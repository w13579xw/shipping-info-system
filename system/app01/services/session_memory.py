# -*- coding: utf-8 -*-
"""
有界短期会话记忆与确定性指代消解查询改写（Memory 模块）
- 零外部数据库依赖，线程安全 LRU 字典（上限 200 会话、每会话最近 5 轮、TTL 2 小时）
- 维护轻量实体槽位（最近提及港口/城市/国家/船司）与日期范围槽位
- 在进入检索前对指代追问执行 Query Rewrite，保持底层检索完全无状态
"""

import re
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from app01.services.port_kg import get_port_kg

_PRONOUN_PATTERN = re.compile(
    r"(该港口|这个港口|那个港口|该港|此港|这个港|那个港|那家公司|这家公司|该船司|这条航线|该航线|那里|这里|它的|它们|它|其)"
)
_FOLLOWUP_CUE_PATTERN = re.compile(
    r"(呢[？?]?$|还有|再查|顺便|最近呢|近况|同期|这段时间|那期间|天气怎么样|风力|风大吗|运价呢|航线呢|新闻呢)"
)
_DATE_RE = re.compile(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})")


def extract_date_range(text: str) -> Optional[Tuple[str, str]]:
    matches = _DATE_RE.findall(text or "")
    if not matches:
        return None
    normalized = [f"{y}/{int(m):02d}/{int(d):02d}" for y, m, d in matches]
    if len(normalized) == 1:
        return (normalized[0], normalized[0])
    return (min(normalized), max(normalized))


class SessionMemoryStore:
    def __init__(self, max_turns: int = 5, max_sessions: int = 200, ttl_sec: int = 7200):
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            sid for sid, st in self._sessions.items()
            if (now - st.get("updated_at", now)) > self.ttl_sec
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)

    def _get_state_locked(self, session_id: str, now: float) -> Optional[Dict[str, Any]]:
        self._evict_expired_locked(now)
        st = self._sessions.get(session_id)
        if st is not None:
            self._sessions.move_to_end(session_id)
        return st

    def rewrite_with_memory(self, session_id: str, question: str) -> Dict[str, Any]:
        sid = (session_id or "").strip()[:64]
        original = (question or "").strip()
        if not sid:
            return {
                "session_id": "",
                "turn_count": 0,
                "slots": {"entities": [], "date_range": None, "last_topic": ""},
                "rewritten": False,
                "original_question": original,
                "rewritten_question": original,
                "rewrite_method": "no_session",
            }

        now = time.monotonic()
        with self._lock:
            st = self._get_state_locked(sid, now)
            if not st or not st["turns"]:
                return {
                    "session_id": sid,
                    "turn_count": 0,
                    "slots": {"entities": [], "date_range": None, "last_topic": ""},
                    "rewritten": False,
                    "original_question": original,
                    "rewritten_question": original,
                    "rewrite_method": "first_turn",
                }
            turn_count = len(st["turns"])
            entities = list(st["entities"])
            date_range = st["date_range"]
            last_topic = st["last_topic"]

        kg = get_port_kg()
        has_explicit_entity = bool(kg.extract_entities(original)) if hasattr(kg, "extract_entities") else False
        if not has_explicit_entity:
            has_explicit_entity = bool(kg.query(original).get("hit"))

        anchor = entities[0] if entities else ""
        rewritten_q = original
        rewritten = False
        method = "passthrough"

        if anchor:
            pronoun_hit = bool(_PRONOUN_PATTERN.search(original))
            followup_hit = bool(_FOLLOWUP_CUE_PATTERN.search(original))
            short_followup = (len(original) < 14 and not has_explicit_entity)

            if pronoun_hit and not has_explicit_entity:
                rewritten_q = _PRONOUN_PATTERN.sub(anchor, original)
                rewritten = rewritten_q != original
                method = "slot_coref"
            elif (followup_hit or short_followup) and not has_explicit_entity:
                rewritten_q = f"{anchor}：{original}"
                rewritten = True
                method = "slot_prepend"

        if date_range and any(k in original for k in ("同期", "这段时间", "那期间", "同样日期")) and not extract_date_range(original):
            s_d, e_d = date_range
            date_hint = s_d if s_d == e_d else f"{s_d} 至 {e_d}"
            rewritten_q = f"{rewritten_q}（时间范围：{date_hint}）"
            rewritten = True
            method = "slot_coref+date" if method != "passthrough" else "slot_date"

        return {
            "session_id": sid,
            "turn_count": turn_count,
            "slots": {
                "entities": entities[:5],
                "date_range": list(date_range) if date_range else None,
                "last_topic": last_topic,
            },
            "rewritten": rewritten,
            "original_question": original,
            "rewritten_question": rewritten_q,
            "rewrite_method": method,
        }

    def record_turn(
        self,
        session_id: str,
        question: str,
        rewritten_question: str,
        answer: str,
        entities: Optional[List[str]] = None,
        date_range: Optional[Tuple[str, str]] = None,
        refusal: bool = False,
    ) -> Dict[str, Any]:
        sid = (session_id or "").strip()[:64]
        if not sid:
            return {"turn_count": 0, "entities": []}

        now = time.monotonic()
        with self._lock:
            self._evict_expired_locked(now)
            st = self._sessions.get(sid)
            if st is None:
                st = {
                    "turns": deque(maxlen=self.max_turns),
                    "entities": [],
                    "date_range": None,
                    "last_topic": "",
                    "updated_at": now,
                }
                self._sessions[sid] = st
            self._sessions.move_to_end(sid)
            st["updated_at"] = now

            st["turns"].append({
                "question": (question or "")[:200],
                "rewritten_question": (rewritten_question or "")[:240],
                "answer_summary": (answer or "")[:160],
                "refusal": bool(refusal),
            })
            if not refusal:
                clean_ents = [str(e).strip() for e in (entities or []) if str(e).strip()]
                if clean_ents:
                    merged: List[str] = []
                    for e in clean_ents + st["entities"]:
                        if e not in merged:
                            merged.append(e)
                    st["entities"] = merged[:6]
                if date_range:
                    st["date_range"] = date_range
                else:
                    inferred_dr = extract_date_range(rewritten_question)
                    if inferred_dr:
                        st["date_range"] = inferred_dr
                st["last_topic"] = (rewritten_question or question)[:60]

            return {
                "turn_count": len(st["turns"]),
                "entities": list(st["entities"][:5]),
                "date_range": list(st["date_range"]) if st["date_range"] else None,
            }

    def reset_session(self, session_id: str) -> bool:
        sid = (session_id or "").strip()[:64]
        if not sid:
            return False
        with self._lock:
            return self._sessions.pop(sid, None) is not None

    def get_session_summary(self, session_id: str) -> Dict[str, Any]:
        sid = (session_id or "").strip()[:64]
        if not sid:
            return {"turn_count": 0, "entities": [], "date_range": None}
        now = time.monotonic()
        with self._lock:
            st = self._get_state_locked(sid, now)
            if not st:
                return {"turn_count": 0, "entities": [], "date_range": None}
            return {
                "turn_count": len(st["turns"]),
                "entities": list(st["entities"][:5]),
                "date_range": list(st["date_range"]) if st["date_range"] else None,
                "last_topic": st["last_topic"],
            }


_MEMORY_SINGLETON: Optional[SessionMemoryStore] = None
_MEMORY_LOCK = threading.Lock()


def get_session_memory() -> SessionMemoryStore:
    global _MEMORY_SINGLETON
    if _MEMORY_SINGLETON is None:
        with _MEMORY_LOCK:
            if _MEMORY_SINGLETON is None:
                _MEMORY_SINGLETON = SessionMemoryStore(max_turns=5, max_sessions=200, ttl_sec=7200)
    return _MEMORY_SINGLETON
