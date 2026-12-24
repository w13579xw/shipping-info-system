# -*- coding: utf-8 -*-
"""
受控多步规划器（Planning 模块 · 奥卡姆剃刀路由 + 硬步数预算 max_steps <= 3）
- 常规单轮/越界问题走 fast_rag（避免简单查表题浪费 3-5 倍延迟）
- 仅在检测到「实时港口气象 / 明确日期筛选 / 运价指数速览 / 多港口对比」时进入 agent_planned
- 所有工具调用强制经过 Pydantic Schema 校验；任何异常或超预算立即回退到确定性三路检索
"""

import re
import time
from typing import Any, Dict, List, Optional, Tuple

from app01.services.agent_tools import execute_tool, resolve_port_coord
from app01.services.hybrid_retriever import retrieve_multirecall
from app01.services.port_kg import get_port_kg
from app01.services.session_memory import extract_date_range

_WEATHER_KEYWORDS = re.compile(r"(天气|风力|风速|气温|阵风|台风|气象|海况)")
_FREIGHT_INDEX_PATTERN = re.compile(r"\b(SCFI|CCFI|BDI)\b|(运价指数|干散货指数)", re.IGNORECASE)
_HARD_MAX_STEPS = 3


def _detect_freight_index(question: str) -> Optional[str]:
    q_up = (question or "").upper()
    hits = [code for code in ("SCFI", "CCFI", "BDI") if code in q_up]
    if len(hits) == 1:
        return hits[0]
    if len(hits) >= 2 or "运价指数" in question or "干散货指数" in question:
        return "ALL"
    return None


def classify_route(question: str, graph_res: Optional[Dict[str, Any]] = None) -> Tuple[str, str]:
    """轻量路由判定：返回 (route, reason)。"""
    q = (question or "").strip()
    if not q:
        return "fast_rag", "empty"

    # 1. 明确港口/海事语境的实时气象查询（严防“明天杭州温度”误触港口工具）
    if _WEATHER_KEYWORDS.search(q) and resolve_port_coord(q) is not None:
        return "agent_planned", "port_realtime_weather"

    # 2. 明确 SCFI / CCFI / BDI 运价指数查询
    if _detect_freight_index(q) is not None:
        return "agent_planned", "freight_index_brief"

    # 3. 明确日期区间的新闻检索
    if extract_date_range(q) is not None:
        return "agent_planned", "date_bounded_news"

    # 4. 多港口/多国家对比（2+ 独立图谱实体）
    kg_info = graph_res if graph_res is not None else get_port_kg().query(q)
    entities = kg_info.get("entity_names") or []
    if len(set(entities)) >= 2 and any(k in q for k in ("对比", "比较", "分别", "各自", "哪个更", "和")):
        return "agent_planned", "multi_entity_compare"

    return "fast_rag", "standard_multirecall"


def _build_plan(question: str, reason: str, max_steps: int) -> List[Tuple[str, Dict[str, Any]]]:
    budget = max(1, min(int(max_steps), _HARD_MAX_STEPS))
    plan: List[Tuple[str, Dict[str, Any]]] = []

    if reason == "port_realtime_weather":
        coord = resolve_port_coord(question)
        port_label = coord[0] if coord else question[:20]
        plan.append(("get_port_weather", {"port_or_city": port_label}))
        plan.append(("query_port_kg", {"query": question[:120]}))
        if budget >= 3:
            plan.append(("search_maritime_news", {"query": f"{port_label} 港口 航运", "mode": "bm25", "top_k": 3}))
    elif reason == "freight_index_brief":
        idx_name = _detect_freight_index(question) or "ALL"
        plan.append(("get_freight_index_brief", {"index_name": idx_name, "top_k": 4}))
        plan.append(("query_port_kg", {"query": question[:120]}))
        if budget >= 3:
            plan.append(("search_maritime_facts", {"query": f"{idx_name} 运价指数", "top_k": 2}))
    elif reason == "date_bounded_news":
        dr = extract_date_range(question)
        s_d, e_d = dr if dr else ("", "")
        plan.append(("search_maritime_news", {"query": question[:120], "start_date": s_d, "end_date": e_d, "mode": "hybrid", "top_k": 5}))
        plan.append(("query_port_kg", {"query": question[:120]}))
    elif reason == "multi_entity_compare":
        plan.append(("query_port_kg", {"query": question[:120]}))
        plan.append(("search_maritime_news", {"query": question[:120], "mode": "hybrid", "top_k": 4}))
        if budget >= 3:
            plan.append(("search_maritime_facts", {"query": question[:120], "top_k": 2}))

    return plan[:budget]


def run_controlled_plan(
    question: str,
    allow_external_api: bool = True,
    max_steps: int = _HARD_MAX_STEPS,
) -> Dict[str, Any]:
    """
    执行受控规划或快速三路召回，返回与 retrieve_multirecall 兼容的统一结构（附带 trace.agent）。
    """
    t0 = time.perf_counter()
    budget = max(1, min(int(max_steps), _HARD_MAX_STEPS))
    route, reason = classify_route(question)

    if route != "agent_planned":
        retrieval = retrieve_multirecall(
            question,
            enable_vector=allow_external_api,
            enable_rerank=allow_external_api,
        )
        retrieval["weather"] = None
        retrieval["trace"]["agent"] = {
            "route": "fast_rag",
            "reason": reason,
            "max_steps": budget,
            "steps_executed": 0,
            "fallback_triggered": False,
            "tool_calls": [],
        }
        return retrieval

    plan = _build_plan(question, reason, budget)
    tool_logs: List[Dict[str, Any]] = []
    graph_res: Dict[str, Any] = {
        "hit": False,
        "backend_mode": "agent_skipped",
        "entities": [],
        "entity_names": [],
        "cypher": "",
        "triples": [],
        "summary_text": "",
        "elapsed_ms": 0.0,
    }
    weather_res: Optional[Dict[str, Any]] = None
    doc_pool: List[Dict[str, Any]] = []
    seen_chunks = set()
    vec_status = "skipped_by_plan"
    rerank_mode = "disabled"
    any_error = False

    for tool_name, raw_args in plan[:budget]:
        outcome = execute_tool(tool_name, raw_args, allow_external_api=allow_external_api)
        tool_logs.append({
            "tool": tool_name,
            "ok": outcome["ok"],
            "elapsed_ms": outcome["elapsed_ms"],
            "error": outcome.get("error", ""),
            "args": outcome.get("args", raw_args),
        })
        if not outcome["ok"]:
            any_error = True
            continue
        data = outcome["data"] or {}
        if tool_name == "query_port_kg":
            graph_res = data.get("graph", graph_res)
        elif tool_name == "get_port_weather":
            if data.get("available"):
                weather_res = data
        elif tool_name in ("search_maritime_news", "search_maritime_facts", "get_freight_index_brief"):
            if tool_name == "search_maritime_news":
                vec_status = data.get("vec_status", vec_status)
                rerank_mode = data.get("rerank_mode", rerank_mode)
            for item in data.get("items", []):
                cid = item.get("chunk_id") or item.get("article_id")
                if cid not in seen_chunks:
                    seen_chunks.add(cid)
                    doc_pool.append(dict(item))

    # 若规划执行失败且无任何可用证据，安全回退到确定性三路召回
    fallback_triggered = False
    if any_error and not graph_res.get("hit") and not doc_pool and not weather_res:
        fallback_triggered = True
        retrieval = retrieve_multirecall(
            question,
            enable_vector=allow_external_api,
            enable_rerank=allow_external_api,
        )
        retrieval["weather"] = None
        retrieval["trace"]["agent"] = {
            "route": "agent_planned",
            "reason": reason,
            "max_steps": budget,
            "steps_executed": len(tool_logs),
            "fallback_triggered": True,
            "tool_calls": tool_logs,
        }
        return retrieval

    # 分配 [百科N] / [新闻N] 引用编号（上限 6 条防 prompt 膨胀）
    final_docs = doc_pool[:6]
    fact_idx = 0
    news_idx = 0
    for item in final_docs:
        if item.get("doc_type") == "maritime_fact":
            fact_idx += 1
            item["source_id"] = f"百科{fact_idx}"
        else:
            news_idx += 1
            item["source_id"] = f"新闻{news_idx}"

    evidence_sufficient = bool(graph_res.get("hit")) or bool(final_docs) or bool(weather_res)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "evidence_sufficient": evidence_sufficient,
        "graph": graph_res,
        "final_news": final_docs,
        "weather": weather_res,
        "trace": {
            "timings_ms": {
                "graph": graph_res.get("elapsed_ms", 0.0),
                "bm25": 0.0,
                "vector": 0.0,
                "rerank": 0.0,
                "retrieval_total": total_ms,
            },
            "vector_status": vec_status,
            "rerank_mode": rerank_mode,
            "counts": {
                "graph_triples": len(graph_res.get("triples", [])),
                "bm25_hits": len(final_docs),
                "vector_hits": 0,
                "fused_candidates": len(doc_pool),
                "final_evidence": len(final_docs) + (1 if weather_res else 0),
            },
            "top_scores": {
                "max_bm25": round(max((float(x.get("bm25_score") or x.get("score") or 0.0) for x in final_docs), default=0.0), 4),
                "bm25_coverage": 1.0 if final_docs else 0.0,
                "max_vector": round(max((float(x.get("vector_score") or 0.0) for x in final_docs), default=0.0), 4),
                "max_rerank": round(max((float(x.get("rerank_score") or 0.0) for x in final_docs), default=0.0), 4),
            },
            "bm25_preview": [
                {"title": h["title"], "article_id": h["article_id"], "score": round(float(h.get("score") or 0.0), 4)}
                for h in final_docs[:5]
            ],
            "vector_preview": [],
            "agent": {
                "route": "agent_planned",
                "reason": reason,
                "max_steps": budget,
                "steps_executed": len(tool_logs),
                "fallback_triggered": fallback_triggered,
                "tool_calls": tool_logs,
            },
        },
    }
