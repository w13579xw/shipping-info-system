# -*- coding: utf-8 -*-
"""
结构化生成 + Pydantic Schema 校验 + 报错自修复 + 无 Key 演示降级服务
支持三类权威证据源：港口知识图谱（[图谱]）、航运事实百科（[百科N]）、航运新闻（[新闻N]）
"""

import os
import time
from typing import Any, Dict, List, Set

from app01.services.model_router import (
    get_cooldown_seconds,
    get_cooldown_tracker,
    get_extra_headers,
    get_llm_endpoints,
    probe_llm_model,
    resolve_llm_model,  # noqa: F401 - re-exported for backward compatibility
)

from app01.services.agent_planner import run_controlled_plan
from app01.services.schema import (
    MARITIME_JSON_SCHEMA_HINT,
    CitationItem,
    MaritimeQAResponse,
    validate_and_score_response,
)
from app01.services.session_memory import get_session_memory

SYSTEM_PROMPT = (
    "你是专业的航运知识图谱、航运事实百科、实时港口气象与航运资讯问答助手。\n"
    "必须严格遵循以下规则：\n"
    "1. 只能基于下方提供的【港口知识图谱事实】、【航运事实百科证据】、【实时港口气象证据】和【航运新闻检索证据】回答，严禁编造未出现的港口、航线、法规、数据或新闻。\n"
    "2. 如果证据不足以回答问题，或问题明显超出航运知识与资讯范围，必须将 refusal 设为 true、confidence 设为 \"low\"，并给出明确 refusal_reason。\n"
    "3. 非拒答时，answer 中的关键事实句后必须附带引用标注，例如 [图谱]、[百科1]、[新闻1] 或 [实时气象]；citations 数组中的 source_id 必须严格来自允许的引用编号集合，且每项的 source_type 必须严格取 \"knowledge_graph\"、\"maritime_fact\"、\"news\" 或 \"realtime_weather\" 之一，严禁简写为 \"graph\"。\n"
    "4. 必须仅输出一个合法的 JSON 对象，不要包含额外解释、Markdown 标题或前后缀文字。\n\n"
    f"目标 JSON Schema：\n{MARITIME_JSON_SCHEMA_HINT}"
)


def _build_evidence_prompt(question: str, retrieval: Dict[str, Any]) -> tuple[str, Set[str], Dict[str, Dict[str, str]]]:
    valid_ids: Set[str] = set()
    source_meta: Dict[str, Dict[str, str]] = {}
    slots: List[str] = []

    graph = retrieval["graph"]
    if graph.get("hit") and graph.get("triples"):
        valid_ids.add("图谱")
        entities_str = "、".join(graph.get("entity_names", [])[:5]) or "港口知识图谱"
        source_meta["图谱"] = {
            "source_type": "knowledge_graph",
            "title": f"港口知识图谱（{entities_str}）",
            "ref_id": graph.get("cypher", "")[:120],
        }
        summary_clipped = graph["summary_text"][:900]
        slots.append(
            "【港口知识图谱事实】（引用编号：[图谱]）\n"
            f"识别实体：{', '.join(graph.get('entities', []))}\n"
            f"三元组事实：\n{summary_clipped}"
        )
    else:
        slots.append("【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）")

    weather = retrieval.get("weather")
    if weather and weather.get("available"):
        valid_ids.add("实时气象")
        source_meta["实时气象"] = {
            "source_type": "realtime_weather",
            "title": f"{weather.get('port', '港口')}实时气象（Open-Meteo）",
            "ref_id": weather.get("url", ""),
        }
        slots.append(
            "【实时港口气象证据】（引用编号：[实时气象]）\n"
            f"{weather['summary_text']}"
        )

    all_docs = retrieval.get("final_news", [])
    fact_docs = [d for d in all_docs if d.get("doc_type") == "maritime_fact"]
    news_docs = [d for d in all_docs if d.get("doc_type") != "maritime_fact"]

    if fact_docs:
        fact_blocks: List[str] = []
        for item in fact_docs:
            sid = item["source_id"]
            valid_ids.add(sid)
            source_meta[sid] = {
                "source_type": "maritime_fact",
                "title": item["title"],
                "ref_id": item["article_id"],
            }
            fact_blocks.append(
                f"[{sid}] 词条：{item['title']}（分类：{item.get('category', '航运百科')}，来源：{item.get('source', '维基百科')}）\n"
                f"内容：{item['text'][:550]}"
            )
        slots.append("【航运事实百科证据】\n" + "\n\n".join(fact_blocks))
    else:
        slots.append("【航运事实百科证据】\n（未检索到相关航运事实百科切片）")

    if news_docs:
        news_blocks: List[str] = []
        for item in news_docs:
            sid = item["source_id"]
            valid_ids.add(sid)
            source_meta[sid] = {
                "source_type": "news",
                "title": item["title"],
                "ref_id": item["article_id"],
            }
            news_blocks.append(
                f"[{sid}] 标题：{item['title']}（日期：{item['date']}，article_id：{item['article_id']}）\n"
                f"片段：{item['text'][:550]}"
            )
        slots.append("【航运新闻检索证据】\n" + "\n\n".join(news_blocks))
    else:
        slots.append("【航运新闻检索证据】\n（未检索到足够相关的航运新闻切片）")

    user_prompt = (
        f"用户问题：{question}\n"
        f"允许使用的引用编号：{sorted(valid_ids) if valid_ids else '无（请拒答）'}\n\n"
        + "\n\n".join(slots)
    )
    return user_prompt, valid_ids, source_meta


def _build_retrieval_fallback(
    question: str,
    retrieval: Dict[str, Any],
    source_meta: Dict[str, Dict[str, str]],
    reason: str = "retrieval_only_mode",
) -> MaritimeQAResponse:
    """无 LLM Key 或调用失败时，用多路检索真实证据直接组装合规结构化回答。"""
    graph = retrieval["graph"]
    all_docs = retrieval.get("final_news", [])
    fact_docs = [d for d in all_docs if d.get("doc_type") == "maritime_fact"]
    news_docs = [d for d in all_docs if d.get("doc_type") != "maritime_fact"]
    citations: List[CitationItem] = []
    parts: List[str] = []
    entities: List[str] = list(graph.get("entity_names", []))

    if graph.get("hit") and graph.get("triples"):
        triple_samples = [
            f"{t['subject']}（{t['predicate']}）{t['object']}"
            for t in graph["triples"][:8]
        ]
        parts.append("知识图谱检索结果显示：" + "；".join(triple_samples) + " [图谱]。")
        meta = source_meta["图谱"]
        citations.append(
            CitationItem(
                source_id="图谱",
                source_type="knowledge_graph",
                title=meta["title"],
                ref_id=meta["ref_id"],
            )
        )

    if fact_docs:
        fact_lines: List[str] = []
        for item in fact_docs[:3]:
            sid = item["source_id"]
            snippet = item["text"].replace("\n", " ")[:120]
            fact_lines.append(f"《{item['title']}》（{item.get('category', '航运百科')}）：{snippet}… [{sid}]")
            citations.append(
                CitationItem(
                    source_id=sid,
                    source_type="maritime_fact",
                    title=item["title"],
                    ref_id=item["article_id"],
                )
            )
        parts.append("权威航运事实百科：\n" + "\n".join(f"- {ln}" for ln in fact_lines))

    if news_docs:
        news_lines: List[str] = []
        for item in news_docs[:3]:
            sid = item["source_id"]
            snippet = item["text"].replace("\n", " ")[:120]
            news_lines.append(f"《{item['title']}》（{item['date']}）提到：{snippet}… [{sid}]")
            citations.append(
                CitationItem(
                    source_id=sid,
                    source_type="news",
                    title=item["title"],
                    ref_id=item["article_id"],
                )
            )
        parts.append("相关航运资讯摘要：\n" + "\n".join(f"- {ln}" for ln in news_lines))

    weather = retrieval.get("weather")
    if weather and weather.get("available"):
        parts.append(f"实时港口气象：{weather['summary_text']} [实时气象]。")
        meta = source_meta.get("实时气象") or {
            "title": f"{weather.get('port', '港口')}实时气象（Open-Meteo）",
            "ref_id": weather.get("url", ""),
        }
        citations.append(
            CitationItem(
                source_id="实时气象",
                source_type="realtime_weather",
                title=meta["title"],
                ref_id=meta["ref_id"],
            )
        )
        if weather.get("port") and weather["port"] not in entities:
            entities.append(weather["port"])

    if not parts:
        return MaritimeQAResponse(
            answer="抱歉，当前航运知识图谱、事实百科与航运新闻库中未检索到与该问题直接相关的依据，无法给出可靠回答。",
            citations=[],
            entities=[],
            confidence="low",
            refusal=True,
            refusal_reason="知识图谱未命中且多路检索最高相关性低于安全阈值。",
        )

    if reason == "login_required":
        note = "（当前未登录，仅启用免费只读检索演示模式；点击右上角登录后即可解锁大模型深度问答、BGE-M3 实时向量召回与 BGE-Reranker 精排）"
    elif reason == "no_api_key":
        note = "（当前为多路检索直出模式，配置 OPENAI_API_KEY 或 vLLM 后将自动生成深度综合总结）"
    else:
        note = ""
    answer_text = "\n\n".join(parts) + (f"\n\n{note}" if note else "")
    return MaritimeQAResponse(
        answer=answer_text,
        citations=citations,
        entities=entities[:8],
        confidence="high" if ((graph.get("hit") or fact_docs) and news_docs) or fact_docs else "medium",
        refusal=False,
        refusal_reason="",
    )


def answer_question(question: str, allow_external_api: bool = True, session_id: str = "") -> Dict[str, Any]:
    """执行短期记忆改写 + 受控 Agent 规划/多路召回 + 结构化生成与校验，返回答案与全链路白盒追踪。"""
    t_total = time.perf_counter()
    mem_store = get_session_memory()
    mem_trace = mem_store.rewrite_with_memory(session_id, question)
    effective_question = mem_trace["rewritten_question"]

    retrieval = run_controlled_plan(
        effective_question,
        allow_external_api=allow_external_api,
        max_steps=3,
    )
    retrieval["trace"].setdefault("agent", {})["memory"] = mem_trace
    user_prompt, valid_ids, source_meta = _build_evidence_prompt(effective_question, retrieval)

    def _record_and_pack(structured_payload: Dict[str, Any], validation_payload: Dict[str, Any]) -> Dict[str, Any]:
        if session_id:
            ent_list = list(structured_payload.get("entities") or [])
            if not ent_list:
                ent_list = list(retrieval["graph"].get("entity_names", []))
            mem_summary = mem_store.record_turn(
                session_id=session_id,
                question=question,
                rewritten_question=effective_question,
                answer=structured_payload.get("answer", ""),
                entities=ent_list,
                refusal=bool(structured_payload.get("refusal")),
            )
            retrieval["trace"]["agent"]["memory"]["after"] = mem_summary
        return {
            "structured": structured_payload,
            "validation": validation_payload,
            "trace": retrieval["trace"],
            "evidence": {
                "graph": retrieval["graph"],
                "news": retrieval["final_news"],
                "weather": retrieval.get("weather"),
            },
        }

    # 1. 证据不足前置安全拒答
    if not retrieval["evidence_sufficient"]:
        refusal_obj = MaritimeQAResponse(
            answer="抱歉，当前航运知识图谱、事实百科与航运新闻库中未检索到与您问题直接相关的依据，为避免模型幻觉，已拒答该问题。",
            citations=[],
            entities=retrieval["graph"].get("entity_names", []),
            confidence="low",
            refusal=True,
            refusal_reason="图谱未命中目标实体且多路检索相关性低于阈值。",
        )
        retrieval["trace"]["timings_ms"]["generation"] = 0.0
        retrieval["trace"]["timings_ms"]["total"] = round((time.perf_counter() - t_total) * 1000, 2)
        return _record_and_pack(
            refusal_obj.model_dump(),
            {
                "json_valid": True,
                "schema_valid": True,
                "citation_valid": True,
                "refusal_valid": True,
                "repaired": False,
                "mode": "pre_retrieval_refusal",
            },
        )

    llm_endpoints = get_llm_endpoints()
    use_json_mode = os.getenv("OPENAI_JSON_MODE", "auto").strip().lower()

    # 2. 未登录门禁：不触发任何外部 API，仅返回免费只读检索摘要
    if not allow_external_api:
        fallback = _build_retrieval_fallback(effective_question, retrieval, source_meta, reason="login_required")
        retrieval["trace"]["timings_ms"]["generation"] = 0.0
        retrieval["trace"]["timings_ms"]["total"] = round((time.perf_counter() - t_total) * 1000, 2)
        return _record_and_pack(
            fallback.model_dump(),
            {
                "json_valid": True,
                "schema_valid": True,
                "citation_valid": True,
                "refusal_valid": True,
                "repaired": False,
                "requires_login": True,
                "mode": "retrieval_only_login_required",
            },
        )

    # 3. 无任何可用 LLM 端点时走纯净检索演示降级
    if not llm_endpoints:
        fallback = _build_retrieval_fallback(effective_question, retrieval, source_meta, reason="no_api_key")
        retrieval["trace"]["timings_ms"]["generation"] = 0.0
        retrieval["trace"]["timings_ms"]["total"] = round((time.perf_counter() - t_total) * 1000, 2)
        return _record_and_pack(
            fallback.model_dump(),
            {
                "json_valid": True,
                "schema_valid": True,
                "citation_valid": True,
                "refusal_valid": True,
                "repaired": False,
                "mode": "retrieval_only_no_key",
            },
        )

    # 4. 主/备自动降级路由（3090 微调模型优先 -> 超时/离线/鉴权失败自动冷却并切换 DeepSeek）
    cooldown = get_cooldown_tracker()
    cooldown_sec = get_cooldown_seconds()
    has_primary = any(ep["tier"] == "primary" for ep in llm_endpoints)
    has_fallback = len(llm_endpoints) > 1
    t_gen = time.perf_counter()
    fallback_triggered = False
    fallback_reason = ""
    routing_info: Dict[str, Any] = {
        "configured_primary": has_primary,
        "selected_tier": "",
        "model": "",
        "fallback_triggered": False,
        "fallback_reason": "",
        "primary_cooldown_remaining_s": 0.0,
    }

    def _create_completion(client: Any, model_id: str, msgs: List[Dict[str, str]], temp: float, req_timeout: Any) -> Any:
        if use_json_mode not in ("false", "0", "off", "no"):
            try:
                return client.chat.completions.create(
                    model=model_id,
                    messages=msgs,
                    temperature=temp,
                    max_tokens=1024,
                    response_format={"type": "json_object"},
                    timeout=req_timeout,
                )
            except Exception:
                pass
        return client.chat.completions.create(
            model=model_id,
            messages=msgs,
            temperature=temp,
            max_tokens=1024,
            timeout=req_timeout,
        )

    structured_dict: Dict[str, Any] | None = None
    validation_info: Dict[str, Any] | None = None
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    for idx, ep in enumerate(llm_endpoints):
        tier = ep["tier"]
        is_last = idx == len(llm_endpoints) - 1
        if tier == "primary" and has_fallback:
            in_cd, remain_s, last_err = cooldown.is_in_cooldown("llm")
            if in_cd:
                fallback_triggered = True
                fallback_reason = f"primary_in_cooldown ({remain_s}s)"
                routing_info["primary_cooldown_remaining_s"] = remain_s
                continue

        ok_probe, model_name, probe_err = probe_llm_model(
            ep["base_url"],
            ep["model"],
            api_key=ep["api_key"],
            timeout_sec=min(ep["connect_timeout"], 2.5),
        )
        if not ok_probe:
            if tier == "primary":
                cooldown.mark_failed("llm", probe_err or "probe_failed", cooldown_sec)
                if not is_last:
                    fallback_triggered = True
                    fallback_reason = f"primary_unreachable: {probe_err}"
                    continue
            model_name = "local-finetuned" if ep["model"].lower() == "auto" else ep["model"]

        repaired = False
        try:
            from openai import OpenAI

            try:
                import httpx

                req_timeout: Any = httpx.Timeout(timeout=ep["timeout"], connect=ep["connect_timeout"])
            except Exception:
                req_timeout = ep["timeout"]
            extra_headers = get_extra_headers(ep["base_url"])
            client = OpenAI(
                api_key=ep["api_key"],
                base_url=ep["base_url"],
                max_retries=0,
                default_headers=extra_headers or None,
            )
            resp = _create_completion(client, model_name, messages, temp=0.1, req_timeout=req_timeout)
            raw_output = resp.choices[0].message.content or ""
            check = validate_and_score_response(
                raw_output,
                valid_source_ids=valid_ids,
                expected_refusal=None,
                allow_minor_punct_fix=True,
            )

            if not (check["json_valid"] and check["schema_valid"] and check["citation_valid"]):
                repaired = True
                repair_messages = messages + [
                    {"role": "assistant", "content": raw_output},
                    {
                        "role": "user",
                        "content": (
                            f"你的上一次 JSON 输出未通过校验：{check['error']}。\n"
                            f"请严格按目标 JSON Schema 修复并仅输出合法 JSON，只能使用引用编号 {sorted(valid_ids)}。"
                        ),
                    },
                ]
                resp2 = _create_completion(client, model_name, repair_messages, temp=0.0, req_timeout=req_timeout)
                raw_output2 = resp2.choices[0].message.content or ""
                check2 = validate_and_score_response(
                    raw_output2,
                    valid_source_ids=valid_ids,
                    expected_refusal=None,
                    allow_minor_punct_fix=True,
                )
                if check2["parsed"] is not None and check2["score"] >= check["score"]:
                    check = check2

            if check["parsed"] is not None:
                if tier == "primary":
                    cooldown.mark_healthy("llm")
                parsed_obj: MaritimeQAResponse = check["parsed"]
                cleaned_citations: List[CitationItem] = []
                for c in parsed_obj.citations:
                    if c.source_id in source_meta:
                        m = source_meta[c.source_id]
                        cleaned_citations.append(
                            CitationItem(
                                source_id=c.source_id,
                                source_type=m["source_type"],  # type: ignore[arg-type]
                                title=m["title"],
                                ref_id=m["ref_id"],
                            )
                        )
                parsed_obj.citations = cleaned_citations
                structured_dict = parsed_obj.model_dump()
                mode_tag = f"llm:{model_name}(fallback)" if fallback_triggered else f"llm:{model_name}"
                validation_info = {
                    "json_valid": check["json_valid"],
                    "schema_valid": check["schema_valid"],
                    "citation_valid": check["citation_valid"],
                    "refusal_valid": check["refusal_valid"],
                    "repaired": repaired,
                    "mode": mode_tag,
                }
                routing_info.update(
                    {
                        "selected_tier": tier,
                        "model": model_name,
                        "fallback_triggered": fallback_triggered,
                        "fallback_reason": fallback_reason,
                    }
                )
                break

            if tier == "primary" and not is_last:
                cooldown.mark_failed("llm", "invalid_json_output", cooldown_sec)
                fallback_triggered = True
                fallback_reason = "primary_invalid_json"
                continue

            fallback = _build_retrieval_fallback(question, retrieval, source_meta, reason="llm_schema_fallback")
            structured_dict = fallback.model_dump()
            validation_info = {
                "json_valid": False,
                "schema_valid": False,
                "citation_valid": True,
                "refusal_valid": True,
                "repaired": repaired,
                "mode": "retrieval_fallback_after_invalid_json",
            }
            routing_info.update(
                {
                    "selected_tier": tier,
                    "model": model_name,
                    "fallback_triggered": fallback_triggered,
                    "fallback_reason": fallback_reason,
                }
            )
            break
        except Exception as exc:
            err_tag = f"{type(exc).__name__}"
            if tier == "primary":
                cooldown.mark_failed("llm", err_tag, cooldown_sec)
                if not is_last:
                    fallback_triggered = True
                    fallback_reason = f"primary_error: {err_tag}"
                    continue
            fallback = _build_retrieval_fallback(question, retrieval, source_meta, reason="llm_error_fallback")
            structured_dict = fallback.model_dump()
            validation_info = {
                "json_valid": True,
                "schema_valid": True,
                "citation_valid": True,
                "refusal_valid": True,
                "repaired": False,
                "mode": "retrieval_fallback_on_api_error",
            }
            routing_info.update(
                {
                    "selected_tier": tier,
                    "model": model_name,
                    "fallback_triggered": fallback_triggered,
                    "fallback_reason": fallback_reason or err_tag,
                }
            )

    if structured_dict is None or validation_info is None:
        fallback = _build_retrieval_fallback(question, retrieval, source_meta, reason="llm_error_fallback")
        structured_dict = fallback.model_dump()
        validation_info = {
            "json_valid": True,
            "schema_valid": True,
            "citation_valid": True,
            "refusal_valid": True,
            "repaired": False,
            "mode": "retrieval_fallback_on_api_error",
        }

    retrieval["trace"]["llm_routing"] = routing_info
    retrieval["trace"]["timings_ms"]["generation"] = round((time.perf_counter() - t_gen) * 1000, 2)
    retrieval["trace"]["timings_ms"]["total"] = round((time.perf_counter() - t_total) * 1000, 2)

    return _record_and_pack(structured_dict, validation_info)
