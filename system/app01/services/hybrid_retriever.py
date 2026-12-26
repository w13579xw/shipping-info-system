# -*- coding: utf-8 -*-
"""
并行三路召回 + RRF 融合 + 可选 BGE-Reranker 精排引擎
路 1：港口知识图谱（内存图 / 可选 Neo4j）
路 2：航运新闻 BM25 稀疏召回
路 3：航运新闻 BGE-M3 持久化向量语义召回
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import requests

from app01.services.news_store import get_news_store
from app01.services.port_kg import get_port_kg


def rrf_fuse(
    bm25_hits: List[Dict[str, Any]],
    vector_hits: List[Dict[str, Any]],
    k: int = 60,
    max_chunks_per_article: int = 2,
    top_n: int = 12,
) -> List[Dict[str, Any]]:
    """倒数排名融合（Reciprocal Rank Fusion），按文章限额防止单篇新闻占满槽位。"""
    merged: Dict[str, Dict[str, Any]] = {}

    for rank, item in enumerate(bm25_hits, start=1):
        cid = item["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                **item,
                "rrf_score": 0.0,
                "bm25_score": None,
                "bm25_rank": None,
                "vector_score": None,
                "vector_rank": None,
                "rerank_score": None,
                "channels": [],
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["bm25_score"] = item["score"]
        entry["bm25_rank"] = rank
        if "bm25" not in entry["channels"]:
            entry["channels"].append("bm25")

    for rank, item in enumerate(vector_hits, start=1):
        cid = item["chunk_id"]
        entry = merged.setdefault(
            cid,
            {
                **item,
                "rrf_score": 0.0,
                "bm25_score": None,
                "bm25_rank": None,
                "vector_score": None,
                "vector_rank": None,
                "rerank_score": None,
                "channels": [],
            },
        )
        entry["rrf_score"] += 1.0 / (k + rank)
        entry["vector_score"] = item["score"]
        entry["vector_rank"] = rank
        if "vector" not in entry["channels"]:
            entry["channels"].append("vector")

    ranked = sorted(merged.values(), key=lambda x: x["rrf_score"], reverse=True)
    for item in ranked:
        item["rrf_score"] = round(item["rrf_score"], 6)

    deduped: List[Dict[str, Any]] = []
    article_counts: Dict[str, int] = {}
    for item in ranked:
        aid = item["article_id"]
        cnt = article_counts.get(aid, 0)
        if cnt >= max_chunks_per_article:
            continue
        article_counts[aid] = cnt + 1
        deduped.append(item)
        if len(deduped) >= top_n:
            break
    return deduped


def rerank_candidates(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], str, float]:
    """调用兼容 /v1/rerank 接口（支持主/备自动降级），无 Key 或全部失败时自动降级 RRF。"""
    t0 = time.perf_counter()
    if not candidates:
        return [], "no_candidates", 0.0

    from app01.services.model_router import (
        get_cooldown_seconds,
        get_cooldown_tracker,
        get_extra_headers,
        get_rerank_endpoints,
    )

    rerank_enabled = os.getenv("ENABLE_RERANK", "true").lower() in ("1", "true", "yes")
    endpoints = get_rerank_endpoints()
    if not rerank_enabled or not endpoints:
        return candidates[:top_k], "rrf_fallback", round((time.perf_counter() - t0) * 1000, 2)

    docs = [f"{c['title']}\n{c['text']}" for c in candidates]
    cooldown = get_cooldown_tracker()
    cooldown_sec = get_cooldown_seconds()
    has_fallback = len(endpoints) > 1
    fallback_used = False

    for idx, ep in enumerate(endpoints):
        tier = ep["tier"]
        if tier == "primary" and has_fallback:
            in_cd, _, _ = cooldown.is_in_cooldown("rerank")
            if in_cd:
                fallback_used = True
                continue
        base_url = ep["base_url"].rstrip("/")
        model = ep["model"]
        try:
            resp = requests.post(
                f"{base_url}/rerank",
                headers={
                    "Authorization": f"Bearer {ep['api_key']}",
                    "Content-Type": "application/json",
                    **get_extra_headers(base_url),
                },
                json={
                    "model": model,
                    "query": query,
                    "documents": docs,
                    "top_n": min(top_k, len(docs)),
                    "return_documents": False,
                },
                timeout=ep["timeout"],
            )
            resp.raise_for_status()
            data = resp.json()
            results = data.get("results") or data.get("data") or []
            reranked: List[Dict[str, Any]] = []
            for item in results:
                ridx = item.get("index")
                if ridx is None or ridx < 0 or ridx >= len(candidates):
                    continue
                cand = dict(candidates[ridx])
                cand["rerank_score"] = round(float(item.get("relevance_score", item.get("score", 0.0))), 4)
                reranked.append(cand)
            if reranked:
                if tier == "primary":
                    cooldown.mark_healthy("rerank")
                mode_tag = f"rerank:{model}(fallback)" if fallback_used else f"rerank:{model}"
                return reranked[:top_k], mode_tag, round((time.perf_counter() - t0) * 1000, 2)
        except Exception as exc:
            if tier == "primary":
                cooldown.mark_failed("rerank", type(exc).__name__, cooldown_sec)
                if idx < len(endpoints) - 1:
                    fallback_used = True
                    continue

    return candidates[:top_k], "rrf_fallback_on_error", round((time.perf_counter() - t0) * 1000, 2)


def retrieve_multirecall(
    question: str,
    bm25_top_k: int = 20,
    vector_top_k: int = 20,
    final_top_k: int = 5,
    enable_graph: bool = True,
    enable_bm25: bool = True,
    enable_vector: bool = True,
    enable_rerank: bool = True,
) -> Dict[str, Any]:
    """执行并行三路召回、RRF 融合与可选 Rerank，返回完整证据与白盒追踪信息。"""
    t_start = time.perf_counter()
    kg = get_port_kg()
    store = get_news_store()

    def run_graph():
        if not enable_graph:
            return {"hit": False, "backend_mode": "disabled", "entities": [], "entity_names": [], "cypher": "", "triples": [], "summary_text": "", "elapsed_ms": 0.0}
        return kg.query(question)

    def run_bm25():
        if not enable_bm25:
            return [], 0.0
        return store.search_bm25(question, top_k=bm25_top_k)

    def run_vector():
        if not enable_vector:
            return [], 0.0, "disabled"
        return store.search_vector(question, top_k=vector_top_k)

    with ThreadPoolExecutor(max_workers=3) as pool:
        f_graph = pool.submit(run_graph)
        f_bm25 = pool.submit(run_bm25)
        f_vec = pool.submit(run_vector)

        graph_res = f_graph.result()
        bm25_hits, bm25_ms = f_bm25.result()
        vec_hits, vec_ms, vec_status = f_vec.result()

    fused = rrf_fuse(bm25_hits, vec_hits, k=60, max_chunks_per_article=2, top_n=12)

    if enable_rerank:
        final_news, rerank_mode, rerank_ms = rerank_candidates(question, fused, top_k=final_top_k)
    else:
        final_news = fused[:final_top_k]
        rerank_mode = "disabled"
        rerank_ms = 0.0

    # 按 doc_type 为最终证据分别分配可引用编号：百科1..M 与 新闻1..N
    fact_idx = 0
    news_idx = 0
    for item in final_news:
        if item.get("doc_type") == "maritime_fact":
            fact_idx += 1
            item["source_id"] = f"百科{fact_idx}"
        else:
            news_idx += 1
            item["source_id"] = f"新闻{news_idx}"

    # 相关性与充分性判断（结合图谱命中、语义向量/重排分、BM25 实词覆盖率防误触发）
    max_bm25 = max((h["score"] for h in bm25_hits), default=0.0)
    max_vec = max((h["score"] for h in vec_hits), default=0.0)
    max_rerank = max((h.get("rerank_score") or 0.0 for h in final_news), default=0.0)

    generic_fillers = {
        "请问", "告诉", "帮我", "能否", "可以", "什么", "哪些", "怎么", "怎么样", "如何",
        "为什么", "近期", "最近", "最新", "今天", "明天", "昨天", "现在", "目前",
        "动态", "情况", "信息", "资料", "新闻", "新闻动态", "报道", "相关", "一下", "一些",
    }
    shipping_domain_terms = {
        "航运", "海运", "航线", "港口", "码头", "船舶", "货船", "集装箱", "运价", "运费",
        "船公司", "班轮", "船队", "船员", "海事", "马士基", "中远", "达飞", "赫伯罗特",
        "地中海航运", "长荣", "油轮", "散货", "造船", "船厂", "吞吐量", "贸易", "关税",
        "提单", "物流", "供应链", "港口群", "苏伊士", "巴拿马", "红海", "波罗的海",
    }
    raw_q_tokens = [t for t in store.bm25._tokenize(question) if len(t) >= 2] if store.bm25 else []
    q_meaningful = list(dict.fromkeys(t for t in raw_q_tokens if t not in generic_fillers))
    bm25_cov = 0.0
    matched_meaningful: List[str] = []
    if bm25_hits and q_meaningful and store.bm25:
        top_doc_text = f"{bm25_hits[0]['title']} {bm25_hits[0]['text']}"
        top_doc_tokens = set(store.bm25._tokenize(top_doc_text))
        matched_meaningful = [t for t in q_meaningful if t in top_doc_tokens]
        bm25_cov = len(matched_meaningful) / len(q_meaningful)

    has_domain_match = any(
        any(dom in tok for dom in shipping_domain_terms)
        for tok in matched_meaningful
    )
    bm25_sufficient = (
        len(final_news) > 0
        and max_bm25 >= 3.5
        and bm25_cov >= 0.35
        and (len(matched_meaningful) >= 2 or has_domain_match)
    )
    semantic_sufficient = len(final_news) > 0 and (max_rerank >= 0.25 or max_vec >= 0.48)
    news_sufficient = bm25_sufficient or semantic_sufficient
    evidence_sufficient = bool(graph_res.get("hit")) or news_sufficient

    total_ms = round((time.perf_counter() - t_start) * 1000, 2)

    return {
        "evidence_sufficient": evidence_sufficient,
        "graph": graph_res,
        "final_news": final_news,
        "trace": {
            "timings_ms": {
                "graph": graph_res.get("elapsed_ms", 0.0),
                "bm25": bm25_ms,
                "vector": vec_ms,
                "rerank": rerank_ms,
                "retrieval_total": total_ms,
            },
            "vector_status": vec_status,
            "rerank_mode": rerank_mode,
            "counts": {
                "graph_triples": len(graph_res.get("triples", [])),
                "bm25_hits": len(bm25_hits),
                "vector_hits": len(vec_hits),
                "fused_candidates": len(fused),
                "final_evidence": len(final_news),
            },
            "top_scores": {
                "max_bm25": round(max_bm25, 4),
                "bm25_coverage": round(bm25_cov, 4),
                "max_vector": round(max_vec, 4),
                "max_rerank": round(max_rerank, 4),
            },
            "bm25_preview": [
                {"title": h["title"], "article_id": h["article_id"], "score": h["score"]}
                for h in bm25_hits[:5]
            ],
            "vector_preview": [
                {"title": h["title"], "article_id": h["article_id"], "score": h["score"]}
                for h in vec_hits[:5]
            ],
        },
    }
