#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
多路检索对比评测脚本：
对比「仅 BM25」vs「仅向量（如已建库）」vs「BM25 + 向量 RRF」vs「多路融合 + Rerank + 图谱」
输出 Recall@5、MRR@5、图谱实体命中率与平均检索延迟（ms）。
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
BENCH_PATH = Path(__file__).resolve().parent / "benchmark_qa.json"

sys.path.insert(0, str(SYSTEM_DIR))
from dotenv import load_dotenv

load_dotenv(SYSTEM_DIR / ".env")

from app01.services.hybrid_retriever import rerank_candidates, rrf_fuse  # noqa: E402
from app01.services.news_store import get_news_store  # noqa: E402
from app01.services.port_kg import get_port_kg  # noqa: E402


def eval_news_mode(items: List[Dict[str, Any]], mode: str, top_k: int = 5) -> Dict[str, Any]:
    store = get_news_store()
    news_items = [x for x in items if x["type"] == "news"]
    hits_at_k = 0
    rr_sum = 0.0
    latencies: List[float] = []

    for row in news_items:
        q = row["query"]
        gold = set(row["gold_article_ids"])
        t0 = time.perf_counter()

        if mode == "bm25":
            bm25_res, _ = store.search_bm25(q, top_k=20)
            dedup_aids: List[str] = []
            for h in bm25_res:
                if h["article_id"] not in dedup_aids:
                    dedup_aids.append(h["article_id"])
            ranked_aids = dedup_aids[:top_k]
        elif mode == "vector":
            vec_res, _, status = store.search_vector(q, top_k=20)
            if status != "ok":
                return {"mode": mode, "skipped": status}
            dedup_aids = []
            for h in vec_res:
                if h["article_id"] not in dedup_aids:
                    dedup_aids.append(h["article_id"])
            ranked_aids = dedup_aids[:top_k]
        elif mode == "rrf":
            bm25_res, _ = store.search_bm25(q, top_k=20)
            vec_res, _, status = store.search_vector(q, top_k=20)
            if status != "ok":
                vec_res = []
            fused = rrf_fuse(bm25_res, vec_res, k=60, max_chunks_per_article=1, top_n=top_k)
            ranked_aids = [h["article_id"] for h in fused]
        else:  # rrf_rerank
            bm25_res, _ = store.search_bm25(q, top_k=20)
            vec_res, _, status = store.search_vector(q, top_k=20)
            if status != "ok":
                vec_res = []
            fused = rrf_fuse(bm25_res, vec_res, k=60, max_chunks_per_article=1, top_n=12)
            reranked, rmode, _ = rerank_candidates(q, fused, top_k=top_k)
            if not rmode.startswith("rerank:"):
                return {"mode": mode, "skipped": rmode}
            ranked_aids = [h["article_id"] for h in reranked]

        latencies.append((time.perf_counter() - t0) * 1000)

        matched_rank = None
        for idx, aid in enumerate(ranked_aids, start=1):
            if aid in gold:
                matched_rank = idx
                break
        if matched_rank is not None:
            hits_at_k += 1
            rr_sum += 1.0 / matched_rank

    n = len(news_items)
    return {
        "mode": mode,
        "skipped": None,
        "count": n,
        "recall_at_5": round(hits_at_k / n, 4) if n else 0.0,
        "mrr_at_5": round(rr_sum / n, 4) if n else 0.0,
        "avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def eval_graph(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    kg = get_port_kg()
    graph_items = [x for x in items if x["type"] == "graph"]
    hit = 0
    latencies: List[float] = []
    for row in graph_items:
        res = kg.query(row["query"])
        latencies.append(res["elapsed_ms"])
        text = res["summary_text"] + " " + " ".join(res["entity_names"])
        if res["hit"] and all(e in text for e in row["gold_entities"] if e):
            hit += 1
    n = len(graph_items)
    return {
        "count": n,
        "hit_rate": round(hit / n, 4) if n else 0.0,
        "avg_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
    }


def main() -> None:
    if not BENCH_PATH.exists():
        raise FileNotFoundError("请先运行 eval/build_retrieval_benchmark.py 生成评测集")
    items = json.loads(BENCH_PATH.read_text(encoding="utf-8"))

    print("### 1. 航运新闻检索评测（N=30）")
    print("| 检索模式 | Recall@5 | MRR@5 | 平均检索耗时 | 备注 |")
    print("| --- | --- | --- | --- | --- |")
    for mode in ("bm25", "vector", "rrf", "rrf_rerank"):
        res = eval_news_mode(items, mode)
        if res.get("skipped"):
            print(f"| {mode} | - | - | - | 跳过 ({res['skipped']}) |")
        else:
            print(
                f"| {mode} | {res['recall_at_5']*100:.1f}% | {res['mrr_at_5']:.4f} | "
                f"{res['avg_ms']:.2f} ms | N={res['count']} |"
            )

    gres = eval_graph(items)
    print("\n### 2. 港口知识图谱检索评测")
    print(f"- 测试题数：{gres['count']} | 三元组实体准确命中率：{gres['hit_rate']*100:.1f}% | 平均耗时：{gres['avg_ms']:.2f} ms")


if __name__ == "__main__":
    main()
