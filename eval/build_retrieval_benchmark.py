#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
基于真实航运新闻与港口图谱构建检索对比评测集（eval/benchmark_qa.json）
"""

import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
DATA_DIR = SYSTEM_DIR / "data"
OUT_PATH = Path(__file__).resolve().parent / "benchmark_qa.json"

sys.path.insert(0, str(SYSTEM_DIR))
from app01.services.port_kg import PortKnowledgeGraph  # noqa: E402


def main() -> None:
    random.seed(2026)
    articles = json.loads((DATA_DIR / "news_articles.json").read_text(encoding="utf-8"))
    kg = PortKnowledgeGraph(DATA_DIR / "port_data.json")

    benchmark: List[Dict[str, Any]] = []

    # 1. 选取有明确关键词和实体事实的新闻构建新闻检索评测题（30 道）
    candidates = [a for a in articles if len(a.get("body", "")) >= 140 and (a.get("keywords") or "").strip()]
    random.shuffle(candidates)

    for art in candidates[:30]:
        kws = [k for k in art["keywords"].split() if len(k) >= 2]
        title = art["title"]
        # 构造自然语言查询（模拟真实提问而非逐字复制整标题）
        sents = [s.strip() for s in re.split(r"[。！？]", art["body"]) if len(s.strip()) >= 16]
        snippet = sents[0][:42] if sents else title
        query = f"{' '.join(kws[:2])} {snippet} 相关航运报道"
        benchmark.append(
            {
                "id": f"eval_news_{art['id']}",
                "type": "news",
                "query": query.strip(),
                "gold_article_ids": [art["id"]],
                "gold_entities": [],
            }
        )

    # 2. 选取港口/国家多跳题构建图谱+新闻检索评测题（10 道）
    sample_ports = ["上海", "宁波", "深圳", "青岛", "天津", "鹿特丹", "新加坡", "汉堡", "釜山", "东京"]
    for p in sample_ports:
        if p not in kg.port_records:
            continue
        rec = kg.port_records[p][0]
        benchmark.append(
            {
                "id": f"eval_kg_{p}",
                "type": "graph",
                "query": f"{p}港属于哪个国家和城市？",
                "gold_article_ids": [],
                "gold_entities": [p, rec.get("国家中文", "")],
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 评测集构建完成：共 {len(benchmark)} 题 -> {OUT_PATH}")


if __name__ == "__main__":
    main()
