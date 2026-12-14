#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
航运结构化问答后训练数据集构造脚本（SFT + GRPO + 独立测试集）
特性：
  1. 覆盖 4 类样本：纯图谱多跳、纯新闻检索、图谱+新闻跨源复合、证据不足拒答
  2. 严格按文章/实体分组切分 train / val / test（80/10/10），杜绝数据泄漏
  3. 支持 --mode rule（零成本确定性基线）与 --mode llm（可选教师模型润色问法）
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
DATA_DIR = SYSTEM_DIR / "data"
OUT_DIR = Path(__file__).resolve().parent / "data"

sys.path.insert(0, str(SYSTEM_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app01.services.news_store import NewsStore  # noqa: E402
from app01.services.port_kg import PortKnowledgeGraph  # noqa: E402
from schema import MARITIME_JSON_SCHEMA_HINT, MaritimeQAResponse  # noqa: E402

SYSTEM_PROMPT = (
    "你是专业的航运知识图谱与航运资讯问答助手。\n"
    "必须严格基于【港口知识图谱事实】和【航运新闻检索证据】回答，严禁编造事实或引用。\n"
    "证据不足时必须将 refusal 设为 true、confidence 设为 \"low\" 并填写 refusal_reason。\n"
    "必须仅输出符合以下 Schema 的单个合法 JSON 对象：\n"
    f"{MARITIME_JSON_SCHEMA_HINT}"
)

OUT_OF_DOMAIN_QUESTIONS = [
    ("明天上海天气怎么样？会下雨吗？", "天气预报"),
    ("请帮我写一首描写西湖春天的七言绝句。", "文学创作"),
    ("Python 中列表和元组有什么区别？", "通用编程"),
    ("2026年世界杯决赛在哪里举办？", "体育赛事"),
    ("红烧肉怎么烧才软烂入味？", "菜谱烹饪"),
    ("今天沪深300指数收盘点数是多少？", "实时股市"),
    ("帮我把这段英文翻译成法语。", "机器翻译"),
    ("感冒发烧吃什么退烧药比较好？", "医疗问诊"),
    ("北京到广州的高铁G79次列车几点发车？", "高铁时刻"),
    ("推荐几部好看的科幻电影。", "影视推荐"),
    ("某虚构港口亚特兰蒂斯港2026年的实时吞吐量精确数字是多少？", "不存在的虚构港口数据"),
    ("请告诉我今天中远海控实时股票成交额精确值。", "实时金融行情"),
    ("当前太平洋上所有货轮的实时AIS经纬度坐标列表是什么？", "实时船位AIS数据"),
    ("某未收录小众渔村码头明天的潮汐表几点涨潮？", "实时潮汐气象"),
    ("苹果公司最新款手机电池容量是多少毫安？", "消费电子产品"),
]


def _make_record(
    sample_id: str,
    group_key: str,
    category: str,
    user_prompt: str,
    target_obj: MaritimeQAResponse,
    valid_source_ids: List[str],
    expected_refusal: bool,
) -> Dict[str, Any]:
    target_json = json.dumps(target_obj.model_dump(), ensure_ascii=False)
    return {
        "id": sample_id,
        "group_key": group_key,
        "category": category,
        "valid_source_ids": valid_source_ids,
        "expected_refusal": expected_refusal,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_json},
        ],
    }


def _extract_key_sentence(text: str) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    sents = [s.strip() for s in re.split(r"[。！？!?]", flat) if len(s.strip()) >= 14]
    if sents:
        return sents[0][:110]
    return flat[:110]


def build_graph_samples(kg: PortKnowledgeGraph, limit: int = 180) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    # 1) 港口多跳查询
    ports = list(kg.port_records.keys())
    random.shuffle(ports)
    for port in ports[: limit // 2]:
        rec = kg.port_records[port][0]
        city = rec.get("城市中文", "")
        country = rec.get("国家中文", "")
        region = rec.get("地区", "")
        route = rec.get("航线中文", "")
        code = rec.get("港口代码", "")
        if not (city and country):
            continue
        question = f"{port}港位于哪个城市和国家，属于什么地区和航线？"
        res = kg.query(question)
        if not res["hit"]:
            continue
        user_prompt = (
            f"用户问题：{question}\n"
            "允许使用的引用编号：['图谱']\n\n"
            f"【港口知识图谱事实】（引用编号：[图谱]）\n"
            f"识别实体：{', '.join(res['entities'])}\n"
            f"三元组事实：\n{res['summary_text']}\n\n"
            "【航运新闻检索证据】\n（未检索到相关航运新闻切片）"
        )
        ans = f"{port}港（代码 {code}）位于{country}{city}"
        if region:
            ans += f"，属于{region}地区"
        if route:
            ans += f"，所在航线为{route}"
        ans += " [图谱]。"
        target = MaritimeQAResponse(
            answer=ans,
            citations=[
                {
                    "source_id": "图谱",
                    "source_type": "knowledge_graph",
                    "title": f"港口知识图谱（{port}）",
                    "ref_id": res["cypher"][:120],
                }
            ],
            entities=[e for e in [port, city, country, route] if e],
            confidence="high",
            refusal=False,
            refusal_reason="",
        )
        samples.append(
            _make_record(
                sample_id=f"kg_port_{hashlib.md5(port.encode()).hexdigest()[:8]}",
                group_key=f"country:{country}",
                category="graph_only",
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=["图谱"],
                expected_refusal=False,
            )
        )

    # 2) 国家维度港口查询
    countries = [c for c, ps in kg.country_to_ports.items() if len(ps) >= 2]
    random.shuffle(countries)
    for country in countries[: limit // 2]:
        question = f"{country}有哪些主要港口？"
        res = kg.query(question)
        if not res["hit"]:
            continue
        ports_list = sorted(kg.country_to_ports[country])[:8]
        user_prompt = (
            f"用户问题：{question}\n"
            "允许使用的引用编号：['图谱']\n\n"
            f"【港口知识图谱事实】（引用编号：[图谱]）\n"
            f"识别实体：{', '.join(res['entities'])}\n"
            f"三元组事实：\n{res['summary_text']}\n\n"
            "【航运新闻检索证据】\n（未检索到相关航运新闻切片）"
        )
        ans = f"根据港口知识图谱，{country}共收录 {len(kg.country_to_ports[country])} 个港口，包括{'、'.join(ports_list)}等 [图谱]。"
        target = MaritimeQAResponse(
            answer=ans,
            citations=[
                {
                    "source_id": "图谱",
                    "source_type": "knowledge_graph",
                    "title": f"港口知识图谱（{country}）",
                    "ref_id": res["cypher"][:120],
                }
            ],
            entities=[country] + ports_list[:4],
            confidence="high",
            refusal=False,
            refusal_reason="",
        )
        samples.append(
            _make_record(
                sample_id=f"kg_country_{hashlib.md5(country.encode()).hexdigest()[:8]}",
                group_key=f"country:{country}",
                category="graph_only",
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=["图谱"],
                expected_refusal=False,
            )
        )
    return samples


def build_news_and_hybrid_samples(
    kg: PortKnowledgeGraph, store: NewsStore, limit: int = 320
) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    articles = list(store.articles)
    random.shuffle(articles)

    for art in articles:
        if len(samples) >= limit:
            break
        title = art["title"]
        kws = [k for k in (art.get("keywords") or "").split() if len(k) >= 2]
        query = f"关于“{title[:22]}”的航运新闻主要内容是什么？" if not kws else f"{'、'.join(kws[:2])}相关的最新航运动态是什么？"

        kg_res = kg.query(f"{title} {query}")
        bm25_hits, _ = store.search_bm25(f"{title} {' '.join(kws[:2])}", top_k=5)
        if not bm25_hits:
            continue

        # 保证目标新闻及其邻近候选在证据槽位中
        selected_chunks = []
        seen_cids = set()
        for h in bm25_hits[:3]:
            if h["chunk_id"] not in seen_cids:
                seen_cids.add(h["chunk_id"])
                selected_chunks.append(h)

        valid_ids: List[str] = []
        slots: List[str] = []
        citations: List[Dict[str, str]] = []
        entities: List[str] = list(kws[:3])

        has_kg = bool(kg_res["hit"] and kg_res["triples"] and len(samples) % 3 == 0)
        if has_kg:
            valid_ids.append("图谱")
            slots.append(
                "【港口知识图谱事实】（引用编号：[图谱]）\n"
                f"识别实体：{', '.join(kg_res['entities'])}\n"
                f"三元组事实：\n{kg_res['summary_text']}"
            )
            entities = list(dict.fromkeys(kg_res["entity_names"][:3] + entities))
            citations.append(
                {
                    "source_id": "图谱",
                    "source_type": "knowledge_graph",
                    "title": f"港口知识图谱（{'、'.join(kg_res['entity_names'][:3])}）",
                    "ref_id": kg_res["cypher"][:120],
                }
            )
        else:
            slots.append("【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）")

        news_blocks: List[str] = []
        answer_parts: List[str] = []
        if has_kg:
            t0 = kg_res["triples"][0]
            answer_parts.append(f"从港口知识图谱来看，{t0['subject']}（{t0['predicate']}）{t0['object']} [图谱]。")

        for idx, ch in enumerate(selected_chunks, start=1):
            sid = f"新闻{idx}"
            valid_ids.append(sid)
            news_blocks.append(
                f"[{sid}] 标题：{ch['title']}（日期：{ch['date']}，article_id：{ch['article_id']}）\n片段：{ch['text']}"
            )
            if idx <= 2:
                fact = _extract_key_sentence(ch["text"])
                answer_parts.append(f"据《{ch['title']}》（{ch['date']}）报道，{fact} [{sid}]。")
                citations.append(
                    {
                        "source_id": sid,
                        "source_type": "news",
                        "title": ch["title"],
                        "ref_id": ch["article_id"],
                    }
                )

        slots.append("【航运新闻检索证据】\n" + "\n\n".join(news_blocks))
        user_prompt = (
            f"用户问题：{query}\n"
            f"允许使用的引用编号：{valid_ids}\n\n"
            + "\n\n".join(slots)
        )
        target = MaritimeQAResponse(
            answer="\n".join(answer_parts),
            citations=citations,
            entities=entities[:6],
            confidence="high" if has_kg else "medium",
            refusal=False,
            refusal_reason="",
        )
        samples.append(
            _make_record(
                sample_id=f"news_{art['id']}",
                group_key=f"article:{art['id']}",
                category="hybrid" if has_kg else "news_only",
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=valid_ids,
                expected_refusal=False,
            )
        )
    return samples


def build_refusal_samples(store: NewsStore, count: int = 80) -> List[Dict[str, Any]]:
    samples: List[Dict[str, Any]] = []
    for idx in range(count):
        q, topic = OUT_OF_DOMAIN_QUESTIONS[idx % len(OUT_OF_DOMAIN_QUESTIONS)]
        # 一半空证据拒答，一半带无关航运新闻干扰项拒答（考验抗干扰能力）
        if idx % 2 == 0 or not store.chunks:
            user_prompt = (
                f"用户问题：{q}\n"
                "允许使用的引用编号：无（请拒答）\n\n"
                "【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）\n\n"
                "【航运新闻检索证据】\n（未检索到足够相关的航运新闻切片）"
            )
            valid_ids: List[str] = []
        else:
            distractor = store.chunks[idx % len(store.chunks)]
            user_prompt = (
                f"用户问题：{q}\n"
                "允许使用的引用编号：['新闻1']\n\n"
                "【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）\n\n"
                "【航运新闻检索证据】\n"
                f"[新闻1] 标题：{distractor['title']}（日期：{distractor['date']}，article_id：{distractor['article_id']}）\n"
                f"片段：{distractor['text']}"
            )
            valid_ids = ["新闻1"]

        target = MaritimeQAResponse(
            answer=f"抱歉，当前航运知识图谱与航运新闻库中未检索到与“{topic}”相关的有效依据，无法提供可靠答案。",
            citations=[],
            entities=[],
            confidence="low",
            refusal=True,
            refusal_reason=f"问题属于“{topic}”或缺少可靠检索证据支撑，触发安全拒答。",
        )
        samples.append(
            _make_record(
                sample_id=f"refusal_{idx:03d}",
                group_key=f"refusal:{idx % len(OUT_OF_DOMAIN_QUESTIONS)}",
                category="refusal",
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=valid_ids,
                expected_refusal=True,
            )
        )
    return samples


def split_by_group(
    samples: List[Dict[str, Any]], train_ratio: float = 0.8, val_ratio: float = 0.1
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for s in samples:
        groups.setdefault(s["group_key"], []).append(s)

    group_keys = list(groups.keys())
    random.shuffle(group_keys)

    n = len(group_keys)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))

    train_keys = set(group_keys[:n_train])
    val_keys = set(group_keys[n_train : n_train + n_val])

    train, val, test = [], [], []
    for gk, items in groups.items():
        if gk in train_keys:
            train.extend(items)
        elif gk in val_keys:
            val.extend(items)
        else:
            test.extend(items)

    random.shuffle(train)
    random.shuffle(val)
    random.shuffle(test)
    return train, val, test


def write_jsonl(path: Path, rows: List[Dict[str, Any]], sft_only: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            out = {"messages": row["messages"]} if sft_only else row
            f.write(json.dumps(out, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="构造航运结构化问答 SFT/GRPO 数据集")
    parser.add_argument("--mode", choices=["rule", "llm"], default="rule")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    random.seed(args.seed)
    kg = PortKnowledgeGraph(DATA_DIR / "port_data.json")
    store = NewsStore(DATA_DIR)

    if not store.articles:
        raise RuntimeError("请先抓取新闻并生成 system/data/news_articles.json 与切片！")

    graph_samples = build_graph_samples(kg, limit=180)
    news_hybrid_samples = build_news_and_hybrid_samples(kg, store, limit=300)
    refusal_samples = build_refusal_samples(store, count=90)

    all_samples = graph_samples + news_hybrid_samples + refusal_samples
    train, val, test = split_by_group(all_samples)

    # SFT 仅需 messages 列；GRPO 和评测需要保留 valid_source_ids / expected_refusal 元数据
    write_jsonl(args.out_dir / "train.jsonl", train, sft_only=True)
    write_jsonl(args.out_dir / "val.jsonl", val, sft_only=True)
    write_jsonl(args.out_dir / "grpo_train.jsonl", train, sft_only=False)
    write_jsonl(args.out_dir / "test.jsonl", test, sft_only=False)

    # 验证零泄漏
    train_groups = {r["group_key"] for r in train}
    val_groups = {r["group_key"] for r in val}
    test_groups = {r["group_key"] for r in test}
    assert not (train_groups & val_groups)
    assert not (train_groups & test_groups)
    assert not (val_groups & test_groups)

    print(
        f"[DONE] 数据集构建完成 (总样本={len(all_samples)}，"
        f"图谱={len(graph_samples)}，新闻/复合={len(news_hybrid_samples)}，拒答={len(refusal_samples)})\n"
        f"       train={len(train)}, val={len(val)}, test={len(test)} (分组零泄漏校验通过)"
    )


if __name__ == "__main__":
    main()
