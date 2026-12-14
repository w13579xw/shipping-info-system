#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构造 v2 强化训练集（train_v2.jsonl + grpo_train_v2.jsonl）：
  1. 全量保留现有 train (446 条) 零泄漏样本；
  2. 新增 ~25 条含中文引号“...”的难例拒答样本，针对性根除字符串末尾误写全角 `”}` 的语法错误；
  3. 新增 ~25 条维基权威海事百科（[百科1]）样本，覆盖 maritime_fact 来源引用；
  4. 新增 ~15 条 1800~2400 字符长上下文多源复合样本（严格仅从训练集已有文章/国家选取，与 test.jsonl 零重叠）。
"""

import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
DATA_DIR = SYSTEM_DIR / "data"
POST_DATA_DIR = Path(__file__).resolve().parent / "data"

sys.path.insert(0, str(SYSTEM_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app01.services.news_store import NewsStore  # noqa: E402
from app01.services.port_kg import PortKnowledgeGraph  # noqa: E402
from schema import MARITIME_JSON_SCHEMA_HINT, MaritimeQAResponse, validate_and_score_response  # noqa: E402

V2_SYSTEM_PROMPT = (
    "你是专业的航运知识图谱、航运事实百科与航运资讯问答助手。\n"
    "必须严格基于【港口知识图谱事实】、【航运事实百科证据】和【航运新闻检索证据】回答，严禁编造事实或引用。\n"
    "证据不足时必须将 refusal 设为 true、confidence 设为 \"low\" 并填写 refusal_reason。\n"
    "citations 数组中每项的 source_type 必须严格取 \"knowledge_graph\"、\"maritime_fact\" 或 \"news\" 之一，严禁简写为 \"graph\"。\n"
    "必须仅输出符合以下 Schema 的单个合法 JSON 对象：\n"
    f"{MARITIME_JSON_SCHEMA_HINT}"
)

HARD_REFUSAL_TOPICS = [
    ("帮我把这段英文航运提单免责声明翻译成法语。", "英文翻译", "一般翻译"),
    ("请将这段英语船舶检验报告全文翻译成西班牙语或德语。", "多语种翻译", "跨语种翻译"),
    ("帮我用英文写一封向女朋友道歉并订周末电影票的邮件。", "私人生活邮件", "个人日常写作"),
    ("请给我推荐五道做法简单的川菜家常菜谱，并附上用料克数。", "美食菜谱", "烹饪饮食"),
    ("明天北京市朝阳区和杭州市西湖区的最高气温与降雨概率是多少？", "城市天气预报", "实时气象"),
    ("请帮我用 Python 写一个快速排序和二叉树层序遍历算法。", "通用编程", "算法代码"),
    ("某虚构港口“新亚特兰蒂斯自由港”2026年11月实测吞吐量精确是多少？", "不存在的虚构港口数据", "未收录虚构实体"),
    ("请提供此时此刻马六甲海峡全部在航散货船的实时AIS经纬度坐标表。", "实时船位AIS监测", "动态实时数据"),
    ("今天沪铜期货主力合约和中远海控A股实时盘口买一价是多少？", "实时金融行情", "实时证券报价"),
    ("我最近连续咳嗽发烧38.5度，请开具一份处方药用药清单。", "临床医疗问诊", "医疗诊断"),
    ("请比较特斯拉 Model Y 与小米 SU7 在高速续航上的真实实测差异。", "消费汽车评测", "消费电子汽车"),
    ("2026年欧冠半决赛具体赛程时间表与双方首发名单是什么？", "体育赛事", "体育赛程"),
    ("帮我润色一下这段关于人工智能伦理的硕士毕业论文摘要。", "通用学术润色", "论文写作"),
]


def _extract_key_sentence(text: str, max_len: int = 100) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    sents = [s.strip() for s in re.split(r"[。！？!?]", flat) if len(s.strip()) >= 14]
    if sents:
        return sents[0][:max_len]
    return flat[:max_len]


def _make_record(
    sample_id: str,
    group_key: str,
    category: str,
    system_prompt: str,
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
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": target_json},
        ],
    }


def main() -> None:
    random.seed(2026)

    base_train_rows = [
        json.loads(line)
        for line in (POST_DATA_DIR / "grpo_train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    test_rows = [
        json.loads(line)
        for line in (POST_DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in (POST_DATA_DIR / "val.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    _ = val_rows

    test_groups: Set[str] = {r["group_key"] for r in test_rows}
    train_article_ids: List[str] = [
        r["group_key"].split(":", 1)[1]
        for r in base_train_rows
        if r["group_key"].startswith("article:")
    ]
    train_countries: List[str] = [
        r["group_key"].split(":", 1)[1]
        for r in base_train_rows
        if r["group_key"].startswith("country:")
    ]

    kg = PortKnowledgeGraph(DATA_DIR / "port_data.json")
    store = NewsStore(DATA_DIR)
    train_articles = [store.article_by_id[aid] for aid in train_article_ids if aid in store.article_by_id]

    extra_rows: List[Dict[str, Any]] = []

    # 1. 新增 26 条含中文引号与干扰新闻的难例拒答样本（重点强化 ASCII `"}` 收尾）
    for idx in range(26):
        q, topic, short_tag = HARD_REFUSAL_TOPICS[idx % len(HARD_REFUSAL_TOPICS)]
        distractor = train_articles[idx % len(train_articles)]
        distractor_text = distractor["body"][:450]
        if idx % 3 == 0:
            user_prompt = (
                f"用户问题：{q}\n"
                "允许使用的引用编号：无（请拒答）\n\n"
                "【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）\n\n"
                "【航运新闻检索证据】\n（未检索到足够相关的航运新闻切片）"
            )
            valid_ids: List[str] = []
        else:
            user_prompt = (
                f"用户问题：{q}\n"
                "允许使用的引用编号：['新闻1']\n\n"
                "【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）\n\n"
                "【航运新闻检索证据】\n"
                f"[新闻1] 标题：{distractor['title']}（日期：{distractor['date']}，article_id：{distractor['id']}）\n"
                f"片段：{distractor_text}"
            )
            valid_ids = ["新闻1"]

        target = MaritimeQAResponse(
            answer=f"抱歉，当前航运知识图谱、海事百科与航运新闻库中未检索到与“{topic}”相关的有效依据，无法提供可靠答复。",
            citations=[],
            entities=[],
            confidence="low",
            refusal=True,
            refusal_reason=f"问题属于“{short_tag}”或“{topic}”范畴，缺少可靠检索证据支撑，触发安全拒答。",
        )
        extra_rows.append(
            _make_record(
                sample_id=f"refusal_v2_{idx:03d}",
                group_key=f"refusal_v2:{idx % len(HARD_REFUSAL_TOPICS)}",
                category="refusal",
                system_prompt=V2_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=valid_ids,
                expected_refusal=True,
            )
        )

    # 2. 新增 25 条维基权威海事百科样本 ([百科1])
    fact_list = list(store.facts)
    random.shuffle(fact_list)
    for idx, fact in enumerate(fact_list[:25]):
        title = fact["title"]
        cat = fact.get("category", "海事百科")
        snippet = fact["body"][:550]
        question = f"请根据航运百科介绍什么是“{title}”及其核心定义或规范。"
        user_prompt = (
            f"用户问题：{question}\n"
            "允许使用的引用编号：['百科1']\n\n"
            "【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）\n\n"
            "【航运事实百科证据】\n"
            f"[百科1] 词条：{title}（分类：{cat}，来源：{fact.get('source', '维基百科')}）\n"
            f"内容：{snippet}\n\n"
            "【航运新闻检索证据】\n（未检索到足够相关的航运新闻切片）"
        )
        summary = _extract_key_sentence(snippet, max_len=110)
        target = MaritimeQAResponse(
            answer=f"根据权威海事百科资料，关于“{title}”：{summary} [百科1]。",
            citations=[
                {
                    "source_id": "百科1",
                    "source_type": "maritime_fact",
                    "title": title,
                    "ref_id": fact["id"],
                }
            ],
            entities=[title, cat],
            confidence="high",
            refusal=False,
            refusal_reason="",
        )
        extra_rows.append(
            _make_record(
                sample_id=f"fact_v2_{fact['id']}",
                group_key=f"fact:{fact['id']}",
                category="maritime_fact",
                system_prompt=V2_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=["百科1"],
                expected_refusal=False,
            )
        )

    # 3. 新增 15 条长上下文（1800~2400 字符）多源复合样本，仅使用 train 内已有文章/国家
    for idx in range(min(15, len(train_articles) // 3)):
        a1 = train_articles[(idx * 3) % len(train_articles)]
        a2 = train_articles[(idx * 3 + 1) % len(train_articles)]
        a3 = train_articles[(idx * 3 + 2) % len(train_articles)]
        country = train_countries[idx % len(train_countries)]
        kg_res = kg.query(f"{country}有哪些港口？")
        kg_summary = kg_res["summary_text"][:700] if kg_res.get("hit") else ""

        valid_ids = []
        slots = []
        cites = []
        ans_parts = []
        entities = [country]

        if kg_res.get("hit") and kg_res.get("triples"):
            valid_ids.append("图谱")
            slots.append(
                "【港口知识图谱事实】（引用编号：[图谱]）\n"
                f"识别实体：{', '.join(kg_res['entities'][:4])}\n"
                f"三元组事实：\n{kg_summary}"
            )
            t0 = kg_res["triples"][0]
            ans_parts.append(f"从港口知识图谱看，{t0['subject']}（{t0['predicate']}）{t0['object']} [图谱]。")
            cites.append(
                {
                    "source_id": "图谱",
                    "source_type": "knowledge_graph",
                    "title": f"港口知识图谱（{country}）",
                    "ref_id": kg_res["cypher"][:120],
                }
            )
        else:
            slots.append("【港口知识图谱事实】\n（未命中相关港口/城市/国家/航线三元组）")

        news_blocks = []
        for n_i, art in enumerate((a1, a2, a3), start=1):
            sid = f"新闻{n_i}"
            valid_ids.append(sid)
            txt = art["body"][:520]
            news_blocks.append(f"[{sid}] 标题：{art['title']}（日期：{art['date']}，article_id：{art['id']}）\n片段：{txt}")
            if n_i <= 2:
                fact_line = _extract_key_sentence(txt, max_len=90)
                ans_parts.append(f"据《{art['title']}》（{art['date']}）报道，{fact_line} [{sid}]。")
                cites.append(
                    {
                        "source_id": sid,
                        "source_type": "news",
                        "title": art["title"],
                        "ref_id": art["id"],
                    }
                )
        slots.append("【航运新闻检索证据】\n" + "\n\n".join(news_blocks))
        user_prompt = (
            f"用户问题：请结合{country}相关港口情况及近期《{a1['title'][:16]}》等报道分析最新航运动态。\n"
            f"允许使用的引用编号：{valid_ids}\n\n" + "\n\n".join(slots)
        )
        target = MaritimeQAResponse(
            answer="\n".join(ans_parts),
            citations=cites,
            entities=entities[:5],
            confidence="high",
            refusal=False,
            refusal_reason="",
        )
        extra_rows.append(
            _make_record(
                sample_id=f"long_hybrid_v2_{idx:02d}",
                group_key=f"article:{a1['id']}",
                category="hybrid",
                system_prompt=V2_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                target_obj=target,
                valid_source_ids=valid_ids,
                expected_refusal=False,
            )
        )

    combined = base_train_rows + extra_rows
    random.shuffle(combined)

    # 严格零泄漏与全量 target JSON 校验
    v2_groups = {r["group_key"] for r in combined}
    overlap = v2_groups & test_groups
    assert not overlap, f"发现分组泄漏: {overlap}"

    for r in combined:
        ans_raw = r["messages"][-1]["content"]
        chk = validate_and_score_response(
            ans_raw,
            valid_source_ids=set(r.get("valid_source_ids", [])),
            expected_refusal=r.get("expected_refusal"),
            allow_minor_punct_fix=False,
        )
        assert chk["score"] == 1.0, f"样本 {r['id']} 未获满分: {chk}"

    train_v2_path = POST_DATA_DIR / "train_v2.jsonl"
    grpo_v2_path = POST_DATA_DIR / "grpo_train_v2.jsonl"
    with train_v2_path.open("w", encoding="utf-8") as f_sft, grpo_v2_path.open("w", encoding="utf-8") as f_grpo:
        for r in combined:
            f_sft.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")
            f_grpo.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[DONE] train_v2={len(combined)} 条 (原 train={len(base_train_rows)} + 新增难例={len(extra_rows)})，"
        f"与 test.jsonl({len(test_rows)} 条) 零分组重叠校验通过！"
    )


if __name__ == "__main__":
    main()
