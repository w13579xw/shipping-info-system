#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
权威航运事实百科采集脚本（数据源：Wikipedia 中文 MediaWiki API，自动繁简转换）
覆盖：运河与海峡、全球枢纽港、主流班轮公司、国际海事公约、船舶类型与吨位、航运业务与运价指数
输出：system/data/maritime_facts.json
"""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

WIKI_API = "https://zh.wikipedia.org/w/api.php"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "system" / "data" / "maritime_facts.json"

HEADERS = {
    "User-Agent": "MaritimeKnowledgeRAG/1.0 (https://github.com/w13579xw/shipping-info-system)"
}

TOPIC_CATALOG: List[Tuple[str, List[str]]] = [
    (
        "运河与战略海峡",
        [
            "苏伊士运河", "巴拿马运河", "马六甲海峡", "霍尔木兹海峡", "曼德海峡",
            "直布罗陀海峡", "博斯普鲁斯海峡", "基尔运河", "好望角", "北方海路",
            "英吉利海峡", "台湾海峡", "白令海峡", "巽他海峡",
        ],
    ),
    (
        "全球现代化枢纽港",
        [
            "上海港", "洋山深水港", "宁波舟山港", "新加坡港", "深圳港", "广州港",
            "青岛港", "天津港", "大连港", "厦门港", "釜山港", "鹿特丹港",
            "安特卫普港", "汉堡港", "洛杉矶港", "长滩港", "纽约和新泽西港",
            "杰贝阿里港", "巴生港", "高雄港", "香港港口", "东京港",
        ],
    ),
    (
        "班轮公司与海运机构",
        [
            "地中海航运公司", "地中海航运", "马士基", "达飞海运集团", "中国远洋海运集团",
            "赫伯罗特", "长荣海运", "阳明海运", "万海航运", "以星航运", "HMM_(航运公司)",
            "海洋网联船务", "上海航运交易所", "招商局集团", "中国船舶集团", "中远海运",
        ],
    ),
    (
        "海事公约与绿色法规",
        [
            "国际海事组织", "国际海上人命安全公约", "国际防止船舶造成污染公约",
            "海员培训、发证和值班标准国际公约", "国际贸易术语解释通则",
            "海牙规则", "鹿特丹规则", "压载水管理公约", "联合国海洋法公约",
            "海商法", "方便旗", "船籍", "港口国监督", "国际安全管理规则",
            "碳排放交易体系", "国际船舶和港口设施保安规则",
        ],
    ),
    (
        "船舶类型与吨位标准",
        [
            "集装箱船", "油轮", "散货船", "液化天然气船", "滚装船", "邮轮",
            "巴拿马型", "苏伊士型", "好望角型", "阿芙拉型", "超大型油轮",
            "标准箱", "载重吨位", "总吨位", "吃水", "船舶自动识别系统",
            "破冰船", "半潜船", "汽车运输船",
        ],
    ),
    (
        "航运业务与运价指数",
        [
            "提单", "滞期费", "租船", "波罗的海干散货指数",
            "上海出口集装箱运价指数", "中国出口集装箱运价指数",
            "海上保险", "共同海损", "船级社", "自由贸易港", "多式联运",
            "集装箱", "海运", "港口", "无船承运人", "集装箱码头",
            "海上丝绸之路", "离岸价", "到岸价", "货运代理",
        ],
    ),
]


def clean_wiki_extract(text: str, max_chars: int = 2400) -> str:
    """清理维基百科纯文本：移除参考文献/参见等尾部章节并压缩多余空行。"""
    text = re.sub(r"\n==+\s*(参见|参考文献|参考资料|外部链接|延伸阅读|注释)[\s\S]*$", "", text)
    text = re.sub(r"==+\s*([^=]+?)\s*==+", r"\n【\1】\n", text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        joined = joined[:max_chars].rsplit("。", 1)[0] + "。"
    return joined


def make_summary(body: str, max_len: int = 160) -> str:
    flat = re.sub(r"\s+", " ", body).strip()
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 1].rstrip("，。；,; ") + "…"


def fetch_single_title(title: str, retry: int = 3) -> Optional[Dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "prop": "extracts|info",
        "explaintext": "1",
        "inprop": "url",
        "redirects": "1",
        "variant": "zh-cn",
        "titles": title,
    }
    for attempt in range(retry):
        try:
            resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for _, page in pages.items():
                if "missing" in page or not page.get("extract"):
                    return None
                return page
            return None
        except Exception:
            time.sleep(0.5 + attempt * 0.5)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="抓取 Wikipedia 中文权威航运事实百科")
    parser.add_argument("--min-len", type=int, default=120, help="过滤过短/消歧义页最小字符数")
    parser.add_argument("--workers", type=int, default=6, help="并发线程数")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    tasks: List[Tuple[str, str]] = [
        (category, title)
        for category, titles in TOPIC_CATALOG
        for title in titles
    ]

    facts: List[Dict[str, Any]] = []
    seen_page_titles = set()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(fetch_single_title, title): (category, title)
            for category, title in tasks
        }
        for future in as_completed(future_map):
            category, orig_title = future_map[future]
            page = future.result()
            if not page:
                continue
            canonical_title = page["title"]
            if canonical_title in seen_page_titles:
                continue
            body = clean_wiki_extract(page.get("extract", ""))
            # 排除消歧义页或过短条目
            if len(body) < args.min_len or "可以指：" in body[:120] or "消歧义" in body[:120]:
                continue

            seen_page_titles.add(canonical_title)
            url = page.get("fullurl") or f"https://zh.wikipedia.org/wiki/{canonical_title}"
            fid = "fact_" + hashlib.sha1(canonical_title.encode("utf-8")).hexdigest()[:10]
            facts.append(
                {
                    "id": fid,
                    "doc_type": "maritime_fact",
                    "category": category,
                    "title": canonical_title,
                    "date": "2026-12-13",
                    "source": "维基百科·航运权威词条",
                    "url": url,
                    "keywords": f"{category} {canonical_title}",
                    "summary": make_summary(body),
                    "body": body,
                }
            )

    facts.sort(key=lambda x: (x["category"], x["title"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] 共采集 {len(facts)} 篇权威航运事实百科条目 -> {args.output}")


if __name__ == "__main__":
    main()
