#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
航运新闻采集与清洗脚本（支持断点续爬、并发抓取与去重）
数据源：https://news.sol.com.cn/shipping_comprehensive/index.asp?pageno=
输出：system/data/news_articles.json
"""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE_DOMAIN = "https://news.sol.com.cn"
LIST_URL_TEMPLATE = "https://news.sol.com.cn/shipping_comprehensive/index.asp?pageno={page}"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "system" / "data" / "news_articles.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    )
}


def clean_body_text(text: str) -> str:
    """清理新闻正文噪声、免责声明和多余空行。"""
    text = re.sub(r"声明：.*", "", text, flags=re.DOTALL)
    text = re.sub(r"【?航运在线[^\n]*】?", "", text)
    text = re.sub(r"原标题：[^\n]*\n?", "", text)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines)


def normalize_date(raw_date: str) -> str:
    """标准化日期格式为 YYYY-MM-DD。"""
    raw_date = (raw_date or "").strip()
    m = re.search(r"(\d{4})[-/.年](\d{1,2})[-/.月](\d{1,2})", raw_date)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return raw_date or "未知时间"


def normalize_keywords(raw_kw: str) -> str:
    """规范化关键词字段。"""
    if not raw_kw or raw_kw.strip() in {"无", "-", "暂无"}:
        return ""
    parts = [p.strip() for p in re.split(r"[,，、;；\s]+", raw_kw.strip()) if p.strip()]
    return " ".join(dict.fromkeys(parts))


def make_article_id(url: str) -> str:
    return "news_" + hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]


def fetch_list_page(session: requests.Session, page: int, retry: int = 3) -> List[Dict[str, str]]:
    """抓取单页新闻列表。"""
    url = LIST_URL_TEMPLATE.format(page=page)
    for attempt in range(retry):
        try:
            resp = session.get(url, headers=HEADERS, timeout=12)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            items: List[Dict[str, str]] = []
            for ul in soup.select("div.flzx-gshsc-newplzx div.box-newplzx-list ul"):
                for li in ul.find_all("li"):
                    a_tag = li.find("a")
                    if not a_tag or not a_tag.get("href"):
                        continue
                    title = re.sub(r"\s+", " ", a_tag.get_text(strip=True))
                    href = a_tag["href"].strip()
                    full_url = urljoin(BASE_DOMAIN, href)
                    time_span = li.find("span", class_="time")
                    news_date = normalize_date(time_span.get_text(strip=True) if time_span else "")
                    if title and full_url:
                        items.append({"url": full_url, "title": title, "date": news_date})
            return items
        except Exception as exc:
            if attempt == retry - 1:
                print(f"[WARN] 第 {page} 页列表抓取失败: {exc}")
            time.sleep(1.0 + attempt)
    return []


def fetch_article_detail(article_url: str, delay: float = 0.2, retry: int = 3) -> Tuple[Optional[str], str]:
    """抓取新闻正文与关键词。"""
    time.sleep(delay)
    for attempt in range(retry):
        try:
            resp = requests.get(article_url, headers=HEADERS, timeout=12)
            resp.raise_for_status()
            soup = BeautifulSoup(resp.content, "html.parser")
            content_div = soup.find("div", id="content")
            if not content_div:
                return None, ""
            paragraphs = content_div.find_all("p")
            raw_body = "\n".join(p.get_text() for p in paragraphs)
            if not raw_body.strip():
                raw_body = content_div.get_text("\n")
            body = clean_body_text(raw_body)
            kw_div = content_div.find("div", class_="newslist-box-keyword")
            kw_text = ""
            if kw_div:
                inner = kw_div.find("div", class_="newslist-box-keyword-text")
                kw_text = inner.get_text(strip=True) if inner else kw_div.get_text(strip=True)
            return body, normalize_keywords(kw_text)
        except Exception:
            time.sleep(0.8 + attempt * 0.5)
    return None, ""


def make_summary(body: str, max_len: int = 160) -> str:
    flat = re.sub(r"\s+", " ", body).strip()
    if len(flat) <= max_len:
        return flat
    return flat[: max_len - 1].rstrip("，。；,; ") + "…"


def load_existing(output_path: Path) -> List[Dict]:
    if not output_path.exists():
        return []
    try:
        data = json.loads(output_path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_articles(output_path: Path, articles: List[Dict]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # 按日期降序排列
    ordered = sorted(articles, key=lambda x: (x.get("date", ""), x.get("id", "")), reverse=True)
    output_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="采集航运综合新闻并导出标准 JSON 数据集")
    parser.add_argument("--target", type=int, default=350, help="目标有效文章数（含已有数据）")
    parser.add_argument("--start-page", type=int, default=1, help="起始列表页码")
    parser.add_argument("--max-pages", type=int, default=40, help="最多扫描列表页数")
    parser.add_argument("--concurrency", type=int, default=4, help="详情页并发线程数")
    parser.add_argument("--delay", type=float, default=0.2, help="单线程详情抓取间隔(秒)")
    parser.add_argument("--min-body-len", type=int, default=60, help="过滤过短正文阈值")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="输出 JSON 路径")
    args = parser.parse_args()

    articles = load_existing(args.output)
    seen_urls = {a["url"] for a in articles if a.get("url")}
    seen_titles = {a["title"] for a in articles if a.get("title")}
    print(f"[INFO] 已有新闻 {len(articles)} 篇，目标 {args.target} 篇")

    if len(articles) >= args.target:
        print("[INFO] 已达到目标数量，无需继续抓取。")
        return

    session = requests.Session()
    candidates: List[Dict[str, str]] = []
    need_count = args.target - len(articles)

    for page in range(args.start_page, args.start_page + args.max_pages):
        items = fetch_list_page(session, page)
        if not items:
            continue
        added = 0
        for item in items:
            if item["url"] in seen_urls or item["title"] in seen_titles:
                continue
            seen_urls.add(item["url"])
            seen_titles.add(item["title"])
            candidates.append(item)
            added += 1
        print(f"[INFO] 列表页 {page}: 新增候选 {added} 条（累计候选 {len(candidates)} 条）")
        if len(candidates) >= int(need_count * 1.15):
            break
        time.sleep(0.2)

    print(f"[INFO] 开始并发抓取 {len(candidates)} 条详情（concurrency={args.concurrency}）...")
    saved_since_flush = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        future_map = {
            pool.submit(fetch_article_detail, item["url"], args.delay): item
            for item in candidates
        }
        for future in as_completed(future_map):
            if len(articles) >= args.target:
                break
            item = future_map[future]
            body, keywords = future.result()
            if not body or len(body) < args.min_body_len:
                continue
            article = {
                "id": make_article_id(item["url"]),
                "title": item["title"],
                "date": item["date"],
                "url": item["url"],
                "keywords": keywords,
                "summary": make_summary(body),
                "body": body,
            }
            articles.append(article)
            saved_since_flush += 1
            if saved_since_flush >= 30:
                save_articles(args.output, articles)
                saved_since_flush = 0
                print(f"[INFO] 已入库 {len(articles)}/{args.target} 篇")

    save_articles(args.output, articles)
    print(f"[DONE] 共保存 {len(articles)} 篇航运新闻到 {args.output}")


if __name__ == "__main__":
    main()
