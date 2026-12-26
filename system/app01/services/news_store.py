# -*- coding: utf-8 -*-
"""
路 2（BM25 全文检索）+ 路 3（持久化向量检索）+ 航运新闻/航运事实百科存储服务
"""

import json
import os
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app01.utils.bm25 import create_bm25, load_bm25

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def normalize_date_str(raw: str) -> str:
    """将 yyyy/mm/dd 或 yyyy-mm-dd 统一标准化为 yyyy-mm-dd，用于范围比较。"""
    s = (raw or "").strip()
    if not s:
        return ""
    m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$", s)
    if not m:
        return ""
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def format_slash_date(raw: str) -> str:
    """将日期格式化为 yyyy/mm/dd 展示。"""
    norm = normalize_date_str(raw)
    return norm.replace("-", "/") if norm else (raw or "")


class NewsStore:
    def __init__(self, data_dir: Path = DATA_DIR):
        self.data_dir = data_dir
        self.articles_path = data_dir / "news_articles.json"
        self.facts_path = data_dir / "maritime_facts.json"
        self.chunks_path = data_dir / "news_chunks.json"
        self.bm25_path = data_dir / "bm25_index.pkl"
        self.vector_dir = data_dir / "vector_index"

        self.articles: List[Dict[str, Any]] = []
        self.article_by_id: Dict[str, Dict[str, Any]] = {}
        self.facts: List[Dict[str, Any]] = []
        self.fact_by_id: Dict[str, Dict[str, Any]] = {}
        self.fact_categories: Dict[str, int] = {}
        self.chunks: List[Dict[str, Any]] = []
        self.bm25 = None
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index = None
        self.vector_meta: Dict[str, Any] = {}
        self._hot_keywords: List[Dict[str, Any]] = []
        self.date_range: Dict[str, str] = {"min": "", "max": ""}
        self._load()

    def _load(self) -> None:
        if self.articles_path.exists():
            self.articles = json.loads(self.articles_path.read_text(encoding="utf-8"))
            self.article_by_id = {a["id"]: a for a in self.articles if a.get("id")}
            valid_dates = sorted(
                d for d in (normalize_date_str(a.get("date", "")) for a in self.articles) if d
            )
            if valid_dates:
                self.date_range = {
                    "min": format_slash_date(valid_dates[0]),
                    "max": format_slash_date(valid_dates[-1]),
                }

        if self.facts_path.exists():
            self.facts = json.loads(self.facts_path.read_text(encoding="utf-8"))
            self.fact_by_id = {f["id"]: f for f in self.facts if f.get("id")}
            self.fact_categories = dict(Counter(f.get("category", "未分类") for f in self.facts))

        if self.chunks_path.exists():
            self.chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))

        if self.chunks:
            corpus = [
                f"{c.get('title', '')} {c.get('keywords', '')} {c.get('text', '')}".strip()
                for c in self.chunks
            ]
            if self.bm25_path.exists():
                try:
                    loaded = load_bm25(str(self.bm25_path), corpus)
                    if getattr(loaded, "doc_count", 0) == len(corpus):
                        self.bm25 = loaded
                except Exception:
                    self.bm25 = None
            if self.bm25 is None:
                self.bm25 = create_bm25(corpus, language="mixed", k1=1.5, b=0.75)

        emb_path = self.vector_dir / "embeddings.npy"
        meta_path = self.vector_dir / "meta.json"
        if emb_path.exists() and meta_path.exists() and self.chunks:
            try:
                self.vector_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                arr = np.load(str(emb_path)).astype(np.float32)
                if len(arr) == len(self.chunks):
                    self.embeddings = arr
                    faiss_path = self.vector_dir / "index.faiss"
                    if faiss_path.exists():
                        try:
                            import faiss

                            self.faiss_index = faiss.read_index(str(faiss_path))
                        except Exception:
                            self.faiss_index = None
            except Exception:
                self.embeddings = None

        self._build_hot_keywords()

    def _build_hot_keywords(self) -> None:
        counter: Counter = Counter()
        for art in self.articles:
            kws = (art.get("keywords") or "").strip()
            if not kws:
                continue
            for kw in kws.split():
                if len(kw) >= 2:
                    counter[kw] += 1
        self._hot_keywords = [{"keyword": k, "count": v} for k, v in counter.most_common(20)]

    def get_hot_keywords(self, top_n: int = 16) -> List[Dict[str, Any]]:
        return self._hot_keywords[:top_n]

    def get_article(self, article_id: str) -> Optional[Dict[str, Any]]:
        art = self.article_by_id.get(article_id)
        if not art:
            return None
        copied = dict(art)
        copied["date"] = format_slash_date(copied.get("date", ""))
        return copied

    def get_fact(self, fact_id: str) -> Optional[Dict[str, Any]]:
        fact = self.fact_by_id.get(fact_id)
        if not fact:
            return None
        copied = dict(fact)
        copied["date"] = format_slash_date(copied.get("date", ""))
        return copied

    def search_bm25(
        self, query: str, top_k: int = 20, doc_type_filter: Optional[str] = None
    ) -> Tuple[List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        if not self.bm25 or not self.chunks or not (query or "").strip():
            return [], 0.0
        fetch_k = min(len(self.chunks), top_k * 3 if doc_type_filter else top_k)
        raw_hits = self.bm25.search(query, top_k=fetch_k)
        hits: List[Dict[str, Any]] = []
        for idx, score in raw_hits:
            if score <= 0:
                continue
            c = self.chunks[idx]
            dt = c.get("doc_type", "news")
            if doc_type_filter and dt != doc_type_filter:
                continue
            hits.append(
                {
                    "chunk_id": c["chunk_id"],
                    "article_id": c["article_id"],
                    "doc_type": dt,
                    "category": c.get("category", ""),
                    "source": c.get("source", "航运新闻" if dt == "news" else "航运事实百科"),
                    "title": c["title"],
                    "date": format_slash_date(c.get("date", "")),
                    "keywords": c.get("keywords", ""),
                    "url": c.get("url", ""),
                    "text": c["text"],
                    "score": round(float(score), 4),
                    "channel": "bm25",
                }
            )
            if len(hits) >= top_k:
                break
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return hits, elapsed_ms

    def encode_query(self, query: str) -> Tuple[Optional[np.ndarray], str]:
        if self.embeddings is None:
            return None, "skipped_no_index"
        from app01.services.model_router import (
            get_cooldown_seconds,
            get_cooldown_tracker,
            get_embedding_endpoints,
            get_extra_headers,
        )

        endpoints = get_embedding_endpoints()
        if not endpoints:
            return None, "skipped_no_key"

        cooldown = get_cooldown_tracker()
        cooldown_sec = get_cooldown_seconds()
        has_fallback = len(endpoints) > 1
        meta_model = self.vector_meta.get("model") if self.vector_meta else None

        try:
            from openai import OpenAI
        except Exception:
            return None, "error"

        for idx, ep in enumerate(endpoints):
            tier = ep["tier"]
            if tier == "primary" and has_fallback:
                in_cd, _, _ = cooldown.is_in_cooldown("embedding")
                if in_cd:
                    continue
            model = meta_model or ep["model"]
            try:
                extra_headers = get_extra_headers(ep["base_url"])
                client = OpenAI(
                    api_key=ep["api_key"],
                    base_url=ep["base_url"],
                    max_retries=0,
                    default_headers=extra_headers or None,
                )
                resp = client.embeddings.create(model=model, input=[query], timeout=ep["timeout"])
                vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
                norm = np.linalg.norm(vec)
                if norm > 0:
                    vec = vec / norm
                if tier == "primary":
                    cooldown.mark_healthy("embedding")
                return vec, "ok"
            except Exception as exc:
                if tier == "primary":
                    cooldown.mark_failed("embedding", type(exc).__name__, cooldown_sec)
                if idx < len(endpoints) - 1:
                    continue
                return None, "error"
        return None, "error"

    def search_vector(
        self,
        query: str,
        top_k: int = 20,
        query_vec: Optional[np.ndarray] = None,
        doc_type_filter: Optional[str] = None,
    ) -> Tuple[List[Dict[str, Any]], float, str]:
        t0 = time.perf_counter()
        if self.embeddings is None or not self.chunks:
            return [], 0.0, "skipped_no_index"

        if query_vec is None:
            query_vec, status = self.encode_query(query)
            if query_vec is None:
                return [], round((time.perf_counter() - t0) * 1000, 2), status

        k = min(len(self.chunks), top_k * 3 if doc_type_filter else top_k)
        if self.faiss_index is not None:
            scores_arr, idx_arr = self.faiss_index.search(query_vec.reshape(1, -1), k)
            pairs = list(zip(idx_arr[0].tolist(), scores_arr[0].tolist()))
        else:
            sims = self.embeddings @ query_vec
            top_indices = np.argsort(-sims)[:k]
            pairs = [(int(i), float(sims[i])) for i in top_indices]

        hits: List[Dict[str, Any]] = []
        for idx, score in pairs:
            if idx < 0 or idx >= len(self.chunks):
                continue
            c = self.chunks[idx]
            dt = c.get("doc_type", "news")
            if doc_type_filter and dt != doc_type_filter:
                continue
            hits.append(
                {
                    "chunk_id": c["chunk_id"],
                    "article_id": c["article_id"],
                    "doc_type": dt,
                    "category": c.get("category", ""),
                    "source": c.get("source", "航运新闻" if dt == "news" else "航运事实百科"),
                    "title": c["title"],
                    "date": format_slash_date(c.get("date", "")),
                    "keywords": c.get("keywords", ""),
                    "url": c.get("url", ""),
                    "text": c["text"],
                    "score": round(float(score), 4),
                    "channel": "vector",
                }
            )
            if len(hits) >= top_k:
                break
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return hits, elapsed_ms, "ok"

    def list_news(
        self,
        keyword: str = "",
        mode: str = "keyword",
        start_date: str = "",
        end_date: str = "",
        page: int = 1,
        page_size: int = 10,
    ) -> Dict[str, Any]:
        keyword = (keyword or "").strip()
        start_norm = normalize_date_str(start_date)
        end_norm = normalize_date_str(end_date)
        if mode == "date":
            keyword = ""
        page = max(1, page)
        page_size = max(1, min(50, page_size))

        def date_ok(art: Dict[str, Any]) -> bool:
            d = normalize_date_str(art.get("date", ""))
            if start_norm and (not d or d < start_norm):
                return False
            if end_norm and (not d or d > end_norm):
                return False
            return True

        if keyword and mode in ("bm25", "vector", "hybrid"):
            ranked_articles: Dict[str, Dict[str, Any]] = {}
            if mode in ("bm25", "hybrid"):
                bm25_hits, _ = self.search_bm25(keyword, top_k=60, doc_type_filter="news")
                for rank, h in enumerate(bm25_hits, start=1):
                    aid = h["article_id"]
                    art = self.article_by_id.get(aid)
                    if not art or not date_ok(art):
                        continue
                    entry = ranked_articles.setdefault(
                        aid, {"article": art, "score": 0.0, "matched_snippet": h["text"][:140]}
                    )
                    entry["score"] += (1.0 / (60 + rank)) if mode == "hybrid" else h["score"]

            if mode in ("vector", "hybrid"):
                vec_hits, _, _ = self.search_vector(keyword, top_k=60, doc_type_filter="news")
                for rank, h in enumerate(vec_hits, start=1):
                    aid = h["article_id"]
                    art = self.article_by_id.get(aid)
                    if not art or not date_ok(art):
                        continue
                    entry = ranked_articles.setdefault(
                        aid, {"article": art, "score": 0.0, "matched_snippet": h["text"][:140]}
                    )
                    entry["score"] += (1.0 / (60 + rank)) if mode == "hybrid" else h["score"]

            sorted_items = sorted(ranked_articles.values(), key=lambda x: x["score"], reverse=True)
            total = len(sorted_items)
            slice_items = sorted_items[(page - 1) * page_size : page * page_size]
            results = []
            for item in slice_items:
                art = item["article"]
                results.append(
                    {
                        "id": art["id"],
                        "title": art["title"],
                        "date": format_slash_date(art.get("date", "")),
                        "keywords": art.get("keywords", ""),
                        "summary": art.get("summary", ""),
                        "url": art.get("url", ""),
                        "score": round(item["score"], 4),
                    }
                )
        else:
            kw_low = keyword.lower()
            filtered = []
            for art in self.articles:
                if not date_ok(art):
                    continue
                if kw_low:
                    haystack = f"{art.get('title', '')} {art.get('keywords', '')} {art.get('summary', '')}".lower()
                    if kw_low not in haystack:
                        continue
                filtered.append(art)
            total = len(filtered)
            page_items = filtered[(page - 1) * page_size : page * page_size]
            results = [
                {
                    "id": a["id"],
                    "title": a["title"],
                    "date": format_slash_date(a.get("date", "")),
                    "keywords": a.get("keywords", ""),
                    "summary": a.get("summary", ""),
                    "url": a.get("url", ""),
                    "score": None,
                }
                for a in page_items
            ]

        total_pages = max(1, (total + page_size - 1) // page_size)
        return {
            "items": results,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "mode": mode,
            "date_range": self.date_range,
        }


_NEWS_STORE: Optional[NewsStore] = None
_NEWS_LOCK = threading.Lock()


def get_news_store() -> NewsStore:
    global _NEWS_STORE
    if _NEWS_STORE is None:
        with _NEWS_LOCK:
            if _NEWS_STORE is None:
                _NEWS_STORE = NewsStore()
    return _NEWS_STORE
