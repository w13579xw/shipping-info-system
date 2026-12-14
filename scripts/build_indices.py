#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
离线切片与多路索引构建脚本
输入：system/data/news_articles.json
输出：
  1. system/data/news_chunks.json         (语义切片，供 BM25 与向量检索共用)
  2. system/data/bm25_index.pkl           (预构建 MixedLanguageBM25 倒排与词频索引)
  3. system/data/vector_index/            (L2 归一化 embeddings.npy + meta.json，可选 FAISS index.faiss)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
DATA_DIR = SYSTEM_DIR / "data"

sys.path.insert(0, str(SYSTEM_DIR))
from dotenv import load_dotenv

load_dotenv(SYSTEM_DIR / ".env")
from app01.utils.bm25 import create_bm25


def split_article_into_chunks(
    article: Dict,
    chunk_size: int = 380,
    overlap: int = 60,
    default_doc_type: str = "news",
) -> List[Dict]:
    """按自然段合并与滑窗将单篇文档（新闻或航运事实百科）切分为语义块，保留来源与分类上下文。"""
    title = (article.get("title") or "").strip()
    keywords = (article.get("keywords") or "").strip()
    date = (article.get("date") or "").strip()
    doc_type = (article.get("doc_type") or default_doc_type).strip()
    category = (article.get("category") or "").strip()
    source = (article.get("source") or ("航运新闻" if doc_type == "news" else "航运事实百科")).strip()
    body = (article.get("body") or "").strip()
    if not body:
        return []

    paragraphs = [p.strip() for p in body.splitlines() if p.strip()]
    raw_chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                raw_chunks.append(current)
                current = ""
            start = 0
            step = max(1, chunk_size - overlap)
            while start < len(para):
                raw_chunks.append(para[start : start + chunk_size])
                if start + chunk_size >= len(para):
                    break
                start += step
        elif len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                raw_chunks.append(current)
            tail = current[-overlap:] if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n{para}".strip() if tail else para

    if current:
        raw_chunks.append(current)

    chunks: List[Dict] = []
    for idx, text in enumerate(raw_chunks):
        prefix = f"分类：{category}\n" if category else ""
        enriched_text = f"标题：{title}\n{prefix}来源：{source}\n日期：{date}\n正文：{text}"
        chunks.append(
            {
                "chunk_id": f"{article['id']}#c{idx}",
                "article_id": article["id"],
                "doc_type": doc_type,
                "category": category,
                "source": source,
                "chunk_index": idx,
                "title": title,
                "date": date,
                "keywords": keywords,
                "url": article.get("url", ""),
                "text": text,
                "index_text": enriched_text,
            }
        )
    return chunks


def build_chunks_and_bm25(
    articles_path: Path,
    facts_path: Path,
    chunks_path: Path,
    bm25_path: Path,
    chunk_size: int = 380,
    overlap: int = 60,
) -> List[Dict]:
    articles = json.loads(articles_path.read_text(encoding="utf-8"))
    chunks: List[Dict] = []
    for article in articles:
        chunks.extend(
            split_article_into_chunks(
                article, chunk_size=chunk_size, overlap=overlap, default_doc_type="news"
            )
        )

    facts_count = 0
    if facts_path.exists():
        facts = json.loads(facts_path.read_text(encoding="utf-8"))
        facts_count = len(facts)
        for fact in facts:
            chunks.extend(
                split_article_into_chunks(
                    fact, chunk_size=chunk_size, overlap=overlap, default_doc_type="maritime_fact"
                )
            )

    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[INFO] 切分完成：{len(articles)} 篇新闻 + {facts_count} 篇航运事实百科 "
        f"-> {len(chunks)} 个语义块 -> {chunks_path}"
    )

    corpus = [
        f"{c['title']} {c['keywords']} {c['text']}".strip()
        for c in chunks
    ]
    t0 = time.perf_counter()
    bm25 = create_bm25(corpus, language="mixed", k1=1.5, b=0.75)
    bm25.save(str(bm25_path))
    elapsed = time.perf_counter() - t0
    print(f"[INFO] BM25 预索引构建完成（{elapsed:.2f}s）-> {bm25_path} ({bm25_path.stat().st_size / 1024:.1f} KB)")
    return chunks


def build_vector_index(
    chunks: List[Dict],
    vector_dir: Path,
    api_key: str,
    base_url: str,
    model: str,
    batch_size: int = 32,
) -> None:
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    vector_dir.mkdir(parents=True, exist_ok=True)
    texts = [c["index_text"] for c in chunks]
    all_vecs: List[List[float]] = []

    t0 = time.perf_counter()
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        resp = client.embeddings.create(model=model, input=batch)
        ordered = sorted(resp.data, key=lambda item: item.index)
        all_vecs.extend([item.embedding for item in ordered])
        if (start // batch_size) % 5 == 0 or start + batch_size >= len(texts):
            print(f"[INFO] 向量化进度: {min(start + batch_size, len(texts))}/{len(texts)}")

    arr = np.asarray(all_vecs, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    arr = arr / norms

    emb_path = vector_dir / "embeddings.npy"
    np.save(str(emb_path), arr)

    has_faiss = False
    try:
        import faiss

        index = faiss.IndexFlatIP(arr.shape[1])
        index.add(arr)
        faiss.write_index(index, str(vector_dir / "index.faiss"))
        has_faiss = True
    except ImportError:
        pass

    meta = {
        "model": model,
        "base_url": base_url,
        "dimension": int(arr.shape[1]),
        "num_chunks": int(arr.shape[0]),
        "normalized": True,
        "has_faiss": has_faiss,
        "chunk_ids": [c["chunk_id"] for c in chunks],
    }
    (vector_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    elapsed = time.perf_counter() - t0
    print(
        f"[DONE] 向量数据库构建完成：{arr.shape} ({elapsed:.2f}s, faiss={has_faiss}) -> {vector_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="构建航运新闻切片、BM25 与持久化向量数据库")
    parser.add_argument("--articles", type=Path, default=DATA_DIR / "news_articles.json")
    parser.add_argument("--facts", type=Path, default=DATA_DIR / "maritime_facts.json")
    parser.add_argument("--chunks", type=Path, default=DATA_DIR / "news_chunks.json")
    parser.add_argument("--bm25", type=Path, default=DATA_DIR / "bm25_index.pkl")
    parser.add_argument("--vector-dir", type=Path, default=DATA_DIR / "vector_index")
    parser.add_argument("--chunk-size", type=int, default=380)
    parser.add_argument("--overlap", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-vector", action="store_true", help="仅构建切片与 BM25")
    args = parser.parse_args()

    if not args.articles.exists():
        raise FileNotFoundError(f"未找到新闻数据集：{args.articles}，请先运行 scripts/crawl_shipping_news.py")

    chunks = build_chunks_and_bm25(
        articles_path=args.articles,
        facts_path=args.facts,
        chunks_path=args.chunks,
        bm25_path=args.bm25,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )

    emb_key = os.getenv("EMBEDDING_API_KEY", "").strip()
    emb_base = os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1").strip()
    emb_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip()

    if args.skip_vector or not emb_key:
        print(
            "[WARN] 未配置 EMBEDDING_API_KEY（或指定了 --skip-vector），本次跳过离线向量库构建。\n"
            "       配置环境变量 EMBEDDING_API_KEY 后运行以下命令即可一键生成向量库：\n"
            "       python scripts/build_indices.py"
        )
        return

    build_vector_index(
        chunks=chunks,
        vector_dir=args.vector_dir,
        api_key=emb_key,
        base_url=emb_base,
        model=emb_model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
