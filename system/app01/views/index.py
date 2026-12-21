# -*- coding: utf-8 -*-
import os
from django.http import JsonResponse
from django.shortcuts import render

from app01.services.news_store import get_news_store
from app01.services.port_kg import get_port_kg
from app01.services.simple_auth import get_auth_status
from app01.services.structured_qa import resolve_llm_model


def workspace(request):
    """免登录双 Tab 主工作台页面。"""
    return render(request, "workspace.html")


def healthz(request):
    """健康检查端点（供 Render / HF Spaces / Docker 使用）。"""
    return JsonResponse({"status": "ok"})


def system_status(request):
    """返回系统数据规模、多路检索状态与模型模式（绝不暴露任何密钥）。"""
    kg = get_port_kg()
    store = get_news_store()

    auth_status = get_auth_status(request)
    allow_api = (not auth_status["required_for_api"]) or auth_status["authenticated"]

    has_llm_key = bool(os.getenv("OPENAI_API_KEY", "").strip())
    llm_base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").strip()
    llm_model_cfg = os.getenv("OPENAI_MODEL", "deepseek-chat").strip()
    if has_llm_key and allow_api:
        llm_model_name = resolve_llm_model(llm_base_url, llm_model_cfg)
    elif has_llm_key and not allow_api:
        llm_model_name = "login_required_demo"
    else:
        llm_model_name = "retrieval_only_demo"
    has_emb_key = bool(os.getenv("EMBEDDING_API_KEY", "").strip())
    has_rerank_key = bool((os.getenv("RERANK_API_KEY") or os.getenv("EMBEDDING_API_KEY") or "").strip())
    rerank_enabled = os.getenv("ENABLE_RERANK", "true").lower() in ("1", "true", "yes")

    return JsonResponse(
        {
            "status": "ok",
            "kg": {
                "ready": bool(kg.records),
                "records": len(kg.records),
                "entities": kg.entity_counts,
                "relations": kg.relation_count,
                "backend": "neo4j_optional+in_memory",
            },
            "news": {
                "articles": len(store.articles),
                "chunks": len(store.chunks),
                "date_range": store.date_range,
                "bm25_ready": store.bm25 is not None,
                "vector_ready": store.embeddings is not None,
                "vector_dim": store.vector_meta.get("dimension") if store.vector_meta else None,
                "vector_model": store.vector_meta.get("model") if store.vector_meta else os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
            },
            "facts": {
                "articles": len(store.facts),
                "categories": store.fact_categories,
            },
            "auth": auth_status,
            "pipeline": {
                "api_keys_configured": has_llm_key,
                "llm_enabled": bool(has_llm_key and allow_api),
                "llm_model": llm_model_name,
                "vector_query_enabled": bool(store.embeddings is not None and has_emb_key and allow_api),
                "rerank_enabled": bool(rerank_enabled and has_rerank_key and allow_api),
                "rerank_model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3") if (rerank_enabled and has_rerank_key and allow_api) else "rrf_fallback",
            },
        }
    )
