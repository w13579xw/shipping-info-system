# -*- coding: utf-8 -*-
import os
from django.http import JsonResponse
from django.shortcuts import render

from app01.services.model_router import get_routing_status
from app01.services.news_store import get_news_store
from app01.services.port_kg import get_port_kg
from app01.services.simple_auth import get_auth_status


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

    pipeline_status = get_routing_status(allow_api=allow_api, vector_ready=store.embeddings is not None)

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
            "pipeline": pipeline_status,
        }
    )
