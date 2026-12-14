# -*- coding: utf-8 -*-
from django.http import JsonResponse
from django.shortcuts import render

from app01.services.news_store import get_news_store


def news_list(request):
    return render(request, "workspace.html", {"initial_tab": "news"})


def news_api_list(request):
    store = get_news_store()
    keyword = (request.GET.get("keyword") or "").strip()
    mode = (request.GET.get("mode") or "keyword").strip().lower()
    if mode not in ("keyword", "bm25", "vector", "hybrid", "date"):
        mode = "keyword"
    start_date = (request.GET.get("start_date") or "").strip()
    end_date = (request.GET.get("end_date") or "").strip()

    try:
        page = max(1, int(request.GET.get("page", 1)))
        page_size = max(1, min(30, int(request.GET.get("page_size", 10))))
    except ValueError:
        page = 1
        page_size = 10

    data = store.list_news(
        keyword=keyword,
        mode=mode,
        start_date=start_date,
        end_date=end_date,
        page=page,
        page_size=page_size,
    )
    return JsonResponse({"code": 200, "message": "成功", "data": data})


def news_hot_keywords(request):
    store = get_news_store()
    return JsonResponse({"code": 200, "data": store.get_hot_keywords(top_n=18)})


def news_api_detail(request, article_id: str):
    store = get_news_store()
    article = store.get_article(article_id)
    if not article:
        return JsonResponse(
            {"code": 404, "message": "未找到对应新闻文章", "data": None},
            status=404,
        )
    return JsonResponse({"code": 200, "message": "成功", "data": article})


def fact_api_detail(request, fact_id: str):
    store = get_news_store()
    fact = store.get_fact(fact_id)
    if not fact:
        return JsonResponse(
            {"code": 404, "message": "未找到对应航运百科词条", "data": None},
            status=404,
        )
    return JsonResponse({"code": 200, "message": "成功", "data": fact})
