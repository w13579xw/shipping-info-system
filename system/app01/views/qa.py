# -*- coding: utf-8 -*-
import json
import os
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from app01.services.rate_limit import SlidingWindowRateLimiter, get_client_ip
from app01.services.simple_auth import is_request_authenticated
from app01.services.structured_qa import answer_question

_LIMITER = None


def _get_limiter() -> SlidingWindowRateLimiter:
    global _LIMITER
    if _LIMITER is None:
        per_hour = int(os.getenv("QA_RATE_LIMIT_PER_HOUR", "30"))
        per_day = int(os.getenv("QA_RATE_LIMIT_PER_DAY", "80"))
        _LIMITER = SlidingWindowRateLimiter(max_per_hour=per_hour, max_per_day=per_day)
    return _LIMITER


def qa_page(request):
    return render(request, "workspace.html", {"initial_tab": "qa"})


@csrf_exempt
def ask_question(request):
    if request.method != "POST":
        return JsonResponse(
            {"code": 405, "message": "仅支持 POST 请求", "data": None},
            status=405,
        )

    client_ip = get_client_ip(request)
    allowed, limit_msg = _get_limiter().check_and_record(client_ip)
    if not allowed:
        return JsonResponse(
            {"code": 429, "message": limit_msg, "data": None},
            status=429,
        )

    try:
        payload = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse(
            {"code": 400, "message": "无效的 JSON 请求体", "data": None},
            status=400,
        )

    question = (payload.get("question") or "").strip()
    if not question:
        return JsonResponse(
            {"code": 400, "message": "问题不能为空", "data": None},
            status=400,
        )
    if len(question) > 300:
        return JsonResponse(
            {"code": 400, "message": "问题长度不能超过 300 个字符", "data": None},
            status=400,
        )

    allow_external_api = is_request_authenticated(request)
    result = answer_question(question, allow_external_api=allow_external_api)
    # 兼容旧前端读取 data.answer 的同时提供完整结构化与白盒追踪字段
    result["answer"] = result["structured"]["answer"]
    return JsonResponse(
        {"code": 200, "message": "成功", "data": result},
        status=200,
    )
