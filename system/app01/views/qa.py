# -*- coding: utf-8 -*-
import json
import os
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from app01.services.agent_tools import list_tool_schemas
from app01.services.rate_limit import SlidingWindowRateLimiter, get_client_ip
from app01.services.session_memory import get_session_memory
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

    session_id = str(payload.get("session_id") or "").strip()[:64]
    allow_external_api = is_request_authenticated(request)
    result = answer_question(
        question,
        allow_external_api=allow_external_api,
        session_id=session_id,
    )
    # 兼容旧前端读取 data.answer 的同时提供完整结构化与白盒追踪字段
    result["answer"] = result["structured"]["answer"]
    return JsonResponse(
        {"code": 200, "message": "成功", "data": result},
        status=200,
    )


@csrf_exempt
def reset_session(request):
    if request.method != "POST":
        return JsonResponse(
            {"code": 405, "message": "仅支持 POST 请求", "data": None},
            status=405,
        )
    try:
        payload = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        payload = {}
    session_id = str(payload.get("session_id") or "").strip()[:64]
    cleared = get_session_memory().reset_session(session_id)
    return JsonResponse(
        {"code": 200, "message": "会话记忆已清空", "data": {"session_id": session_id, "cleared": cleared}},
        status=200,
    )


def list_agent_tools(request):
    tools = list_tool_schemas()
    return JsonResponse(
        {"code": 200, "message": "成功", "data": {"count": len(tools), "tools": tools}},
        status=200,
    )
