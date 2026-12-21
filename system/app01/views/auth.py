# -*- coding: utf-8 -*-
"""
单账号登录/登出/状态 API（显式禁用注册）。
"""

import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from app01.services.rate_limit import SlidingWindowRateLimiter, get_client_ip
from app01.services.simple_auth import (
    get_auth_status,
    get_configured_account,
    login_user_session,
    logout_user_session,
    verify_credentials,
)

_LOGIN_LIMITER = SlidingWindowRateLimiter(max_per_hour=20, max_per_day=60)


@csrf_exempt
def auth_login(request):
    if request.method != "POST":
        return JsonResponse(
            {"code": 405, "message": "仅支持 POST 请求", "data": None},
            status=405,
        )

    client_ip = get_client_ip(request)
    allowed, limit_msg = _LOGIN_LIMITER.check_and_record(client_ip)
    if not allowed:
        return JsonResponse(
            {"code": 429, "message": limit_msg, "data": None},
            status=429,
        )

    _, cfg_pass = get_configured_account()
    if not cfg_pass:
        return JsonResponse(
            {"code": 503, "message": "服务端尚未配置 QA_AUTH_PASSWORD 登录密码", "data": None},
            status=503,
        )

    try:
        payload = json.loads(request.body or "{}")
    except json.JSONDecodeError:
        return JsonResponse(
            {"code": 400, "message": "无效的 JSON 请求体", "data": None},
            status=400,
        )

    username = (payload.get("username") or "").strip()
    password = payload.get("password") or ""
    if not username or not password:
        return JsonResponse(
            {"code": 400, "message": "请输入账号和密码", "data": None},
            status=400,
        )

    if not verify_credentials(username, password):
        return JsonResponse(
            {"code": 401, "message": "账号或密码错误", "data": None},
            status=401,
        )

    login_user_session(request, username)
    return JsonResponse(
        {"code": 200, "message": "登录成功", "data": get_auth_status(request)},
        status=200,
    )


@csrf_exempt
def auth_logout(request):
    if request.method != "POST":
        return JsonResponse(
            {"code": 405, "message": "仅支持 POST 请求", "data": None},
            status=405,
        )
    logout_user_session(request)
    return JsonResponse(
        {"code": 200, "message": "已退出登录", "data": get_auth_status(request)},
        status=200,
    )


def auth_me(request):
    return JsonResponse(
        {"code": 200, "message": "成功", "data": get_auth_status(request)},
        status=200,
    )


def auth_register_disabled(request):
    return JsonResponse(
        {"code": 403, "message": "当前系统未开放注册，仅支持预设单账号登录", "data": None},
        status=403,
    )
