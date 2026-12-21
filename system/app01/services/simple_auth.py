# -*- coding: utf-8 -*-
"""
单账号环境变量鉴权服务（不开放注册，仅保护需要消耗外部 API 额度的能力）。
"""

import hmac
import os
from typing import Any, Dict, Tuple


SESSION_KEY = "qa_auth_user"


def is_auth_required() -> bool:
    """默认 fail-closed（true）：未登录时禁止调用任何付费/外部 API。"""
    return os.getenv("QA_AUTH_REQUIRED", "true").strip().lower() in ("1", "true", "yes", "on")


def get_configured_account() -> Tuple[str, str]:
    username = (os.getenv("QA_AUTH_USERNAME", "admin") or "admin").strip()
    password = os.getenv("QA_AUTH_PASSWORD", "").strip()
    return username, password


def verify_credentials(username: str, password: str) -> bool:
    cfg_user, cfg_pass = get_configured_account()
    if not cfg_pass:
        return False
    user_ok = hmac.compare_digest((username or "").strip(), cfg_user)
    pass_ok = hmac.compare_digest(password or "", cfg_pass)
    return user_ok and pass_ok


def is_request_authenticated(request) -> bool:
    if not is_auth_required():
        return True
    cfg_user, cfg_pass = get_configured_account()
    if not cfg_pass:
        return False
    session_user = str(request.session.get(SESSION_KEY) or "")
    return bool(session_user) and hmac.compare_digest(session_user, cfg_user)


def login_user_session(request, username: str) -> None:
    request.session.cycle_key()
    request.session[SESSION_KEY] = username.strip()
    # 会话保持 7 天，避免演示频繁掉线
    request.session.set_expiry(7 * 24 * 3600)


def logout_user_session(request) -> None:
    request.session.pop(SESSION_KEY, None)
    request.session.flush()


def get_auth_status(request) -> Dict[str, Any]:
    cfg_user, cfg_pass = get_configured_account()
    required = is_auth_required()
    authenticated = is_request_authenticated(request)
    return {
        "required_for_api": required,
        "account_configured": bool(cfg_pass),
        "authenticated": authenticated,
        "username": (cfg_user if (authenticated and required) else ""),
        "registration_enabled": False,
    }
