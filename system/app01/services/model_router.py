# -*- coding: utf-8 -*-
"""
主/备模型自动降级路由器（带轻量冷却熔断）
- 支持主节点（如 3090 微调 Qwen3-8B / 本地 BGE 服务，经 Cloudflare Tunnel 或内网访问）
- 主节点未配置、鉴权失败、超时或离线时，自动进入冷却期并无缝降级至备用云端 API（DeepSeek / SiliconFlow）
- 严格隔离密钥：绝不把云端 OPENAI_API_KEY 发送给主节点域名
"""

import json
import os
import threading
import time
import urllib.request
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

_MODEL_CACHE: Dict[Tuple[str, str, bool], Tuple[str, float]] = {}
_CACHE_LOCK = threading.Lock()


class _CooldownTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, Dict[str, Any]] = {}

    def is_in_cooldown(self, service: str) -> Tuple[bool, float, str]:
        now = time.monotonic()
        with self._lock:
            entry = self._state.get(service)
            if not entry:
                return False, 0.0, ""
            until = float(entry.get("until", 0.0))
            if now < until:
                return True, round(until - now, 1), str(entry.get("error", ""))
            return False, 0.0, ""

    def mark_failed(self, service: str, reason: str, cooldown_sec: float) -> None:
        if cooldown_sec <= 0:
            return
        with self._lock:
            self._state[service] = {
                "until": time.monotonic() + cooldown_sec,
                "error": (reason or "primary_error")[:160],
            }

    def mark_healthy(self, service: str) -> None:
        with self._lock:
            self._state.pop(service, None)

    def reset_all(self) -> None:
        with self._lock:
            self._state.clear()


_COOLDOWN = _CooldownTracker()


def get_cooldown_tracker() -> _CooldownTracker:
    return _COOLDOWN


def get_cooldown_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("PRIMARY_COOLDOWN_SECONDS", "60")))
    except ValueError:
        return 60.0


def _is_loopback_url(url: str) -> bool:
    try:
        host = (urlparse(url).hostname or "").lower()
        return host in ("127.0.0.1", "localhost", "::1")
    except Exception:
        return False


def get_extra_headers(base_url: str) -> Dict[str, str]:
    """ngrok 免费域名需附带跳过浏览器提示页请求头，防止 API 返回 HTML 拦截页。"""
    if base_url and "ngrok" in base_url.lower():
        return {"ngrok-skip-browser-warning": "1"}
    return {}


def _probe_models_endpoint(base_url: str, api_key: str = "", timeout_sec: float = 2.5) -> Tuple[bool, str, str]:
    url = f"{base_url.rstrip('/')}/models"
    headers = {"Accept": "application/json", **get_extra_headers(base_url)}
    if api_key and api_key != "local-no-key":
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        items = payload.get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return True, str(items[0]["id"]), ""
        return False, "", "empty_models_list"
    except Exception as exc:
        return False, "", f"{type(exc).__name__}: {str(exc)[:120]}"


def probe_llm_model(
    base_url: str,
    configured_model: str,
    api_key: str = "",
    timeout_sec: float = 2.5,
) -> Tuple[bool, str, str]:
    """当 OPENAI_MODEL / PRIMARY_OPENAI_MODEL=auto 时，探测 /v1/models（支持 Bearer 鉴权）。"""
    model_cfg = (configured_model or "").strip() or "deepseek-chat"
    if model_cfg.lower() != "auto":
        return True, model_cfg, ""

    cache_key = (base_url.rstrip("/"), model_cfg, bool(api_key and api_key != "local-no-key"))
    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _MODEL_CACHE.get(cache_key)
        if cached and (now - cached[1]) < 10.0:
            return True, cached[0], ""

    ok, resolved, err = _probe_models_endpoint(base_url, api_key=api_key, timeout_sec=timeout_sec)
    if ok and resolved:
        with _CACHE_LOCK:
            _MODEL_CACHE[cache_key] = (resolved, now)
        return True, resolved, ""
    return False, "", err


def resolve_llm_model(
    base_url: str,
    configured_model: str,
    api_key: str = "",
    timeout_sec: float = 2.5,
) -> str:
    """兼容旧调用：失败时返回 'local-finetuned'。"""
    ok, resolved, _ = probe_llm_model(base_url, configured_model, api_key=api_key, timeout_sec=timeout_sec)
    if ok and resolved:
        return resolved
    return "local-finetuned"


def clear_model_cache() -> None:
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _safe_float(name: str, default: float) -> float:
    try:
        val = float(os.getenv(name, str(default)))
        return val if val > 0 else default
    except ValueError:
        return default


def get_llm_endpoints() -> List[Dict[str, Any]]:
    """返回按优先级排序的 LLM 端点列表：先主（PRIMARY_*），后备（OPENAI_*）。"""
    endpoints: List[Dict[str, Any]] = []

    primary_url = os.getenv("PRIMARY_OPENAI_BASE_URL", "").strip()
    if primary_url:
        primary_key = os.getenv("PRIMARY_OPENAI_API_KEY", "").strip()
        # 严禁复用云端 OPENAI_API_KEY，避免把 DeepSeek 密钥泄露给第三方/自建域名
        if primary_key or _is_loopback_url(primary_url):
            endpoints.append(
                {
                    "tier": "primary",
                    "base_url": primary_url,
                    "api_key": primary_key or "local-no-key",
                    "model": os.getenv("PRIMARY_OPENAI_MODEL", "auto").strip() or "auto",
                    "connect_timeout": _safe_float("PRIMARY_OPENAI_CONNECT_TIMEOUT", 4.0),
                    "timeout": _safe_float("PRIMARY_OPENAI_TIMEOUT", 35.0),
                }
            )

    fallback_key = os.getenv("OPENAI_API_KEY", "").strip()
    if fallback_key:
        fallback_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").strip()
        fallback_model = os.getenv("OPENAI_MODEL", "deepseek-chat").strip() or "deepseek-chat"
        endpoints.append(
            {
                "tier": "fallback" if endpoints else "single",
                "base_url": fallback_url,
                "api_key": fallback_key,
                "model": fallback_model,
                "connect_timeout": 10.0,
                "timeout": _safe_float("OPENAI_TIMEOUT", 90.0),
            }
        )
    return endpoints


def get_embedding_endpoints() -> List[Dict[str, Any]]:
    endpoints: List[Dict[str, Any]] = []

    primary_url = os.getenv("PRIMARY_EMBEDDING_BASE_URL", "").strip()
    if primary_url:
        primary_key = os.getenv("PRIMARY_EMBEDDING_API_KEY", "").strip()
        if primary_key or _is_loopback_url(primary_url):
            endpoints.append(
                {
                    "tier": "primary",
                    "base_url": primary_url,
                    "api_key": primary_key or "local-no-key",
                    "model": os.getenv("PRIMARY_EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3",
                    "timeout": _safe_float("PRIMARY_EMBEDDING_TIMEOUT", 6.0),
                }
            )

    fallback_key = os.getenv("EMBEDDING_API_KEY", "").strip()
    if fallback_key:
        endpoints.append(
            {
                "tier": "fallback" if endpoints else "single",
                "base_url": os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1").strip(),
                "api_key": fallback_key,
                "model": os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip() or "BAAI/bge-m3",
                "timeout": 12.0,
            }
        )
    return endpoints


def get_rerank_endpoints() -> List[Dict[str, Any]]:
    endpoints: List[Dict[str, Any]] = []

    primary_url = os.getenv("PRIMARY_RERANK_BASE_URL", "").strip()
    if primary_url:
        primary_key = os.getenv("PRIMARY_RERANK_API_KEY", "").strip()
        if primary_key or _is_loopback_url(primary_url):
            endpoints.append(
                {
                    "tier": "primary",
                    "base_url": primary_url,
                    "api_key": primary_key or "local-no-key",
                    "model": os.getenv("PRIMARY_RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip() or "BAAI/bge-reranker-v2-m3",
                    "timeout": _safe_float("PRIMARY_RERANK_TIMEOUT", 6.0),
                }
            )

    fallback_key = (os.getenv("RERANK_API_KEY") or os.getenv("EMBEDDING_API_KEY") or "").strip()
    if fallback_key:
        endpoints.append(
            {
                "tier": "fallback" if endpoints else "single",
                "base_url": os.getenv("RERANK_BASE_URL", "https://api.siliconflow.cn/v1").strip(),
                "api_key": fallback_key,
                "model": os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3").strip() or "BAAI/bge-reranker-v2-m3",
                "timeout": 12.0,
            }
        )
    return endpoints


def get_routing_status(allow_api: bool, vector_ready: bool = True) -> Dict[str, Any]:
    """供 /api/system/status 返回脱敏后的主/备路由状态（绝不泄露任何密钥或完整地址）。"""
    llm_eps = get_llm_endpoints()
    emb_eps = get_embedding_endpoints()
    rr_eps = get_rerank_endpoints()

    has_primary_llm = any(e["tier"] == "primary" for e in llm_eps)
    has_fallback_llm = any(e["tier"] in ("fallback", "single") for e in llm_eps)
    has_any_llm = bool(llm_eps)
    in_cooldown, remain_s, _ = _COOLDOWN.is_in_cooldown("llm")

    if has_primary_llm and has_fallback_llm:
        routing_mode = "primary_with_fallback"
    elif has_primary_llm:
        routing_mode = "primary_only"
    elif has_any_llm:
        routing_mode = "single"
    else:
        routing_mode = "disabled"

    if has_any_llm and allow_api:
        active_ep = llm_eps[0]
        if has_primary_llm and has_fallback_llm and in_cooldown:
            active_ep = llm_eps[1]
        llm_model_name = resolve_llm_model(
            active_ep["base_url"],
            active_ep["model"],
            api_key=active_ep["api_key"],
            timeout_sec=min(active_ep["connect_timeout"], 2.0),
        )
    elif has_any_llm and not allow_api:
        llm_model_name = "login_required_demo"
    else:
        llm_model_name = "retrieval_only_demo"

    rerank_enabled_env = os.getenv("ENABLE_RERANK", "true").lower() in ("1", "true", "yes")
    has_emb = bool(emb_eps)
    has_rr = bool(rr_eps)
    rerank_model_name = (
        rr_eps[0]["model"]
        if (rerank_enabled_env and has_rr and allow_api)
        else "rrf_fallback"
    )

    return {
        "api_keys_configured": has_any_llm,
        "llm_enabled": bool(has_any_llm and allow_api),
        "llm_model": llm_model_name,
        "llm_routing_mode": routing_mode,
        "primary_llm_configured": has_primary_llm,
        "fallback_llm_configured": has_fallback_llm,
        "primary_in_cooldown": in_cooldown if has_primary_llm else False,
        "primary_cooldown_remaining_s": remain_s if has_primary_llm else 0.0,
        "primary_embedding_configured": any(e["tier"] == "primary" for e in emb_eps),
        "primary_rerank_configured": any(e["tier"] == "primary" for e in rr_eps),
        "vector_query_enabled": bool(vector_ready and has_emb and allow_api),
        "rerank_enabled": bool(rerank_enabled_env and has_rr and allow_api),
        "rerank_model": rerank_model_name,
    }
