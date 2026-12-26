#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RTX 3090 单端口统一鉴权网关（默认 127.0.0.1:8010）
配合 ngrok 免费固定域名，将 8008（Qwen3-8B LLM）与 8009（BGE-M3 + Reranker）合并为单一 HTTPS 入口：
  - GET  /healthz              （免鉴权，聚合探测 8008 与 8009 健康状态）
  - GET  /v1/models            （Bearer 鉴权 -> 8008）
  - POST /v1/chat/completions  （Bearer 鉴权 -> 8008）
  - POST /v1/completions       （Bearer 鉴权 -> 8008）
  - POST /v1/embeddings        （Bearer 鉴权 -> 8009）
  - POST /v1/rerank            （Bearer 鉴权 -> 8009）
其余路径统一返回 404，最大限度缩小暴露面。
"""

import argparse
import hmac
import os
from typing import Optional

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import Response


def _verify_bearer(authorization: Optional[str], expected_key: str) -> None:
    if not expected_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def build_app(llm_url: str, bge_url: str, api_key: str = "") -> FastAPI:
    expected_key = (api_key or "").strip()
    llm_base = llm_url.rstrip("/")
    bge_base = bge_url.rstrip("/")
    app = FastAPI(title="3090 Unified Authenticated Inference Gateway")

    @app.get("/healthz")
    async def healthz():
        llm_ok = False
        bge_ok = False
        async with httpx.AsyncClient(timeout=3.0) as client:
            try:
                r_llm = await client.get(f"{llm_base}/v1/models")
                llm_ok = r_llm.status_code == 200
            except Exception:
                llm_ok = False
            try:
                r_bge = await client.get(f"{bge_base}/healthz")
                bge_ok = r_bge.status_code == 200
            except Exception:
                bge_ok = False
        return {
            "status": "ok" if (llm_ok and bge_ok) else "degraded",
            "llm_8008": llm_ok,
            "bge_8009": bge_ok,
            "auth_enabled": bool(expected_key),
        }

    async def _forward(
        request: Request,
        target_base: str,
        path: str,
        timeout_sec: float,
        authorization: Optional[str],
    ) -> Response:
        _verify_bearer(authorization, expected_key)
        headers = {"Content-Type": request.headers.get("content-type", "application/json")}
        if authorization:
            headers["Authorization"] = authorization
        body = await request.body()
        try:
            async with httpx.AsyncClient(timeout=timeout_sec) as client:
                upstream = await client.request(
                    method=request.method,
                    url=f"{target_base}{path}",
                    headers=headers,
                    content=body if request.method != "GET" else None,
                )
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Upstream inference timeout")
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Upstream unreachable: {type(exc).__name__}")

        media_type = upstream.headers.get("content-type", "application/json")
        return Response(content=upstream.content, status_code=upstream.status_code, media_type=media_type)

    @app.get("/v1/models")
    async def proxy_models(request: Request, authorization: Optional[str] = Header(default=None)):
        return await _forward(request, llm_base, "/v1/models", 10.0, authorization)

    @app.post("/v1/chat/completions")
    async def proxy_chat(request: Request, authorization: Optional[str] = Header(default=None)):
        return await _forward(request, llm_base, "/v1/chat/completions", 120.0, authorization)

    @app.post("/v1/completions")
    async def proxy_completions(request: Request, authorization: Optional[str] = Header(default=None)):
        return await _forward(request, llm_base, "/v1/completions", 120.0, authorization)

    @app.post("/v1/embeddings")
    async def proxy_embeddings(request: Request, authorization: Optional[str] = Header(default=None)):
        return await _forward(request, bge_base, "/v1/embeddings", 30.0, authorization)

    @app.post("/v1/rerank")
    async def proxy_rerank(request: Request, authorization: Optional[str] = Header(default=None)):
        return await _forward(request, bge_base, "/v1/rerank", 30.0, authorization)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3090 单端口统一鉴权网关 (8010 -> 8008 LLM + 8009 BGE)")
    parser.add_argument("--llm-url", default="http://127.0.0.1:8008")
    parser.add_argument("--bge-url", default="http://127.0.0.1:8009")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--api-key", default=os.getenv("GATEWAY_API_KEY", "").strip())
    args = parser.parse_args()

    api_key = (args.api_key or "").strip()
    print(
        f"[GATEWAY] 127.0.0.1:{args.port} -> llm={args.llm_url}, bge={args.bge_url}, auth={'ENABLED' if api_key else 'DISABLED'}",
        flush=True,
    )
    app = build_app(args.llm_url, args.bge_url, api_key=api_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
