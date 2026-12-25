#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
RTX 3090 单进程轻量化 Embedding + Rerank 服务（协议 100% 兼容 SiliconFlow / OpenAI 客户端）
默认端口 8009，暴露：
  - GET  /healthz
  - GET  /v1/models
  - POST /v1/embeddings   (BAAI/bge-m3, CLS pooling + L2 normalize, 1024d)
  - POST /v1/rerank       (BAAI/bge-reranker-v2-m3, sigmoid relevance_score in (0, 1))
"""

import argparse
import hmac
import os
import threading
import time
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

EMB_MODEL_ID = "BAAI/bge-m3"
RERANK_MODEL_ID = "BAAI/bge-reranker-v2-m3"


class EmbeddingRequest(BaseModel):
    model: Optional[str] = EMB_MODEL_ID
    input: Union[str, List[str]]


class RerankRequest(BaseModel):
    model: Optional[str] = RERANK_MODEL_ID
    query: str
    documents: List[str] = Field(default_factory=list)
    top_n: Optional[int] = None
    return_documents: bool = False


class BGEServerState:
    def __init__(self, bge_m3_path: str, reranker_path: str, dtype_name: str = "bfloat16") -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype_name == "bfloat16" and self.device == "cuda" and torch.cuda.is_bf16_supported():
            self.dtype = torch.bfloat16
        elif self.device == "cuda":
            self.dtype = torch.float16
        else:
            self.dtype = torch.float32
        self.lock = threading.Lock()

        t0 = time.perf_counter()
        print(f"[LOAD] Loading {EMB_MODEL_ID} from {bge_m3_path} ({self.device}, {self.dtype})...", flush=True)
        self.emb_tokenizer = AutoTokenizer.from_pretrained(bge_m3_path, local_files_only=True)
        self.emb_model = AutoModel.from_pretrained(
            bge_m3_path,
            dtype=self.dtype,
            local_files_only=True,
        ).to(self.device)
        self.emb_model.eval()

        print(f"[LOAD] Loading {RERANK_MODEL_ID} from {reranker_path} ({self.device}, {self.dtype})...", flush=True)
        self.rr_tokenizer = AutoTokenizer.from_pretrained(reranker_path, local_files_only=True)
        self.rr_model = AutoModelForSequenceClassification.from_pretrained(
            reranker_path,
            dtype=self.dtype,
            local_files_only=True,
        ).to(self.device)
        self.rr_model.eval()
        print(f"[READY] Both BGE models loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    def encode(self, texts: List[str], max_length: int = 1024) -> List[List[float]]:
        if not texts:
            return []
        with self.lock, torch.inference_mode():
            batch = self.emb_tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.emb_model(**batch)
            # BGE-M3 dense 向量使用 CLS pooling + L2 归一化（与 SiliconFlow 及 embeddings.npy 一致）
            emb = outputs.last_hidden_state[:, 0]
            emb = F.normalize(emb.float(), p=2, dim=-1)
            return emb.cpu().tolist()

    def rerank(self, query: str, documents: List[str], top_n: Optional[int], return_documents: bool) -> List[dict]:
        if not documents:
            return []
        pairs = [[query, doc] for doc in documents]
        with self.lock, torch.inference_mode():
            batch = self.rr_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                max_length=1024,
                return_tensors="pt",
            ).to(self.device)
            logits = self.rr_model(**batch, return_dict=True).logits.view(-1).float()
            scores = torch.sigmoid(logits).cpu().tolist()

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        if top_n is not None and top_n > 0:
            ranked = ranked[: min(top_n, len(ranked))]

        results = []
        for idx, score in ranked:
            item = {"index": idx, "relevance_score": round(float(score), 6)}
            if return_documents:
                item["document"] = {"text": documents[idx]}
            results.append(item)
        return results


def _verify_bearer(authorization: Optional[str], expected_key: str) -> None:
    if not expected_key:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    token = authorization[7:].strip()
    if not token or not hmac.compare_digest(token, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def build_app(state: BGEServerState, api_key: str = "") -> FastAPI:
    expected_key = (api_key or "").strip()
    app = FastAPI(title="Local BGE-M3 Embedding & Reranker Service")

    @app.get("/healthz")
    def healthz():
        return {
            "status": "ok",
            "device": state.device,
            "dtype": str(state.dtype),
            "auth_enabled": bool(expected_key),
        }

    @app.get("/v1/models")
    def list_models(authorization: Optional[str] = Header(default=None)):
        _verify_bearer(authorization, expected_key)
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {"id": EMB_MODEL_ID, "object": "model", "created": now, "owned_by": "local-bge"},
                {"id": RERANK_MODEL_ID, "object": "model", "created": now, "owned_by": "local-bge"},
            ],
        }

    @app.post("/v1/embeddings")
    def create_embeddings(req: EmbeddingRequest, authorization: Optional[str] = Header(default=None)):
        _verify_bearer(authorization, expected_key)
        texts = [req.input] if isinstance(req.input, str) else list(req.input)
        if not texts:
            raise HTTPException(status_code=400, detail="input must not be empty")
        vectors = state.encode(texts)
        return {
            "object": "list",
            "model": req.model or EMB_MODEL_ID,
            "data": [
                {"object": "embedding", "index": i, "embedding": vec}
                for i, vec in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": 0, "total_tokens": 0},
        }

    @app.post("/v1/rerank")
    def rerank_docs(req: RerankRequest, authorization: Optional[str] = Header(default=None)):
        _verify_bearer(authorization, expected_key)
        results = state.rerank(req.query, req.documents, req.top_n, req.return_documents)
        return {
            "model": req.model or RERANK_MODEL_ID,
            "results": results,
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3090 本地 BGE-M3 + BGE-Reranker-v2-m3 服务")
    parser.add_argument("--bge-m3-path", default="/home/ez/models/bge-m3")
    parser.add_argument("--reranker-path", default="/home/ez/models/bge-reranker-v2-m3")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8009)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--api-key", default=os.getenv("BGE_API_KEY", "").strip())
    args = parser.parse_args()

    api_key = (args.api_key or "").strip()
    print(f"[AUTH] Bearer API key authentication: {'ENABLED' if api_key else 'DISABLED'}", flush=True)
    state = BGEServerState(args.bge_m3_path, args.reranker_path, dtype_name=args.dtype)
    app = build_app(state, api_key=api_key)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
