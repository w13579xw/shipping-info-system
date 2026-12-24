#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
精简下载 BAAI/bge-m3 与 BAAI/bge-reranker-v2-m3（跳过 onnx / imgs / assets 等冗余文件，省 ~2.3 GB 空间）
使用 curl -fL -C - 断点续传 + 自动重试，适配低带宽环境无人值守拉取。
"""

import subprocess
import time
from pathlib import Path
from typing import List, Tuple
from urllib.parse import quote

from modelscope.hub.api import HubApi

MODELS: List[Tuple[str, Path, Tuple[str, ...]]] = [
    (
        "BAAI/bge-m3",
        Path("/home/ez/models/bge-m3"),
        ("onnx/", "imgs/", "long.jpg", "colbert_linear.pt", "sparse_linear.pt", "README.md", ".gitattributes"),
    ),
    (
        "BAAI/bge-reranker-v2-m3",
        Path("/home/ez/models/bge-reranker-v2-m3"),
        ("assets/", "README.md", ".gitattributes"),
    ),
]


def should_skip(rel_path: str, ignore_prefixes: Tuple[str, ...]) -> bool:
    for prefix in ignore_prefixes:
        if prefix.endswith("/") and rel_path.startswith(prefix):
            return True
        if rel_path == prefix:
            return True
    return False


def verify_file(path: Path) -> None:
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            _ = list(f.keys())


def download_one(repo_id: str, dest_dir: Path, rel_path: str, expected_size: int) -> None:
    target = dest_dir / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and expected_size > 0 and target.stat().st_size == expected_size:
        try:
            verify_file(target)
            print(f"[SKIP] {repo_id}/{rel_path} ({expected_size} bytes verified)", flush=True)
            return
        except Exception as exc:
            print(f"[WARN] Corrupt file {target}, re-downloading: {exc}", flush=True)
            target.unlink(missing_ok=True)

    url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{quote(rel_path)}"
    for attempt in range(1, 30):
        cur = target.stat().st_size if target.exists() else 0
        print(f"[DL attempt {attempt}] {repo_id}/{rel_path} ({cur}/{expected_size})", flush=True)
        cmd = [
            "curl", "-fL", "-C", "-",
            "--retry", "20", "--retry-delay", "5", "--retry-all-errors",
            "--connect-timeout", "20", "--speed-limit", "15000", "--speed-time", "30",
            "-o", str(target), url,
        ]
        proc = subprocess.run(cmd)
        if proc.returncode == 0 and target.exists():
            actual = target.stat().st_size
            if expected_size <= 0 or actual == expected_size:
                verify_file(target)
                print(f"[OK] {repo_id}/{rel_path} ({actual} bytes)", flush=True)
                return
            print(f"[RETRY] Size mismatch {rel_path}: {actual} != {expected_size}", flush=True)
            if actual > expected_size:
                target.unlink(missing_ok=True)
        time.sleep(min(attempt * 2, 15))
    raise RuntimeError(f"Failed downloading {repo_id}/{rel_path} after 29 attempts")


def main() -> None:
    api = HubApi()
    for repo_id, dest_dir, ignore_prefixes in MODELS:
        dest_dir.mkdir(parents=True, exist_ok=True)
        files = api.get_model_files(repo_id)
        items = [
            f for f in files
            if f.get("Type") != "tree"
            and f.get("Path")
            and int(f.get("Size") or 0) > 0
            and not should_skip(f["Path"], ignore_prefixes)
        ]
        items.sort(key=lambda x: int(x.get("Size") or 0))
        total_mb = sum(int(x.get("Size") or 0) for x in items) / (1024 * 1024)
        print(f"=== {repo_id}: {len(items)} files (~{total_mb:.1f} MB) -> {dest_dir} ===", flush=True)
        for item in items:
            download_one(repo_id, dest_dir, item["Path"], int(item.get("Size") or 0))
    print("ALL_BGE_MODELS_VERIFIED", flush=True)


if __name__ == "__main__":
    main()
