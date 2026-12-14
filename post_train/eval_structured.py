#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
结构化输出对比评测脚本（支持对比 Base / SFT / SFT+GRPO / DeepSeek API）
用法：
  python post_train/eval_structured.py --base-url http://127.0.0.1:8008/v1 --model shipping-agent-3b --api-key EMPTY --label GRPO
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import validate_and_score_response  # noqa: E402

DEFAULT_TEST_FILE = Path(__file__).resolve().parent / "data" / "test.jsonl"


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=env_path, override=False)
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    parser = argparse.ArgumentParser(description="评测大模型在航运结构化问答测试集上的输出合规率与引用忠实度")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--env-file", type=Path, default=None, help="可选加载 .env 文件中的 OPENAI_* 配置")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--label", default="Model")
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示全量评测")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json-mode", action="store_true", help="启用 response_format={type: json_object}")
    parser.add_argument("--strict-enum-hint", action="store_true", help="追加 source_type 严格枚举提醒")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    if args.env_file:
        _load_env_file(args.env_file)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").strip()
    api_key = args.api_key or os.getenv("OPENAI_API_KEY", "").strip() or "EMPTY"
    model_name = args.model or os.getenv("OPENAI_MODEL", "deepseek-chat").strip()

    rows: List[Dict[str, Any]] = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    def _eval_one(item: Tuple[int, Dict[str, Any]]) -> Tuple[str, float]:
        idx, row = item
        client = OpenAI(base_url=base_url, api_key=api_key)
        msgs = []
        for m in row["messages"]:
            if m["role"] == "system" and args.strict_enum_hint:
                msgs.append({
                    "role": "system",
                    "content": m["content"] + '\n补充约束：citations 中的 source_type 必须严格为 "knowledge_graph"、"maritime_fact" 或 "news"，严禁简写为 "graph"。',
                })
            elif m["role"] in ("system", "user"):
                msgs.append(m)
        t0 = time.perf_counter()
        content = ""
        req_kwargs: Dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "timeout": 60,
        }
        if args.json_mode:
            req_kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(2):
            try:
                resp = client.chat.completions.create(**req_kwargs)
                content = resp.choices[0].message.content or ""
                break
            except Exception as exc:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                print(f"[WARN] 样本 {idx} 请求失败: {exc}")
        return content, time.perf_counter() - t0

    t_wall = time.perf_counter()
    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(_eval_one, enumerate(rows, start=1)))
    else:
        results = [_eval_one((idx, row)) for idx, row in enumerate(rows, start=1)]
    wall_sec = time.perf_counter() - t_wall

    total = len(rows)
    json_ok = pure_json_ok = schema_ok = cite_ok = refusal_ok = 0
    total_score = 0.0
    latencies: List[float] = []

    for row, (content, lat) in zip(rows, results):
        latencies.append(lat)
        res = validate_and_score_response(
            content,
            valid_source_ids=set(row.get("valid_source_ids", [])),
            expected_refusal=row.get("expected_refusal"),
        )
        json_ok += int(res["json_valid"])
        schema_ok += int(res["schema_valid"])
        cite_ok += int(res["citation_valid"])
        refusal_ok += int(res["refusal_valid"])
        total_score += float(res["score"])
        stripped = (content or "").strip()
        if res["json_valid"] and stripped.startswith("{") and stripped.endswith("}"):
            pure_json_ok += 1

    avg_ms = (sum(latencies) / len(latencies) * 1000) if latencies else 0.0
    summary = {
        "label": args.label,
        "model": model_name,
        "samples": total,
        "wall_sec": round(wall_sec, 2),
        "avg_ms_per_sample": round(avg_ms, 1),
        "json_valid_rate": round(json_ok / total * 100, 1) if total else 0.0,
        "pure_json_rate": round(pure_json_ok / total * 100, 1) if total else 0.0,
        "schema_valid_rate": round(schema_ok / total * 100, 1) if total else 0.0,
        "citation_valid_rate": round(cite_ok / total * 100, 1) if total else 0.0,
        "refusal_valid_rate": round(refusal_ok / total * 100, 1) if total else 0.0,
        "avg_score": round(total_score / total, 4) if total else 0.0,
    }

    print(f"\n### {args.label} 评测结果（样本数 N={total}，总耗时 {summary['wall_sec']}s）")
    print("| 模型标签 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {args.label} | {summary['json_valid_rate']:.1f}% | {summary['pure_json_rate']:.1f}% | "
        f"{summary['schema_valid_rate']:.1f}% | {summary['citation_valid_rate']:.1f}% | "
        f"{summary['refusal_valid_rate']:.1f}% | {summary['avg_score']:.4f} | {summary['avg_ms_per_sample']:.0f} ms |"
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
