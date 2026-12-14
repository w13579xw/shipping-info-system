#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
结构化输出对比评测脚本（支持对比 Base / SFT / SFT+GRPO / DeepSeek API）
用法：
  python post_train/eval_structured.py --base-url http://127.0.0.1:8008/v1 --model shipping-agent-3b --api-key EMPTY --label GRPO
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import validate_and_score_response  # noqa: E402

DEFAULT_TEST_FILE = Path(__file__).resolve().parent / "data" / "test.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="评测大模型在航运结构化问答测试集上的输出合规率与引用忠实度")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", default="Model")
    parser.add_argument("--max-samples", type=int, default=60)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ][: args.max_samples]

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    total = len(rows)
    json_ok = schema_ok = cite_ok = refusal_ok = 0
    total_score = 0.0
    latencies: List[float] = []

    for idx, row in enumerate(rows, start=1):
        msgs = [m for m in row["messages"] if m["role"] in ("system", "user")]
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=msgs,
                temperature=0.0,
                max_tokens=768,
                timeout=45,
            )
            content = resp.choices[0].message.content or ""
        except Exception as exc:
            content = ""
            print(f"[WARN] 样本 {idx} 请求失败: {exc}")
        latencies.append(time.perf_counter() - t0)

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

    avg_ms = (sum(latencies) / len(latencies) * 1000) if latencies else 0.0
    print(f"\n### {args.label} 评测结果（样本数 N={total}）")
    print("| 模型标签 | JSON 合法率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {args.label} | {json_ok/total*100:.1f}% | {schema_ok/total*100:.1f}% | "
        f"{cite_ok/total*100:.1f}% | {refusal_ok/total*100:.1f}% | "
        f"{total_score/total:.4f} | {avg_ms:.0f} ms |"
    )


if __name__ == "__main__":
    main()
