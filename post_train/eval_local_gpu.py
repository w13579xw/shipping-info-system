#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
本地 GPU 批量盲测评测脚本（HuggingFace / MS-SWIFT 合并权重直测，免起 vLLM 服务）
用法：
  python post_train/eval_local_gpu.py --model ./output/merged_grpo --label SFT+GRPO --batch-size 8
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import validate_and_score_response  # noqa: E402

DEFAULT_TEST_FILE = Path(__file__).resolve().parent / "data" / "test.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3090 本地批量评测航运结构化问答盲测集")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--model", required=True, help="本地模型目录或 HuggingFace/ModelScope ID")
    parser.add_argument("--adapter", default="", help="可选 PEFT LoRA 适配器目录")
    parser.add_argument("--label", default="Model")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=3072)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示全量评测")
    parser.add_argument("--disable-thinking", action="store_true", help="关闭 Qwen3 等推理模型思考标签")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows: List[Dict[str, Any]] = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    t_load = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
        use_kernels=False,
        local_files_only=True,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    load_sec = time.perf_counter() - t_load

    total = len(rows)
    outputs: List[str] = []
    t_infer_start = time.perf_counter()

    with torch.inference_mode():
        for start in range(0, total, args.batch_size):
            batch = rows[start : start + args.batch_size]
            chat_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if args.disable_thinking:
                chat_kwargs["enable_thinking"] = False
            prompts = [
                tokenizer.apply_chat_template(
                    [m for m in row["messages"] if m["role"] in ("system", "user")],
                    **chat_kwargs,
                )
                for row in batch
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_length,
            ).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            for seq in gen:
                text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True).strip()
                outputs.append(text)

    infer_sec = time.perf_counter() - t_infer_start
    avg_ms = (infer_sec / total * 1000.0) if total else 0.0

    json_ok = schema_ok = cite_ok = refusal_ok = pure_json_ok = 0
    total_score = 0.0
    fb_schema_ok = fb_cite_ok = fb_refusal_ok = 0
    fb_total_score = 0.0
    for row, content in zip(rows, outputs):
        valid_ids = set(row.get("valid_source_ids", []))
        exp_ref = row.get("expected_refusal")
        res = validate_and_score_response(
            content,
            valid_source_ids=valid_ids,
            expected_refusal=exp_ref,
            allow_minor_punct_fix=False,
        )
        json_ok += int(res["json_valid"])
        schema_ok += int(res["schema_valid"])
        cite_ok += int(res["citation_valid"])
        refusal_ok += int(res["refusal_valid"])
        total_score += float(res["score"])
        stripped = content.strip()
        if res["json_valid"] and stripped.startswith("{") and stripped.endswith("}"):
            pure_json_ok += 1

        res_fb = validate_and_score_response(
            content,
            valid_source_ids=valid_ids,
            expected_refusal=exp_ref,
            allow_minor_punct_fix=True,
        )
        fb_schema_ok += int(res_fb["schema_valid"])
        fb_cite_ok += int(res_fb["citation_valid"])
        fb_refusal_ok += int(res_fb["refusal_valid"])
        fb_total_score += float(res_fb["score"])

    summary = {
        "label": args.label,
        "model": str(args.model),
        "samples": total,
        "max_input_length": args.max_input_length,
        "load_sec": round(load_sec, 2),
        "infer_sec": round(infer_sec, 2),
        "avg_ms_per_sample": round(avg_ms, 1),
        "json_valid_rate": round(json_ok / total * 100, 1) if total else 0.0,
        "pure_json_rate": round(pure_json_ok / total * 100, 1) if total else 0.0,
        "schema_valid_rate": round(schema_ok / total * 100, 1) if total else 0.0,
        "citation_valid_rate": round(cite_ok / total * 100, 1) if total else 0.0,
        "refusal_valid_rate": round(refusal_ok / total * 100, 1) if total else 0.0,
        "avg_score": round(total_score / total, 4) if total else 0.0,
        "fallback_schema_rate": round(fb_schema_ok / total * 100, 1) if total else 0.0,
        "fallback_citation_rate": round(fb_cite_ok / total * 100, 1) if total else 0.0,
        "fallback_refusal_rate": round(fb_refusal_ok / total * 100, 1) if total else 0.0,
        "fallback_avg_score": round(fb_total_score / total, 4) if total else 0.0,
    }

    print(f"\n### {args.label} 评测结果（样本数 N={total}，max_input={args.max_input_length}，加载 {summary['load_sec']}s，总推理 {summary['infer_sec']}s）")
    print("| 模型标签 | JSON 合法率 | 纯 JSON 率 | Schema 合规率 | 引用忠实率 | 拒答准确率 | 综合得分 | 平均延迟 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {args.label} | {summary['json_valid_rate']:.1f}% | {summary['pure_json_rate']:.1f}% | "
        f"{summary['schema_valid_rate']:.1f}% | {summary['citation_valid_rate']:.1f}% | "
        f"{summary['refusal_valid_rate']:.1f}% | {summary['avg_score']:.4f} | {summary['avg_ms_per_sample']:.0f} ms |"
    )
    print(
        f"含全角引号容错兜底得分（{args.label}）：Schema {summary['fallback_schema_rate']:.1f}% / "
        f"引用 {summary['fallback_citation_rate']:.1f}% / 拒答 {summary['fallback_refusal_rate']:.1f}% / "
        f"综合得分 {summary['fallback_avg_score']:.4f}"
    )

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
