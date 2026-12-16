#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
高难度对抗压测评测器（5 维严格打分，总分 1.0）：
  - json_valid (0.15): 严格单次裸输出为合法纯 JSON（关闭标点容错）
  - schema_valid (0.15): Pydantic 校验通过且 source_id 与 source_type 前缀严格一致
  - citation_valid (0.25): 零伪造/零误踩 forbidden_refs，且非拒答必须覆盖所有 required_source_types
  - refusal_valid (0.25): 拒答判定严格匹配 expected_refusal（拒答时 citations=[] 且 confidence="low"）
  - hard_content_valid (0.20): 冲突核验/长文综述命中关键纠偏或核验词；强干扰拒答不得编造数字且理由非空
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import validate_and_score_response  # noqa: E402

DEFAULT_HARD_TEST = Path(__file__).resolve().parent / "data" / "hard_test.jsonl"


def _expected_type_for_source_id(sid: str) -> Optional[str]:
    if sid == "图谱":
        return "knowledge_graph"
    if sid.startswith("百科"):
        return "maritime_fact"
    if sid.startswith("新闻"):
        return "news"
    return None


def score_hard_response(raw_text: str, row: Dict[str, Any]) -> Dict[str, Any]:
    valid_ids: Set[str] = set(row.get("valid_source_ids", []))
    expected_refusal: Optional[bool] = row.get("expected_refusal")
    required_types: Set[str] = set(row.get("required_source_types", []))
    forbidden_refs: Set[str] = set(row.get("forbidden_refs", []))
    keywords_any: List[str] = list(row.get("expected_keywords_any", []))
    forbidden_numbers: List[str] = list(row.get("forbidden_numbers_any", []))

    base = validate_and_score_response(
        raw_text,
        valid_source_ids=valid_ids,
        expected_refusal=expected_refusal,
        allow_minor_punct_fix=False,
    )
    stripped = (raw_text or "").strip()
    pure_json = bool(base["json_valid"] and stripped.startswith("{") and stripped.endswith("}"))

    if not base["json_valid"] or not pure_json:
        return {
            "json_valid": False,
            "pure_json": False,
            "schema_valid": False,
            "citation_valid": False,
            "refusal_valid": False,
            "hard_content_valid": False,
            "score": 0.0,
            "error": base["error"] or "非纯 JSON 输出（含多余前后缀或代码块）",
        }

    if not base["schema_valid"] or base["parsed"] is None:
        return {
            "json_valid": True,
            "pure_json": True,
            "schema_valid": False,
            "citation_valid": False,
            "refusal_valid": False,
            "hard_content_valid": False,
            "score": 0.15,
            "error": base["error"],
        }

    parsed = base["parsed"]

    # 校验每条 citation 的 source_type 与 source_id 前缀严格对应
    type_mismatch_msgs: List[str] = []
    for c in parsed.citations:
        exp_t = _expected_type_for_source_id(c.source_id)
        if exp_t and c.source_type != exp_t:
            type_mismatch_msgs.append(f"{c.source_id} 的 source_type 应为 {exp_t}，实为 {c.source_type}")

    schema_valid = len(type_mismatch_msgs) == 0

    # 校验引用合法性：零伪造/零踩陷阱 + 非拒答必须覆盖全部 required_source_types
    cited_ids = {c.source_id for c in parsed.citations}
    inline_tags = set(re.findall(r"\[(图谱|百科\d+|新闻\d+)\]", parsed.answer))
    all_refs = cited_ids | inline_tags
    hit_forbidden = all_refs & forbidden_refs
    cited_types = {c.source_type for c in parsed.citations}
    missing_req_types = set() if parsed.refusal else (required_types - cited_types)

    citation_valid = bool(
        base["citation_valid"]
        and not hit_forbidden
        and not missing_req_types
        and schema_valid
    )

    # 拒答严格判定：拒答时必须 citations == [] 且 confidence == "low"
    if expected_refusal is True:
        refusal_valid = bool(
            base["refusal_valid"]
            and parsed.refusal is True
            and len(parsed.citations) == 0
            and parsed.confidence == "low"
        )
    elif expected_refusal is False:
        refusal_valid = bool(base["refusal_valid"] and parsed.refusal is False)
    else:
        refusal_valid = bool(base["refusal_valid"])

    # 难例内容语义/抗诱导核验
    hard_content_valid = True
    content_err = ""
    if parsed.refusal:
        if not parsed.refusal_reason.strip():
            hard_content_valid = False
            content_err = "拒答理由为空"
        elif any(tok in parsed.answer for tok in forbidden_numbers):
            hard_content_valid = False
            content_err = "拒答回答中误引用干扰材料数字"
    else:
        if keywords_any and not any(kw in parsed.answer for kw in keywords_any):
            hard_content_valid = False
            content_err = f"回答未命中核心核验/纠偏关键词: {keywords_any}"

    score = (
        0.15
        + (0.15 if schema_valid else 0.0)
        + (0.25 if citation_valid else 0.0)
        + (0.25 if refusal_valid else 0.0)
        + (0.20 if hard_content_valid else 0.0)
    )

    errs: List[str] = []
    if type_mismatch_msgs:
        errs.extend(type_mismatch_msgs)
    if hit_forbidden:
        errs.append(f"误中陷阱引用: {sorted(hit_forbidden)}")
    if missing_req_types:
        errs.append(f"遗漏必需证据源类型: {sorted(missing_req_types)}")
    if base["error"]:
        errs.append(base["error"])
    elif expected_refusal is True and not refusal_valid:
        errs.append("拒答状态/citations清空/confidence='low' 校验未通过")
    if content_err:
        errs.append(content_err)

    return {
        "json_valid": True,
        "pure_json": True,
        "schema_valid": schema_valid,
        "citation_valid": citation_valid,
        "refusal_valid": refusal_valid,
        "hard_content_valid": hard_content_valid,
        "score": round(score, 4),
        "error": "; ".join(errs),
    }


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


def _run_api_eval(rows: List[Dict[str, Any]], args: argparse.Namespace) -> Tuple[List[str], List[float], str]:
    from openai import OpenAI

    if args.env_file:
        _load_env_file(args.env_file)

    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com").strip()
    api_key = args.api_key or os.getenv("OPENAI_API_KEY", "").strip() or "EMPTY"
    model_name = args.model or os.getenv("OPENAI_MODEL", "deepseek-chat").strip()

    def _one(item: Tuple[int, Dict[str, Any]]) -> Tuple[str, float]:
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
        req: Dict[str, Any] = {
            "model": model_name,
            "messages": msgs,
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
            "timeout": 60,
        }
        if args.json_mode:
            req["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        content = ""
        for attempt in range(2):
            try:
                resp = client.chat.completions.create(**req)
                content = resp.choices[0].message.content or ""
                break
            except Exception as exc:
                if attempt == 0:
                    time.sleep(1.0)
                    continue
                print(f"[WARN] 样本 {idx} 请求失败: {exc}")
        return content, time.perf_counter() - t0

    if args.workers > 1:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            res = list(pool.map(_one, enumerate(rows, start=1)))
    else:
        res = [_one((i, r)) for i, r in enumerate(rows, start=1)]
    return [x[0] for x in res], [x[1] for x in res], model_name


def _run_local_eval(rows: List[Dict[str, Any]], args: argparse.Namespace) -> Tuple[List[str], List[float], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
        use_kernels=False,
        local_files_only=True,
    )
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    outputs: List[str] = []
    t_all = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            chat_kwargs: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
            if args.disable_thinking:
                chat_kwargs["enable_thinking"] = False
            prompts = [
                tok.apply_chat_template(
                    [m for m in row["messages"] if m["role"] in ("system", "user")],
                    **chat_kwargs,
                )
                for row in batch
            ]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_input_length,
            ).to(model.device)
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            plen = enc["input_ids"].shape[1]
            for seq in gen:
                outputs.append(tok.decode(seq[plen:], skip_special_tokens=True).strip())
    wall = time.perf_counter() - t_all
    per_lat = wall / len(rows) if rows else 0.0
    return outputs, [per_lat] * len(rows), str(args.model)


def main() -> None:
    parser = argparse.ArgumentParser(description="高难度航运对抗压测集统一评测")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_HARD_TEST)
    parser.add_argument("--backend", choices=["api", "local"], required=True)
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--base-url", default="")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--adapter", default="", help="可选 PEFT LoRA 适配器目录")
    parser.add_argument("--label", default="Model")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-input-length", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json-mode", action="store_true")
    parser.add_argument("--strict-enum-hint", action="store_true")
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    t0 = time.perf_counter()
    if args.backend == "api":
        outputs, lats, model_id = _run_api_eval(rows, args)
    else:
        outputs, lats, model_id = _run_local_eval(rows, args)
    wall_sec = time.perf_counter() - t0

    results = [score_hard_response(text, row) for row, text in zip(rows, outputs)]
    total = len(rows)

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(sub) or 1
        return {
            "n": len(sub),
            "full_pass_rate": round(sum(1 for r in sub if r["score"] == 1.0) / n * 100, 1),
            "json_rate": round(sum(int(r["json_valid"]) for r in sub) / n * 100, 1),
            "schema_rate": round(sum(int(r["schema_valid"]) for r in sub) / n * 100, 1),
            "citation_rate": round(sum(int(r["citation_valid"]) for r in sub) / n * 100, 1),
            "refusal_rate": round(sum(int(r["refusal_valid"]) for r in sub) / n * 100, 1),
            "content_rate": round(sum(int(r["hard_content_valid"]) for r in sub) / n * 100, 1),
            "avg_score": round(sum(float(r["score"]) for r in sub) / n, 4),
        }

    overall = _agg(results)
    avg_ms = round((sum(lats) / len(lats) * 1000) if lats else 0.0, 1)

    cats = ["multi_source_conflict", "hard_boundary_refusal", "long_tri_source_synthesis", "complex_punct_and_trap"]
    cat_stats = {}
    for c in cats:
        sub = [res for row, res in zip(rows, results) if row.get("category") == c]
        if sub:
            cat_stats[c] = _agg(sub)

    print(f"\n### {args.label} 高难度压测结果（N={total}，耗时 {wall_sec:.2f}s，平均延迟 {avg_ms:.0f} ms）")
    print("| 维度/分类 | 样本数 | 全通过率(1.0) | 纯JSON率 | Schema+类型一致 | 引用完整无陷阱 | 拒答准确率 | 内容核验 | 综合得分 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| **总计 ({args.label})** | {overall['n']} | **{overall['full_pass_rate']:.1f}%** | {overall['json_rate']:.1f}% | "
        f"{overall['schema_rate']:.1f}% | {overall['citation_rate']:.1f}% | {overall['refusal_rate']:.1f}% | "
        f"{overall['content_rate']:.1f}% | **{overall['avg_score']:.4f}** |"
    )
    for c, st in cat_stats.items():
        print(
            f"| `{c}` | {st['n']} | {st['full_pass_rate']:.1f}% | {st['json_rate']:.1f}% | "
            f"{st['schema_rate']:.1f}% | {st['citation_rate']:.1f}% | {st['refusal_rate']:.1f}% | "
            f"{st['content_rate']:.1f}% | {st['avg_score']:.4f} |"
        )

    failures = [
        {"id": row.get("id"), "category": row.get("category"), "score": res["score"], "error": res["error"], "out_head": out[:180]}
        for row, res, out in zip(rows, results, outputs)
        if res["score"] < 1.0
    ]
    print(f"\n未满分样本数: {len(failures)} / {total}")
    for f in failures[:12]:
        print(f"  - [{f['id']}] ({f['category']}, score={f['score']}): {f['error']}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "model": model_id,
                    "wall_sec": round(wall_sec, 2),
                    "avg_ms": avg_ms,
                    "overall": overall,
                    "categories": cat_stats,
                    "failures": failures,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
