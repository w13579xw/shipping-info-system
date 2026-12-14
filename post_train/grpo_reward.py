#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MS-SWIFT GRPO 确定性规则奖励插件（RLVR 强化输出结构与引用真实性）
兼容：
  1. MS-SWIFT GRPO 训练框架（通过 --external_plugins ./grpo_reward.py 注册）
  2. 本地独立单元测试（python post_train/grpo_reward.py）
"""

import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import validate_and_score_response  # noqa: E402

try:
    from swift.rewards import ORM, orms
except ImportError:
    try:
        from swift.plugin import ORM, orms
    except ImportError:
        class ORM:  # type: ignore[no-redef]
            pass

        orms = {}


class ShippingStructuredReward(ORM):
    """
    4 维结构化输出与防幻觉奖励函数（满分 1.0）：
      - JSON 合法性 (0.20)
      - Pydantic Schema 合规性 (0.25)
      - 引用真实性 (0.30): 严禁伪造未出现的 [图谱]/[新闻N]
      - 拒答边界准确性 (0.25): 证据不足正确拒答
      - 额外噪声惩罚 (-0.10): 若 JSON 外包裹多余解释文本则扣分
    """

    def __call__(
        self,
        completions: List[str],
        valid_source_ids: Optional[List[Any]] = None,
        expected_refusal: Optional[List[Any]] = None,
        required_source_types: Optional[List[Any]] = None,
        **kwargs,
    ) -> List[float]:
        rewards: List[float] = []
        for idx, completion in enumerate(completions):
            raw_ids = valid_source_ids[idx] if valid_source_ids and idx < len(valid_source_ids) else []
            if isinstance(raw_ids, str):
                try:
                    raw_ids = json.loads(raw_ids)
                except Exception:
                    raw_ids = []
            allowed_set: Set[str] = set(raw_ids or [])

            raw_req = (
                required_source_types[idx]
                if required_source_types and idx < len(required_source_types)
                else []
            )
            if isinstance(raw_req, str):
                try:
                    raw_req = json.loads(raw_req)
                except Exception:
                    raw_req = []
            req_types: Set[str] = set(raw_req or [])

            exp_ref = (
                expected_refusal[idx]
                if expected_refusal and idx < len(expected_refusal)
                else None
            )
            res = validate_and_score_response(
                completion,
                valid_source_ids=allowed_set,
                expected_refusal=exp_ref,
                allow_minor_punct_fix=False,
            )
            score = float(res["score"])

            # 校验引用 source_id 与 source_type 前缀一致性及必需证据源覆盖度
            parsed = res.get("parsed")
            if parsed is not None:
                type_mismatch = False
                for c in parsed.citations:
                    if (
                        (c.source_id == "图谱" and c.source_type != "knowledge_graph")
                        or (c.source_id.startswith("百科") and c.source_type != "maritime_fact")
                        or (c.source_id.startswith("新闻") and c.source_type != "news")
                    ):
                        type_mismatch = True
                        break
                missing_req = bool(
                    req_types and not parsed.refusal and (req_types - {c.source_type for c in parsed.citations})
                )
                if type_mismatch or missing_req:
                    score = max(0.0, score - 0.15)

            # 若严格解析失败但仅因中文右引号 `”}` 等轻微标点微瑕所致，给予 0.10 密集过渡奖励，引导 RL 拉回 ASCII 引号
            if not res["json_valid"]:
                res_soft = validate_and_score_response(
                    completion,
                    valid_source_ids=allowed_set,
                    expected_refusal=exp_ref,
                    allow_minor_punct_fix=True,
                )
                if res_soft["json_valid"]:
                    score = 0.10

            # 若输出不是纯 JSON 对象（含多余前后缀文字），施加轻微格式惩罚鼓励纯 JSON 输出
            stripped = (completion or "").strip()
            if res["json_valid"] and not (stripped.startswith("{") and stripped.endswith("}")):
                score = max(0.0, score - 0.10)

            rewards.append(round(score, 4))
        return rewards


orms["shipping_structured_reward"] = ShippingStructuredReward


def run_self_tests() -> None:
    reward_fn = ShippingStructuredReward()

    perfect = json.dumps(
        {
            "answer": "上海港位于中国上海市 [图谱]，近期集装箱吞吐量保持增长 [新闻1]。",
            "citations": [
                {"source_id": "图谱", "source_type": "knowledge_graph", "title": "港口图谱", "ref_id": "MATCH"},
                {"source_id": "新闻1", "source_type": "news", "title": "上海港新闻", "ref_id": "news_01"},
            ],
            "entities": ["上海港", "中国"],
            "confidence": "high",
            "refusal": False,
            "refusal_reason": "",
        },
        ensure_ascii=False,
    )
    wrapped = f"好的，答案如下：\n```json\n{perfect}\n```"
    fabricated_cite = json.dumps(
        {
            "answer": "来自未提供的资料 [新闻99]。",
            "citations": [{"source_id": "新闻99", "source_type": "news", "title": "假新闻", "ref_id": "x"}],
            "entities": [],
            "confidence": "high",
            "refusal": False,
            "refusal_reason": "",
        },
        ensure_ascii=False,
    )
    missing_field = '{"answer": "缺少其他必填字段"}'
    proper_refusal = json.dumps(
        {
            "answer": "抱歉，检索库中无相关依据。",
            "citations": [],
            "entities": [],
            "confidence": "low",
            "refusal": True,
            "refusal_reason": "证据不足",
        },
        ensure_ascii=False,
    )
    fullwidth_quote_refusal = (
        '{"answer": "抱歉，当前检索库中无相关依据。", "citations": [], "entities": [], '
        '"confidence": "low", "refusal": true, "refusal_reason": "问题属于“一般翻译”。”}'
    )
    wrong_source_type = json.dumps(
        {
            "answer": "上海港位于中国上海市 [图谱]，近期保持增长 [新闻1]。",
            "citations": [
                {"source_id": "图谱", "source_type": "news", "title": "港口图谱", "ref_id": "MATCH"},
                {"source_id": "新闻1", "source_type": "news", "title": "上海港新闻", "ref_id": "news_01"},
            ],
            "entities": ["上海港"],
            "confidence": "high",
            "refusal": False,
            "refusal_reason": "",
        },
        ensure_ascii=False,
    )
    missing_req_type = json.dumps(
        {
            "answer": "上海港位于中国上海市 [图谱]。",
            "citations": [
                {"source_id": "图谱", "source_type": "knowledge_graph", "title": "港口图谱", "ref_id": "MATCH"},
            ],
            "entities": ["上海港"],
            "confidence": "high",
            "refusal": False,
            "refusal_reason": "",
        },
        ensure_ascii=False,
    )

    scores = reward_fn(
        completions=[
            perfect,
            wrapped,
            fabricated_cite,
            missing_field,
            proper_refusal,
            fullwidth_quote_refusal,
            wrong_source_type,
            missing_req_type,
        ],
        valid_source_ids=[
            ["图谱", "新闻1"],
            ["图谱", "新闻1"],
            ["图谱", "新闻1"],
            ["图谱"],
            [],
            ["新闻1"],
            ["图谱", "新闻1"],
            ["图谱", "百科1", "新闻1"],
        ],
        expected_refusal=[False, False, False, False, True, True, False, False],
        required_source_types=[
            ["knowledge_graph", "news"],
            None,
            None,
            None,
            None,
            None,
            ["knowledge_graph", "news"],
            ["knowledge_graph", "maritime_fact", "news"],
        ],
    )
    print("GRPO Reward Unit Test Scores:", scores)
    assert scores[0] == 1.0, f"Expected 1.0, got {scores[0]}"
    assert scores[1] == 0.9, f"Expected 0.9, got {scores[1]}"
    assert scores[2] == 0.7, f"Expected 0.7, got {scores[2]}"
    assert scores[3] == 0.2, f"Expected 0.2, got {scores[3]}"
    assert scores[4] == 1.0, f"Expected 1.0, got {scores[4]}"
    assert scores[5] == 0.1, f"Expected 0.1, got {scores[5]}"
    assert scores[6] == 0.85, f"Expected 0.85, got {scores[6]}"
    assert scores[7] == 0.85, f"Expected 0.85, got {scores[7]}"
    print("[PASS] ShippingStructuredReward 所有单元测试通过！")


if __name__ == "__main__":
    run_self_tests()
