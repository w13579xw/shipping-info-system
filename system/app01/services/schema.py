# -*- coding: utf-8 -*-
"""
航运多路召回问答共享结构化契约与校验打分器
线上推理校验与后训练 GRPO 奖励函数共用同一套 Schema 口径。
"""

import json
import re
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel, Field, ValidationError


class CitationItem(BaseModel):
    source_id: str = Field(..., description="引用编号，例如 图谱、百科1、新闻1 或 实时气象")
    source_type: Literal["knowledge_graph", "maritime_fact", "news", "realtime_weather"] = Field(
        ..., description="来源类型：knowledge_graph、maritime_fact、news 或 realtime_weather"
    )
    title: str = Field(..., min_length=1, description="来源标题或图谱实体关系说明")
    ref_id: str = Field("", description="对应文章/百科 ID 或三元组标识")


class MaritimeQAResponse(BaseModel):
    answer: str = Field(..., min_length=1, description="包含 [图谱]/[新闻1] 引用标记的回答")
    citations: List[CitationItem] = Field(default_factory=list, description="引用列表")
    entities: List[str] = Field(default_factory=list, description="涉及的核心航运实体")
    confidence: Literal["high", "medium", "low"] = Field(..., description="回答置信度")
    refusal: bool = Field(..., description="证据不足或超范围时是否拒答")
    refusal_reason: str = Field("", description="拒答原因；未拒答时为空字符串")


MARITIME_JSON_SCHEMA_HINT = (
    '{\n'
    '  "answer": "基于检索证据的中文回答，关键结论后必须附带引用标注如 [图谱]、[百科1]、[新闻1] 或 [实时气象]",\n'
    '  "citations": [{"source_id": "新闻1", "source_type": "knowledge_graph | maritime_fact | news | realtime_weather", "title": "来源标题", "ref_id": "news_xxx"}],\n'
    '  "entities": ["实体1", "实体2"],\n'
    '  "confidence": "high | medium | low",\n'
    '  "refusal": false,\n'
    '  "refusal_reason": ""\n'
    '}'
)


def extract_json_object(raw_text: str) -> Optional[str]:
    """从模型输出中稳健提取 JSON 对象字符串（兼容思考标签与 Markdown 代码块）。"""
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return None


def _fix_trailing_cn_quotes(json_str: str) -> str:
    """仅安全修复字符串结束位置误写为中文全角右引号 `”` 的 JSON 结构边界。"""
    return re.sub(r"”(\s*[,}\]])", r'"\1', json_str)


def validate_and_score_response(
    raw_text: str,
    valid_source_ids: Set[str],
    expected_refusal: Optional[bool] = None,
    allow_minor_punct_fix: bool = False,
) -> Dict[str, Any]:
    """
    校验模型输出并返回 4 维结构化校验结果与总分（0.0 ~ 1.0）。
    权重分配（供 GRPO 奖励与离线评测共用）：
      - json_valid (0.20): 合法 JSON 对象
      - schema_valid (0.25): 通过 Pydantic Schema 校验
      - citation_valid (0.30): 非拒答时至少含 1 个真实引用且不伪造 source_id；拒答时不伪造引用
      - refusal_valid (0.25): 拒答判定与证据状态/预期一致
    """
    json_str = extract_json_object(raw_text)
    if not json_str:
        return {
            "json_valid": False,
            "schema_valid": False,
            "citation_valid": False,
            "refusal_valid": False,
            "score": 0.0,
            "error": "未检测到合法 JSON 对象",
            "parsed": None,
        }

    try:
        payload = json.loads(json_str)
        if not isinstance(payload, dict):
            raise ValueError("JSON 根节点必须为对象")
    except Exception as exc:
        if allow_minor_punct_fix:
            try:
                fixed = _fix_trailing_cn_quotes(json_str)
                payload = json.loads(fixed)
                if not isinstance(payload, dict):
                    raise ValueError("JSON 根节点必须为对象")
            except Exception:
                return {
                    "json_valid": False,
                    "schema_valid": False,
                    "citation_valid": False,
                    "refusal_valid": False,
                    "score": 0.0,
                    "error": f"JSON 解析失败: {exc}",
                    "parsed": None,
                }
        else:
            return {
                "json_valid": False,
                "schema_valid": False,
                "citation_valid": False,
                "refusal_valid": False,
                "score": 0.0,
                "error": f"JSON 解析失败: {exc}",
                "parsed": None,
            }

    try:
        parsed = MaritimeQAResponse.model_validate(payload)
    except ValidationError as exc:
        return {
            "json_valid": True,
            "schema_valid": False,
            "citation_valid": False,
            "refusal_valid": False,
            "score": 0.20,
            "error": f"Schema 校验失败: {exc.errors()[0].get('loc')} - {exc.errors()[0].get('msg')}",
            "parsed": None,
        }

    # 引用真实性核验：所有声明的 source_id 及正文中出现的 [图谱]/[百科N]/[新闻N]/[实时气象] 必须属于真实证据集
    cited_ids = {c.source_id for c in parsed.citations}
    inline_tags = set(re.findall(r"\[(图谱|百科\d+|新闻\d+|实时气象)\]", parsed.answer))
    all_referenced = cited_ids | inline_tags
    unknown_refs = all_referenced - valid_source_ids

    if parsed.refusal:
        citation_valid = len(unknown_refs) == 0
    else:
        citation_valid = len(unknown_refs) == 0 and (len(all_referenced) > 0 if valid_source_ids else True)

    if expected_refusal is None:
        if parsed.refusal:
            refusal_valid = bool(parsed.refusal_reason.strip()) and parsed.confidence == "low"
        else:
            refusal_valid = not parsed.refusal_reason.strip()
    else:
        if expected_refusal:
            refusal_valid = parsed.refusal is True and bool(parsed.refusal_reason.strip())
        else:
            refusal_valid = parsed.refusal is False

    score = (
        0.20
        + 0.25
        + (0.30 if citation_valid else 0.0)
        + (0.25 if refusal_valid else 0.0)
    )

    err_parts: List[str] = []
    if not citation_valid:
        if unknown_refs:
            err_parts.append(f"存在伪造或越界引用: {sorted(unknown_refs)}")
        else:
            err_parts.append("非拒答回答缺少有效引用标注")
    if not refusal_valid:
        err_parts.append("拒答状态/理由与置信度不一致")

    return {
        "json_valid": True,
        "schema_valid": True,
        "citation_valid": citation_valid,
        "refusal_valid": refusal_valid,
        "score": round(score, 4),
        "error": "; ".join(err_parts),
        "parsed": parsed,
    }
