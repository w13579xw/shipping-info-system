# -*- coding: utf-8 -*-
"""
共享契约桥接：直接复用 system/app01/services/schema.py，确保训练奖励与线上校验口径 100% 一致。
"""

import sys
from pathlib import Path

SYSTEM_DIR = Path(__file__).resolve().parent.parent / "system"
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

from app01.services.schema import (  # noqa: E402
    MARITIME_JSON_SCHEMA_HINT,
    CitationItem,
    MaritimeQAResponse,
    extract_json_object,
    validate_and_score_response,
)

__all__ = [
    "MARITIME_JSON_SCHEMA_HINT",
    "CitationItem",
    "MaritimeQAResponse",
    "extract_json_object",
    "validate_and_score_response",
]
