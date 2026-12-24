#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
零依赖标准 Stdio MCP Server（JSON-RPC 2.0）
将航运系统的 5 个只读工具暴露给 Claude Code / Cursor / Antigravity 等 MCP 客户端。

启动方式：
  python scripts/mcp_server.py
"""

import json
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SYSTEM_DIR = ROOT_DIR / "system"
if str(SYSTEM_DIR) not in sys.path:
    sys.path.insert(0, str(SYSTEM_DIR))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "myProject.settings")

from app01.services.agent_tools import execute_tool, list_tool_schemas  # noqa: E402

SERVER_INFO = {"name": "shipping-info-mcp", "version": "1.0.0"}
PROTOCOL_VERSION = "2024-11-05"


def _send(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def handle_message(msg: dict) -> None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "initialize":
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        })
    elif method == "notifications/initialized":
        return
    elif method == "tools/list":
        tools = [
            {
                "name": s["name"],
                "description": s["description"],
                "inputSchema": s["inputSchema"],
            }
            for s in list_tool_schemas()
        ]
        _send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": tools}})
    elif method == "tools/call":
        name = params.get("name", "")
        arguments = params.get("arguments") or {}
        allow_ext = os.getenv("MCP_ALLOW_EXTERNAL_API", "true").lower() in ("1", "true", "yes")
        res = execute_tool(name, arguments, allow_external_api=allow_ext)
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                "isError": not res["ok"],
            },
        })
    elif msg_id is not None:
        _send({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        })


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue
        handle_message(msg)


if __name__ == "__main__":
    main()
