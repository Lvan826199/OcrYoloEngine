"""MCP 装配层测试:真实 MCPServer 实例上断言工具注册与入参 schema。"""

from __future__ import annotations

import asyncio

from ocr_yolo_engine.mcp_server.server import build_server
from tests.conftest import build_context

EXPECTED_TOOLS = {
    "ocr",
    "detect",
    "detect_open",
    "match",
    "recognize",
    "list_models",
    "list_templates",
}


def _list_tools(server):
    return asyncio.run(server.list_tools())


def test_build_server_registers_expected_tools():
    ctx = build_context()
    try:
        tools = _list_tools(build_server(ctx))
        names = {t.name for t in tools}
        # 精确等于 7 个:不暴露 unload/reload 等运维破坏性操作(见 ADR 0008)。
        assert names == EXPECTED_TOOLS
        assert "unload" not in " ".join(names)
        assert "reload" not in " ".join(names)
    finally:
        ctx.executor.shutdown()


def test_tool_schemas_expose_required_fields():
    ctx = build_context()
    try:
        by_name = {t.name: t for t in _list_tools(build_server(ctx))}
        assert "model" in by_name["detect"].input_schema["required"]
        assert "classes" in by_name["detect_open"].input_schema["required"]
        assert "templates" in by_name["match"].input_schema["required"]
        assert "methods" in by_name["recognize"].input_schema["required"]
    finally:
        ctx.executor.shutdown()


def test_tool_descriptions_guide_agent_to_image_path():
    """工具描述即 Agent 提示词:识别类工具必须引导优先使用 image_path。"""
    ctx = build_context()
    try:
        by_name = {t.name: t for t in _list_tools(build_server(ctx))}
        for name in ("ocr", "detect", "detect_open", "match", "recognize"):
            assert "image_path" in (by_name[name].description or ""), name
    finally:
        ctx.executor.shutdown()
