"""MCP 契约测试:真实 MCPServer + 真实内存客户端会话,完整协议往返,零 mock。"""

from __future__ import annotations

import asyncio
import json

from mcp.client import Client

from ocr_yolo_engine.mcp_server.server import build_server
from tests.conftest import PATCH_CENTER, SCENE_H, SCENE_W, TEMPLATE_NAME, build_context
from tests.fixtures.factory import make_scene_with_patch, scene_b64


def _run_session(coro_fn):
    """构造真实 ctx + server,在真实 MCP 会话里执行断言,收尾关线程池。"""

    async def main():
        ctx = build_context()
        try:
            async with Client(build_server(ctx)) as client:
                await coro_fn(client)
        finally:
            ctx.executor.shutdown()

    asyncio.run(main())


def test_list_tools_over_real_session():
    async def check(client):
        result = await client.list_tools()
        by_name = {t.name: t for t in result.tools}
        assert set(by_name) == {
            "ocr",
            "detect",
            "detect_open",
            "match",
            "recognize",
            "list_models",
            "list_templates",
        }
        for tool in by_name.values():
            assert (tool.description or "").strip(), f"{tool.name} 描述不能为空"

    _run_session(check)


def test_call_match_tool_over_real_session_returns_real_coordinates():
    async def check(client):
        b64 = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
        res = await client.call_tool("match", {"templates": [TEMPLATE_NAME], "image_base64": b64})
        assert not res.is_error, res.content
        body = json.loads(res.content[0].text)
        dets = body["method_results"]["template"]["detections"]
        assert dets
        cx, cy = dets[0]["center"]
        assert abs(cx - PATCH_CENTER[0]) <= 3
        assert abs(cy - PATCH_CENTER[1]) <= 3
        assert "debug_image" not in body

    _run_session(check)


def test_call_tool_with_unknown_template_returns_is_error():
    async def check(client):
        b64 = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
        res = await client.call_tool("match", {"templates": ["不存在的模板"], "image_base64": b64})
        assert res.is_error
        text = res.content[0].text
        assert "TEMPLATE_NOT_FOUND" in text

    _run_session(check)


def test_call_list_templates_over_real_session():
    async def check(client):
        res = await client.call_tool("list_templates", {})
        assert not res.is_error
        body = json.loads(res.content[0].text)
        assert {"name": TEMPLATE_NAME, "version": "v1"} in body["templates"]

    _run_session(check)
