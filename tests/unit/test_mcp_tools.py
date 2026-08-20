"""MCP 工具纯业务层测试:真实 AppContext(真实 TemplateRecognizer + 真实模板图),零 mock。"""

from __future__ import annotations

import pytest

from ocr_yolo_engine.mcp_server.tools import (
    McpToolError,
    tool_list_models,
    tool_list_templates,
    tool_match,
)
from tests.conftest import PATCH_CENTER, SCENE_H, SCENE_W, TEMPLATE_NAME, build_context
from tests.fixtures.factory import make_scene_with_patch, scene_b64


@pytest.fixture
def ctx():
    c = build_context()
    yield c
    c.executor.shutdown()


@pytest.fixture
def scene() -> str:
    return scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))


def test_tool_match_returns_real_detection(ctx, scene):
    out = tool_match(ctx, templates=[TEMPLATE_NAME], image_base64=scene)
    dets = out["method_results"]["template"]["detections"]
    assert dets
    cx, cy = dets[0]["center"]
    assert abs(cx - PATCH_CENTER[0]) <= 3
    assert abs(cy - PATCH_CENTER[1]) <= 3


def test_tool_list_templates_returns_registered(ctx):
    out = tool_list_templates(ctx)
    assert {"name": TEMPLATE_NAME, "version": "v1"} in out["templates"]


def test_tool_list_models_returns_registered(ctx):
    out = tool_list_models(ctx)
    assert any(m["name"] == "game" for m in out["models"])


def test_tool_requires_exactly_one_image_source(ctx, scene):
    with pytest.raises(McpToolError, match="^VALIDATION_ERROR"):
        tool_match(ctx, templates=[TEMPLATE_NAME])
    with pytest.raises(McpToolError, match="^VALIDATION_ERROR"):
        tool_match(ctx, templates=[TEMPLATE_NAME], image_base64=scene, image_path="/tmp/x.png")


def test_tool_binds_fresh_request_id_each_call(ctx, scene):
    r1 = tool_match(ctx, templates=[TEMPLATE_NAME], image_base64=scene)
    r2 = tool_match(ctx, templates=[TEMPLATE_NAME], image_base64=scene)
    assert r1["request_id"] != "-"
    assert r2["request_id"] != "-"
    assert r1["request_id"] != r2["request_id"]


def test_tool_engine_error_carries_error_code(ctx, scene):
    with pytest.raises(McpToolError, match="^TEMPLATE_NOT_FOUND"):
        tool_match(ctx, templates=["不存在的模板"], image_base64=scene)


def test_tool_response_omits_debug_image(ctx, scene):
    out = tool_match(ctx, templates=[TEMPLATE_NAME], image_base64=scene)
    assert "debug_image" not in out
