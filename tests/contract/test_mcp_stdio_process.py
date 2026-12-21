"""真实 `ocr-yolo mcp` 进程 + 真实 stdio 传输:协议往返正确,stdout 上只有协议消息。

其余 MCP 契约测试用的是内存会话(不经过标准输入输出);这里补上真实传输这一段:
stdout 是协议通道,任何多余的输出(第三方库的打印、日志)都会让客户端解析失败。
"""

from __future__ import annotations

import json

import pytest

from tests.fixtures.mcp_stdio import FIXTURES, StdioMcpProcess


@pytest.fixture
def mcp_process(tmp_path):
    process = StdioMcpProcess(tmp_path)
    yield process
    if process.proc.poll() is None:
        process.proc.kill()
        process.proc.wait(10)


def test_real_stdio_round_trip_keeps_stdout_protocol_only(mcp_process):
    """真实进程里走完:握手 → 模板匹配(真实截图)→ 业务错误 → 客户端断开后退出。"""
    init = mcp_process.initialize()
    assert init["result"]["serverInfo"]["name"]

    found = mcp_process.call_tool(
        2, "match", {"templates": ["patch"], "image_path": str(FIXTURES / "golden_scene.png")}
    )
    assert not found.get("isError"), found
    body = json.loads(found["content"][0]["text"])
    detections = body["method_results"]["template"]["detections"]
    assert detections and detections[0]["confidence"] >= 0.8

    missing = mcp_process.call_tool(
        3, "match", {"templates": ["没登记"], "image_path": str(FIXTURES / "golden_scene.png")}
    )
    assert missing["isError"] is True
    assert "TEMPLATE_NOT_FOUND" in missing["content"][0]["text"]

    assert mcp_process.close() == 0
    assert mcp_process.not_protocol == []
