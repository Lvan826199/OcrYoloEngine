"""指标模块单元测试:用真实计数,断言 Prometheus 文本输出。"""

import pytest

from ocr_yolo_engine.observability import metrics
from ocr_yolo_engine.observability.logging import bind_caller, reset_caller


@pytest.fixture(autouse=True)
def _neutral_caller():
    """固定 caller 基线为 "-":防其他测试(如 MCP 工具)绑定的 contextvar 线程级残留。"""
    token = bind_caller("-")
    yield
    reset_caller(token)


def test_record_and_render():
    metrics.reset()
    metrics.record("template", 12.0, ok=True)
    metrics.record("template", 8.0, ok=True)
    metrics.record("yolo", 50.0, ok=False)
    out = metrics.render()

    assert "# TYPE oye_requests_total counter" in out
    assert 'oye_requests_total{method="template",status="ok",caller="-"} 2' in out
    assert 'oye_requests_total{method="yolo",status="error",caller="-"} 1' in out
    assert 'oye_inference_seconds_count{method="template"} 2' in out
    # 两次 template 共 20ms = 0.02s
    assert 'oye_inference_seconds_sum{method="template"} 0.020000' in out


def test_reset_clears():
    metrics.record("ocr", 5.0)
    metrics.reset()
    out = metrics.render()
    assert "oye_requests_total" in out  # 头部仍在
    assert 'method="ocr"' not in out  # 数据已清空


def test_requests_counter_carries_caller_label():
    """请求计数按调用方归因:caller 取自 contextvar。"""
    metrics.reset()
    token = bind_caller("agent-01")
    try:
        metrics.record("ocr", 12.0, ok=True)
    finally:
        reset_caller(token)
    metrics.record("ocr", 8.0, ok=True)  # 未绑定时归为 "-"

    text = metrics.render()
    assert 'oye_requests_total{method="ocr",status="ok",caller="agent-01"} 1' in text
    assert 'oye_requests_total{method="ocr",status="ok",caller="-"} 1' in text
    metrics.reset()
