import json
import logging
import subprocess
import sys
import textwrap

from ocr_yolo_engine.observability.logging import (
    JsonFormatter,
    bind_request_id,
    current_request_id,
    new_request_id,
)


def test_request_id_contextvar_roundtrip():
    bind_request_id("req-123")
    assert current_request_id() == "req-123"


def test_new_request_id_is_unique():
    a = new_request_id()
    b = new_request_id()
    assert a != b
    assert len(a) >= 8


def test_json_formatter_includes_request_id():
    bind_request_id("req-xyz")
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    line = JsonFormatter().format(record)
    payload = json.loads(line)
    assert payload["message"] == "hello world"
    assert payload["request_id"] == "req-xyz"
    assert payload["level"] == "INFO"


def test_json_formatter_merges_extra_fields():
    """extra={"extra_fields": {...}} 的结构化字段应并入 JSON 输出顶层。"""
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "access", (), None)
    record.extra_fields = {"method": "POST", "path": "/v1/match", "status": 200}
    payload = json.loads(JsonFormatter().format(record))
    assert payload["method"] == "POST"
    assert payload["path"] == "/v1/match"
    assert payload["status"] == 200


def test_json_formatter_includes_utc_timestamp():
    """日志必须带时间戳(ISO8601 UTC),否则生产排查无法对时间线。"""
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "hi", (), None)
    payload = json.loads(JsonFormatter().format(record))
    assert "time" in payload
    # ISO8601 且为 UTC(以 +00:00 结尾)。
    assert payload["time"].endswith("+00:00")
    assert payload["time"][:4].isdigit()


def test_json_formatter_includes_caller():
    """所有日志自动带 caller 字段(调用方归因)。"""
    import json
    import logging

    from ocr_yolo_engine.observability.logging import JsonFormatter, bind_caller

    token = bind_caller("agent-01")
    try:
        record = logging.LogRecord("t", logging.INFO, __file__, 1, "msg", None, None)
        payload = json.loads(JsonFormatter().format(record))
        assert payload["caller"] == "agent-01"
    finally:
        from ocr_yolo_engine.observability.logging import _caller

        _caller.reset(token)


def test_service_info_logs_survive_third_party_changing_root_level():
    """第三方库在导入时改了根日志器的级别,服务自己的 INFO 日志(访问日志等)不能因此消失。

    paddlepaddle 2.6 就是这么做的:paddle.distributed.utils.log_utils.get_logger 的默认名字是
    "root",几个模块在导入时用它把根日志器设成 WARNING——服务第一次处理 OCR 请求之后,访问日志
    就再也不出现了。这里在全新的进程里逐行照做它的操作(默认测试环境不装 paddle),真实 paddle
    上的兜底见 tests/smoke 的 test_service_logs_survive_real_ocr_load。
    """
    script = textwrap.dedent(
        """
        import logging

        from ocr_yolo_engine.observability.logging import setup_logging

        setup_logging()
        access = logging.getLogger("ocr_yolo_engine.access")
        access.info("before")

        root = logging.getLogger("root")  # paddle 的 get_logger(log_level, name="root")
        root.propagate = False
        root.setLevel(logging.WARNING)

        access.info("after")
        logging.getLogger("ocr_yolo_engine.recognizers.ocr").info("loaded")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 0, done.stderr
    records = [json.loads(line) for line in done.stderr.splitlines() if line.startswith("{")]
    assert [(r["level"], r["message"]) for r in records] == [
        ("INFO", "before"),
        ("INFO", "after"),
        ("INFO", "loaded"),
    ]
