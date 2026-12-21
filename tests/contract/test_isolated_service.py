"""进程隔离识别器接进真实服务后的端到端契约:HTTP → 管线 → 执行器 → 工作进程。

默认环境没有 OCR 依赖,这里把真实 TemplateRecognizer 放进工作进程来验证整条链路;
OCR 自己的隔离接线由 tests/smoke 里的真实模型用例兜底。
"""

from __future__ import annotations

import importlib.util
import multiprocessing
import threading

import pytest
from fastapi.testclient import TestClient

from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer
from ocr_yolo_engine.service import deps
from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.settings import Settings
from ocr_yolo_engine.templates.store import TemplateSpec
from tests.conftest import (
    PATCH_CENTER,
    TEMPLATE_NAME,
    TEMPLATE_THRESHOLD,
    build_context,
    make_client,
)


def _isolated_context(workers: int = 2) -> tuple[AppContext, ProcessIsolatedRecognizer]:
    """与默认测试上下文相同,只是模板识别器跑在独立的工作进程里。"""
    ctx = build_context()
    host = ProcessIsolatedRecognizer(
        "tests.fixtures.isolated_factories:template_recognizer",
        name="template",
        factory_kwargs={
            "template_path": ctx.template_store.spec(TEMPLATE_NAME).path,
            "threshold": TEMPLATE_THRESHOLD,
            "name": TEMPLATE_NAME,
        },
        workers=workers,
    )
    ctx.recognizers["template"] = host
    return ctx, host


def _match_payload(image_b64: str) -> dict[str, object]:
    return {"image": {"base64": image_b64}, "methods": ["template"], "templates": [TEMPLATE_NAME]}


def _comparable(body: dict[str, object]) -> dict[str, object]:
    """去掉每次请求都不同的字段(请求号、耗时),剩下的应逐项相同。"""
    volatile = {"request_id", "elapsed_ms"}
    cleaned = {k: v for k, v in body.items() if k not in volatile}
    results = cleaned.get("method_results")
    if isinstance(results, dict):
        cleaned["method_results"] = {
            method: {k: v for k, v in result.items() if k not in volatile}
            for method, result in results.items()
        }
    return cleaned


def test_http_response_identical_to_in_process(scene_with_target_b64, scene_without_target_b64):
    """同一个请求,识别器放进工作进程与留在服务进程内,响应逐项相同(含无目标的空结果)。"""
    ctx, host = _isolated_context()
    with TestClient(create_app(ctx=ctx)) as isolated, make_client() as in_process:
        for image in (scene_with_target_b64, scene_without_target_b64):
            got = isolated.post("/v1/match", json=_match_payload(image))
            expected = in_process.post("/v1/match", json=_match_payload(image))
            assert got.status_code == expected.status_code == 200
            assert _comparable(got.json()) == _comparable(expected.json())

        detections = isolated.post("/v1/match", json=_match_payload(scene_with_target_b64)).json()[
            "method_results"
        ]["template"]["detections"]
        cx, cy = detections[0]["center"]
        assert abs(cx - PATCH_CENTER[0]) <= 3 and abs(cy - PATCH_CENTER[1]) <= 3
        assert host.stats()["alive"] == 1


def test_error_body_identical_to_in_process(scene_with_target_b64):
    """工作进程里抛出的业务错误,到 HTTP 层仍是统一错误体(状态码、错误码、details 都不走样)。"""
    ctx, _host = _isolated_context()
    # 让错误确实发生在工作进程里:服务侧登记了 ghost(指向同一张模板图),
    # 工作进程里的识别器并不认识它。
    spec = ctx.template_store.spec(TEMPLATE_NAME)
    ctx.template_store.register(TemplateSpec("ghost", spec.path, "v1", dict(spec.params)))
    payload = {
        "image": {"base64": scene_with_target_b64},
        "methods": ["template"],
        "templates": ["ghost"],
    }
    with TestClient(create_app(ctx=ctx)) as client:
        response = client.post("/v1/match", json=payload)

    assert response.status_code == 404
    body = response.json()
    assert body["error_code"] == "TEMPLATE_NOT_FOUND"
    assert body["details"] == {"template": "ghost"}
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_parallel_requests_share_the_worker_pool(scene_with_target_b64):
    """并发请求数超过工作进程数:全部成功,工作进程数不超过配置的上限。"""
    ctx, host = _isolated_context(workers=2)
    with TestClient(create_app(ctx=ctx)) as client:
        statuses: list[int] = []

        def call() -> None:
            response = client.post("/v1/match", json=_match_payload(scene_with_target_b64))
            statuses.append(response.status_code)

        threads = [threading.Thread(target=call) for _ in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)

        assert statuses == [200] * 6
        assert 1 <= host.stats()["alive"] <= 2


def test_service_shutdown_stops_worker_processes(scene_with_target_b64):
    """服务停止(lifespan 收尾)时工作进程一并结束,不留孤儿。"""
    ctx, host = _isolated_context()
    with TestClient(create_app(ctx=ctx)) as client:
        assert (
            client.post("/v1/match", json=_match_payload(scene_with_target_b64)).status_code == 200
        )
        pids = set(host.stats()["pids"])
        assert pids and pids <= {child.pid for child in multiprocessing.active_children()}

    assert host.stats()["alive"] == 0
    assert not pids & {child.pid for child in multiprocessing.active_children()}


@pytest.mark.skipif(
    importlib.util.find_spec("paddleocr") is not None,
    reason="本环境装了 paddleocr,测不到「依赖未安装」;装了依赖的隔离模式由 tests/smoke 覆盖",
)
def test_isolated_ocr_without_dependency_matches_in_process_error(scene_with_target_b64):
    """没装 OCR 依赖时,开不开进程隔离都是同一个错误体,而且不会白白拉起一个工作进程。"""
    payload = {"base64": scene_with_target_b64}
    bodies = []
    for workers in (0, 2):
        ctx = build_context()
        recognizer = deps.build_ocr_recognizer(Settings(ocr_workers=workers))
        ctx.recognizers["ocr"] = recognizer
        with TestClient(create_app(ctx=ctx)) as client:
            response = client.post("/v1/ocr", json=payload)
        assert response.status_code == 503
        bodies.append({k: v for k, v in response.json().items() if k != "request_id"})
        if isinstance(recognizer, ProcessIsolatedRecognizer):
            assert recognizer.stats()["spawned"] == 0

    assert bodies[0]["error_code"] == "DEPENDENCY_NOT_INSTALLED"
    assert bodies[0]["details"]["install"] == "uv sync --extra ocr"
    assert bodies[0] == bodies[1]
