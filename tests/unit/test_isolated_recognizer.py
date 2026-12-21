"""进程隔离识别器:真实工作进程 + 真实管道 + 真实模板匹配识别器。

被测对象是「把识别器放进独立进程」这套机制本身,与托管的是哪种识别器无关,所以用
不需要重依赖的真实 TemplateRecognizer 来验证;OCR 的接线由 tests/smoke 里的真实模型用例兜底。
场景图是入库的真实游戏截图,模板从截图上现裁。
"""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.observability import metrics
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer
from tests.fixtures.isolated_factories import TEMPLATE_NAME, template_recognizer

_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES = _ROOT / "tests" / "fixtures"
_FACTORIES = "tests.fixtures.isolated_factories"
# 截图里「Online 地球按钮」的位置(与 game_menu.expected.json 一致)。
_BUTTON = (662, 348, 96, 112)
# 16 档尺度 + 放大三倍的场景:一次真实匹配要几百毫秒以上,用来制造「推理进行中」的窗口。
_MANY_SCALES = [round(0.5 + 0.05 * i, 2) for i in range(16)]
_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)
_needs_sigstop = pytest.mark.skipif(
    not hasattr(signal, "SIGSTOP"), reason="要用 SIGSTOP 把工作进程挂起,仅 POSIX 可用"
)


@pytest.fixture(scope="module")
def scene() -> np.ndarray:
    bgr = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert bgr is not None
    rgb: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


@pytest.fixture(scope="module")
def big_scene(scene: np.ndarray) -> np.ndarray:
    big: np.ndarray = cv2.resize(scene, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    return big


@pytest.fixture(scope="module")
def template_path(tmp_path_factory: pytest.TempPathFactory, scene: np.ndarray) -> str:
    x, y, w, h = _BUTTON
    path = tmp_path_factory.mktemp("isolated") / "button.png"
    assert cv2.imwrite(str(path), cv2.cvtColor(scene[y : y + h, x : x + w], cv2.COLOR_RGB2BGR))
    return str(path)


def _ctx(*names: str) -> InferContext:
    return InferContext(conf_threshold=0.5, templates=list(names or (TEMPLATE_NAME,)))


def _make(template_path: str, **kwargs: object) -> ProcessIsolatedRecognizer:
    factory_kwargs = {"template_path": template_path}
    factory_kwargs.update(kwargs.pop("factory_kwargs", {}))  # type: ignore[call-overload]
    return ProcessIsolatedRecognizer(
        f"{_FACTORIES}:template_recognizer",
        name="template",
        factory_kwargs=factory_kwargs,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.fixture
def host(template_path: str) -> Iterator[ProcessIsolatedRecognizer]:
    recognizer = _make(template_path)
    yield recognizer
    recognizer.close()


def _make_marking(template_path: str, marker: Path, **kwargs: object) -> ProcessIsolatedRecognizer:
    """托管「推理一开始就建标记文件」的识别器,并用很多档尺度让一次推理足够久。"""
    return ProcessIsolatedRecognizer(
        f"{_FACTORIES}:marking_template_recognizer",
        name="template",
        factory_kwargs={
            "template_path": template_path,
            "marker": str(marker),
            "scales": _MANY_SCALES,
        },
        **kwargs,  # type: ignore[arg-type]
    )


def _child_pids() -> set[int | None]:
    return {child.pid for child in multiprocessing.active_children()}


def _pid_alive(pid: int) -> bool:
    """另一个进程是否还活着(不影响它)。"""
    if os.name == "nt":
        # Windows 上 os.kill(pid, 0) 不是探测而是直接结束进程,这里改用系统接口查询。
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            still_running = 0x00000102  # WAIT_TIMEOUT:等了 0 毫秒,进程还没结束
            return bool(kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0) == still_running)
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until(predicate, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


# ---------------------------------------------------------------------------
# 结果与生命周期
# ---------------------------------------------------------------------------


def test_results_identical_to_in_process_recognizer(host, scene, template_path):
    """放进工作进程后,结果与同一个识别器在本进程里跑逐项相同。"""
    expected = template_recognizer(template_path).infer(scene, _ctx())
    assert expected, "对照组应能在截图上找回按钮"

    got = host.infer(scene, _ctx())

    assert got == expected
    x, y, w, h = _BUTTON
    assert got[0].bbox == [float(x), float(y), float(x + w), float(y + h)]
    assert got[0].confidence >= 0.99


def test_roi_view_is_transferred_correctly(host, scene, template_path):
    """传入的是非连续内存的切片视图(管线裁 ROI 后就是这样)时,像素原样到达工作进程。"""
    x, y, w, h = _BUTTON
    roi = scene[y - 40 : y + h + 40, x - 60 : x + w + 60]
    assert not roi.flags["C_CONTIGUOUS"]

    got = host.infer(roi, _ctx())

    assert got == template_recognizer(template_path).infer(np.ascontiguousarray(roi), _ctx())
    assert got[0].bbox == [60.0, 40.0, 60.0 + w, 40.0 + h]


def test_worker_starts_lazily_and_is_reused(host, scene):
    """不推理就不起进程;连续的请求复用同一个工作进程。"""
    assert host.stats() == {"capacity": 1, "alive": 0, "idle": 0, "pids": [], "spawned": 0}

    host.infer(scene, _ctx())
    first = host.stats()
    host.infer(scene, _ctx())

    assert first["alive"] == 1 and first["idle"] == 1 and first["spawned"] == 1
    assert first["pids"][0] != os.getpid()
    assert host.stats() == first


def test_concurrent_requests_run_in_separate_workers(template_path, big_scene):
    """workers=2:两个同时到来的请求各用一个工作进程(真并行),结果都正确。"""
    host = _make(template_path, workers=2, factory_kwargs={"scales": _MANY_SCALES})
    try:
        results: list[list] = []
        threads = [
            threading.Thread(target=lambda: results.append(host.infer(big_scene, _ctx())))
            for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        stats = host.stats()
        assert len(results) == 2 and results[0] == results[1]
        assert stats["alive"] == 2 and len(set(stats["pids"])) == 2
        assert host.max_concurrency == 2
    finally:
        host.close()


def _make_downloading(
    template_path: str, assets: Path, workers: int, hold_s: float
) -> ProcessIsolatedRecognizer:
    return ProcessIsolatedRecognizer(
        f"{_FACTORIES}:downloading_template_recognizer",
        name="template",
        factory_kwargs={"template_path": template_path, "assets": str(assets), "hold_s": hold_s},
        workers=workers,
    )


def _load_times(assets: Path) -> list[tuple[float, float]]:
    """各个工作进程加载识别器的(开始, 结束)时刻,按开始的先后排。"""
    spans = []
    for record in assets.glob("loaded-*.txt"):
        started, ended = record.read_text().split()
        spans.append((float(started), float(ended)))
    return sorted(spans)


def _infer_together(host: ProcessIsolatedRecognizer, scene: np.ndarray, count: int) -> list:
    """count 个请求同时发出;返回每个请求的结果(检出列表,或抛出的异常)。"""
    outcomes: list = []

    def call() -> None:
        try:
            outcomes.append(host.infer(scene, _ctx()))
        except Exception as exc:  # noqa: BLE001 - 用例要看到每个请求各自的结局
            outcomes.append(exc)

    threads = [threading.Thread(target=call) for _ in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    return outcomes


def test_first_worker_starts_alone_so_first_time_downloads_do_not_collide(
    tmp_path, template_path, scene
):
    """全新的环境里两个请求同时到:两个工作进程不能同时去下载识别器要用的文件。

    真实的 PaddleOCR 上实测过(OYE_OCR_WORKERS=2、模型还没下载):一个请求成功,另一个
    `INTERNAL: ocr 工作进程启动失败:FileNotFoundError …ch_PP-OCRv4_det_infer.tar.tmp`。
    """
    host = _make_downloading(template_path, tmp_path, workers=2, hold_s=1.0)
    try:
        outcomes = _infer_together(host, scene, 2)

        expected = template_recognizer(template_path).infer(scene, _ctx())
        assert outcomes == [expected, expected]
        assert host.stats()["alive"] == 2
    finally:
        host.close()


def test_only_the_first_worker_waits_the_rest_start_together(tmp_path, template_path, scene):
    """单独启动的只有第一个:它就绪之后,其余的同时加载,不是一个接一个。"""
    host = _make_downloading(template_path, tmp_path, workers=3, hold_s=2.0)
    try:
        outcomes = _infer_together(host, scene, 3)

        assert all(isinstance(found, list) for found in outcomes), outcomes
        first, second, third = _load_times(tmp_path)
        assert first[1] <= second[0]  # 第一个加载完,后面的才开始
        assert third[0] < second[1]  # 后两个的加载时间是重叠的
    finally:
        host.close()


def test_a_failed_first_start_does_not_hold_up_the_next_one(tmp_path, template_path, scene):
    host = ProcessIsolatedRecognizer(
        f"{_FACTORIES}:fails_once_template_recognizer",
        name="template",
        factory_kwargs={"template_path": template_path, "marker": str(tmp_path / "tried")},
        workers=2,
    )
    try:
        with pytest.raises(EngineError) as info:
            host.infer(scene, _ctx())
        assert info.value.code is ErrorCode.INTERNAL and "第一次加载失败" in info.value.message

        outcomes = _infer_together(host, scene, 2)  # 上一次没成,这一次仍然是一个先来、另一个等

        assert all(isinstance(found, list) for found in outcomes), outcomes
        assert host.stats()["alive"] == 2
    finally:
        host.close()


def test_warm_up_starts_every_worker_ahead_of_the_first_request(template_path, scene):
    """warm_up:不等请求来,先把工作进程全部拉起来;之后的请求直接用,不再起进程。"""
    host = _make(template_path, workers=3)
    try:
        host.warm_up()
        ready = host.stats()
        host.warm_up()  # 再调一次:都已经在了,不会多起

        assert ready["alive"] == 3 and ready["idle"] == 3 and ready["spawned"] == 3
        assert len(set(ready["pids"])) == 3
        assert host.stats() == ready

        outcomes = _infer_together(host, scene, 3)
        assert all(isinstance(found, list) for found in outcomes), outcomes
        assert host.stats()["spawned"] == 3
    finally:
        host.close()


def test_warm_up_starts_the_first_worker_alone_then_the_rest_together(tmp_path, template_path):
    host = _make_downloading(template_path, tmp_path, workers=3, hold_s=2.0)
    try:
        host.warm_up()

        first, second, third = _load_times(tmp_path)
        assert first[1] <= second[0]  # 第一个加载完(文件下载好了),后面的才开始
        assert third[0] < second[1]  # 后两个同时在加载
        assert host.stats()["idle"] == 3
    finally:
        host.close()


def test_warm_up_passes_on_why_a_worker_cannot_start():
    host = ProcessIsolatedRecognizer(f"{_FACTORIES}:missing_dependency", name="demo", workers=2)
    try:
        with pytest.raises(EngineError) as info:
            host.warm_up()

        assert info.value.code is ErrorCode.DEPENDENCY_NOT_INSTALLED
        assert info.value.details["install"] == "uv sync --extra demo"
        assert host.stats()["alive"] == 0
    finally:
        host.close()


def test_single_worker_serves_concurrent_requests_one_by_one(host, scene):
    """workers=1:同时到来的请求排队共用一个工作进程,不会多起进程。"""
    results: list[list] = []
    threads = [
        threading.Thread(target=lambda: results.append(host.infer(scene, _ctx()))) for _ in range(4)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)

    assert len(results) == 4 and all(r == results[0] for r in results)
    assert host.stats()["alive"] == 1


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="靠 /dev/fd 数文件描述符,仅 POSIX 可用")
def test_replacing_workers_does_not_leak_file_descriptors(host, scene):
    """工作进程反复被换掉(超时、被杀都会触发)后,服务进程打开的文件描述符数量不增长。"""

    def open_fds() -> int:
        return len(os.listdir("/dev/fd"))

    def lose_worker() -> None:
        os.kill(host.stats()["pids"][0], _KILL)
        assert _wait_until(lambda: host.stats()["alive"] == 0)

    host.infer(scene, _ctx())
    lose_worker()  # 第一轮顺带建起只建一次的东西(如 multiprocessing 的资源跟踪进程)
    host.infer(scene, _ctx())
    baseline = open_fds()

    for _ in range(3):
        lose_worker()
        host.infer(scene, _ctx())

    assert open_fds() <= baseline


def test_close_stops_workers_and_rejects_new_requests(host, scene):
    host.infer(scene, _ctx())
    assert len(multiprocessing.active_children()) >= 1

    host.close()
    host.close()  # 可重复调用

    assert host.stats()["alive"] == 0
    with pytest.raises(EngineError) as ei:
        host.infer(scene, _ctx())
    assert ei.value.code is ErrorCode.OVERLOADED


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError):
        ProcessIsolatedRecognizer(f"{_FACTORIES}:template_recognizer", name="t", workers=0)
    with pytest.raises(ValueError):
        ProcessIsolatedRecognizer("没有冒号的路径", name="t")


# ---------------------------------------------------------------------------
# 错误传递
# ---------------------------------------------------------------------------


def test_engine_error_in_worker_keeps_code_and_details(host, scene):
    """工作进程里的 EngineError 连同错误码与 details 原样传回(与进程内一致)。"""
    with pytest.raises(EngineError) as ei:
        host.infer(scene, _ctx("没登记的模板"))

    assert ei.value.code is ErrorCode.TEMPLATE_NOT_FOUND
    assert ei.value.details == {"template": "没登记的模板"}


def test_unexpected_error_in_worker_fails_request_but_keeps_worker(host, scene):
    """推理抛了未预期的异常(这里是真实的 cv2.error):本次请求报内部错误,工作进程照常可用。"""
    host.infer(scene, _ctx())
    pid = host.stats()["pids"]
    not_an_image = np.zeros((8, 8), dtype=np.float64)  # 模板识别器要 3 通道图,转灰度会抛 cv2.error

    with pytest.raises(EngineError) as ei:
        host.infer(not_an_image, _ctx())

    assert ei.value.code is ErrorCode.INTERNAL
    assert "error" in ei.value.message.lower()
    assert host.infer(scene, _ctx())  # 同一个工作进程继续服务
    assert host.stats()["pids"] == pid


def test_startup_engine_error_propagates_unchanged():
    """建识别器阶段的 EngineError(如依赖未安装)在握手时传回,错误契约不变。"""
    host = ProcessIsolatedRecognizer(f"{_FACTORIES}:missing_dependency", name="demo")
    try:
        with pytest.raises(EngineError) as ei:
            host.infer(np.zeros((4, 4, 3), dtype=np.uint8), _ctx())
        assert ei.value.code is ErrorCode.DEPENDENCY_NOT_INSTALLED
        assert ei.value.details == {
            "method": "demo",
            "package": "demo-pkg",
            "install": "uv sync --extra demo",
        }
        assert host.stats()["alive"] == 0
    finally:
        host.close()


@pytest.mark.parametrize(
    ("factory", "fragment"),
    [
        (f"{_FACTORIES}:broken", "RuntimeError: boom"),
        ("tests.fixtures.no_such_module:factory", "ModuleNotFoundError"),
        (f"{_FACTORIES}:no_such_function", "AttributeError"),
    ],
)
def test_startup_failure_reports_internal_error(factory: str, fragment: str):
    """工厂抛异常、模块或函数不存在:报内部错误并带上原因,不留进程,之后仍可重试。"""
    host = ProcessIsolatedRecognizer(factory, name="demo")
    try:
        for _ in range(2):
            with pytest.raises(EngineError) as ei:
                host.infer(np.zeros((4, 4, 3), dtype=np.uint8), _ctx())
            assert ei.value.code is ErrorCode.INTERNAL
            assert fragment in ei.value.message
        stats = host.stats()
        assert stats["alive"] == 0 and stats["spawned"] == 2
    finally:
        host.close()


def test_precheck_failure_starts_no_process(template_path, scene):
    """precheck 抛错时不拉起工作进程(依赖没装就不白起一个进程)。"""
    before = len(multiprocessing.active_children())
    calls: list[int] = []

    def precheck() -> None:
        calls.append(1)
        raise EngineError(ErrorCode.DEPENDENCY_NOT_INSTALLED, "依赖未安装")

    host = _make(template_path, precheck=precheck)
    try:
        with pytest.raises(EngineError) as ei:
            host.infer(scene, _ctx())
        assert ei.value.code is ErrorCode.DEPENDENCY_NOT_INSTALLED
        assert calls == [1]
        assert host.stats()["spawned"] == 0
        assert len(multiprocessing.active_children()) == before
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 工作进程失联与超时
# ---------------------------------------------------------------------------


def test_worker_killed_while_idle_is_replaced_transparently(host, scene):
    """空闲的工作进程被杀(内存不足、人工 kill):下一个请求无感重建,不报错。"""
    expected = host.infer(scene, _ctx())
    old_pid = host.stats()["pids"][0]
    metrics.reset()

    os.kill(old_pid, _KILL)
    assert _wait_until(lambda: host.stats()["alive"] == 0)

    assert host.infer(scene, _ctx()) == expected
    new_pid = host.stats()["pids"][0]
    assert new_pid != old_pid
    rendered = metrics.render()
    assert 'oye_worker_events_total{recognizer="template",event="lost"} 1' in rendered
    assert 'oye_worker_events_total{recognizer="template",event="started"} 1' in rendered


def test_worker_killed_mid_inference_fails_that_request_then_recovers(
    tmp_path, template_path, big_scene
):
    """推理中途工作进程被杀:本次请求报内部错误(带退出码),下一个请求用新进程正常完成。"""
    marker = tmp_path / "inferring"
    host = _make_marking(template_path, marker)
    try:
        host.infer(big_scene[:300, :300], _ctx())  # 先把工作进程拉起来
        old_pid = host.stats()["pids"][0]
        marker.unlink()
        metrics.reset()
        outcome: list[object] = []

        def call() -> None:
            try:
                outcome.append(host.infer(big_scene, _ctx()))
            except EngineError as exc:
                outcome.append(exc)

        thread = threading.Thread(target=call)
        thread.start()
        assert _wait_until(marker.exists, 30), "工作进程应已开始推理"
        os.kill(old_pid, _KILL)
        thread.join(30)

        error = outcome[0]
        assert isinstance(error, EngineError), f"应报错,实际 {error!r}"
        assert error.code is ErrorCode.INTERNAL
        assert error.details["recognizer"] == "template"
        assert error.details["exit_code"] not in (0, None)
        assert 'oye_worker_events_total{recognizer="template",event="lost"} 1' in metrics.render()

        assert host.infer(big_scene[:300, :300], _ctx()) is not None
        assert host.stats()["pids"][0] != old_pid
    finally:
        host.close()


@_needs_sigstop
def test_worker_lost_before_request_is_delivered_is_retried_transparently(host, scene):
    """请求还没送达工作进程就没了(这里:挂起后在发送途中被杀):换一个重发,请求照常成功。

    推理还没开始,重发不会让同一张图被处理两遍;调用方完全无感。
    """
    expected = host.infer(scene, _ctx())
    old_pid = host.stats()["pids"][0]
    metrics.reset()
    os.kill(old_pid, signal.SIGSTOP)  # 活着,但不再读管道:1.9 MB 的图发不完,发送会卡住
    outcome: list[object] = []
    thread = threading.Thread(target=lambda: outcome.append(host.infer(scene, _ctx())))
    thread.start()
    assert _wait_until(lambda: host.stats()["idle"] == 0), "请求应已取走这个工作进程"
    time.sleep(0.2)

    os.kill(old_pid, _KILL)
    thread.join(30)

    assert outcome == [expected]
    assert host.stats()["pids"] != [old_pid]
    rendered = metrics.render()
    assert 'oye_worker_events_total{recognizer="template",event="lost"} 1' in rendered
    assert 'oye_worker_events_total{recognizer="template",event="started"} 1' in rendered


@_needs_sigstop
@pytest.mark.parametrize("payload", ["large", "small"])
def test_unresponsive_worker_is_killed_at_deadline(template_path, scene, payload):
    """工作进程活着却不干活(被挂起):到时限报 504 并结束它,下一个请求换新进程。

    large:图像大于管道缓冲,发送本身就卡住(看门狗解围);small:发送成功,卡在等结果。
    两种都不能让调用线程无限期挂着。
    """
    host = _make(template_path, infer_timeout_s=0.5)
    try:
        image = scene if payload == "large" else np.ascontiguousarray(scene[:8, :8])
        assert host.infer(scene, _ctx())
        old_pid = host.stats()["pids"][0]
        metrics.reset()
        os.kill(old_pid, signal.SIGSTOP)

        started = time.perf_counter()
        with pytest.raises(EngineError) as ei:
            host.infer(image, _ctx())
        elapsed = time.perf_counter() - started

        assert ei.value.code is ErrorCode.TIMEOUT
        assert 0.4 <= elapsed < 5.0
        assert host.stats()["alive"] == 0
        assert old_pid not in _child_pids()
        assert 'oye_worker_events_total{recognizer="template",event="timeout"} 1' in (
            metrics.render()
        )

        assert host.infer(scene, _ctx())
        assert host.stats()["pids"] != [old_pid]
    finally:
        host.close()


def test_close_during_inference_ends_worker_and_fails_request_cleanly(
    tmp_path, template_path, big_scene
):
    """关停时还在推理的请求:工作进程被结束,请求得到明确的「正在关停」,不留进程。"""
    marker = tmp_path / "inferring"
    host = _make_marking(template_path, marker)
    outcome: list[object] = []

    def call() -> None:
        try:
            outcome.append(host.infer(big_scene, _ctx()))
        except EngineError as exc:
            outcome.append(exc)

    thread = threading.Thread(target=call)
    try:
        thread.start()
        assert _wait_until(marker.exists, 30), "工作进程应已开始推理"
        pid = host.stats()["pids"][0]

        host.close()
        thread.join(30)

        error = outcome[0]
        assert isinstance(error, EngineError), f"应报错,实际 {error!r}"
        assert error.code is ErrorCode.OVERLOADED
        assert _wait_until(lambda: pid not in _child_pids())
    finally:
        host.close()


def test_inference_timeout_kills_worker_and_next_request_recovers(template_path, big_scene, scene):
    """推理超过时限:报 504 并杀掉那个工作进程(线程做不到);排队等待不计入,下一个请求正常。"""
    host = _make(template_path, infer_timeout_s=0.3, factory_kwargs={"scales": _MANY_SCALES})
    try:
        x, y, w, h = _BUTTON
        small = np.ascontiguousarray(scene[y - 8 : y + h + 8, x - 8 : x + w + 8])
        assert host.infer(small, _ctx())  # 小图很快,不会超时
        old_pid = host.stats()["pids"][0]
        metrics.reset()

        started = time.perf_counter()
        with pytest.raises(EngineError) as ei:
            host.infer(big_scene, _ctx())
        elapsed = time.perf_counter() - started

        assert ei.value.code is ErrorCode.TIMEOUT
        assert ei.value.details == {"timeout_s": 0.3}
        assert elapsed < 5.0, "应在时限附近返回,而不是等推理自己跑完"
        assert host.stats()["alive"] == 0, "超时的工作进程应已被结束"
        assert 'oye_worker_events_total{recognizer="template",event="timeout"} 1' in (
            metrics.render()
        )

        assert host.infer(small, _ctx())  # 新进程的启动时间不算在推理时限里
        assert host.stats()["pids"][0] != old_pid
    finally:
        host.close()


# ---------------------------------------------------------------------------
# 跨进程行为:父进程退出、标准输出
# ---------------------------------------------------------------------------

_HELPER_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(_ROOT / "src"), str(_ROOT)])}


def _write_helper(tmp_path: Path, body: str) -> Path:
    """写一个带 __main__ 保护的辅助脚本(spawn 会在工作进程里重新导入父进程的入口脚本)。"""
    script = tmp_path / "helper.py"
    script.write_text(
        "import sys, time\n"
        "import cv2\n"
        "from ocr_yolo_engine.recognizers.base import InferContext\n"
        "from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer\n\n"
        "def main():\n" + textwrap.indent(textwrap.dedent(body), "    ") + "\n\n"
        'if __name__ == "__main__":\n    main()\n',
        encoding="utf-8",
    )
    return script


def test_worker_exits_when_parent_process_dies(tmp_path, template_path):
    """服务进程被强杀(来不及做任何清理)时,工作进程读到管道 EOF 自行退出,不留孤儿。"""
    script = _write_helper(
        tmp_path,
        f"""
        host = ProcessIsolatedRecognizer(
            "{_FACTORIES}:template_recognizer", name="template",
            factory_kwargs={{"template_path": {template_path!r}}},
        )
        scene = cv2.cvtColor(cv2.imread({str(_FIXTURES / "game_menu.png")!r}), cv2.COLOR_BGR2RGB)
        host.infer(scene, InferContext(conf_threshold=0.5, templates=["{TEMPLATE_NAME}"]))
        print(host.stats()["pids"][0], flush=True)
        time.sleep(120)
        """,
    )
    parent = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.PIPE, env=_HELPER_ENV, text=True
    )
    try:
        assert parent.stdout is not None
        worker_pid = int(parent.stdout.readline().strip())
        assert _pid_alive(worker_pid), "对照前提:工作进程此刻活着"

        parent.kill()
        parent.wait(10)

        gone = _wait_until(lambda: not _pid_alive(worker_pid), 10)
        assert gone, "父进程被杀后工作进程应自行退出"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(10)


def test_worker_logs_reach_stderr_in_service_log_format(template_path, scene, capfd):
    """工作进程里的日志与服务进程同一种 JSON 格式、写到 stderr,INFO 级别也不丢:
    识别器加载模型时的结论(比如某项配置是否生效)要能在服务日志里查到。"""
    message = "worker-log 工作进程日志"
    host = ProcessIsolatedRecognizer(
        f"{_FACTORIES}:logging_template_recognizer",
        name="template",
        factory_kwargs={"template_path": template_path, "message": message},
    )
    try:
        capfd.readouterr()  # 只看工作进程从这里开始打的
        host.infer(scene, InferContext(conf_threshold=0.5, templates=[TEMPLATE_NAME]))
    finally:
        host.close()
    captured = capfd.readouterr().err

    records = []
    for line in captured.splitlines():
        if line.startswith("{"):
            try:
                records.append(json.loads(line))
            except ValueError:
                continue
    mine = [(r["level"], r["message"]) for r in records if r.get("logger") == "oye.test.worker"]
    assert mine == [("INFO", message), ("WARNING", message)], f"stderr 上实际收到:{captured!r}"


def test_worker_never_touches_parent_stdout_or_stdin(tmp_path, template_path):
    """工作进程里写标准输出(print 或直接写 fd 1)都落到 stderr,读标准输入只读到空;
    父进程的 stdout 保持干净,stdin 里的内容一个字节都不少。

    MCP stdio 模式下这两个描述符是协议通道,第三方库的日志一旦混进去协议就坏了。
    """
    script = _write_helper(
        tmp_path,
        f"""
        host = ProcessIsolatedRecognizer(
            "{_FACTORIES}:chatty_template_recognizer", name="template",
            factory_kwargs={{"template_path": {template_path!r}}},
        )
        scene = cv2.cvtColor(cv2.imread({str(_FIXTURES / "game_menu.png")!r}), cv2.COLOR_BGR2RGB)
        found = host.infer(scene, InferContext(conf_threshold=0.5, templates=["{TEMPLATE_NAME}"]))
        host.close()
        request = sys.stdin.readline().strip()
        print("PROTOCOL:" + request + ":" + ("found" if found else "empty"), flush=True)
        """,
    )
    done = subprocess.run(
        [sys.executable, str(script)],
        input="hello-protocol\n",
        capture_output=True,
        env=_HELPER_ENV,
        text=True,
        timeout=120,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout == "PROTOCOL:hello-protocol:found\n"
    for marker in (
        "STDOUT-NOISE:factory",
        "STDOUT-NOISE:python-print",
        "STDOUT-NOISE:fd-write",
        "STDIN-READ:b''",
    ):
        assert marker in done.stderr


def test_cannot_spawn_reports_clear_error(tmp_path, template_path):
    """本进程不被允许再起子进程(这里:自己就是守护进程)时,报明确的内部错误而不是抛出断言异常。"""
    script = tmp_path / "helper.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import json
            import multiprocessing
            import cv2
            from ocr_yolo_engine.errors import EngineError
            from ocr_yolo_engine.recognizers.base import InferContext
            from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer

            def inside_daemon(queue):
                host = ProcessIsolatedRecognizer(
                    "{_FACTORIES}:template_recognizer", name="template",
                    factory_kwargs={{"template_path": {template_path!r}}},
                )
                scene = cv2.imread({str(_FIXTURES / "game_menu.png")!r})
                ctx = InferContext(conf_threshold=0.5, templates=["{TEMPLATE_NAME}"])
                try:
                    host.infer(scene, ctx)
                    queue.put(["no error raised", "", -1])
                except EngineError as exc:
                    queue.put([exc.code.value, exc.message, host.stats()["alive"]])
                finally:
                    host.close()

            if __name__ == "__main__":
                context = multiprocessing.get_context("spawn")
                queue = context.Queue()
                daemon = context.Process(target=inside_daemon, args=(queue,), daemon=True)
                daemon.start()
                print(json.dumps(queue.get(timeout=60)), flush=True)  # 纯 ASCII,不受输出编码影响
                daemon.join(10)
            """
        ),
        encoding="utf-8",
    )
    done = subprocess.run(
        [sys.executable, str(script)], capture_output=True, env=_HELPER_ENV, text=True, timeout=120
    )

    assert done.returncode == 0, done.stderr
    code, message, alive = json.loads(done.stdout)
    assert code == "INTERNAL"
    assert "工作进程无法启动" in message
    assert alive == 0
