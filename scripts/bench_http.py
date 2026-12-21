"""HTTP 端到端基准:真实 uvicorn 服务 + 真实 HTTP 客户端 + 真实截图,量模板匹配请求的全程耗时。

场景与模板的造法同 `scripts/bench_template.py`:入库的真实游戏截图等比放大到目标分辨率,
模板从放大后的场景上现裁。量三类数字:

1. 单请求延迟(串行逐个发,取中位数):base64 / 本地路径 / 文件上传 / 带 ROI / 单尺度模板;
2. 缓存命中延迟(开启结果缓存后重复发同一请求);
3. 并发吞吐(多个客户端线程同时发,看每秒完成数与 P50 / P95 延迟)。

用法(在仓库根目录):
  uv run python scripts/bench_http.py                         # 默认 1920x1080,4 路并发
  uv run python scripts/bench_http.py --size 1080x2400 --concurrency 8

脚本只量「当前检出的代码」;要看某次改动的前后差距,在两个提交上各跑一次再对比
(场景图与模板都是现场生成的,两次完全相同)。
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import socket
import statistics
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import httpx
import uvicorn

from ocr_yolo_engine.cache import LruResultCache, NullResultCache
from ocr_yolo_engine.concurrency.executor import InferenceExecutor
from ocr_yolo_engine.console import make_stdout_safe
from ocr_yolo_engine.models.registry import ModelRegistry
from ocr_yolo_engine.recognizers.template import TemplateRecognizer
from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
from ocr_yolo_engine.service.app import create_app
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.settings import Settings
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "game_menu.png"
# 原图(1065x594)上的裁剪框 (x, y, w, h),随场景一起等比放大。
CROPS = {
    "button": (662, 348, 96, 112),
    "icon": (680, 360, 48, 48),
    "title": (420, 60, 220, 60),
}
THRESHOLD = 0.97


def _median_ms(fn: Callable[[], object], rounds: int) -> float:
    fn()  # 预热
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def _percentile(sorted_values: list[float], fraction: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(len(sorted_values) * fraction))]


class _Server:
    """在后台线程里起一个真实的 uvicorn 服务(随机空闲端口),用完即停。"""

    def __init__(self, specs: dict[str, TemplateSpec], root: str, cache_size: int, workers: int):
        settings = Settings(api_keys=[], allowed_path_roots=[root], result_cache_size=cache_size)
        store = TemplateStore(dict(specs))
        # 未指定并行度时不传该参数,脚本因此也能在引入并行之前的旧代码上跑(用于前后对比)。
        extra: dict[str, Any] = {"max_parallel": workers} if workers else {}
        ctx = AppContext(
            settings=settings,
            registry=ModelRegistry({}, loader_fn=load_model_for_spec, cache_size=1),
            template_store=store,
            executor=InferenceExecutor(
                settings.max_workers, settings.max_queue, settings.request_timeout_s
            ),
            recognizers={"template": TemplateRecognizer(store=store, **extra)},
            cache=LruResultCache(cache_size) if cache_size else NullResultCache(),
        )
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        config = uvicorn.Config(
            create_app(ctx=ctx), host="127.0.0.1", port=port, log_level="critical", access_log=False
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._ctx = ctx
        self.base = f"http://127.0.0.1:{port}"

    def __enter__(self) -> _Server:
        self._thread.start()
        while not self._server.started:
            time.sleep(0.02)
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)
        self._ctx.executor.shutdown()


def _load_test(send: Callable[[], object], clients: int, total: int) -> tuple[float, float, float]:
    """clients 个线程共发 total 个请求;返回 (每秒完成数, P50 毫秒, P95 毫秒)。"""
    latencies: list[float] = []
    lock = threading.Lock()
    remaining = [total]

    def worker() -> None:
        while True:
            with lock:
                if remaining[0] <= 0:
                    return
                remaining[0] -= 1
            started = time.perf_counter()
            send()
            elapsed = (time.perf_counter() - started) * 1000
            with lock:
                latencies.append(elapsed)

    threads = [threading.Thread(target=worker) for _ in range(clients)]
    started = time.perf_counter()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    latencies.sort()
    return total / wall, _percentile(latencies, 0.5), _percentile(latencies, 0.95)


def main() -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="HTTP 端到端基准(真实服务 + 真实截图)")
    parser.add_argument("--size", default="1920x1080", help="场景分辨率 宽x高,默认 1920x1080")
    parser.add_argument("--rounds", type=int, default=9, help="单请求延迟每项重复次数,取中位数")
    parser.add_argument("--concurrency", type=int, default=4, help="并发吞吐测试的客户端线程数")
    parser.add_argument("--requests", type=int, default=48, help="并发吞吐测试的请求总数")
    parser.add_argument(
        "--template-workers", type=int, default=0, help="模板匹配并行度(0 = 用识别器默认值)"
    )
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))
    logging.disable(logging.CRITICAL)  # 访问日志会刷屏,也会给被测路径添一点开销

    source = cv2.imread(str(FIXTURE), cv2.IMREAD_COLOR)
    if source is None:
        raise SystemExit(f"无法读取样例图:{FIXTURE}")
    fx, fy = width / source.shape[1], height / source.shape[0]
    scene = cv2.resize(source, (width, height), interpolation=cv2.INTER_CUBIC)

    with tempfile.TemporaryDirectory(prefix="oye_bench_http_") as tmp:
        scene_path = str(Path(tmp) / "scene.png")
        cv2.imwrite(scene_path, scene)
        specs: dict[str, TemplateSpec] = {}
        for name, (x, y, w, h) in CROPS.items():
            x0, y0, w0, h0 = int(x * fx), int(y * fy), int(w * fx), int(h * fy)
            path = str(Path(tmp) / f"{name}.png")
            cv2.imwrite(path, scene[y0 : y0 + h0, x0 : x0 + w0])
            specs[name] = TemplateSpec(name, path, "bench", {"threshold": THRESHOLD})
            if name == "button":
                roi = {"x": max(0, x0 - 100), "y": max(0, y0 - 50), "w": 400, "h": 300}
                # 同一张模板图再登记一份「只匹配原尺度」的;不支持 scales 的旧代码会忽略该参数。
                specs["button_1x"] = TemplateSpec(
                    "button_1x", path, "bench", {"threshold": THRESHOLD, "scales": [1.0]}
                )
        raw = Path(scene_path).read_bytes()
        b64 = base64.b64encode(raw).decode()
        names = list(CROPS)
        headers = {"content-type": "application/json"}

        def body(templates: list[str], **extra: object) -> bytes:
            return json.dumps({"image": {"base64": b64}, "templates": templates, **extra}).encode()

        one, three = body(["button"]), body(names)
        with_roi, single_scale = body(["button"], roi=roi), body(["button_1x"])
        by_path = json.dumps({"image": {"path": scene_path}, "templates": ["button"]}).encode()
        limits = httpx.Limits(max_connections=max(16, args.concurrency * 2))

        print(f"场景 {width}x{height} PNG {len(raw) / 1e6:.2f} MB,阈值 {THRESHOLD},单位 ms")
        with httpx.Client(timeout=120, limits=limits) as client:

            def post(path: str, content: bytes) -> httpx.Response:
                return client.post(path, content=content, headers=headers).raise_for_status()

            def upload(base: str) -> httpx.Response:
                return client.post(
                    f"{base}/v1/recognize/upload",
                    files={"file": ("scene.png", raw, "image/png")},
                    data={"methods": "template", "templates": "button"},
                ).raise_for_status()

            with _Server(specs, tmp, 0, args.template_workers) as server:
                match = f"{server.base}/v1/match"
                first = post(match, one).json()["method_results"]["template"]
                found = [(d["confidence"], d["bbox"]) for d in first["detections"]]
                print(f"检出(1 模板): {found}")
                rows: list[tuple[str, Callable[[], object]]] = [
                    ("/v1/match base64,1 模板(默认五档)", lambda: post(match, one)),
                    ("/v1/match base64,3 模板", lambda: post(match, three)),
                    ("/v1/match 本地路径,1 模板", lambda: post(match, by_path)),
                    ("/v1/recognize/upload,1 模板", lambda: upload(server.base)),
                    ("/v1/match base64 + ROI 400x300", lambda: post(match, with_roi)),
                    ("/v1/match base64,1 模板 scales=[1.0]", lambda: post(match, single_scale)),
                ]
                for label, fn in rows:
                    print(f"  {label:<40}{_median_ms(fn, args.rounds):>9.1f}")
                for label, payload in (("默认五档", one), ("scales=[1.0]", single_scale)):
                    rate, p50, p95 = _load_test(
                        lambda p=payload: post(match, p), args.concurrency, args.requests
                    )
                    print(
                        f"  并发 {args.concurrency} 路 x 共 {args.requests} 个请求,1 模板({label}):"
                        f" {rate:.1f} 请求/秒, P50 {p50:.0f}, P95 {p95:.0f}"
                    )

            with _Server(specs, tmp, 64, args.template_workers) as server:
                match = f"{server.base}/v1/match"
                hits: list[tuple[str, Callable[[], object]]] = [
                    ("缓存命中 base64", lambda: post(match, one)),
                    ("缓存命中 本地路径", lambda: post(match, by_path)),
                    ("缓存命中 文件上传", lambda: upload(server.base)),
                ]
                for label, fn in hits:
                    print(f"  {label:<40}{_median_ms(fn, args.rounds * 2):>9.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
