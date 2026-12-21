"""OCR 进程隔离(OYE_OCR_WORKERS / OYE_OCR_WORKER_THREADS)基准:真实服务进程 + 真实 PaddleOCR
+ 真实截图。

PaddleOCR 推理期间几乎全程占着 GIL。OCR 留在服务进程内时,同一时刻进来的其他请求
(模板匹配、YOLO、缓存命中)都得等它;放进独立工作进程后互不影响,多个工作进程还能并行。
这个脚本把差距量出来,好决定你的机器上这两项该配几。

每个配置各起一个真实的服务进程(`ocr-yolo serve` 同一条启动路径),量:

1. 模板匹配单独跑的延迟(对照);
2. OCR 单独跑:1 / 2 / 4 路并发的每秒完成数与延迟(文字少的赛车截图),外加一张文字多的
   菜单截图的单路延迟;
3. 混合:2 路 OCR 不停地发,同时发模板匹配请求——看模板匹配被拖慢多少;
4. 第一个 OCR 请求要等多久(加载模型;隔离模式下还包括启动工作进程);
5. 跑完后服务进程与单个 OCR 工作进程各占多少内存(Windows 上不量);
6. 配了线程数的,当前 paddle 构建是否真的支持(不支持时服务会自动按不配置处理)。

配置写成「进程数」或「进程数x线程数」:0 = OCR 在服务进程内;2 = 2 个工作进程、不配线程数;
2x2 = 2 个工作进程、每个 2 个推理线程。

用法(需要装好 OCR 依赖:uv sync --extra ocr):
  uv run python scripts/bench_ocr_isolation.py                          # 对比 0 / 1 / 2
  uv run python scripts/bench_ocr_isolation.py --configs 0,2,2x2,4x1 --seconds 20

跑之前先确认机器是闲的(脚本会打印负载):别的程序占着 CPU 时,数字没有参考价值。
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import httpx

from ocr_yolo_engine.console import make_stdout_safe

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
# 模板匹配场景:菜单截图等比放大到 1920x1080,模板从放大后的图上现裁(同 bench_http.py)。
MENU_BUTTON = (662, 348, 96, 112)
SCENE_SIZE = (1920, 1080)


def _parse_config(config: str) -> tuple[int, int]:
    """「进程数」或「进程数x线程数」→ (OYE_OCR_WORKERS, OYE_OCR_WORKER_THREADS)。"""
    workers, _, threads = config.partition("x")
    return int(workers), int(threads or 0)


def _cpu_model() -> str:
    """CPU 型号(同样的核数,不同型号的数字差得很远;记下来才知道一组数字是在什么机器上测的)。"""
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            brand = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return brand.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return platform.processor()


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _Service:
    """一个真实的服务进程:与 `ocr-yolo serve` 走同一个入口,配置全由环境变量给出。"""

    def __init__(self, config: str, workdir: Path, max_workers: int) -> None:
        ocr_workers, worker_threads = _parse_config(config)
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        env = {
            **os.environ,
            "OYE_OCR_WORKERS": str(ocr_workers),
            "OYE_OCR_WORKER_THREADS": str(worker_threads),
            "OYE_MAX_WORKERS": str(max_workers),
            "OYE_TEMPLATES_CONFIG_PATH": str(workdir / "templates.yaml"),
            "OYE_MODELS_CONFIG_PATH": str(workdir / "models.yaml"),
            "OYE_MANAGED_TEMPLATES_DIR": str(workdir / "managed"),
            "OYE_API_KEYS": "[]",
            "OYE_RESULT_CACHE_SIZE": "0",
        }
        self._log = (workdir / f"service-{config}.log").open("wb")
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "ocr_yolo_engine.cli", "serve"]
            + ["--host", "127.0.0.1", "--port", str(self.port)],
            cwd=workdir,
            env=env,
            stdout=self._log,
            stderr=subprocess.STDOUT,
        )

    def wait_ready(self, client: httpx.Client, timeout_s: float = 60.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise SystemExit(
                    f"服务进程启动失败(退出码 {self._proc.returncode}),日志见 {self._log.name}"
                )
            try:
                if client.get(f"{self.base}/health").status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.1)
        raise SystemExit("服务进程迟迟没有就绪")

    def memory_mb(self) -> tuple[float, float]:
        """(服务进程的常驻内存, 它最大的子进程的常驻内存),单位 MB;量不到的为 nan。

        OCR 工作进程是服务进程的直接子进程;子进程里最大的那个就是加载了模型的工作进程。
        """
        try:
            listing = subprocess.run(
                ["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True, timeout=10
            ).stdout
        except (OSError, subprocess.SubprocessError):
            return math.nan, math.nan
        own = child = math.nan
        for line in listing.splitlines():
            fields = line.split()
            if len(fields) != 3 or not all(field.isdigit() for field in fields):
                continue
            pid, parent, rss_kb = (int(field) for field in fields)
            if pid == self._proc.pid:
                own = rss_kb / 1024
            elif parent == self._proc.pid and not rss_kb / 1024 <= child:
                child = rss_kb / 1024
        return own, child

    def threads_applied(self) -> float:
        """线程数配置的结论(取自服务日志):1 = 生效,0 = 当前 paddle 不支持而回退,nan = 没配置。"""
        self._log.flush()
        text = Path(self._log.name).read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("logger") != "ocr_yolo_engine.recognizers.ocr":
                continue
            if "已配置为" in record.get("message", ""):
                return 1.0
            if "已回退到默认配置" in record.get("message", ""):
                return 0.0
        return math.nan

    def stop(self) -> None:
        self._proc.terminate()
        try:
            self._proc.wait(20)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait(10)
        self._log.close()


def _percentile(sorted_values: list[float], fraction: float) -> float:
    return sorted_values[min(len(sorted_values) - 1, int(len(sorted_values) * fraction))]


def _run_for(
    seconds: float, senders: list[Callable[[], object]]
) -> tuple[list[list[float]], float]:
    """每个 sender 各占一个线程,在 seconds 秒内不停地发。

    返回 (各自每次请求的耗时毫秒, 实际用时秒)。到点时还在途中的请求会跑完,所以实际用时
    略长于 seconds;吞吐要按实际用时算,否则慢请求会被多算。
    """
    began = time.perf_counter()
    stop_at = began + seconds
    samples: list[list[float]] = [[] for _ in senders]

    def loop(index: int) -> None:
        send = senders[index]
        while time.perf_counter() < stop_at:
            started = time.perf_counter()
            send()
            samples[index].append((time.perf_counter() - started) * 1000)

    threads = [threading.Thread(target=loop, args=(i,)) for i in range(len(senders))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return samples, time.perf_counter() - began


def _latency(samples: list[float]) -> tuple[float, float]:
    ordered = sorted(samples)
    return statistics.median(ordered), _percentile(ordered, 0.95)


def _ocr_workers_started(client: httpx.Client, base: str) -> int:
    for line in client.get(f"{base}/metrics").text.splitlines():
        if line.startswith('oye_worker_events_total{recognizer="ocr",event="started"}'):
            return int(float(line.rsplit(" ", 1)[1]))
    return 0


def _measure(config: str, args: argparse.Namespace, workdir: Path) -> dict[str, float]:
    ocr_workers, _ = _parse_config(config)
    service = _Service(config, workdir, args.max_workers)
    headers = {"content-type": "application/json"}
    limits = httpx.Limits(max_connections=32)
    try:
        with httpx.Client(timeout=600, limits=limits) as client:
            service.wait_ready(client)
            ocr_body, ocr_dense_body = (
                json.dumps(
                    {"base64": base64.b64encode((FIXTURES / name).read_bytes()).decode()}
                ).encode()
                for name in ("game_race.jpg", "game_menu.png")
            )
            match_body = (workdir / "match_body.json").read_bytes()

            def send_ocr() -> None:
                client.post(
                    f"{service.base}/v1/ocr", content=ocr_body, headers=headers
                ).raise_for_status()

            def send_ocr_dense() -> None:
                client.post(
                    f"{service.base}/v1/ocr", content=ocr_dense_body, headers=headers
                ).raise_for_status()

            def send_match() -> None:
                client.post(
                    f"{service.base}/v1/match", content=match_body, headers=headers
                ).raise_for_status()

            # 预热:模型加载(及工作进程启动)不计入延迟与吞吐;第一个 OCR 请求的耗时单独记一行。
            # 隔离模式下再并发发几轮,直到工作进程全部就绪。
            send_match()
            first_started = time.perf_counter()
            send_ocr()
            first_ocr_s = time.perf_counter() - first_started
            for _ in range(6):
                if ocr_workers <= 1 or _ocr_workers_started(client, service.base) >= ocr_workers:
                    break
                _run_for(1.0, [send_ocr] * ocr_workers)
            _run_for(2.0, [send_ocr] * max(1, min(ocr_workers, 4)))

            result: dict[str, float] = {"first_ocr_s": first_ocr_s}
            alone, _ = _run_for(args.seconds, [send_match])
            result["match_alone_p50"], result["match_alone_p95"] = _latency(alone[0])
            for clients in (1, 2, 4):
                samples, wall = _run_for(args.seconds, [send_ocr] * clients)
                merged = [v for per_client in samples for v in per_client]
                result[f"ocr{clients}_rps"] = len(merged) / wall
                result[f"ocr{clients}_p50"] = _latency(merged)[0]
            send_ocr_dense()
            dense, _ = _run_for(args.seconds, [send_ocr_dense])
            result["ocr_dense_p50"] = _latency(dense[0])[0]
            mixed, wall = _run_for(args.seconds, [send_match, send_ocr, send_ocr])
            result["match_mixed_p50"], result["match_mixed_p95"] = _latency(mixed[0])
            result["match_mixed_rps"] = len(mixed[0]) / wall
            result["ocr_mixed_rps"] = (len(mixed[1]) + len(mixed[2])) / wall
            result["service_mb"], worker_mb = service.memory_mb()
            result["worker_mb"] = worker_mb if ocr_workers else math.nan
            result["threads_applied"] = service.threads_applied()
            return result
    finally:
        service.stop()


def main() -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="OCR 进程隔离基准(真实服务 + 真实 PaddleOCR)")
    parser.add_argument(
        "--configs",
        default="0,1,2",
        help="要对比的配置,逗号分隔:进程数,或 进程数x线程数(如 0,2,2x2)",
    )
    parser.add_argument("--seconds", type=float, default=15.0, help="每一项持续多少秒")
    parser.add_argument("--max-workers", type=int, default=4, help="服务的 OYE_MAX_WORKERS")
    args = parser.parse_args()
    if importlib.util.find_spec("paddleocr") is None:
        raise SystemExit("没装 OCR 依赖:先运行 uv sync --extra ocr")
    configs = [v.strip() for v in args.configs.split(",") if v.strip()]
    for config in configs:
        try:  # 写错的配置在起服务之前就报出来
            _parse_config(config)
        except ValueError:
            raise SystemExit(
                f"配置 {config!r} 写法不对:应为 进程数 或 进程数x线程数,如 2 或 2x2"
            ) from None

    source = cv2.imread(str(FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    if source is None:
        raise SystemExit("无法读取样例图 game_menu.png")
    fx, fy = SCENE_SIZE[0] / source.shape[1], SCENE_SIZE[1] / source.shape[0]
    scene = cv2.resize(source, SCENE_SIZE, interpolation=cv2.INTER_CUBIC)
    x, y, w, h = (int(v * f) for v, f in zip(MENU_BUTTON, (fx, fy, fx, fy), strict=True))

    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else 0.0
    cores = os.cpu_count() or 1
    print(f"CPU:{_cpu_model() or '未知型号'},逻辑核数 {cores},当前 1 分钟负载 {load:.2f}")
    if load > cores / 4:
        print("  注意:机器现在不闲,下面的数字会偏慢、波动也大,仅供参考")

    # Windows 上服务进程是被强制结束的,它的 OCR 工作进程要过一会儿才退出,期间还占着日志文件:
    # 临时目录删不掉就留给系统清理,不让基准因此报错。
    with tempfile.TemporaryDirectory(prefix="oye_bench_ocr_", ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        cv2.imwrite(str(workdir / "button.png"), scene[y : y + h, x : x + w])
        (workdir / "templates.yaml").write_text(
            "templates:\n  button:\n    path: button.png\n    version: bench\n"
            "    params:\n      threshold: 0.97\n",
            encoding="utf-8",
        )
        (workdir / "models.yaml").write_text("models: {}\n", encoding="utf-8")
        ok, encoded = cv2.imencode(".png", scene)
        if not ok:
            raise SystemExit("场景图编码失败")
        (workdir / "match_body.json").write_text(
            json.dumps(
                {
                    "image": {"base64": base64.b64encode(encoded.tobytes()).decode()},
                    "templates": ["button"],
                }
            ),
            encoding="utf-8",
        )

        results = {config: _measure(config, args, workdir) for config in configs}

    print(f"\n每项持续 {args.seconds:g} 秒;延迟单位 ms,吞吐单位 次/秒")
    print("列:OCR 工作进程数(0 = 在服务进程内);带 x 的是「进程数x每个进程的推理线程数」")
    print(f"{'':<28}" + "".join(f"{config:>10}" for config in configs))
    rows = [
        ("模板匹配单独 中位", "match_alone_p50", ".0f"),
        ("模板匹配单独 P95", "match_alone_p95", ".0f"),
        ("混合时模板匹配 中位", "match_mixed_p50", ".0f"),
        ("混合时模板匹配 P95", "match_mixed_p95", ".0f"),
        ("混合时模板匹配 吞吐", "match_mixed_rps", ".2f"),
        ("混合时 OCR 吞吐", "ocr_mixed_rps", ".2f"),
        ("OCR 1 路 吞吐", "ocr1_rps", ".2f"),
        ("OCR 1 路 中位延迟", "ocr1_p50", ".0f"),
        ("OCR 2 路 吞吐", "ocr2_rps", ".2f"),
        ("OCR 2 路 中位延迟", "ocr2_p50", ".0f"),
        ("OCR 4 路 吞吐", "ocr4_rps", ".2f"),
        ("OCR 4 路 中位延迟", "ocr4_p50", ".0f"),
        ("文字多的图 1 路 中位延迟", "ocr_dense_p50", ".0f"),
        ("首个 OCR 请求 秒", "first_ocr_s", ".1f"),
        ("服务进程内存 MB", "service_mb", ".0f"),
        ("单个 OCR 工作进程内存 MB", "worker_mb", ".0f"),
        ("线程数配置生效(1 是 0 否)", "threads_applied", ".0f"),
    ]
    for label, key, fmt in rows:
        # 中文字符占两格:按显示宽度补齐,列才能对齐。
        pad = 28 - sum(2 if ord(ch) > 127 else 1 for ch in label)
        cells = (
            f"{'-':>10}" if math.isnan(results[c][key]) else f"{results[c][key]:>10{fmt}}"
            for c in configs
        )
        print(label + " " * max(1, pad) + "".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
