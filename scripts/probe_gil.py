"""诊断脚本:识别推理期间,底层库有没有一直占着 GIL。

Python 的线程要轮流拿到 GIL 才能执行。底层库在长时间计算时如果不释放 GIL,同一进程里的
其他请求(模板匹配、健康检查、收发 HTTP)都会跟着卡住——并发线程再多也没用。

做法:后台线程跑真实推理(真实识别器 + 入库的真实截图),主线程每 1 毫秒醒一次,
记录「本该 1 毫秒却实际隔了多久」,把明显超时的间隔累加成「被卡住的时长」。
结论看占比(被卡住的时长 ÷ 推理耗时):接近 0 = 推理期间释放了 GIL;过半 = 推理大部分
时间占着 GIL。不能只看「最长一次停顿」——推理本身很快时(例如 Linux 上一次 OCR 约
180 毫秒),单次停顿不到 100 毫秒,但加起来仍然占了推理时间的近九成。

用法(在仓库根目录;ocr / yolo 需要装对应的可选依赖,没装会跳过):
  uv run python scripts/probe_gil.py                           # 默认测 ocr 与 template
  uv run python scripts/probe_gil.py --methods ocr,yolo,template

说明:yolo 会用 `yolov8n.pt`(本地没有时由 ultralytics 自动下载到当前目录)。
"""

from __future__ import annotations

import argparse
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ocr_yolo_engine.console import make_stdout_safe
from ocr_yolo_engine.errors import EngineError
from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.template import TemplateRecognizer
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_yolo_model
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
# 停顿超过这个值就算「被卡住」(正常的线程切换间隔是 5 毫秒量级)。
STALL_MS = 20.0
# 被卡住的时长占推理耗时的比例:超过 HELD 判定为占着 GIL,低于 FREE 判定为会释放。
HELD_RATIO = 0.5
FREE_RATIO = 0.1


def _measure(work: Callable[[], object]) -> tuple[float, float, float]:
    """后台线程执行 work;返回 (推理墙钟, 主线程最长停顿, 被卡住的累计时长),单位毫秒。"""
    finished = threading.Event()
    wall: list[float] = []

    def runner() -> None:
        started = time.perf_counter()
        try:
            work()
        finally:
            wall.append((time.perf_counter() - started) * 1000)
            finished.set()

    thread = threading.Thread(target=runner)
    gaps: list[float] = []
    thread.start()
    last = time.perf_counter()
    while not finished.is_set():
        time.sleep(0.001)  # 睡眠期间不占 GIL;醒来后要重新拿到 GIL 才能往下走
        now = time.perf_counter()
        gaps.append((now - last) * 1000)
        last = now
    thread.join()
    stalled = sum(gap for gap in gaps if gap > STALL_MS)
    return wall[0], max(gaps, default=0.0), stalled


def verdict(wall_ms: float, stalled_ms: float) -> str:
    """按「被卡住的时长占推理耗时的比例」下结论。"""
    ratio = stalled_ms / wall_ms if wall_ms > 0 else 0.0
    if ratio >= HELD_RATIO:
        return "推理期间大部分时间占着 GIL"
    if ratio <= FREE_RATIO:
        return "推理期间会释放 GIL"
    return "推理期间有一部分时间占着 GIL"


def _load_rgb(name: str) -> np.ndarray:
    bgr = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f"无法读取样例图:{FIXTURES / name}")
    rgb: np.ndarray = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def _ocr_work() -> Callable[[], object]:
    recognizer = OcrRecognizer()
    image = _load_rgb("game_race.jpg")
    ctx = InferContext(conf_threshold=0.5)
    return lambda: recognizer.infer(image, ctx)


def _yolo_work() -> Callable[[], object]:
    registry = ModelRegistry(
        {"yolov8n": ModelSpec(name="yolov8n", path="yolov8n.pt", version="v8n", classes={})},
        loader_fn=load_yolo_model,
        cache_size=1,
    )
    recognizer = YoloRecognizer(registry=registry)
    image = _load_rgb("game_race.jpg")
    ctx = InferContext(conf_threshold=0.25, model="yolov8n")
    return lambda: recognizer.infer(image, ctx)


def _template_work(tmp: str) -> Callable[[], object]:
    menu = cv2.imread(str(FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    if menu is None:
        raise SystemExit(f"无法读取样例图:{FIXTURES / 'game_menu.png'}")
    scene = cv2.resize(menu, (1920, 1080), interpolation=cv2.INTER_CUBIC)
    path = str(Path(tmp) / "button.png")
    cv2.imwrite(path, scene[632:835, 1193:1366])
    store = TemplateStore({"button": TemplateSpec("button", path, "probe", {"threshold": 0.97})})
    # 关掉并行:只看 OpenCV 自己在一次长计算里放不放 GIL。
    recognizer = TemplateRecognizer(store=store, max_parallel=1)
    image: np.ndarray = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    ctx = InferContext(conf_threshold=0.25, templates=["button"])
    return lambda: recognizer.infer(image, ctx)


def main() -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="诊断:识别推理期间是否一直占着 GIL")
    parser.add_argument("--methods", default="ocr,template", help="逗号分隔:ocr / yolo / template")
    parser.add_argument(
        "--rounds", type=int, default=3, help="每种方式测几轮(取被卡住占比最高的一轮)"
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="oye_probe_") as tmp:
        builders: dict[str, Callable[[], Callable[[], object]]] = {
            "ocr": _ocr_work,
            "yolo": _yolo_work,
            "template": lambda: _template_work(tmp),
        }
        for method in [m.strip() for m in args.methods.split(",") if m.strip()]:
            if method not in builders:
                print(f"{method}: 未知方式,跳过")
                continue
            try:
                work = builders[method]()
                work()  # 预热:模型加载、首次推理的一次性开销不计入
            except EngineError as exc:
                print(f"{method}: 跳过({exc.message})")
                continue
            rounds = [_measure(work) for _ in range(args.rounds)]
            wall, longest, stalled = max(rounds, key=lambda item: item[2] / max(item[0], 1e-9))
            share = stalled / wall if wall > 0 else 0.0
            print(
                f"{method}: 单次推理 {wall:.0f} ms;其他线程被卡住累计 {stalled:.0f} ms"
                f"(占 {share:.0%}),最长一次停顿 {longest:.0f} ms → {verdict(wall, stalled)}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
