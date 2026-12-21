"""模板匹配基准:改造前的原始算法 vs 当前识别器(串行 / 自动并行),真实样例图实测。

场景取入库的真实游戏截图 `tests/fixtures/game_menu.png`,等比放大到目标分辨率;
模板从放大后的场景上裁出(按钮 / 小图标 / 标题),保证存在真实命中。

用法:
  uv run python scripts/bench_template.py                 # 默认 1920x1080
  uv run python scripts/bench_template.py --size 1080x2400 --rounds 9
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ocr_yolo_engine.console import make_stdout_safe
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.template import TemplateRecognizer, default_parallelism
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore

FIXTURE = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "game_menu.png"
# 原图(1065x594)上的裁剪框 (x, y, w, h),随场景一起等比放大。
CROPS = {
    "button": (662, 348, 96, 112),
    "icon": (680, 360, 48, 48),
    "title": (420, 60, 220, 60),
}
SCALES = (0.8, 0.9, 1.0, 1.1, 1.2)
Box = tuple[float, float, float, float, float]


def _legacy_iou(a: Box, b: Box) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def legacy_infer(store: TemplateStore, image: np.ndarray, names: list[str], conf: float) -> int:
    """改造前的算法原样保留作对照:逐尺度串行 + 整图换算得分 + 纯 Python NMS。返回检出数。"""
    scene = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    total = 0
    for name in names:
        configured = store.spec(name).params.get("threshold")
        threshold = float(configured) if configured is not None else max(conf, 0.5)
        tmpl = store.get_gray(name)
        boxes: list[Box] = []
        for scale in SCALES:
            th, tw = int(tmpl.shape[0] * scale), int(tmpl.shape[1] * scale)
            if th < 4 or tw < 4 or th > scene.shape[0] or tw > scene.shape[1]:
                continue
            resized = cv2.resize(tmpl, (tw, th))
            diff = cv2.matchTemplate(scene, resized, cv2.TM_SQDIFF)
            res = 1.0 - diff / ((255.0**2) * resized.size)
            ys, xs = np.where(res >= threshold)
            scores = res[ys, xs]
            if scores.size > 200:
                top = np.argpartition(scores, -200)[-200:]
                xs, ys, scores = xs[top], ys[top], scores[top]
            for x, y, s in zip(xs.tolist(), ys.tolist(), scores.tolist(), strict=True):
                boxes.append((float(x), float(y), float(x + tw), float(y + th), float(s)))
        kept: list[Box] = []
        for box in sorted(boxes, key=lambda b: b[4], reverse=True):
            if all(_legacy_iou(box, k) < 0.4 for k in kept):
                kept.append(box)
        total += len(kept)
    return total


def _median_ms(fn: Callable[[], object], rounds: int) -> float:
    fn()  # 预热
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - started) * 1000)
    return statistics.median(samples)


def main() -> int:
    make_stdout_safe()
    parser = argparse.ArgumentParser(description="模板匹配基准(真实样例图,前后对比)")
    parser.add_argument("--size", default="1920x1080", help="场景分辨率 宽x高,默认 1920x1080")
    parser.add_argument("--rounds", type=int, default=7, help="每项重复次数,取中位数")
    args = parser.parse_args()
    width, height = (int(v) for v in args.size.lower().split("x"))

    source = cv2.imread(str(FIXTURE), cv2.IMREAD_COLOR)
    if source is None:
        raise SystemExit(f"无法读取样例图:{FIXTURE}")
    fx, fy = width / source.shape[1], height / source.shape[0]
    scene = cv2.resize(source, (width, height), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)

    with tempfile.TemporaryDirectory(prefix="oye_bench_") as tmp:
        paths = {}
        for name, (x, y, w, h) in CROPS.items():
            x0, y0, w0, h0 = int(x * fx), int(y * fy), int(w * fx), int(h * fy)
            paths[name] = str(Path(tmp) / f"{name}.png")
            cv2.imwrite(paths[name], scene[y0 : y0 + h0, x0 : x0 + w0])

        auto = default_parallelism()
        print(f"场景 {width}x{height},默认并行度 {auto},每项 {args.rounds} 次取中位数(ms)")
        print(f"{'场景':<30}{'改造前':>10}{'现:串行':>12}{'现:自动并行':>14}{'提速':>8}")
        cases = (
            ("阈值 0.97,1 模板", {"threshold": 0.97}, ["button"]),
            ("阈值 0.97,3 模板", {"threshold": 0.97}, ["button", "icon", "title"]),
            ("未配阈值(0.5),1 模板", {}, ["button"]),
            ("未配阈值(0.5),3 模板", {}, ["button", "icon", "title"]),
            # 改造前没有 scales 配置(恒为五档);同分辨率场景现在可只算原尺度。
            ("阈值 0.97,1 模板,scales=[1.0]", {"threshold": 0.97, "scales": [1.0]}, ["button"]),
        )
        for label, params, names in cases:
            store = TemplateStore(
                {
                    n: TemplateSpec(name=n, path=paths[n], version="bench", params=dict(params))
                    for n in names
                }
            )
            ctx = InferContext(conf_threshold=0.25, templates=names)
            serial = TemplateRecognizer(store=store, max_parallel=1)
            parallel = TemplateRecognizer(store=store)
            old = _median_ms(lambda s=store, n=names: legacy_infer(s, rgb, n, 0.25), args.rounds)
            new1 = _median_ms(lambda r=serial, c=ctx: r.infer(rgb, c), args.rounds)
            newp = _median_ms(lambda r=parallel, c=ctx: r.infer(rgb, c), args.rounds)
            print(f"{label:<30}{old:>10.1f}{new1:>12.1f}{newp:>14.1f}{old / newp:>7.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
