"""OpenCV 模板匹配识别器:多尺度 + 阈值 + NMS 去重。

匹配核仍是 `cv2.matchTemplate(TM_SQDIFF)`(得分口径不变);本模块在其外围做三件事:
(模板 × 尺度)任务并行、不物化全图得分的候选提取、向量化 NMS。
"""

from __future__ import annotations

import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, TypeVar

import cv2
import numpy as np

from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer
from ocr_yolo_engine.templates.store import TemplateSpec, normalize_scales

Box = tuple[float, float, float, float, float]  # x1,y1,x2,y2,score

# 模板未显式配置 threshold 时的阈值下限:归一化平方差得分普遍偏高,
# 过低的请求阈值会让全图逐像素命中(百万级候选)。显式配置的模板阈值不受此限。
MIN_FALLBACK_THRESHOLD = 0.5
# 每个尺度保留的最高分候选数上限,封顶 NMS 的 O(n²) 开销。
MAX_CANDIDATES_PER_SCALE = 200

# 候选预筛的得分余量:先按略宽的平方差上限筛出候选,再用与历史实现完全相同的
# float32 表达式复核 `得分 >= 阈值`。余量只需盖过 float32 的舍入(约 1e-7)。
_SCORE_SLACK = 4e-7
# top-K 选取前先对平方差图等距抽样估分位数,抽样规模上限(够用即可,越大越慢)。
_SAMPLE_TARGET = 32768
# 框数不超过此值时用逐对 Python 循环(小输入下比 numpy 的调用开销更省),否则向量化。
_NMS_VECTORIZE_MIN = 32
# 单个匹配任务的峰值内存按「场景像素数 × 此系数」估算,取最保守的情形并留余量:
# matchTemplate 走通用路径时内部有两张 float64 积分图,加 DFT 缓冲、float32 结果图与候选掩码。
# 实测(带 IPP 的 x86 构建):模板面积不到场景 2% 时约 5~7 字节/像素,10% 时约 12;
# 超过场景四分之一时 OpenCV 退回通用路径,约 24~26。没有 IPP 的构建预计始终走通用路径。
_TASK_BYTES_PER_PIXEL = 28
# 并行的内存预算,用在两处:一次 infer 的并行度上限(大图自动降并行度),
# 以及所有请求共用的帮手线程额度(并行带来的额外内存有全局上限,不随并发请求数放大)。
_PARALLEL_MEMORY_BUDGET = 768 * 1024 * 1024
# 场景小于此像素数时不值得跨线程(调度开销与计算本身同量级),直接在调用线程里算。
_INLINE_PIXELS = 256 * 256

_EMPTY_INDEX = np.empty(0, dtype=np.intp)
_EMPTY_SCORE = np.empty(0, dtype=np.float32)

T = TypeVar("T")

_pool_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None


class _HelperBudget:
    """并行帮手线程的全局内存额度(进程内所有请求共用)。

    调用线程自己干活不记账(内存占用与不并行时一致);只有额外借来的帮手线程按任务的
    估算内存占用额度。额度不够时帮手直接收工,把活留给调用线程——最差退回串行。
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._used = 0
        self._lock = threading.Lock()

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def try_acquire(self, cost: int) -> bool:
        with self._lock:
            if self._used + cost > self._limit:
                return False
            self._used += cost
            return True

    def release(self, cost: int) -> None:
        with self._lock:
            self._used -= cost


_helper_budget = _HelperBudget(_PARALLEL_MEMORY_BUDGET)


def _cpu_count() -> int:
    # 3.13+ 的 process_cpu_count 尊重 CPU 亲和性(如 docker --cpuset-cpus);旧版本退回总核数。
    counter: Callable[[], int | None] = getattr(os, "process_cpu_count", os.cpu_count)
    return counter() or 1


def default_parallelism() -> int:
    """单次 infer 默认并行度:不超过 8,也不超过可用逻辑核数。"""
    return max(1, min(8, _cpu_count()))


def _match_pool() -> ThreadPoolExecutor:
    """模块级匹配线程池(懒创建,进程内共享):所有识别器实例共用,线程总数有界。

    与推理执行器的线程池分开:匹配任务从不等待池内其他任务,不会互相卡死。
    """
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(
                max_workers=max(1, min(32, _cpu_count())),
                thread_name_prefix="oye-match",
            )
        return _pool


def _run_jobs(jobs: list[Callable[[], T]], parallel: int, cost: int = 0) -> list[T]:
    """按原顺序返回各任务结果;parallel>1 时借匹配线程池并行。

    调用线程自己也参与消化任务:池被其他请求占满时不会空等,最差退化为串行。
    cost 是单个任务的估算内存(字节):每个帮手线程干活期间占用这么多全局额度,
    占不到就不接活。
    """
    if parallel <= 1 or len(jobs) <= 1:
        return [job() for job in jobs]
    results: dict[int, T] = {}
    errors: list[BaseException] = []
    pending = deque(range(len(jobs)))

    def drain() -> None:
        while True:
            try:
                index = pending.popleft()
            except IndexError:
                return
            try:
                results[index] = jobs[index]()
            except BaseException as exc:  # 任一任务失败:清空待办,由调用线程统一抛出
                errors.append(exc)
                pending.clear()
                return

    budget = _helper_budget

    def help_drain() -> None:
        if not budget.try_acquire(cost):
            return
        try:
            drain()
        finally:
            budget.release(cost)

    pool = _match_pool()
    helpers = [pool.submit(help_drain) for _ in range(min(parallel, len(jobs)) - 1)]
    drain()
    for helper in helpers:
        # 还没轮到执行的帮手直接取消(活已被干完);已在跑的等它收尾。
        if not helper.cancel():
            helper.result()
    if errors:
        raise errors[0]
    return [results[i] for i in range(len(jobs))]


class _StoreLike(Protocol):
    def get_gray(self, name: str) -> np.ndarray: ...
    def spec(self, name: str) -> TemplateSpec: ...


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2, _ = a
    bx1, by1, bx2, by2, _ = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def non_max_suppression(boxes: list[Box], iou_threshold: float) -> list[Box]:
    """贪心 NMS:按得分降序(稳定排序,并列保持输入顺序),丢弃与已保留框 IoU >= 阈值者。"""
    if len(boxes) < _NMS_VECTORIZE_MIN:
        ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept: list[Box] = []
        for box in ordered:
            if all(_iou(box, k) < iou_threshold for k in kept):
                kept.append(box)
        return kept

    # 向量化:每保留一个框,一次性算出它与其后所有框的 IoU 并打抑制标记。
    # 运算顺序与 `_iou` 一致(同为 float64),结果与逐对循环逐位相同。
    data = np.asarray(boxes, dtype=np.float64)
    order = np.argsort(-data[:, 4], kind="stable")
    x1, y1, x2, y2 = (data[order, i] for i in range(4))
    areas = (x2 - x1) * (y2 - y1)
    suppressed = np.zeros(len(boxes), dtype=bool)
    kept_index: list[int] = []
    for i in range(len(boxes)):
        if suppressed[i]:
            continue
        kept_index.append(int(order[i]))
        rest = slice(i + 1, None)
        iw = np.maximum(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0.0)
        ih = np.maximum(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0.0)
        inter = iw * ih
        union = areas[rest] + areas[i] - inter
        overlap = np.zeros_like(inter)
        np.divide(inter, union, out=overlap, where=inter > 0)
        suppressed[rest] |= overlap >= iou_threshold
    return [boxes[i] for i in kept_index]


def _smallest_k(flat: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """返回 flat 中最小的 k 个元素的下标(升序);并列时取下标小的。调用方保证达标数 > k。"""
    subset: np.ndarray | None = None
    step = flat.size // _SAMPLE_TARGET
    if step > 1:
        # 先在等距抽样上估一个分位数,把范围从全图缩到几千个元素再精确选。
        # 抽样只影响快慢不影响对错:缩出来的集合不足 k 个就退回全量。
        sample = flat[::step]
        rank = min(sample.size - 1, (4 * k) // step + 16)
        pivot = np.partition(sample, rank)[rank]
        narrowed = np.flatnonzero(flat <= pivot)
        if narrowed.size >= k:
            subset = narrowed
    if subset is None:
        subset = np.flatnonzero(mask)
    values = flat[subset]
    kth = np.partition(values, k - 1)[k - 1]
    below = subset[values < kth]
    ties = subset[values == kth][: k - below.size]
    picked: np.ndarray = np.sort(np.concatenate((below, ties)))
    return picked


def select_candidates(
    ssd: np.ndarray, n_pixels: int, threshold: float, limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """从平方差图提取候选,返回 (xs, ys, scores),按行优先(先 y 后 x)排序。

    - 得分 = 1 - 平方差 / (255² × 模板像素数),与历史实现同一个 float32 表达式;
    - 保留得分 >= threshold 的位置;超过 limit 个时只留平方差最小的 limit 个
      (并列按行优先位置取前者,结果确定);
    - 对外得分截断到 [0, 1]。

    只对候选位置换算得分,不物化整张得分图:严格阈值下候选寥寥,宽松阈值下
    候选可达百万,两种情况都只需对平方差图做一遍比较。
    """
    max_diff = (255.0**2) * n_pixels
    flat = ssd.reshape(-1)
    loose_limit = np.float32(((1.0 - threshold) + _SCORE_SLACK) * max_diff)
    mask = flat <= loose_limit
    count = int(np.count_nonzero(mask))
    if count == 0:
        return _EMPTY_INDEX, _EMPTY_INDEX, _EMPTY_SCORE
    index = _smallest_k(flat, mask, limit) if count > limit else np.flatnonzero(mask)

    scores = 1.0 - flat[index] / max_diff
    passing = scores >= threshold
    if not passing.all():
        index, scores = index[passing], scores[passing]
    clipped: np.ndarray = np.clip(scores, 0.0, 1.0)
    width = ssd.shape[1]
    return index % width, index // width, clipped


def _match_one(
    scene: np.ndarray, tmpl: np.ndarray, size: tuple[int, int], threshold: float
) -> list[Box]:
    """单个(模板, 尺度)的匹配:缩放模板 → 平方差图 → 候选框(行优先顺序)。"""
    tw, th = size
    resized: np.ndarray = cv2.resize(tmpl, (tw, th))
    diff: np.ndarray = cv2.matchTemplate(scene, resized, cv2.TM_SQDIFF)
    xs, ys, scores = select_candidates(diff, resized.size, threshold, MAX_CANDIDATES_PER_SCALE)
    return [
        (float(x), float(y), float(x + tw), float(y + th), float(score))
        for x, y, score in zip(xs.tolist(), ys.tolist(), scores.tolist(), strict=True)
    ]


def _make_job(
    scene: np.ndarray, tmpl: np.ndarray, size: tuple[int, int], threshold: float
) -> Callable[[], list[Box]]:
    return lambda: _match_one(scene, tmpl, size, threshold)


class TemplateRecognizer(Recognizer):
    # 纯 OpenCV 计算,线程安全,无需按模型锁串行。
    requires_serial_inference = False

    def __init__(
        self,
        store: _StoreLike,
        scales: tuple[float, ...] = (0.8, 0.9, 1.0, 1.1, 1.2),
        iou_threshold: float = 0.4,
        max_parallel: int | None = None,
    ) -> None:
        """max_parallel:单次 infer 内(模板 × 尺度)任务的并行度;None/0 = 自动,1 = 串行。"""
        self._store = store
        self._scales = scales
        self._iou = iou_threshold
        self._max_parallel = max_parallel if max_parallel else default_parallelism()

    @property
    def max_parallel(self) -> int:
        """单次 infer 的并行度上限(实际并行度还受任务数、图尺寸与内存预算约束)。"""
        return self._max_parallel

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        scene: np.ndarray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        scene_h, scene_w = scene.shape[:2]

        # 先解析完所有模板(未注册的在这里就报错),再统一做重计算。
        # 每个任务 = 一个(模板, 尺度);task_owner 记录任务属于第几个模板。
        jobs: list[Callable[[], list[Box]]] = []
        task_owner: list[int] = []
        for owner, name in enumerate(ctx.templates):
            spec = self._store.spec(name)
            configured = spec.params.get("threshold")
            threshold = (
                float(configured)
                if configured is not None
                else max(ctx.conf_threshold, MIN_FALLBACK_THRESHOLD)
            )
            # 模板可用 params.scales 覆盖默认尺度:模板与截图同分辨率时只配 [1.0],少算四档。
            configured_scales = spec.params.get("scales")
            scales = (
                self._scales
                if configured_scales is None
                else tuple(normalize_scales(configured_scales))
            )
            tmpl = self._store.get_gray(name)
            for scale in scales:
                th, tw = int(tmpl.shape[0] * scale), int(tmpl.shape[1] * scale)
                if th < 4 or tw < 4 or th > scene_h or tw > scene_w:
                    continue
                jobs.append(_make_job(scene, tmpl, (tw, th), threshold))
                task_owner.append(owner)

        per_template: list[list[Box]] = [[] for _ in ctx.templates]
        scene_pixels = scene_h * scene_w
        outputs = _run_jobs(
            jobs, self._parallelism(scene_pixels), cost=scene_pixels * _TASK_BYTES_PER_PIXEL
        )
        for owner, boxes in zip(task_owner, outputs, strict=True):
            # 同一模板的各尺度候选按尺度顺序拼接,NMS 的并列次序由此确定。
            per_template[owner].extend(boxes)

        results: list[RawDetection] = []
        for name, boxes in zip(ctx.templates, per_template, strict=True):
            for x1, y1, x2, y2, score in non_max_suppression(boxes, self._iou):
                results.append(
                    RawDetection(
                        source="template",
                        label=name,
                        text=None,
                        confidence=score,
                        bbox=[x1, y1, x2, y2],
                    )
                )
        return results

    def _parallelism(self, scene_pixels: int) -> int:
        """本次 infer 的并行度:小图不并行;大图按内存预算收紧。"""
        if scene_pixels < _INLINE_PIXELS:
            return 1
        by_memory = _PARALLEL_MEMORY_BUDGET // (scene_pixels * _TASK_BYTES_PER_PIXEL)
        return max(1, min(self._max_parallel, by_memory))
