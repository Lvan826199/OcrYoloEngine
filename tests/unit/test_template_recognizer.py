"""模板识别器单测:NMS 用真实数据;匹配用真实 TemplateStore + 真实模板 PNG。"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.template import TemplateRecognizer, non_max_suppression
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore


def test_nms_keeps_highest_and_drops_overlap():
    boxes = [
        (10, 10, 50, 50, 0.9),
        (12, 12, 52, 52, 0.7),
        (200, 200, 240, 240, 0.8),
    ]
    kept = non_max_suppression(boxes, iou_threshold=0.4)
    assert len(kept) == 2
    assert kept[0][4] == 0.9
    assert kept[1][4] == 0.8


def test_nms_empty():
    assert non_max_suppression([], iou_threshold=0.4) == []


def _store_with_black_template(name: str = "blk", params: dict | None = None) -> TemplateStore:
    """在临时目录真实写出 10x10 黑块模板 PNG 并注册。"""
    tmp_dir = tempfile.mkdtemp(prefix="ocr_yolo_tmpl_test_")
    path = os.path.join(tmp_dir, f"{name}.png")
    cv2.imwrite(path, np.zeros((10, 10, 3), dtype=np.uint8))
    if params is None:
        params = {"threshold": 0.8}
    return TemplateStore({name: TemplateSpec(name=name, path=path, version="v1", params=params)})


def test_recognizer_finds_template_in_scene():
    scene = np.full((100, 100, 3), 255, dtype=np.uint8)
    scene[40:50, 30:40] = 0
    store = _store_with_black_template("blk")

    rec = TemplateRecognizer(store=store, scales=(1.0,))
    out = rec.infer(scene, InferContext(conf_threshold=0.8, templates=["blk"]))
    assert len(out) == 1
    d = out[0]
    assert d.source == "template"
    assert d.label == "blk"
    assert abs(d.bbox[0] - 30) <= 2 and abs(d.bbox[1] - 40) <= 2
    assert d.confidence >= 0.8


def test_fallback_threshold_has_floor():
    """模板未配 threshold 时,过低的请求阈值要被抬到下限,防止全图逐像素命中。

    真实数据:200 灰度纯色场景 vs 黑色模板,逐像素得分约 0.385——
    高于请求的 0.1、低于下限 0.5,旧实现会全图命中,新实现应一无所获。
    """
    scene = np.full((100, 100, 3), 200, dtype=np.uint8)
    store = _store_with_black_template("blk", params={})
    rec = TemplateRecognizer(store=store, scales=(1.0,))
    out = rec.infer(scene, InferContext(conf_threshold=0.1, templates=["blk"]))
    assert out == []


def test_candidate_count_is_bounded_per_scale():
    """得分普遍高于阈值时,每尺度候选数有 top-K 上限,封顶 NMS 的 O(n²) 开销。

    真实数据:100 灰度纯色场景 vs 黑色模板,逐像素得分约 0.846,
    全图 141x141 ≈ 2 万个候选;有上限后 NMS 输入有界,结果数 ≤ 上限。
    """
    scene = np.full((150, 150, 3), 100, dtype=np.uint8)
    store = _store_with_black_template("blk", params={})
    rec = TemplateRecognizer(store=store, scales=(1.0,))
    started = time.perf_counter()
    out = rec.infer(scene, InferContext(conf_threshold=0.5, templates=["blk"]))
    elapsed = time.perf_counter() - started
    assert len(out) <= 200, "NMS 后结果数不应超过每尺度候选上限"
    assert elapsed < 5, "候选受限后应远快于无界 NMS"


# ---------------------------------------------------------------------------
# 性能优化批次(2026-12-21)新增:向量化 NMS、并行、与 OpenCV 参考实现的结果一致性。
# ---------------------------------------------------------------------------

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _reference_iou(a, b) -> float:
    ax1, ay1, ax2, ay2, _ = a
    bx1, by1, bx2, by2, _ = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)


def _reference_nms(boxes, iou_threshold: float):
    """贪心 NMS 的直白逐对实现(优化前的原始算法),作为向量化版本的对照基准。"""
    kept = []
    for box in sorted(boxes, key=lambda b: b[4], reverse=True):
        if all(_reference_iou(box, k) < iou_threshold for k in kept):
            kept.append(box)
    return kept


def test_nms_vectorized_matches_pairwise_reference():
    """大批量框(含并列得分、密集重叠簇、零面积框):向量化结果与逐对实现逐元素相同。"""
    rng = np.random.default_rng(20261221)
    boxes = []
    for _ in range(40):  # 40 个簇,每簇 20 个抖动框 → 800 个
        cx, cy = rng.uniform(0, 1500), rng.uniform(0, 900)
        w, h = rng.uniform(8, 120), rng.uniform(8, 120)
        for _ in range(20):
            x, y = cx + rng.integers(-15, 16), cy + rng.integers(-15, 16)
            score = float(np.float32(rng.choice([0.91, 0.95, 0.97, rng.uniform(0.5, 1.0)])))
            boxes.append((float(x), float(y), float(x + w), float(y + h), score))
    boxes.append((10.0, 10.0, 10.0, 30.0, 0.99))  # 零面积框
    for threshold in (0.4, 0.5, 0.0, 1.0):
        assert non_max_suppression(boxes, threshold) == _reference_nms(boxes, threshold)


# 真实菜单截图上的裁剪框 (x, y, w, h)。label 是大片平坦的深色条:严格阈值下每尺度仍有
# 数百上千个候选,专门用来压每尺度候选上限(top-K)路径;其余几个是纹理丰富的按钮/标题/文字。
_CROPS = {
    "button": (662, 348, 96, 112),
    "icon": (680, 360, 48, 48),
    "label": (640, 470, 120, 28),
    "title": (420, 60, 220, 60),
    "text": (460, 470, 130, 30),
}


def _game_store(tmp_path: Path, names: list[str], params: dict) -> tuple[TemplateStore, np.ndarray]:
    """从入库的真实游戏菜单截图裁出真实区域,落盘注册为模板。"""
    scene = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert scene is not None
    specs = {}
    for name in names:
        x, y, w, h = _CROPS[name]
        path = tmp_path / f"{name}.png"
        assert cv2.imwrite(str(path), scene[y : y + h, x : x + w])
        specs[name] = TemplateSpec(name=name, path=str(path), version="v1", params=dict(params))
    return TemplateStore(specs), scene


def _as_tuples(dets) -> list[tuple]:
    return [(d.label, tuple(d.bbox), d.confidence) for d in dets]


def test_parallel_and_sequential_results_are_identical(tmp_path):
    """多模板 × 多尺度并行与串行必须给出完全相同的结果(顺序、坐标、置信度逐位相同)。

    覆盖三种候选规模:严格阈值(寥寥数个)、平坦模板(触发每尺度上限)、
    未配阈值走 0.5 下限(几乎全图都是候选)。
    """
    names = ["button", "icon", "label"]
    for params in ({"threshold": 0.97}, {}):
        store, scene = _game_store(tmp_path, names, params)
        rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        ctx = InferContext(conf_threshold=0.25, templates=names)
        sequential = TemplateRecognizer(store=store, max_parallel=1).infer(rgb, ctx)
        parallel = TemplateRecognizer(store=store, max_parallel=4).infer(rgb, ctx)
        assert {d.label for d in sequential} == set(names), "真实截图上三个模板都应有命中"
        assert _as_tuples(parallel) == _as_tuples(sequential)


def _opencv_reference_infer(store, scene_rgb, names, scales, iou_threshold):
    """优化前的原始算法(逐尺度 cv2.matchTemplate + 阈值 + NMS),作为兼容性对照。

    返回 (检出列表, 单尺度最大候选数);后者用于确认对照前提(未触发每尺度候选上限)。
    """
    scene = cv2.cvtColor(scene_rgb, cv2.COLOR_RGB2GRAY)
    out = []
    max_candidates = 0
    for name in names:
        threshold = float(store.spec(name).params["threshold"])
        tmpl = store.get_gray(name)
        boxes = []
        for scale in scales:
            th, tw = int(tmpl.shape[0] * scale), int(tmpl.shape[1] * scale)
            if th < 4 or tw < 4 or th > scene.shape[0] or tw > scene.shape[1]:
                continue
            resized = cv2.resize(tmpl, (tw, th))
            diff = cv2.matchTemplate(scene, resized, cv2.TM_SQDIFF)
            res = 1.0 - diff / ((255.0**2) * resized.size)
            ys, xs = np.where(res >= threshold)
            max_candidates = max(max_candidates, int(xs.size))
            for x, y, score in zip(xs.tolist(), ys.tolist(), res[ys, xs].tolist(), strict=True):
                boxes.append((float(x), float(y), float(x + tw), float(y + th), float(score)))
        out.extend((name, box[:4], box[4]) for box in _reference_nms(boxes, iou_threshold))
    return out, max_candidates


def test_results_identical_to_plain_opencv_reference(tmp_path):
    """真实游戏截图 + 3 个真实模板 + 默认 5 尺度:检出结果(顺序、坐标、置信度)
    与优化前的原始算法逐位相同——并行与候选提取的改写不得改变任何输出。

    选纹理丰富的模板 + 严格阈值:候选不触发每尺度上限,结果唯一确定;
    其中 text 在 1.0 与 1.1 两个尺度都有候选,顺带覆盖跨尺度 NMS。
    """
    names = ["button", "title", "text"]
    store, scene = _game_store(tmp_path, names, {"threshold": 0.97})
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    recognizer = TemplateRecognizer(store=store)
    got = _as_tuples(recognizer.infer(rgb, InferContext(conf_threshold=0.25, templates=names)))
    scales = (0.8, 0.9, 1.0, 1.1, 1.2)
    want, max_candidates = _opencv_reference_infer(store, rgb, names, scales, 0.4)
    assert 0 < max_candidates < 200, "对照前提:候选未触发每尺度上限"
    assert {name for name, _, _ in got} == set(names), "三个模板都应被找回"
    assert got == want


def test_exact_match_confidence_never_exceeds_one(tmp_path):
    names = ["button", "icon", "title"]
    store, scene = _game_store(tmp_path, names, {"threshold": 0.97})
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    dets = TemplateRecognizer(store=store).infer(
        rgb, InferContext(conf_threshold=0.25, templates=names)
    )
    assert dets
    assert all(0.97 <= d.confidence <= 1.0 for d in dets)
    assert max(d.confidence for d in dets) >= 0.999999


def test_unknown_template_fails_before_any_matching():
    """未注册模板应直接报 TEMPLATE_NOT_FOUND(先解析完所有模板规格,再做重计算)。"""
    scene = np.full((60, 60, 3), 255, dtype=np.uint8)
    rec = TemplateRecognizer(store=_store_with_black_template("blk"))
    with pytest.raises(EngineError) as ei:
        rec.infer(scene, InferContext(conf_threshold=0.8, templates=["blk", "missing"]))
    assert ei.value.code is ErrorCode.TEMPLATE_NOT_FOUND


def test_scales_that_do_not_fit_are_skipped():
    """模板与场景同尺寸:放大后的尺度放不下,直接跳过;原尺度仍精确命中。"""
    scene = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert scene is not None
    region = np.ascontiguousarray(scene[340:470, 650:780])  # 130x130 真实截图裁片
    fd, path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    assert cv2.imwrite(path, region)
    spec = TemplateSpec(name="whole", path=path, version="v1", params={"threshold": 0.99})
    rec = TemplateRecognizer(store=TemplateStore({"whole": spec}))
    out = rec.infer(
        cv2.cvtColor(region, cv2.COLOR_BGR2RGB),
        InferContext(conf_threshold=0.25, templates=["whole"]),
    )
    assert [d.bbox for d in out] == [[0.0, 0.0, 130.0, 130.0]]
    assert out[0].confidence >= 0.999999


def test_run_jobs_keeps_order_and_propagates_errors():
    """并行调度(真实线程):结果按任务原顺序返回;任一任务抛错则向上传播,
    之后线程池仍可正常使用。"""
    from ocr_yolo_engine.recognizers.template import _run_jobs

    def slow(i: int):
        def job() -> int:
            time.sleep(0.002 * (7 - i % 7))  # 让完成顺序与提交顺序不同
            return i

        return job

    jobs = [slow(i) for i in range(40)]
    assert _run_jobs(jobs, parallel=6) == list(range(40))
    assert _run_jobs(jobs[:5], parallel=1) == list(range(5))

    executed: list[int] = []

    def tracked(i: int):
        def job() -> int:
            executed.append(i)
            if i == 3:
                raise ValueError("任务 3 失败")
            time.sleep(0.005)
            return i

        return job

    with pytest.raises(ValueError, match="任务 3 失败"):
        _run_jobs([tracked(i) for i in range(200)], parallel=4)
    assert len(executed) < 200, "出错后应停止派发剩余任务"
    # 出错不影响后续调用。
    assert _run_jobs(jobs[:8], parallel=4) == list(range(8))


def test_corrupt_template_error_surfaces_from_parallel_matching(tmp_path):
    """并行匹配中底层 OpenCV 报错(模板与场景位深不一致)必须原样抛出,不能被吞或卡死。"""

    class _BadStore:
        def spec(self, name: str) -> TemplateSpec:
            return TemplateSpec(name=name, path="unused", version="v1", params={})

        def get_gray(self, name: str) -> np.ndarray:
            return np.zeros((16, 16), dtype=np.float64)  # 非 uint8:matchTemplate 会拒绝

    scene = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert scene is not None
    rec = TemplateRecognizer(store=_BadStore(), max_parallel=4)
    with pytest.raises(cv2.error):
        rec.infer(
            cv2.cvtColor(scene, cv2.COLOR_BGR2RGB),
            InferContext(conf_threshold=0.9, templates=["bad"]),
        )


def _enlarged_button_store(tmp_path: Path, params: dict) -> tuple[TemplateStore, np.ndarray]:
    """模板 = 真实按钮裁片放大 1.25 倍(模拟模板截自更高分辨率的设备):
    在真实截图上只有 0.8 尺度能对上(实测得分 0.9995),原尺度对不上(最高 0.9585)。"""
    scene = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert scene is not None
    x, y, w, h = _CROPS["button"]
    enlarged = cv2.resize(scene[y : y + h, x : x + w], (120, 140), interpolation=cv2.INTER_CUBIC)
    path = tmp_path / "enlarged.png"
    assert cv2.imwrite(str(path), enlarged)
    spec = TemplateSpec(name="enlarged", path=str(path), version="v1", params=dict(params))
    return TemplateStore({"enlarged": spec}), scene


def test_template_scales_param_overrides_default_scales(tmp_path):
    """模板 params.scales 覆盖默认五档:只算指定的尺度。"""
    ctx = InferContext(conf_threshold=0.25, templates=["enlarged"])

    def run(params: dict):
        store, scene = _enlarged_button_store(tmp_path, params)
        rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
        return _as_tuples(TemplateRecognizer(store=store).infer(rgb, ctx))

    default = run({"threshold": 0.97})
    assert default and default[0][1] == (662.0, 348.0, 758.0, 460.0), "默认五档应在 0.8 尺度找回"
    assert default[0][2] >= 0.999

    # 只留命中的那一档:结果与默认完全相同,但少算四档。
    assert run({"threshold": 0.97, "scales": [0.8]}) == default
    assert run({"threshold": 0.97, "scales": [0.8, 1.0]}) == default
    # 只留对不上的档:找不到——证明 scales 确实生效而非被忽略。
    assert run({"threshold": 0.97, "scales": [1.0]}) == []
    assert run({"threshold": 0.97, "scales": 1.0}) == []


def test_template_scales_param_invalid_raises(tmp_path):
    store, scene = _enlarged_button_store(tmp_path, {"scales": [0]})
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    with pytest.raises(ValueError):
        TemplateRecognizer(store=store).infer(
            rgb, InferContext(conf_threshold=0.25, templates=["enlarged"])
        )


def test_helper_threads_are_bounded_by_global_memory_budget(monkeypatch):
    """并行帮手按任务的估算内存占用全局额度:额度不够时帮手不接活,任务全由调用线程
    自己干完(最差退回串行,结果与顺序不变);额度充裕时帮手确实参与。真实线程。"""
    import threading

    from ocr_yolo_engine.recognizers import template as tm

    def job() -> str:
        time.sleep(0.01)
        return threading.current_thread().name

    me = threading.current_thread().name
    budget = tm._HelperBudget(limit=100)
    monkeypatch.setattr(tm, "_helper_budget", budget)

    # 每个任务估 60:额度 100 只容得下 1 个帮手 → 至多两个线程在干活。
    names = tm._run_jobs([job] * 12, parallel=6, cost=60)
    assert len(names) == 12
    assert me in names
    assert len(set(names)) <= 2
    assert budget.used == 0

    # 单个任务的估算就超过额度:帮手全部收工,调用线程独自完成。
    assert set(tm._run_jobs([job] * 6, parallel=6, cost=101)) == {me}
    assert budget.used == 0

    # 额度充裕:帮手参与,并行生效。
    monkeypatch.setattr(tm, "_helper_budget", tm._HelperBudget(limit=10_000))
    assert len(set(tm._run_jobs([job] * 12, parallel=6, cost=60))) > 1


def test_helper_budget_is_shared_across_concurrent_requests(monkeypatch):
    """额度是全局的:几个请求同时并行匹配时,帮手线程的总数仍受同一个额度约束
    (并行带来的额外内存不随并发请求数放大)。真实线程。"""
    import threading

    from ocr_yolo_engine.recognizers import template as tm

    budget = tm._HelperBudget(limit=100)
    monkeypatch.setattr(tm, "_helper_budget", budget)
    lock = threading.Lock()
    state = {"helpers": 0, "peak": 0}
    totals: list[int] = []

    def job() -> int:
        helper = threading.current_thread().name.startswith("oye-match")
        if helper:
            with lock:
                state["helpers"] += 1
                state["peak"] = max(state["peak"], state["helpers"])
        time.sleep(0.01)
        if helper:
            with lock:
                state["helpers"] -= 1
        return 1

    def request() -> None:
        totals.append(sum(tm._run_jobs([job] * 16, parallel=4, cost=40)))

    callers = [threading.Thread(target=request) for _ in range(3)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()

    assert totals == [16, 16, 16]
    # 额度 100、每个任务估 40:三个请求合计至多 2 个帮手同时在跑。
    assert 1 <= state["peak"] <= 2
    assert budget.used == 0


def test_helper_budget_released_when_job_fails(monkeypatch):
    """任务抛错时帮手占用的额度必须归还,否则之后的请求会永久退化为串行。"""
    from ocr_yolo_engine.recognizers import template as tm

    budget = tm._HelperBudget(limit=1000)
    monkeypatch.setattr(tm, "_helper_budget", budget)

    def job(i: int):
        def run() -> int:
            time.sleep(0.005)
            if i % 5 == 4:
                raise RuntimeError("匹配失败")
            return i

        return run

    with pytest.raises(RuntimeError, match="匹配失败"):
        tm._run_jobs([job(i) for i in range(40)], parallel=4, cost=100)
    assert budget.used == 0


def test_recognizer_charges_scene_memory_and_survives_exhausted_budget(tmp_path, monkeypatch):
    """真实识别器:帮手按「场景像素数 × 每像素系数」记账;额度耗尽时结果与串行完全相同。"""
    from ocr_yolo_engine.recognizers import template as tm

    names = ["button", "icon", "label"]
    store, scene = _game_store(tmp_path, names, {"threshold": 0.97})
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)
    ctx = InferContext(conf_threshold=0.25, templates=names)
    expected = _as_tuples(TemplateRecognizer(store=store, max_parallel=1).infer(rgb, ctx))
    assert expected

    class RecordingBudget(tm._HelperBudget):
        """直通记录器:只观察真实的记账请求,不改变行为。"""

        def __init__(self, limit: int) -> None:
            super().__init__(limit)
            self.costs: list[int] = []

        def try_acquire(self, cost: int) -> bool:
            self.costs.append(cost)
            return super().try_acquire(cost)

    per_task = scene.shape[0] * scene.shape[1] * tm._TASK_BYTES_PER_PIXEL
    for limit in (0, per_task, per_task * 64):
        budget = RecordingBudget(limit)
        monkeypatch.setattr(tm, "_helper_budget", budget)
        got = TemplateRecognizer(store=store, max_parallel=4).infer(rgb, ctx)
        assert _as_tuples(got) == expected
        assert budget.costs and set(budget.costs) == {per_task}
        assert budget.used == 0
