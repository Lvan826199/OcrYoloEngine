"""模板匹配候选提取单测:平方差图一律出自真实 cv2.matchTemplate + 真实游戏截图。

对照基准是一份直白的参考实现(整图换算得分 → 阈值 → 稳定排序取前 K),
验证「只看候选、不物化整张得分图」的快速路径与它逐元素一致。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ocr_yolo_engine.recognizers.template import select_candidates

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _menu_gray() -> np.ndarray:
    img = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_GRAYSCALE)
    assert img is not None, "游戏菜单样例图应可读取"
    return img


def _real_ssd(crop: tuple[int, int, int, int]) -> tuple[np.ndarray, int]:
    """真实截图上裁一块当模板,返回 cv2.matchTemplate 的平方差图与模板像素数。"""
    scene = _menu_gray()
    x, y, w, h = crop
    tmpl = np.ascontiguousarray(scene[y : y + h, x : x + w])
    return cv2.matchTemplate(scene, tmpl, cv2.TM_SQDIFF), tmpl.size


def _reference_select(
    ssd: np.ndarray, n_pixels: int, threshold: float, limit: int
) -> tuple[list[int], list[int], list[float]]:
    """直白参考实现:得分达标者中取平方差最小的 limit 个,并列按行优先。"""
    max_diff = 255.0**2 * n_pixels
    flat = ssd.reshape(-1)
    scores = 1.0 - flat / max_diff
    passing = np.flatnonzero(scores >= threshold)
    if passing.size > limit:
        order = np.argsort(flat[passing], kind="stable")[:limit]
        passing = np.sort(passing[order])
    width = ssd.shape[1]
    kept_scores = np.clip(scores[passing], 0.0, 1.0)
    return (passing % width).tolist(), (passing // width).tolist(), kept_scores.tolist()


def test_under_limit_matches_reference_on_real_ssd_map():
    """严格阈值、候选寥寥:位置、顺序(行优先)、得分与参考实现完全一致。"""
    ssd, n_pixels = _real_ssd((662, 348, 96, 112))  # 真实按钮
    for threshold in (0.97, 0.985, 0.999):
        xs, ys, scores = select_candidates(ssd, n_pixels, threshold, limit=200)
        want_xs, want_ys, want_scores = _reference_select(ssd, n_pixels, threshold, 200)
        assert 0 < len(want_xs) < 200
        assert xs.tolist() == want_xs
        assert ys.tolist() == want_ys
        assert scores.tolist() == want_scores
    # 模板出自场景本身:原位必为候选,且得分最高。
    xs, ys, scores = select_candidates(ssd, n_pixels, 0.97, limit=200)
    best = int(np.argmax(scores))
    assert (int(xs[best]), int(ys[best])) == (662, 348)
    assert scores.dtype == np.float32


def test_topk_matches_reference_on_real_ssd_map():
    """候选远超上限(平坦模板、宽松阈值,几十万候选):top-K 与参考实现完全一致。"""
    for crop in ((680, 360, 48, 48), (640, 470, 120, 28)):
        ssd, n_pixels = _real_ssd(crop)
        for threshold in (0.5, 0.9, 0.97):
            xs, ys, scores = select_candidates(ssd, n_pixels, threshold, limit=200)
            want_xs, want_ys, want_scores = _reference_select(ssd, n_pixels, threshold, 200)
            assert xs.tolist() == want_xs
            assert ys.tolist() == want_ys
            assert scores.tolist() == want_scores


def test_topk_small_map_without_sampling():
    """小平方差图(不足以抽样估分位数)同样走得通,结果与参考实现一致。"""
    scene = _menu_gray()
    region = np.ascontiguousarray(scene[340:470, 650:780])  # 130x130
    tmpl = np.ascontiguousarray(region[20:36, 30:46])
    ssd = cv2.matchTemplate(region, tmpl, cv2.TM_SQDIFF)
    xs, ys, scores = select_candidates(ssd, tmpl.size, 0.5, limit=50)
    want_xs, want_ys, want_scores = _reference_select(ssd, tmpl.size, 0.5, 50)
    assert len(want_xs) == 50
    assert xs.tolist() == want_xs
    assert ys.tolist() == want_ys
    assert scores.tolist() == want_scores


def test_empty_when_nothing_passes():
    ssd, n_pixels = _real_ssd((662, 348, 96, 112))
    # 阈值高于满分 1.0:任何位置都达不到,结果必然为空。
    xs, ys, scores = select_candidates(ssd, n_pixels, 1.5, limit=200)
    assert xs.size == 0 and ys.size == 0 and scores.size == 0


def test_ties_resolved_by_position():
    """纯色场景配纯色模板:全图平方差相同(并列),取行优先的前 limit 个——结果确定。"""
    scene = np.full((47, 57), 200, dtype=np.uint8)
    tmpl = np.full((8, 8), 200, dtype=np.uint8)
    ssd = cv2.matchTemplate(scene, tmpl, cv2.TM_SQDIFF)  # 40x50,全 0
    xs, ys, scores = select_candidates(ssd, tmpl.size, 0.5, limit=200)
    assert xs.size == 200
    assert (ys * 50 + xs).tolist() == list(range(200))
    assert np.all(scores == 1.0)


def test_score_clamped_to_unit_interval():
    """浮点舍入可能让命中处的平方差略小于 0;对外得分不应超过 1。"""
    ssd = np.array([[-3.0, 5.0e6]], dtype=np.float32)
    xs, ys, scores = select_candidates(ssd, n_pixels=100, threshold=0.9, limit=200)
    assert xs.tolist() == [0] and ys.tolist() == [0]
    assert scores.tolist() == [1.0]


def test_boundary_candidates_follow_exact_score_predicate():
    """阈值恰好卡在某个真实得分上:预筛放进来的「差一点点」的位置必须被复核剔除,
    最终结果与参考实现(整图换算得分后直接比较)完全一致。"""
    ssd, n_pixels = _real_ssd((680, 360, 48, 48))
    max_diff = 255.0**2 * n_pixels
    values = np.unique(ssd)
    # 找两个相邻且得分差小于预筛余量的真实平方差:v1 恰好达标时 v2 落在余量带内。
    gaps = np.diff(values) / max_diff
    close = np.flatnonzero((gaps > 0) & (gaps < 2e-7))
    assert close.size > 0, "真实平方差图上应存在得分极接近的相邻取值"
    checked = 0
    for i in close[:: max(1, close.size // 25)]:
        threshold = float(np.float32(1.0) - np.float32(values[i]) / np.float32(max_diff))
        xs, ys, scores = select_candidates(ssd, n_pixels, threshold, limit=10**9)
        want_xs, want_ys, want_scores = _reference_select(ssd, n_pixels, threshold, 10**9)
        assert xs.tolist() == want_xs
        assert ys.tolist() == want_ys
        assert scores.tolist() == want_scores
        assert np.all(scores >= np.float32(threshold))
        checked += 1
    assert checked >= 5
