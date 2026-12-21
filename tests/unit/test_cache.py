"""结果缓存单元测试:真实 LruResultCache(get/set/LRU 淘汰/clear/ttl 过期)
与 compute_cache_key 的稳定性/区分性。全部真实数据,无 mock。
"""

from __future__ import annotations

import base64
import time

import cv2
import numpy as np

from ocr_yolo_engine.cache import (
    CachedResult,
    LruResultCache,
    NullResultCache,
    compute_cache_key,
)
from ocr_yolo_engine.schemas import ImageInput, MethodResult, RecognizeRequest


def _make_result(n: int = 1) -> CachedResult:
    return CachedResult(
        method_results={"template": MethodResult(elapsed_ms=float(n))},
        image_size=[n, n],
    )


def test_null_cache_is_noop():
    c = NullResultCache()
    c.set("k", _make_result())
    assert c.get("k") is None
    c.clear()  # 不应抛错


def test_lru_get_set_and_miss():
    c = LruResultCache(maxsize=4)
    assert c.get("缺失") is None
    v = _make_result(3)
    c.set("a", v)
    got = c.get("a")
    assert got is not None
    assert got.image_size == [3, 3]


def test_lru_eviction_by_maxsize():
    c = LruResultCache(maxsize=2)
    c.set("a", _make_result(1))
    c.set("b", _make_result(2))
    # 访问 a 使其变为最近使用,接着插 c 应淘汰最久未用的 b。
    assert c.get("a") is not None
    c.set("c", _make_result(3))
    assert c.get("a") is not None
    assert c.get("c") is not None
    assert c.get("b") is None


def test_lru_clear():
    c = LruResultCache(maxsize=2)
    c.set("a", _make_result())
    c.set("b", _make_result())
    c.clear()
    assert c.get("a") is None
    assert c.get("b") is None


def test_lru_does_not_keep_a_result_computed_before_the_last_clear():
    """算结果之前记下「清空过几次」,写入时带上:这期间清空过,说明资产变了,这次写入不算数。"""
    c = LruResultCache(maxsize=4)
    started = c.generation()
    c.clear()  # 结果还在算,资产变了

    c.set("a", _make_result(), generation=started)

    assert c.get("a") is None
    fresh = _make_result(2)
    c.set("a", fresh, generation=c.generation())
    assert c.get("a") is fresh


def test_lru_set_without_a_generation_always_stores():
    c = LruResultCache(maxsize=4)
    c.clear()
    v = _make_result()
    c.set("a", v)
    assert c.get("a") is v


def test_null_cache_has_a_generation_too():
    c = NullResultCache()
    started = c.generation()
    c.clear()
    c.set("k", _make_result(), generation=started)
    assert c.get("k") is None


def test_lru_ttl_expiry():
    # 极小 ttl + 真实 sleep:存入后睡过期窗口,命中视为 miss。
    c = LruResultCache(maxsize=4, ttl_s=1)
    c.set("a", _make_result())
    assert c.get("a") is not None  # 立即取仍在
    time.sleep(1.05)
    assert c.get("a") is None  # 已过期


def _png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _b64_of(img: np.ndarray) -> str:
    return base64.b64encode(_png_bytes(img)).decode()


def test_cache_key_stable_for_same_image_and_params():
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    req = RecognizeRequest(
        image=ImageInput(base64=_b64_of(img)), methods=["template"], templates=["patch"]
    )
    k1 = compute_cache_key(raw, req)
    k2 = compute_cache_key(raw, req)
    assert k1 == k2


def test_cache_key_differs_for_different_params():
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    b64 = _b64_of(img)
    req_a = RecognizeRequest(
        image=ImageInput(base64=b64), methods=["template"], templates=["patch"]
    )
    req_b = RecognizeRequest(
        image=ImageInput(base64=b64), methods=["template"], templates=["other"]
    )
    assert compute_cache_key(raw, req_a) != compute_cache_key(raw, req_b)


def test_cache_key_differs_for_different_image():
    img_a = np.full((20, 20, 3), 100, dtype=np.uint8)
    img_b = np.full((20, 20, 3), 200, dtype=np.uint8)
    req_a = RecognizeRequest(
        image=ImageInput(base64=_b64_of(img_a)), methods=["template"], templates=["patch"]
    )
    req_b = RecognizeRequest(
        image=ImageInput(base64=_b64_of(img_b)), methods=["template"], templates=["patch"]
    )
    assert compute_cache_key(_png_bytes(img_a), req_a) != compute_cache_key(
        _png_bytes(img_b), req_b
    )


def test_cache_key_ignores_cache_mode():
    # cache 模式不应影响键(它决定读写策略,不决定结果)。
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    b64 = _b64_of(img)
    req_auto = RecognizeRequest(
        image=ImageInput(base64=b64), methods=["template"], templates=["patch"], cache="auto"
    )
    req_refresh = RecognizeRequest(
        image=ImageInput(base64=b64), methods=["template"], templates=["patch"], cache="refresh"
    )
    assert compute_cache_key(raw, req_auto) == compute_cache_key(raw, req_refresh)


def test_cache_key_keeps_order_sensitive_params():
    """methods/templates 顺序会影响 priority 短路与响应顺序,缓存键不能排序吞掉差异。"""
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    b64 = _b64_of(img)
    req_template_first = RecognizeRequest(
        image=ImageInput(base64=b64),
        methods=["template", "ocr"],
        templates=["patch", "other"],
        merge="priority",
    )
    req_ocr_first = RecognizeRequest(
        image=ImageInput(base64=b64),
        methods=["ocr", "template"],
        templates=["patch", "other"],
        merge="priority",
    )
    req_template_order_changed = RecognizeRequest(
        image=ImageInput(base64=b64),
        methods=["template", "ocr"],
        templates=["other", "patch"],
        merge="priority",
    )

    assert compute_cache_key(raw, req_template_first) != compute_cache_key(raw, req_ocr_first)
    assert compute_cache_key(raw, req_template_first) != compute_cache_key(
        raw, req_template_order_changed
    )


def test_cache_key_differs_by_class_prompts():
    """同图同模型不同提示词必须不同键,否则开放词汇结果串缓存。"""
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    b64 = _b64_of(img)
    k_kart = compute_cache_key(
        raw,
        RecognizeRequest(
            image=ImageInput(base64=b64), methods=["yolo_world"], model="world", classes=["kart"]
        ),
    )
    k_person = compute_cache_key(
        raw,
        RecognizeRequest(
            image=ImageInput(base64=b64), methods=["yolo_world"], model="world", classes=["person"]
        ),
    )
    k_none = compute_cache_key(
        raw,
        RecognizeRequest(image=ImageInput(base64=b64), methods=["yolo_world"], model="world"),
    )
    assert len({k_kart, k_person, k_none}) == 3


def test_cache_key_preserves_class_order():
    """提示词顺序决定类别下标映射,缓存键必须区分顺序。"""
    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    raw = _png_bytes(img)
    b64 = _b64_of(img)
    k_ab = compute_cache_key(
        raw,
        RecognizeRequest(
            image=ImageInput(base64=b64),
            methods=["yolo_world"],
            model="world",
            classes=["a", "b"],
        ),
    )
    k_ba = compute_cache_key(
        raw,
        RecognizeRequest(
            image=ImageInput(base64=b64),
            methods=["yolo_world"],
            model="world",
            classes=["b", "a"],
        ),
    )
    assert k_ab != k_ba
