"""管线测试:真实 TemplateRecognizer + 真实模板图 + 真实场景图,验证真实行为。"""

from __future__ import annotations

import base64
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_yolo_engine import pipeline_runner
from ocr_yolo_engine.cache import LruResultCache
from ocr_yolo_engine.concurrency.executor import InferenceExecutor
from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelRegistry
from ocr_yolo_engine.pipeline_runner import run_recognition
from ocr_yolo_engine.recognizers.template import TemplateRecognizer
from ocr_yolo_engine.recognizers.yolo import load_yolo_model
from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest
from ocr_yolo_engine.service.deps import AppContext
from ocr_yolo_engine.settings import Settings
from tests.conftest import (
    SCENE_H,
    SCENE_W,
    TEMPLATE_NAME,
    TEMPLATE_VERSION,
    build_template_store,
)
from tests.fixtures.factory import make_scene_with_patch, scene_b64


def _ctx(store) -> AppContext:
    settings = Settings(api_keys=[], allowed_path_roots=[])
    return AppContext(
        settings=settings,
        registry=ModelRegistry({}, loader_fn=load_yolo_model, cache_size=1),
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5),
        recognizers={"template": TemplateRecognizer(store=store)},
    )


def test_run_template_returns_finalized_detection():
    """全图无 ROI:bbox 为全图像素坐标,且带 center / 归一化坐标。"""
    store = build_template_store()
    ctx = _ctx(store)
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    resp = run_recognition(ctx, req)
    assert resp.image_size == [SCENE_W, SCENE_H]
    dets = resp.method_results["template"].detections
    assert dets
    d = dets[0]
    assert d.source == "template"
    assert d.label == TEMPLATE_NAME
    # bbox 左上角接近黑块真实位置(±3)。
    assert abs(d.bbox[0] - 30) <= 3
    assert abs(d.bbox[1] - 40) <= 3
    # center 与归一化坐标真实计算。
    assert abs(d.center[0] - 36) <= 3
    assert d.bbox_norm[0] == d.bbox[0] / SCENE_W
    assert d.center_norm[1] == d.center[1] / SCENE_H
    ctx.executor.shutdown()


def test_run_applies_roi_offset():
    """ROI 裁剪后识别器返回的是裁剪图局部坐标,finalize 须加回偏移到全图坐标。"""
    store = build_template_store()
    ctx = _ctx(store)
    # 黑块放在 (50, 30),ROI 框住 (40, 20, 40, 40) 这块区域。
    img = make_scene_with_patch(SCENE_W, SCENE_H, (50, 30, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
        roi={"x": 40, "y": 20, "w": 40, "h": 40},
    )
    resp = run_recognition(ctx, req)
    dets = resp.method_results["template"].detections
    assert dets
    d = dets[0]
    # bbox 已加回偏移,接近全图真实坐标 (50, 30)。
    assert abs(d.bbox[0] - 50) <= 3
    assert abs(d.bbox[1] - 30) <= 3
    ctx.executor.shutdown()


def test_template_versions_in_response():
    """响应里携带真实模板版本号。"""
    store = build_template_store()
    ctx = _ctx(store)
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    resp = run_recognition(ctx, req)
    assert resp.method_results["template"].template_versions == {TEMPLATE_NAME: TEMPLATE_VERSION}
    ctx.executor.shutdown()


def test_conf_threshold_gates_matches():
    """阈值透传的真实行为:高阈值无匹配,低阈值有匹配。

    用浅灰块,使其与纯黑模板的相似度处于中间区间,从而被阈值区分。
    """
    store = build_template_store()
    ctx = _ctx(store)
    # 深灰块(非纯黑):与纯黑模板有中等差异,落在阈值可区分区间。
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12), patch_color=(70, 70, 70))

    high = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
        conf_threshold=0.99,
    )
    low = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
        conf_threshold=0.1,
    )
    # 注:spec.params 里的 threshold 优先于 ctx.conf_threshold;此用例验证识别器
    # 真实阈值门控行为,故临时清空模板自带 threshold,让请求 conf 生效。
    store.spec(TEMPLATE_NAME).params.pop("threshold", None)

    resp_high = run_recognition(ctx, high)
    resp_low = run_recognition(ctx, low)
    assert resp_high.method_results["template"].detections == []
    assert resp_low.method_results["template"].detections
    ctx.executor.shutdown()


def test_registry_backed_recognizer_gets_classes_and_model_version():
    """泛化验证:识别器声明 uses_model_registry 后,锁键用模型名、
    响应回填 spec 版本、InferContext 透传保序 classes——不再依赖方法名硬编码。
    用最小真实识别器捕获 InferContext(不触发权重加载,注册表只查 spec)。
    """
    from ocr_yolo_engine.models.registry import ModelSpec
    from ocr_yolo_engine.recognizers.base import Recognizer

    captured: list[list[str]] = []

    class CaptureWorld(Recognizer):
        requires_serial_inference = False
        uses_model_registry = True

        def infer(self, image, ctx):
            captured.append(list(ctx.classes))
            return []

    store = build_template_store()
    settings = Settings(api_keys=[], allowed_path_roots=[])
    ctx = AppContext(
        settings=settings,
        registry=ModelRegistry(
            {"world": ModelSpec(name="world", path="w.pt", version="v2", kind="yolo_world")},
            loader_fn=load_yolo_model,
            cache_size=1,
        ),
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5),
        recognizers={"yolo_world": CaptureWorld()},
    )
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)),
        methods=["yolo_world"],
        model="world",
        classes=["kart", "coin"],
    )
    resp = run_recognition(ctx, req)
    assert captured == [["kart", "coin"]]
    assert resp.method_results["yolo_world"].model_version == "v2"
    ctx.executor.shutdown()


# ---------------------------------------------------------------------------
# 性能优化批次(2026-12-21):缓存命中免解码、原始字节直传、ROI 先裁后转色。
# ---------------------------------------------------------------------------

_FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


def _cached_ctx(store, **settings_kwargs) -> AppContext:
    """开启真实结果缓存(LRU)的上下文。"""
    settings = Settings(api_keys=[], result_cache_size=8, **settings_kwargs)
    return AppContext(
        settings=settings,
        registry=ModelRegistry({}, loader_fn=load_yolo_model, cache_size=1),
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5),
        recognizers={"template": TemplateRecognizer(store=store)},
        cache=LruResultCache(8),
    )


def _count_calls(monkeypatch, name: str) -> list[object]:
    """直通计数器:包住管线里真实的函数,只记录调用,不改变任何行为。"""
    real = getattr(pipeline_runner, name)
    calls: list[object] = []

    def counting(*args, **kwargs):
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(pipeline_runner, name, counting)
    return calls


def _png_bytes(img: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_cache_hit_skips_image_decoding(monkeypatch):
    """缓存键只依赖原始字节:命中时不应再解码整张图(解码是命中路径上最贵的一步)。"""
    ctx = _cached_ctx(build_template_store())
    decodes = _count_calls(monkeypatch, "decode_image_bytes")
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)), methods=["template"], templates=[TEMPLATE_NAME]
    )
    first = run_recognition(ctx, req)
    assert first.from_cache is False
    assert len(decodes) == 1

    second = run_recognition(ctx, req)
    assert second.from_cache is True
    assert len(decodes) == 1, "命中缓存不应解码图像"
    assert second.image_size == first.image_size == [SCENE_W, SCENE_H]
    assert second.method_results["template"].detections
    assert (
        second.method_results["template"].detections == first.method_results["template"].detections
    )
    ctx.executor.shutdown()


def test_cache_hit_skips_image_decoding_for_path_input(monkeypatch, tmp_path):
    """path 来源同理:命中时只读文件字节算键,不解码。"""
    ctx = _cached_ctx(build_template_store(), allowed_path_roots=[str(tmp_path)])
    decodes = _count_calls(monkeypatch, "decode_image_bytes")
    scene_path = tmp_path / "scene.png"
    scene_path.write_bytes(_png_bytes(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))))
    req = RecognizeRequest(
        image=ImageInput(path=str(scene_path)), methods=["template"], templates=[TEMPLATE_NAME]
    )
    assert run_recognition(ctx, req).from_cache is False
    assert run_recognition(ctx, req).from_cache is True
    assert len(decodes) == 1
    ctx.executor.shutdown()


def test_raw_bytes_input_shares_cache_entry_with_base64(monkeypatch):
    """上传接口直传原始字节:与同图 base64 请求算出同一个缓存键,互相命中。"""
    ctx = _cached_ctx(build_template_store())
    decodes = _count_calls(monkeypatch, "decode_image_bytes")
    raw = _png_bytes(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    via_b64 = RecognizeRequest(
        image=ImageInput(base64=base64.b64encode(raw).decode()),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    # 直传字节时 image 字段只是占位,管线不得读取它。
    placeholder = RecognizeRequest(
        image=ImageInput(base64="!!not-base64!!"), methods=["template"], templates=[TEMPLATE_NAME]
    )
    first = run_recognition(ctx, placeholder, raw_bytes=raw)
    assert first.from_cache is False
    assert first.method_results["template"].detections
    assert run_recognition(ctx, via_b64).from_cache is True
    assert run_recognition(ctx, placeholder, raw_bytes=raw).from_cache is True
    assert len(decodes) == 1
    ctx.executor.shutdown()


def test_cache_disabled_computes_no_key(monkeypatch):
    """缓存关闭(默认)时核心管线零开销:连缓存键(整图哈希)都不计算。"""
    ctx = _ctx(build_template_store())
    hashes = _count_calls(monkeypatch, "compute_cache_key")
    img = make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12))
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(img)), methods=["template"], templates=[TEMPLATE_NAME]
    )
    assert run_recognition(ctx, req).from_cache is False
    assert hashes == []
    ctx.executor.shutdown()


def test_undecodable_and_oversized_inputs_rejected_with_cache_enabled():
    """查缓存提前到解码之前,不得放过坏图与超限图:错误码不变,且不写入缓存。"""
    ctx = _cached_ctx(build_template_store(), max_image_pixels=SCENE_W * SCENE_H - 1)
    garbage = RecognizeRequest(
        image=ImageInput(base64=base64.b64encode(b"definitely not an image").decode()),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    too_many_pixels = RecognizeRequest(
        image=ImageInput(
            base64=scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
        ),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    for _ in range(2):  # 连发两次:第二次也必须报错,而不是命中脏缓存
        with pytest.raises(EngineError) as bad:
            run_recognition(ctx, garbage)
        assert bad.value.code is ErrorCode.INVALID_IMAGE
        with pytest.raises(EngineError) as big:
            run_recognition(ctx, too_many_pixels)
        assert big.value.code is ErrorCode.IMAGE_TOO_LARGE
    ctx.executor.shutdown()


def test_raw_bytes_over_byte_limit_rejected():
    """直传字节同样受字节上限约束(不依赖调用方先行校验)。"""
    store = build_template_store()
    settings = Settings(api_keys=[], max_image_bytes=64)
    ctx = AppContext(
        settings=settings,
        registry=ModelRegistry({}, loader_fn=load_yolo_model, cache_size=1),
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5),
        recognizers={"template": TemplateRecognizer(store=store)},
    )
    req = RecognizeRequest(
        image=ImageInput(base64="placeholder"), methods=["template"], templates=[TEMPLATE_NAME]
    )
    with pytest.raises(EngineError) as exc:
        run_recognition(ctx, req, raw_bytes=b"x" * 1024)
    assert exc.value.code is ErrorCode.IMAGE_TOO_LARGE
    ctx.executor.shutdown()


def test_roi_crop_is_converted_alone_and_pixel_exact():
    """ROI 请求只对裁剪区做通道转换:识别器拿到的是连续内存的 RGB 裁片,
    像素与「整图转 RGB 后再裁」逐位相同(真实游戏截图)。"""
    from ocr_yolo_engine.recognizers.base import Recognizer

    seen: list[np.ndarray] = []

    class CaptureImage(Recognizer):
        requires_serial_inference = False

        def infer(self, image, ctx):
            seen.append(image)
            return []

    scene = cv2.imread(str(_FIXTURES / "game_menu.png"), cv2.IMREAD_COLOR)
    assert scene is not None
    store = build_template_store()
    ctx = AppContext(
        settings=Settings(api_keys=[]),
        registry=ModelRegistry({}, loader_fn=load_yolo_model, cache_size=1),
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=5),
        recognizers={"template": CaptureImage()},
    )
    req = RecognizeRequest(
        image=ImageInput(base64=scene_b64(scene)),
        methods=["template"],
        templates=[TEMPLATE_NAME],
        roi={"x": 600, "y": 300, "w": 223, "h": 161},
    )
    run_recognition(ctx, req)
    assert len(seen) == 1
    got = seen[0]
    want = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)[300:461, 600:823]
    assert got.shape == (161, 223, 3)
    assert got.flags.c_contiguous, "识别器应拿到连续内存的裁片,而非整图的视图"
    assert np.array_equal(got, want)
    ctx.executor.shutdown()
