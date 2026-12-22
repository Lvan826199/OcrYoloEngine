"""真实端到端冒烟测试:真实模型(PaddleOCR / YOLO)+ 真实模板 HTTP 链路。

运行:uv run pytest -m smoke
重依赖缺失时由 importorskip 优雅跳过;模型下载需联网,失败时 skip 并注明原因。
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from ocr_yolo_engine.recognizers.base import InferContext, RawDetection
from ocr_yolo_engine.runtime import preload_package_if_available

pytestmark = pytest.mark.smoke


@pytest.fixture(autouse=True)
def _preload_torch_runtime() -> None:
    """smoke 里会直接 import OCR/YOLO 重依赖,先复用项目运行时预加载保护。"""
    preload_package_if_available("torch")


def test_ocr_real_inference():
    """真实 PaddleOCR:在白底图上写 "HELLO",断言识别到非空文字(内容带容差)。"""
    pytest.importorskip("paddleocr")
    import cv2

    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer

    img = np.full((120, 400, 3), 255, dtype=np.uint8)
    cv2.putText(img, "HELLO", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)

    rec = OcrRecognizer()  # engine=None → 懒加载真实 PaddleOCR
    try:
        out = rec.infer(img, InferContext(conf_threshold=0.0))
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")

    assert isinstance(out, list)
    assert all(isinstance(d, RawDetection) for d in out)
    assert any((d.text or "").strip() for d in out), "应识别到至少一段非空文字"


def test_yolo_real_inference():
    """真实 YOLO:加载 yolov8n.pt,对真实图推理,断言返回规整 RawDetection 列表。"""
    pytest.importorskip("ultralytics")

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_yolo_model

    registry = ModelRegistry(
        {"yolov8n": ModelSpec(name="yolov8n", path="yolov8n.pt", version="v8n", classes={})},
        loader_fn=load_yolo_model,
        cache_size=1,
    )
    rec = YoloRecognizer(registry=registry)
    img = np.zeros((640, 640, 3), dtype=np.uint8)

    try:
        out = rec.infer(img, InferContext(conf_threshold=0.25, model="yolov8n"))
    except Exception as exc:  # noqa: BLE001 - 权重下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 yolov8n 权重:{exc}")

    assert isinstance(out, list)
    for d in out:
        assert isinstance(d, RawDetection)
        assert len(d.bbox) == 4
        assert all(isinstance(v, float) for v in d.bbox)


def test_reload_real_model_http():
    """真实 TestClient + 真实可加载 registry:POST reload 真实加载 yolov8n 权重。"""
    pytest.importorskip("ultralytics")

    from fastapi.testclient import TestClient

    from ocr_yolo_engine.concurrency.executor import InferenceExecutor
    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
    from ocr_yolo_engine.recognizers.template import TemplateRecognizer
    from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_yolo_model
    from ocr_yolo_engine.service.app import create_app
    from ocr_yolo_engine.service.deps import AppContext
    from ocr_yolo_engine.settings import Settings
    from tests.conftest import build_template_store

    settings = Settings(api_keys=[], allowed_path_roots=[])
    # 真实可加载 registry:reload 会触发 load_yolo_model 真实下载/加载权重。
    registry = ModelRegistry(
        {"yolov8n": ModelSpec(name="yolov8n", path="yolov8n.pt", version="v8n", classes={})},
        loader_fn=load_yolo_model,
        cache_size=1,
    )
    store = build_template_store()
    ctx = AppContext(
        settings=settings,
        registry=registry,
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=30),
        recognizers={
            "ocr": OcrRecognizer(settings=settings),
            "yolo": YoloRecognizer(registry=registry),
            "template": TemplateRecognizer(store=store),
        },
    )
    client = TestClient(create_app(ctx=ctx))

    try:
        r = client.post("/v1/models/yolov8n/reload")
    except Exception as exc:  # noqa: BLE001 - 权重下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 yolov8n 权重:{exc}")

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "reloaded"
    assert body["version"] == "v8n"
    # 真实加载成功后,缓存里应含 yolov8n。
    assert "yolov8n" in registry.loaded_names()


def test_recognize_multi_method_merge_concat_real():
    """真实多方法 /v1/recognize:场景含文字 + 黑块,template+ocr,merge=concat。

    断言 merged 同时含模板与 OCR 的检测,且按置信度降序有序。
    """
    pytest.importorskip("paddleocr")

    import cv2

    from tests.conftest import TEMPLATE_NAME, make_client
    from tests.fixtures.factory import make_scene_with_patch, scene_b64

    # 真实场景:白底 + 文字 "HELLO"(供 OCR)+ 12x12 黑块(供模板匹配)。
    img = make_scene_with_patch(400, 160, (300, 120, 12, 12))
    cv2.putText(img, "HELLO", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 4)

    client = make_client()
    try:
        r = client.post(
            "/v1/recognize",
            json={
                "image": {"base64": scene_b64(img)},
                "methods": ["template", "ocr"],
                "templates": [TEMPLATE_NAME],
                "merge": "concat",
            },
        )
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")

    assert r.status_code == 200, r.text
    body = r.json()
    tmpl = body["method_results"]["template"]["detections"]
    ocr = body["method_results"]["ocr"]["detections"]
    assert tmpl, "应检出模板黑块"
    assert ocr, "应识别到文字"
    merged = body["merged"]
    assert merged is not None
    # 合并后应同时包含模板与 OCR 来源的检测。
    sources = {d["source"] for d in merged}
    assert {"template", "ocr"} <= sources
    assert len(merged) == len(tmpl) + len(ocr)
    # 按置信度降序有序。
    confs = [d["confidence"] for d in merged]
    assert confs == sorted(confs, reverse=True)


def _game_fixture(name: str):
    """读入库的真实游戏截图样例(来源/许可见 tests/fixtures/README.md)。"""
    import json
    from pathlib import Path

    import cv2

    fixtures = Path(__file__).resolve().parent.parent / "fixtures"
    with (fixtures / f"{name}.expected.json").open(encoding="utf-8") as f:
        expected = json.load(f)
    img = cv2.imread(str(fixtures / expected["scene"]), cv2.IMREAD_COLOR)
    assert img is not None, f"样例图 {expected['scene']} 应可读取"
    return img, expected


def _to_rgb(bgr):
    import cv2

    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_ocr_game_race_hud_real():
    """真实 PaddleOCR 读真实游戏竞速 HUD:计时器/圈数/赛道名,坐标带容差。"""
    pytest.importorskip("paddleocr")
    import cv2

    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer

    img, expected = _game_fixture("game_race")
    rec = OcrRecognizer()
    try:
        out = rec.infer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), InferContext(conf_threshold=0.5))
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")

    for want in expected["expectations"]["ocr"]:
        hits = [d for d in out if want["text_contains"] in (d.text or "")]
        assert hits, f"应识别到含 '{want['text_contains']}' 的文字,实际:{[d.text for d in out]}"
        d = hits[0]
        cx = (d.bbox[0] + d.bbox[2]) / 2
        cy = (d.bbox[1] + d.bbox[3]) / 2
        tol = want["tolerance_px"]
        assert abs(cx - want["center"][0]) <= tol
        assert abs(cy - want["center"][1]) <= tol


def test_ocr_game_menu_labels_real():
    """真实 PaddleOCR 读真实游戏菜单:按钮文字标签应可识别(供文字定位点击)。"""
    pytest.importorskip("paddleocr")
    import cv2

    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer

    img, _ = _game_fixture("game_menu")
    rec = OcrRecognizer()
    try:
        out = rec.infer(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), InferContext(conf_threshold=0.5))
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")

    texts = [(d.text or "") for d in out]
    for label in ("Story Mode", "Online"):
        assert any(label in t for t in texts), f"菜单标签 '{label}' 应被识别,实际:{texts}"


def test_yolo_game_race_real():
    """真实 yolov8n 看真实游戏画面:应检出赛道旁的站立角色(person),位置带容差。"""
    pytest.importorskip("ultralytics")

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_yolo_model

    img, expected = _game_fixture("game_race")
    want = expected["expectations"]["yolo"][0]
    registry = ModelRegistry(
        {
            want["model"]: ModelSpec(
                name=want["model"],
                path=f"{want['model']}.pt",
                version="v8n",
                classes={0: "person"},
            )
        },
        loader_fn=load_yolo_model,
        cache_size=1,
    )
    rec = YoloRecognizer(registry=registry)
    try:
        # 识别器契约:输入为 RGB(与管线一致),由识别器负责转成模型要的 BGR。
        out = rec.infer(_to_rgb(img), InferContext(conf_threshold=0.25, model=want["model"]))
    except Exception as exc:  # noqa: BLE001 - 权重下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 {want['model']} 权重:{exc}")

    persons = [
        d for d in out if d.label == want["label"] and d.confidence >= want["min_confidence"]
    ]
    assert persons, f"应检出 {want['label']},实际:{[(d.label, d.confidence) for d in out]}"
    tol = want["tolerance_px"]
    best = max(persons, key=lambda d: d.confidence)
    cx = (best.bbox[0] + best.bbox[2]) / 2
    cy = (best.bbox[1] + best.bbox[3]) / 2
    assert abs(cx - want["center"][0]) <= tol
    assert abs(cy - want["center"][1]) <= tol


def test_missing_or_broken_weights_are_reported_clearly_real(tmp_path, monkeypatch, capsys):
    """真实的服务装配 + 真实的 ultralytics:登记的权重文件不存在、或文件不是权重时,
    检测请求得到点名模型与文件的 MODEL_LOAD_FAILED(而不是含糊的「服务内部错误」);
    把真正的权重放到位之后,服务不用重启,下一次请求就能检测。"""
    pytest.importorskip("ultralytics")
    import base64
    import json
    from pathlib import Path

    from fastapi.testclient import TestClient
    from ultralytics import YOLO

    from ocr_yolo_engine import cli
    from ocr_yolo_engine.service.app import create_app
    from ocr_yolo_engine.service.deps import build_context
    from ocr_yolo_engine.settings import Settings

    try:
        real = YOLO("yolov8n.pt")
    except Exception as exc:  # noqa: BLE001 - 权重下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 yolov8n 权重:{exc}")

    gone, broken = tmp_path / "gone.pt", tmp_path / "broken.pt"
    broken.write_bytes(b"this is not a weights file")
    (tmp_path / "models.yaml").write_text(
        "models:\n"
        f"  gone:\n    path: {json.dumps(str(gone))}\n    version: v1\n"
        "    classes:\n      0: person\n"
        f"  broken:\n    path: {json.dumps(str(broken))}\n    version: v1\n",
        encoding="utf-8",
    )
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    ctx = build_context(
        Settings(
            api_keys=[],
            allowed_path_roots=[],
            models_config_path=str(tmp_path / "models.yaml"),
            templates_config_path=str(tmp_path / "templates.yaml"),
            managed_templates_dir=str(tmp_path / "managed"),
        )
    )
    client = TestClient(create_app(ctx=ctx))
    scene = Path(__file__).resolve().parent.parent / "fixtures" / "game_race.jpg"
    image = {"base64": base64.b64encode(scene.read_bytes()).decode()}

    def detect(model: str):
        return client.post("/v1/detect", json={"image": image, "model": model})

    try:
        missing = detect("gone")
        assert missing.status_code == 500, missing.text
        body = missing.json()
        assert body["error_code"] == "MODEL_LOAD_FAILED"
        assert body["message"] == f"模型 gone 的权重文件不存在:{gone}"
        assert body["details"]["model"] == "gone" and body["details"]["reason"]

        unreadable = detect("broken")
        assert unreadable.status_code == 500, unreadable.text
        body = unreadable.json()
        assert body["error_code"] == "MODEL_LOAD_FAILED"
        assert body["message"] == f"模型 broken 的权重文件加载失败:{broken}"
        assert body["details"]["reason"], "要带上训练框架给的原因"

        assert client.post("/v1/models/broken/reload").json()["error_code"] == "MODEL_LOAD_FAILED"

        # 命令行单图识别遇到同样的问题:两行说明,不是一屏调用栈
        monkeypatch.setenv("OYE_MODELS_CONFIG_PATH", str(tmp_path / "models.yaml"))
        monkeypatch.setenv("OYE_TEMPLATES_CONFIG_PATH", str(tmp_path / "templates.yaml"))
        monkeypatch.setenv("OYE_MANAGED_TEMPLATES_DIR", str(tmp_path / "managed"))
        capsys.readouterr()
        assert cli.main(["infer", str(scene), "--methods", "yolo", "--model", "gone"]) == 1
        printed = capsys.readouterr()
        assert printed.out == ""
        lines = printed.err.strip().splitlines()
        assert lines[0] == f"识别失败(MODEL_LOAD_FAILED):模型 gone 的权重文件不存在:{gone}"
        assert len(lines) == 2 and lines[1].startswith("  详情:"), printed.err

        real.save(str(gone))  # 把真正的权重放到登记的位置
        fixed = detect("gone")
        assert fixed.status_code == 200, fixed.text
        result = fixed.json()["method_results"]["yolo"]
        assert result["model_version"] == "v1"
        assert any(d["label"] == "person" for d in result["detections"]), result["detections"]
    finally:
        ctx.close()


def test_template_real_http_e2e():
    """真实 TestClient + 真实模板:无重依赖,完整 HTTP 跑通模板匹配。"""
    from tests.conftest import PATCH_CENTER, SCENE_H, SCENE_W, TEMPLATE_NAME, make_client
    from tests.fixtures.factory import make_scene_with_patch, scene_b64

    client = make_client()
    b64 = scene_b64(make_scene_with_patch(SCENE_W, SCENE_H, (30, 40, 12, 12)))
    r = client.post(
        "/v1/match",
        json={
            "image": {"base64": b64},
            "methods": ["template"],
            "templates": [TEMPLATE_NAME],
        },
    )
    assert r.status_code == 200
    dets = r.json()["method_results"]["template"]["detections"]
    assert dets
    cx, cy = dets[0]["center"]
    assert abs(cx - PATCH_CENTER[0]) <= 3
    assert abs(cy - PATCH_CENTER[1]) <= 3


def test_yolo_world_game_race_real():
    """真实 yolov8s-worldv2 开放词汇检测:传文字提示词,应检出 person,位置带容差。"""
    pytest.importorskip("ultralytics")

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
    from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer

    img, expected = _game_fixture("game_race")
    want = expected["expectations"]["yolo_world"][0]
    registry = ModelRegistry(
        {
            want["model"]: ModelSpec(
                name=want["model"],
                path="yolov8s-worldv2.pt",
                version="v2",
                kind="yolo_world",
            )
        },
        loader_fn=load_model_for_spec,
        cache_size=1,
    )
    rec = YoloWorldRecognizer(registry=registry)
    try:
        out = rec.infer(
            _to_rgb(img),
            InferContext(conf_threshold=0.25, model=want["model"], classes=want["classes"]),
        )
    except Exception as exc:  # noqa: BLE001 - 权重/CLIP 下载失败时优雅跳过
        pytest.skip(f"无法获取 {want['model']} 权重或 CLIP 编码器:{exc}")

    hits = [d for d in out if d.label == want["label"] and d.confidence >= want["min_confidence"]]
    assert hits, f"应检出 {want['label']},实际:{[(d.label, d.confidence) for d in out]}"
    # label 必须出自传入的提示词(而非 COCO 类别表)。
    assert all(d.label in want["classes"] for d in out)
    tol = want["tolerance_px"]
    best = max(hits, key=lambda d: d.confidence)
    cx = (best.bbox[0] + best.bbox[2]) / 2
    cy = (best.bbox[1] + best.bbox[3]) / 2
    assert abs(cx - want["center"][0]) <= tol
    assert abs(cy - want["center"][1]) <= tol


def test_yolo_world_prompt_switch_reuses_the_text_encoder_real(monkeypatch):
    """真实的开放词汇模型来回换提示词:文字编码器只从磁盘加载一次,检出与 ultralytics 公开接口
    逐项一致。

    ultralytics 8.4.251 公开的 `set_classes` 每次都重新加载文字编码器(约 350 MB 的 CLIP),本机实测
    每换一次 3.1 秒;识别器改成直接调内层接口、把编码器留着,0.4 秒。这条用例守两件事:
    - 编码器确实只建了一次——以后升级 ultralytics,内层接口对不上、悄悄退回了慢的公开接口,这里会红;
    - 检出的东西与公开接口一样——照着公开接口做的那三步里少了哪一步,这里会红(只改提示词、
      不重置 predictor 时,检出的是上一组提示词的结果,而且不报错)。
    """
    pytest.importorskip("ultralytics")
    import gc
    import time
    import weakref

    from ultralytics import YOLOWorld
    from ultralytics.nn import text_model

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
    from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer

    # 数一数文字编码器建了几次:原函数照常执行,只是多记一笔
    built: list[tuple] = []
    build = text_model.build_text_model

    def counting(*args, **kwargs):
        built.append(args)
        return build(*args, **kwargs)

    monkeypatch.setattr(text_model, "build_text_model", counting)

    img, _ = _game_fixture("game_race")
    registry = ModelRegistry(
        {
            "world": ModelSpec(
                name="world", path="yolov8s-worldv2.pt", version="v2", kind="yolo_world"
            )
        },
        loader_fn=load_model_for_spec,
        cache_size=1,
    )
    recognizer = YoloWorldRecognizer(registry=registry)
    asked = [["person", "car"], ["kart", "tree"], ["wheel", "road", "sign"], ["person", "car"]]
    ours = []
    took = []
    try:
        for prompts in asked:
            started = time.perf_counter()
            request = InferContext(conf_threshold=0.1, model="world", classes=prompts)
            ours.append(recognizer.infer(_to_rgb(img), request))
            took.append(time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - 权重/CLIP 下载失败时优雅跳过
        pytest.skip(f"无法获取 yolov8s-worldv2 权重或 CLIP 编码器:{exc}")
    print("各次请求用时(秒,第一次含加载权重与文字编码器):", [round(t, 2) for t in took])

    assert len(built) == 1, f"文字编码器建了 {len(built)} 次"

    # 对照:另一个全新的模型对象,每组提示词都走 ultralytics 公开的 set_classes
    reference = YOLOWorld("yolov8s-worldv2.pt")
    for prompts, found in zip(asked, ours, strict=True):
        reference.set_classes(list(prompts))
        boxes = reference.predict(img, conf=0.1, verbose=False)[0].boxes.cpu().numpy()
        expected = sorted(
            (prompts[int(c)], round(float(conf), 3), [round(float(v), 1) for v in box])
            for box, conf, c in zip(boxes.xyxy, boxes.conf, boxes.cls, strict=True)
        )
        got = sorted(
            (d.label, round(d.confidence, 3), [round(float(v), 1) for v in d.bbox]) for d in found
        )
        assert [(label, len(box)) for label, _, box in got] == [
            (label, len(box)) for label, _, box in expected
        ], (prompts, got, expected)
        for (_, got_conf, got_box), (_, want_conf, want_box) in zip(got, expected, strict=True):
            assert abs(got_conf - want_conf) <= 0.002
            assert np.allclose(got_box, want_box, atol=0.5)
    assert any(ours), "对照前提:至少有一组提示词真的检出了东西"
    assert not ours[1] or ours[1] != ours[0], "换了提示词,结果不该原封不动"

    # 留着的编码器跟着模型走:模型卸载之后它也释放(约 0.5 GB),不留在识别器或别的什么地方
    kept = registry.get("world")._oye_text_encoder
    encoder = weakref.ref(kept[0])
    del kept
    registry.unload("world")
    gc.collect()
    assert encoder() is None, "模型卸载之后,文字编码器还被什么东西拿着"


def test_yolo_world_text_encoder_that_cannot_be_loaded_real(tmp_path):
    """不能联网、文字编码器又没下载过的机器上用开放词汇模型(真实服务、真实模型):

    - 启动时预加载点了这个模型:服务不启动,退出码 2,几行说明(改之前是几十行调用栈、退出码 1);
    - 不预加载:请求返回 500 MODEL_LOAD_FAILED,带原因和文件该放的目录(改之前是含糊的 INTERNAL);
    - 把编码器文件拷到它说的那个目录之后,不用重启,下一个请求成功。

    「不能联网」用把服务进程的代理指到一个不通的端口来模拟。服务进程的权重目录经 ultralytics
    自己的设置指到一个空目录——否则它用的是这台机器上早就下载好的那一份,看不到加载不了的情形。
    """
    pytest.importorskip("ultralytics")
    import base64
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    from ultralytics.utils import SETTINGS

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
    from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
    from tests.fixtures.http_service import FIXTURES, ServiceProcess

    # 权重与编码器都要先在这台机器上有一份(没有就在这里下载):服务进程不能联网,下不了
    weights = Path("yolov8s-worldv2.pt").resolve()
    encoder = Path(SETTINGS["weights_dir"]).resolve() / "clip" / "ViT-B-32.pt"
    img, _ = _game_fixture("game_race")
    if not (weights.is_file() and encoder.is_file()):
        spec = ModelSpec(name="world", path=str(weights), version="v2", kind="yolo_world")
        registry = ModelRegistry({"world": spec}, loader_fn=load_model_for_spec, cache_size=1)
        try:
            YoloWorldRecognizer(registry=registry).infer(
                _to_rgb(img), InferContext(conf_threshold=0.25, model="world", classes=["person"])
            )
        except Exception as exc:  # noqa: BLE001 - 权重/CLIP 下载失败时优雅跳过
            pytest.skip(f"无法获取 yolov8s-worldv2 权重或 CLIP 编码器:{exc}")
    assert encoder.is_file(), f"编码器不在预期的位置:{encoder}"

    # 服务进程用一份单独的 ultralytics 设置,权重目录指到空目录
    service_weights = tmp_path / "service weights"
    settings_dir = tmp_path / "ultralytics settings"
    settings_dir.mkdir()
    set_weights_dir = (
        "import sys; from ultralytics import settings as s; s.update(weights_dir=sys.argv[1])"
    )
    configured = subprocess.run(
        [sys.executable, "-c", set_weights_dir, str(service_weights)],
        env=os.environ | {"YOLO_CONFIG_DIR": str(settings_dir)},
        capture_output=True,
        timeout=300,
        check=False,
    )
    assert configured.returncode == 0, configured.stderr.decode("utf-8", "replace")[-1000:]

    (tmp_path / "world_models.yaml").write_text(
        f"models:\n  world:\n    path: {json.dumps(str(weights))}\n    version: v2\n"
        "    kind: yolo_world\n    default_classes: [person, car]\n",
        encoding="utf-8",
    )
    unreachable = "http://127.0.0.1:9"  # 没有东西在听的端口:任何联网都立刻失败
    env = {
        "PYTHONIOENCODING": "utf-8",  # 下面要按原文找说明;Windows 上重定向的输出默认不是 UTF-8
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "world_models.yaml"),
        "YOLO_CONFIG_DIR": str(settings_dir),
        "HTTP_PROXY": unreachable,
        "HTTPS_PROXY": unreachable,
        "ALL_PROXY": unreachable,
    }
    if os.name != "nt":  # 环境变量名区分大小写的系统上,小写的优先
        env |= {"http_proxy": unreachable, "https_proxy": unreachable, "all_proxy": unreachable}
    expected_dir = (service_weights / "clip").resolve()

    # ---- 启动时预加载:起不来,几行说明 ----
    (tmp_path / "preload").mkdir()
    service = ServiceProcess(tmp_path / "preload", env | {"OYE_PRELOAD_MODELS": '["world"]'})
    try:
        code = service.proc.wait(300)
        said = service.log_text()
    finally:
        service.stop()
    assert code == 2, said[-2000:]
    assert "Traceback" not in said, said[-2000:]
    assert "浏览器打开" not in said
    assert "预加载失败,无法启动" in said
    assert "模型 world 加载不了(MODEL_LOAD_FAILED)" in said
    assert "文字编码器" in said and str(expected_dir) in said
    assert "原因:URLError" in said

    # ---- 不预加载:请求得到说得清楚的错误;把文件放到它说的目录,不重启就好 ----
    (tmp_path / "serve").mkdir()
    service = ServiceProcess(tmp_path / "serve", env)
    request = {
        "image": {"base64": base64.b64encode((FIXTURES / "game_race.jpg").read_bytes()).decode()},
        "model": "world",
        "classes": ["person", "car"],
    }
    try:
        service.wait_ready(timeout_s=120)
        status, body = service.request("POST", "/v1/detect/open", request, timeout=120)
        assert (status, body["error_code"]) == (500, "MODEL_LOAD_FAILED"), body
        assert "文字编码器" in body["message"]
        assert body["details"]["method"] == "yolo_world"
        assert body["details"]["reason"].startswith("URLError")
        assert Path(body["details"]["dir"]) == expected_dir

        expected_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(encoder, expected_dir / encoder.name)
        status, body = service.request("POST", "/v1/detect/open", request, timeout=120)
        assert status == 200, body
        labels = [d["label"] for d in body["method_results"]["yolo_world"]["detections"]]
        assert "person" in labels, labels
    finally:
        service.stop()


def test_yolo_world_concurrent_prompts_real():
    """并发不同提示词打同一模型:经执行器模型锁串行,结果不得串味(ADR 0007 守护)。

    线程 A 找 person(图中确实有),线程 B 找 zebra(图中没有);若 set_classes 与
    predict 不在同一把锁内,A 会在 B 的词表下推理而丢失 person。
    """
    pytest.importorskip("ultralytics")

    import base64
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from ocr_yolo_engine.concurrency.executor import InferenceExecutor
    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
    from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
    from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest
    from ocr_yolo_engine.service.deps import AppContext
    from ocr_yolo_engine.settings import Settings
    from tests.conftest import build_template_store

    img, expected = _game_fixture("game_race")
    want = expected["expectations"]["yolo_world"][0]
    registry = ModelRegistry(
        {
            "world": ModelSpec(
                name="world", path="yolov8s-worldv2.pt", version="v2", kind="yolo_world"
            )
        },
        loader_fn=load_model_for_spec,
        cache_size=1,
    )
    store = build_template_store()
    settings = Settings(api_keys=[], allowed_path_roots=[])
    ctx = AppContext(
        settings=settings,
        registry=registry,
        template_store=store,
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=120),
        recognizers={"yolo_world": YoloWorldRecognizer(registry=registry)},
    )
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode()

    def _ask(classes: list[str]):
        req = RecognizeRequest(
            image=ImageInput(base64=b64), methods=["yolo_world"], model="world", classes=classes
        )
        return run_recognition(ctx, req).method_results["yolo_world"].detections

    try:
        # 预热一次(触发权重与 CLIP 下载),失败则跳过。
        _ask(["person"])
    except Exception as exc:  # noqa: BLE001 - 权重/CLIP 下载失败时优雅跳过
        ctx.executor.shutdown()
        pytest.skip(f"无法获取 yolov8s-worldv2 权重或 CLIP 编码器:{exc}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(3):
            fa = pool.submit(_ask, ["person"])
            fb = pool.submit(_ask, ["zebra"])
            person_dets, zebra_dets = fa.result(), fb.result()
            hits = [
                d
                for d in person_dets
                if d.label == "person" and d.confidence >= want["min_confidence"]
            ]
            assert hits, "并发下线程 A 每轮都应检出 person(串味会丢失)"
            zebra_labels_ok = all(d.label == "zebra" for d in zebra_dets)
            assert zebra_labels_ok, "线程 B 的 label 只能来自自己的提示词"
    ctx.executor.shutdown()


def _pipeline_ctx(recognizers, registry=None):
    """最小真实管线上下文:只装被测的真实识别器。"""
    from ocr_yolo_engine.concurrency.executor import InferenceExecutor
    from ocr_yolo_engine.models.registry import ModelRegistry
    from ocr_yolo_engine.recognizers.yolo import load_model_for_spec
    from ocr_yolo_engine.service.deps import AppContext
    from ocr_yolo_engine.settings import Settings
    from tests.conftest import build_template_store

    return AppContext(
        settings=Settings(api_keys=[], allowed_path_roots=[]),
        registry=registry or ModelRegistry({}, loader_fn=load_model_for_spec, cache_size=1),
        template_store=build_template_store(),
        executor=InferenceExecutor(max_workers=2, max_queue=8, timeout_s=120),
        recognizers=recognizers,
    )


def _race_fixture_request(**kwargs):
    """真实游戏截图的原始文件字节 → base64 请求(与线上调用方的用法一致)。"""
    import base64
    from pathlib import Path

    from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest

    path = Path(__file__).resolve().parent.parent / "fixtures" / "game_race.jpg"
    b64 = base64.b64encode(path.read_bytes()).decode()
    return path, RecognizeRequest(image=ImageInput(base64=b64), **kwargs)


def test_yolo_pipeline_matches_native_file_prediction():
    """通道顺序守护:同一张真实截图,服务管线的 YOLO 检出必须与 ultralytics 自己读文件
    推理的结果逐个一致。

    ultralytics 对 ndarray 输入按 BGR 处理;管线内部是 RGB,若识别器不转回 BGR,
    模型看到的是红蓝对调的图——实测本图会从 4 个检出掉到 1 个、框偏移 20 多像素。
    """
    pytest.importorskip("ultralytics")

    from ocr_yolo_engine.models.registry import ModelRegistry, ModelSpec
    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_yolo_model

    registry = ModelRegistry(
        {"yolov8n": ModelSpec(name="yolov8n", path="yolov8n.pt", version="v8n", classes={})},
        loader_fn=load_yolo_model,
        cache_size=1,
    )
    ctx = _pipeline_ctx({"yolo": YoloRecognizer(registry=registry)}, registry)
    path, req = _race_fixture_request(methods=["yolo"], model="yolov8n", conf_threshold=0.25)
    try:
        got = run_recognition(ctx, req).method_results["yolo"].detections
        native = registry.get("yolov8n").predict(str(path), conf=0.25, verbose=False)[0]
    except Exception as exc:  # noqa: BLE001 - 权重下载/联网失败时优雅跳过
        ctx.executor.shutdown()
        pytest.skip(f"无法获取 yolov8n 权重:{exc}")
    ctx.executor.shutdown()

    boxes = native.boxes.cpu().numpy()
    want = sorted(
        zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True),
        key=lambda item: -item[1],
    )
    got = sorted(got, key=lambda d: -d.confidence)
    assert len(want) >= 2, "对照前提:原生推理在这张图上应有多个检出"
    assert len(got) == len(want)
    for det, (cls_idx, conf, xyxy) in zip(got, want, strict=True):
        assert det.label == str(int(cls_idx))
        assert abs(det.confidence - conf) < 1e-4
        assert all(abs(a - b) < 0.5 for a, b in zip(det.bbox, xyxy, strict=True))


def test_ocr_pipeline_matches_native_file_prediction():
    """通道顺序守护:服务管线的 OCR 结果必须与 PaddleOCR 自己读文件识别的结果逐条一致
    (文字、置信度、框)。PaddleOCR 读文件得到的是 BGR,管线必须把同样的 BGR 递给它。"""
    pytest.importorskip("paddleocr")

    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer

    rec = OcrRecognizer()
    ctx = _pipeline_ctx({"ocr": rec})
    path, req = _race_fixture_request(methods=["ocr"], conf_threshold=0.5)
    try:
        got = run_recognition(ctx, req).method_results["ocr"].detections
        native = rec._ensure_engine().ocr(str(path), cls=True)[0] or []
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        ctx.executor.shutdown()
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")
    ctx.executor.shutdown()

    want = [(text, conf, box) for box, (text, conf) in native if conf >= 0.5]
    assert len(want) >= 3, "对照前提:原生识别在这张图上应读出多段文字"
    assert [d.text for d in got] == [text for text, _, _ in want]
    for det, (_, conf, box) in zip(got, want, strict=True):
        assert abs(det.confidence - conf) < 1e-4
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        native_bbox = [min(xs), min(ys), max(xs), max(ys)]
        assert all(abs(a - b) < 0.5 for a, b in zip(det.bbox, native_bbox, strict=True))


def test_ocr_process_isolation_matches_in_process_real():
    """OYE_OCR_WORKERS:真实 PaddleOCR 放进独立工作进程后,结果与在服务进程内推理逐条相同;
    并发请求由多个工作进程分担,每个都得到同样的结果。"""
    pytest.importorskip("paddleocr")
    import threading

    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.recognizers.isolated import ProcessIsolatedRecognizer
    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
    from ocr_yolo_engine.service.deps import build_ocr_recognizer
    from ocr_yolo_engine.settings import Settings

    in_process = _pipeline_ctx({"ocr": OcrRecognizer()})
    host = build_ocr_recognizer(Settings(ocr_workers=2))
    assert isinstance(host, ProcessIsolatedRecognizer)
    isolated = _pipeline_ctx({"ocr": host})
    _, req = _race_fixture_request(methods=["ocr"], conf_threshold=0.5)

    def summarize(ctx):
        detections = run_recognition(ctx, req).method_results["ocr"].detections
        return [(d.text, round(d.confidence, 4), [round(v, 1) for v in d.bbox]) for d in detections]

    try:
        try:
            expected = summarize(in_process)
        except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
            pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")
        assert len(expected) >= 3, "对照前提:这张图上应读出多段文字"

        assert summarize(isolated) == expected

        results: list[object] = []

        def call() -> None:
            try:
                results.append(summarize(isolated))
            except Exception as exc:  # noqa: BLE001 - 线程里的失败带回主线程断言
                results.append(exc)

        threads = [threading.Thread(target=call) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(300)

        assert results == [expected] * 4
        stats = host.stats()
        assert stats["alive"] == 2 and stats["spawned"] == 2, f"应恰好用到两个工作进程:{stats}"
    finally:
        in_process.close()
        isolated.close()
    assert host.stats()["alive"] == 0


def test_two_ocr_workers_starting_cold_together_real(tmp_path):
    """全新的环境(PaddleOCR 的模型还没下载)+ 两个文字识别工作进程,两个请求同时到:都要成功。

    PaddleOCR 下载模型时先写一个固定名字的临时文件,再挪成正式的名字;两个工作进程同时下载,
    后挪的那个报 FileNotFoundError——修复前这里是一个 200、一个
    `500 INTERNAL: ocr 工作进程启动失败:FileNotFoundError …ch_PP-OCRv4_det_infer.tar.tmp`。
    服务进程的家目录指到一个空目录,等于一台从没跑过文字识别的机器。
    """
    pytest.importorskip("paddleocr")
    import base64
    import threading

    from tests.fixtures.http_service import FIXTURES, ServiceProcess

    home = tmp_path / "home"
    home.mkdir()
    service = ServiceProcess(
        tmp_path,
        {
            "HOME": str(home),
            "USERPROFILE": str(home),  # Windows 上「家目录」看的是它
            "OYE_OCR_WORKERS": "2",
            "OYE_REQUEST_TIMEOUT_S": "900",  # 头一个请求要等模型下载完
        },
    )
    image = base64.b64encode((FIXTURES / "game_race.jpg").read_bytes()).decode()
    answers: list[tuple[int, object]] = []

    def ask() -> None:
        answers.append(service.request("POST", "/v1/ocr", {"base64": image}, timeout=900))

    try:
        service.wait_ready()
        threads = [threading.Thread(target=ask) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(900)
    finally:
        service.stop()

    assert len(answers) == 2
    if all(status != 200 and "Download" in str(body) for status, body in answers):
        pytest.skip(f"无法获取 PaddleOCR 模型:{str(answers[0][1])[:300]}")
    assert [status for status, _ in answers] == [200, 200], answers
    texts = [
        [d["text"] for d in body["method_results"]["ocr"]["detections"]]  # type: ignore[index]
        for _, body in answers
    ]
    assert texts[0] == texts[1] and len(texts[0]) >= 3
    assert (home / ".paddleocr").is_dir(), "对照前提:模型确实是这次下载到空的家目录里的"


@pytest.mark.parametrize("ocr_workers", ["0", "1"])
def test_ocr_models_that_cannot_be_loaded_real(tmp_path, ocr_workers):
    """真实 PaddleOCR 的模型加载不了时,答复是 MODEL_LOAD_FAILED 加一句原因,不是含糊的
    「服务内部错误」;文字识别在服务进程内(0)和在工作进程里(1)都一样。原因消除之后不用重启。

    最常见的原因是离线环境下模型下载不下来;这里用一个不用断网就能稳定复现的办法——家目录下的
    `.paddleocr` 是个文件,PaddleOCR 连模型目录都建不出来。
    """
    pytest.importorskip("paddleocr")
    import base64
    import shutil
    from pathlib import Path

    from tests.fixtures.http_service import FIXTURES, ServiceProcess

    home = tmp_path / "home"
    home.mkdir()
    (home / ".paddleocr").write_text("not a directory", encoding="utf-8")
    service = ServiceProcess(
        tmp_path,
        {
            "HOME": str(home),
            "USERPROFILE": str(home),  # Windows 上「家目录」看的是它
            "OYE_OCR_WORKERS": ocr_workers,
            "OYE_REQUEST_TIMEOUT_S": "900",
        },
    )
    image = base64.b64encode((FIXTURES / "game_race.jpg").read_bytes()).decode()
    try:
        service.wait_ready()
        status, body = service.request("POST", "/v1/ocr", {"base64": image})

        assert status == 500 and body["error_code"] == "MODEL_LOAD_FAILED", body
        assert "文字识别" in body["message"]
        assert body["details"]["method"] == "ocr" and body["details"]["reason"], body

        # 原因消除:把挡路的文件拿掉。本机已经下载过模型的话拷过来(离线环境的做法),没有就让它自己下。
        (home / ".paddleocr").unlink()
        downloaded = Path.home() / ".paddleocr"
        copied = downloaded.is_dir()
        if copied:
            shutil.copytree(downloaded, home / ".paddleocr")
        attempts_before = service.log_text().count("download https")
        status, body = service.request("POST", "/v1/ocr", {"base64": image}, timeout=900)
        if status != 200 and "Download" in str(body):
            pytest.skip(f"无法获取 PaddleOCR 模型:{str(body)[:300]}")

        assert status == 200, body
        assert len(body["method_results"]["ocr"]["detections"]) >= 3
        if copied:  # 模型目录是拷过来的:这一次不该再去下载
            assert service.log_text().count("download https") == attempts_before
    finally:
        service.stop()


@pytest.mark.parametrize("ocr_workers", ["0", "2"])
def test_serve_preloads_real_models_before_listening(tmp_path, ocr_workers):
    """配了预加载(OYE_PRELOAD_OCR / OYE_PRELOAD_MODELS):服务在打开端口之前,把真实的文字识别
    引擎和点了名的 YOLO 模型加载好;端口一通,头一个请求不用再等加载。

    文字识别在服务进程内(0)的那一组,服务进程的家目录指到一个空目录——等于一台从没跑过文字
    识别的机器:不预加载时头一个文字识别请求要先下载模型,本机实测 38~48 秒,超过默认的 30 秒
    超时,得到的是 504。预加载把下载挪到了启动阶段,所以这里不调超时,头一个请求就要成功。
    """
    pytest.importorskip("paddleocr")
    pytest.importorskip("ultralytics")
    import base64
    import json
    from pathlib import Path

    from tests.fixtures.http_service import FIXTURES, ServiceProcess

    # 两个模型:yolov8n 点名预加载;spare 只登记、不预加载(它的权重文件并不存在)
    weights = Path("yolov8n.pt").resolve()  # 与别的冒烟用例用同一份;不在的话加载时自动下载
    (tmp_path / "preload_models.yaml").write_text(
        f"models:\n  yolov8n:\n    path: {json.dumps(str(weights))}\n    version: v8n\n"
        "  spare:\n    path: never-loaded.pt\n    version: v1\n",
        encoding="utf-8",
    )
    env = {
        "PYTHONIOENCODING": "utf-8",  # 下面要按原文找启动提示;Windows 上重定向的输出默认不是 UTF-8
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "preload_models.yaml"),
        "OYE_PRELOAD_OCR": "true",
        "OYE_PRELOAD_MODELS": '["yolov8n"]',
        "OYE_OCR_WORKERS": ocr_workers,
    }
    home = tmp_path / "home"
    if ocr_workers == "0":
        home.mkdir()
        env |= {"HOME": str(home), "USERPROFILE": str(home)}  # Windows 上「家目录」看的是后者
    service = ServiceProcess(tmp_path, env)
    image = base64.b64encode((FIXTURES / "game_race.jpg").read_bytes()).decode()
    try:
        try:
            service.wait_ready(timeout_s=900)  # 预加载期间端口不通;全新的家目录还要先下载模型
        except AssertionError:
            log = service.log_text()
            if "预加载失败" in log and "ownload" in log:
                pytest.skip(f"无法获取模型:{log[-400:]}")
            raise

        # ---- 一个识别请求都还没发:该加载的已经加载好了 ----
        said = service.log_text()
        steps = [
            "预加载文字识别(OCR)……",
            "文字识别(OCR)已就绪",
            "预加载模型 yolov8n……",
            "模型 yolov8n 已就绪",
            "浏览器打开",
        ]
        positions = [said.find(step) for step in steps]
        assert -1 not in positions and positions == sorted(positions), said[-2000:]
        _, unloaded = service.request("POST", "/v1/models/spare/unload")  # 顺带看内存里有哪些模型
        assert unloaded["loaded"] == ["yolov8n"]
        if ocr_workers == "0":
            assert list((home / ".paddleocr").rglob("*.pdmodel")), "模型应当已经下载到空的家目录里"
        else:
            _, metrics_text = _get_text(service, "/metrics")
            started = 'oye_worker_events_total{recognizer="ocr",event="started"} 2'
            assert started in metrics_text, metrics_text
            assert "(2 个工作进程)" in said

        # ---- 头一个请求:用的是默认的 30 秒超时 ----
        status, body = service.request("POST", "/v1/ocr", {"base64": image})
        assert status == 200, body
        assert len(body["method_results"]["ocr"]["detections"]) >= 3
        status, body = service.request(
            "POST", "/v1/detect", {"image": {"base64": image}, "model": "yolov8n"}
        )
        assert status == 200, body
        assert body["method_results"]["yolo"]["model_version"] == "v8n"
        if ocr_workers == "2":  # 请求用的是预先拉起的工作进程,没有再起
            _, metrics_text = _get_text(service, "/metrics")
            assert started in metrics_text, metrics_text
    finally:
        service.stop()


def _get_text(service, path: str) -> tuple[int, str]:
    """取一个不是 JSON 的接口(如 /metrics)的原文。"""
    import urllib.request

    with urllib.request.urlopen(service.base + path, timeout=30) as response:
        return response.status, response.read().decode("utf-8")


# 在全新的进程里跑 OCR 工作进程的识别器工厂(与真实的工作进程一样,不带别的进程已加载的库),
# 把结论以一行 JSON 打到标准输出(json.dumps 默认转义非 ASCII,不受输出编码影响)。
_OCR_FACTORY_PROBE = """
import json
import sys

import cv2

from ocr_yolo_engine.recognizers.base import InferContext
from ocr_yolo_engine.recognizers.ocr import _self_check_image, build_ocr_recognizer

recognizer = build_ocr_recognizer(device="cpu", cpu_threads=int(sys.argv[1]))
torch_loaded = "torch" in sys.modules
image = cv2.cvtColor(cv2.imread(sys.argv[2], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
ctx = InferContext(conf_threshold=0.5)
import paddle

report = {
    "applied": recognizer.cpu_threads_applied,
    "supported": hasattr(paddle.inference.Config, "set_mkldnn_cache_capacity"),
    "torch_loaded_by_factory": torch_loaded,
    "detections": [[d.text, d.confidence, d.bbox] for d in recognizer.infer(image, ctx)],
    "self_check_texts": [d.text for d in recognizer.infer(_self_check_image(), ctx)],
}
print("RESULT " + json.dumps(report))
"""


def _run_ocr_factory_probe(tmp_path, cpu_threads: int) -> dict:
    import json
    import subprocess
    import sys

    path, _ = _race_fixture_request(methods=["ocr"])
    done = subprocess.run(
        [sys.executable, "-c", _OCR_FACTORY_PROBE, str(cpu_threads), str(path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=900,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("RESULT ")]
    assert done.returncode == 0 and lines, f"工厂进程失败:\n{done.stderr[-3000:]}"
    return json.loads(lines[-1][len("RESULT ") :])


def test_ocr_worker_threads_real(tmp_path):
    """OYE_OCR_WORKER_THREADS:OCR 工作进程按线程数配置加载真实 PaddleOCR。

    - 不配(0):加载顺序与服务进程内相同(装了 torch 就先加载它);
    - 配 2:Linux 的 paddle 上必须真的生效;不支持的 paddle 构建(如 macOS 的 2.6.2)自动回退。

    两种情况下识别结果都与不配时一致(允许浮点误差);自检用的小图能读出文字,说明自检
    确实把检测、识别模型都跑到了。
    """
    pytest.importorskip("paddleocr")
    import importlib.util
    import sys

    from ocr_yolo_engine.recognizers.ocr import OcrRecognizer, _self_check_image

    try:  # 先在本进程确认模型拿得到:拿不到就跳过,后面子进程里的失败才能算真失败
        OcrRecognizer().infer(_self_check_image(), InferContext(conf_threshold=0.5))
    except Exception as exc:  # noqa: BLE001 - 模型下载/联网失败时优雅跳过
        pytest.skip(f"无法获取 PaddleOCR 模型:{exc}")

    default = _run_ocr_factory_probe(tmp_path, 0)
    tuned = _run_ocr_factory_probe(tmp_path, 2)

    assert default["applied"] == 0
    assert default["torch_loaded_by_factory"] == (importlib.util.find_spec("torch") is not None)
    assert len(default["detections"]) >= 3, "对照前提:这张图上应读出多段文字"
    assert any(text.strip() for text in default["self_check_texts"]), "自检图应能读出文字"

    if sys.platform.startswith("linux"):
        assert tuned["supported"], "Linux 的 paddle 应带线程数配置所需的接口"
    assert tuned["applied"] == (2 if tuned["supported"] else 0), tuned
    assert [d[0] for d in tuned["detections"]] == [d[0] for d in default["detections"]]
    for (_, conf, bbox), (_, want_conf, want_bbox) in zip(
        tuned["detections"], default["detections"], strict=True
    ):
        assert abs(conf - want_conf) < 1e-3
        assert all(abs(a - b) < 1.0 for a, b in zip(bbox, want_bbox, strict=True))
    assert tuned["self_check_texts"] == default["self_check_texts"]


@pytest.mark.parametrize("ocr_workers", ["0", "1"])
def test_service_logs_survive_real_ocr_load(tmp_path, ocr_workers):
    """真实服务进程 + 真实 PaddleOCR:加载 paddle 之后,服务自己的 INFO 日志还在。

    paddlepaddle 2.6(Windows 的锁定版本)在导入时把根日志器的级别改成 WARNING。OCR 在服务
    进程内(0)时,受影响的是访问日志——OCR 请求本身和之后的请求都必须有记录;OCR 在工作进程里
    (1,并配了 2 个推理线程)时,工作进程加载引擎后打的结论(线程数配置生效还是回退)必须能在
    服务日志里看到。

    反过来,PaddleOCR 自己的调试输出(加载时一行参数、每次识别三行各阶段耗时)不该出现在
    服务的输出里:它们不是 JSON,每个文字识别请求三行。
    """
    pytest.importorskip("paddleocr")
    import base64
    import sys

    from tests.fixtures.http_service import FIXTURES, ServiceProcess

    service = ServiceProcess(
        tmp_path, {"OYE_OCR_WORKERS": ocr_workers, "OYE_OCR_WORKER_THREADS": "2"}
    )
    image = base64.b64encode((FIXTURES / "game_race.jpg").read_bytes()).decode()
    try:
        service.wait_ready()
        assert service.request("GET", "/ready")[0] == 200
        status, body = service.request("POST", "/v1/ocr", {"base64": image})
        if status != 200:
            pytest.skip(f"无法获取 PaddleOCR 模型:{str(body)[:300]}")
        assert len(body["method_results"]["ocr"]["detections"]) >= 3
        assert service.request("GET", "/ready")[0] == 200
    finally:
        service.stop()

    assert service.access_log() == [("/ready", 200), ("/v1/ocr", 200), ("/ready", 200)]
    chatter = [line for line in service.log_text().splitlines() if "ppocr DEBUG" in line]
    assert chatter == [], f"PaddleOCR 的调试输出混进了服务日志:{chatter[:3]}"

    engine_log = [
        (record["level"], record["message"])
        for record in service.log_records()
        if record.get("logger") == "ocr_yolo_engine.recognizers.ocr"
    ]
    applied = [m for level, m in engine_log if level == "INFO" and "已配置为 2" in m]
    fell_back = [m for level, m in engine_log if level == "WARNING" and "已回退到默认配置" in m]
    if ocr_workers == "0":
        assert not applied and not fell_back, "线程数配置只对 OCR 工作进程有效"
    else:
        assert len(applied) + len(fell_back) == 1, f"应恰有一条线程数配置的结论:{engine_log}"
        if sys.platform.startswith("linux"):
            assert applied, f"Linux 上线程数配置应生效:{engine_log}"


@pytest.mark.parametrize("ocr_workers", ["0", "1"])
def test_mcp_stdio_with_real_ocr_keeps_stdout_protocol_only(tmp_path, ocr_workers):
    """真实 `ocr-yolo mcp` 进程 + 真实 PaddleOCR:OCR 在服务进程内(0)或独立工作进程里(1),
    stdout 上都只有协议消息——PaddleOCR 自己的日志不能混进协议通道。"""
    pytest.importorskip("paddleocr")
    import json

    from tests.fixtures.mcp_stdio import FIXTURES, StdioMcpProcess

    process = StdioMcpProcess(tmp_path, {"OYE_OCR_WORKERS": ocr_workers})
    try:
        process.initialize()
        texts: list[list[str]] = []
        for message_id in (2, 3):
            result = process.call_tool(
                message_id, "ocr", {"image_path": str(FIXTURES / "game_race.jpg")}
            )
            if result.get("isError"):
                pytest.skip(f"无法获取 PaddleOCR 模型:{result['content'][0]['text'][:300]}")
            body = json.loads(result["content"][0]["text"])
            texts.append([d["text"] for d in body["method_results"]["ocr"]["detections"]])
        assert process.close() == 0
    finally:
        if process.proc.poll() is None:
            process.proc.kill()
            process.proc.wait(10)

    assert len(texts[0]) >= 3 and texts[0] == texts[1]
    assert process.not_protocol == []


def test_cli_infer_with_real_ocr_prints_only_the_result(tmp_path):
    """真实 `ocr-yolo infer` 进程 + 真实 PaddleOCR:标准输出只有结果这一份 JSON。

    PaddleOCR 加载时往标准输出打一行参数、每次识别打三行耗时,第一次使用还有下载模型的提示;
    混在结果前面的话,`ocr-yolo infer ... | jq`、`json.loads(标准输出)` 这类用法全都读不了。
    """
    pytest.importorskip("paddleocr")
    import json
    import os
    import subprocess
    import sys

    from tests.fixtures.http_service import FIXTURES

    root = FIXTURES.parents[1]
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
        "PYTHONIOENCODING": "utf-8",
        "OYE_TEMPLATES_CONFIG_PATH": str(tmp_path / "templates.yaml"),
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "models.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(tmp_path / "managed"),
    }

    done = subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "infer"]
        + [str(FIXTURES / "game_race.jpg"), "--methods", "ocr"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=tmp_path,
        timeout=900,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    if done.returncode == 1 and "识别失败" in done.stderr:
        pytest.skip(f"无法获取 PaddleOCR 模型:{done.stderr[:300]}")
    assert done.returncode == 0, done.stderr[-2000:]
    body = json.loads(done.stdout)  # 混进任何别的内容,这里就解析不了
    assert len(body["method_results"]["ocr"]["detections"]) >= 3
    assert "ppocr" not in done.stdout


def test_cli_infer_error_after_loading_real_ultralytics_keeps_the_encoding(tmp_path):
    """真实 `ocr-yolo infer` 进程 + 真实的 ultralytics:权重文件不存在的报错,是在 ultralytics 被导入
    之后打印的。Windows 上它一被导入就把输出改成 UTF-8;报错的编码不能因此被换掉。

    让输出编码容不下中文(与英文 Windows 上把输出重定向到文件相同):报错应当是 \\uXXXX 转义。
    其他系统上 ultralytics 不改编码,这条用例在那里只是照常通过。
    """
    pytest.importorskip("ultralytics")
    import os
    import subprocess
    import sys

    from tests.fixtures.http_service import FIXTURES

    root = FIXTURES.parents[1]
    (tmp_path / "templates.yaml").write_text("templates: {}\n", encoding="utf-8")
    (tmp_path / "models.yaml").write_text(
        "models:\n  gone:\n    path: gone.pt\n    version: v1\n", encoding="utf-8"
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(root / "src"), str(root), os.environ.get("PYTHONPATH", "")]
        ),
        "PYTHONIOENCODING": "ascii",
        "OYE_TEMPLATES_CONFIG_PATH": str(tmp_path / "templates.yaml"),
        "OYE_MODELS_CONFIG_PATH": str(tmp_path / "models.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(tmp_path / "managed"),
    }

    done = subprocess.run(
        [sys.executable, "-m", "ocr_yolo_engine.cli", "infer"]
        + [str(FIXTURES / "game_race.jpg"), "--methods", "yolo", "--model", "gone"],
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=900,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    assert done.returncode == 1, done.stderr[-2000:]
    assert done.stdout == b""
    expected = "识别失败".encode("unicode_escape") + b"(MODEL_LOAD_FAILED)"
    assert any(line.startswith(expected) for line in done.stderr.splitlines()), done.stderr[-2000:]
    assert "识别失败".encode() not in done.stderr
