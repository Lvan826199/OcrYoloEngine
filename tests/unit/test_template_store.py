import cv2
import numpy as np
import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.templates.store import TemplateSpec, TemplateStore


def _write_png(path, w=6, h=6):
    cv2.imwrite(str(path), np.zeros((h, w, 3), dtype=np.uint8))


def test_get_loads_and_caches(tmp_path):
    p = tmp_path / "icon.png"
    _write_png(p)
    specs = {
        "icon": TemplateSpec(name="icon", path=str(p), version="v1", params={"threshold": 0.8})
    }
    store = TemplateStore(specs)
    img1 = store.get_image("icon")
    img2 = store.get_image("icon")
    assert img1 is img2
    assert img1.shape == (6, 6, 3)


def test_get_gray_caches_and_matches_color(tmp_path):
    """灰度图按名缓存(同对象),内容等于彩色图的灰度转换。"""
    p = tmp_path / "icon.png"
    _write_png(p)
    store = TemplateStore({"icon": TemplateSpec(name="icon", path=str(p), version="v1", params={})})
    g1 = store.get_gray("icon")
    g2 = store.get_gray("icon")
    assert g1 is g2
    assert g1.ndim == 2
    expected = cv2.cvtColor(store.get_image("icon"), cv2.COLOR_BGR2GRAY)
    assert np.array_equal(g1, expected)


def test_get_unknown_raises(tmp_path):
    store = TemplateStore({})
    with pytest.raises(EngineError) as ei:
        store.get_image("nope")
    assert ei.value.code is ErrorCode.TEMPLATE_NOT_FOUND


def test_spec_and_versions(tmp_path):
    p = tmp_path / "icon.png"
    _write_png(p)
    specs = {"icon": TemplateSpec(name="icon", path=str(p), version="v3", params={})}
    store = TemplateStore(specs)
    assert store.spec("icon").version == "v3"
    assert store.versions(["icon"]) == {"icon": "v3"}
    assert store.list_templates() == ["icon"]


def test_register_and_unregister_runtime(tmp_path):
    """运行时增删模板:register 后可取图,unregister 清缓存且再取报 404。"""
    p = str(tmp_path / "t.png")
    _write_png(p, w=12, h=12)
    store = TemplateStore({})
    spec = TemplateSpec(name="dyn", path=p, version="v1", params={})

    store.register(spec)
    assert "dyn" in store.list_templates()
    assert store.get_gray("dyn").shape == (12, 12)

    # 同名重注册(新版本)必须失效旧图缓存
    p2 = str(tmp_path / "t2.png")
    _write_png(p2, w=20, h=20)
    store.register(TemplateSpec(name="dyn", path=p2, version="v2", params={}))
    assert store.get_gray("dyn").shape == (20, 20)

    store.unregister("dyn")
    assert "dyn" not in store.list_templates()
    with pytest.raises(EngineError) as exc:
        store.get_image("dyn")
    assert exc.value.code is ErrorCode.TEMPLATE_NOT_FOUND
