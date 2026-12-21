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


# ---------------------------------------------------------------------------
# 模板 params.scales 规范化(性能优化批次 2026-12-21)
# ---------------------------------------------------------------------------


def test_normalize_scales_accepts_list_and_single_number():
    from ocr_yolo_engine.templates.store import normalize_scales

    assert normalize_scales([1.0]) == [1.0]
    assert normalize_scales([0.9, 1, 1.1]) == [0.9, 1.0, 1.1]
    assert normalize_scales(1) == [1.0]  # yaml 里写成 `scales: 1.0` 也认
    assert normalize_scales((0.5, 2)) == [0.5, 2.0]
    # 重复项去重但保持首次出现的顺序(顺序影响并列时的去重次序)。
    assert normalize_scales([1.0, 0.9, 1.0]) == [1.0, 0.9]
    assert all(isinstance(v, float) for v in normalize_scales([1, 2]))


@pytest.mark.parametrize(
    "bad",
    [
        [],
        "1.0",
        ["1.0"],
        [0],
        [-1.0],
        [10.5],
        [float("nan")],
        [float("inf")],
        [True],
        True,
        None,
        [[1.0]],
        {"a": 1},
        [0.1 * i for i in range(1, 18)],  # 17 档,超过上限
    ],
)
def test_normalize_scales_rejects_invalid(bad):
    from ocr_yolo_engine.templates.store import normalize_scales

    with pytest.raises(ValueError):
        normalize_scales(bad)


def test_threshold_is_normalized_to_a_number():
    """threshold 是「匹配得分达到多少才算找到」:0 到 1 之间的数。yaml 里加了引号的数字也认。"""
    from ocr_yolo_engine.templates.store import normalize_template_params

    assert normalize_template_params({"threshold": 0.9}) == {"threshold": 0.9}
    assert normalize_template_params({"threshold": 1}) == {"threshold": 1.0}
    assert normalize_template_params({"threshold": 0}) == {"threshold": 0.0}
    assert normalize_template_params({"threshold": "0.85"}) == {"threshold": 0.85}
    assert normalize_template_params({"threshold": None}) == {}  # 写了空值等同于没配
    assert normalize_template_params(None) == {}
    assert isinstance(normalize_template_params({"threshold": 1})["threshold"], float)


@pytest.mark.parametrize("bad", ["高", 1.5, -0.2, True, [0.9], {"v": 0.9}, float("nan"), "", "1e9"])
def test_threshold_out_of_range_or_not_a_number_is_rejected(bad):
    """写错的 threshold 以前照单全收:非数字的让每一次匹配请求都返回 500,
    超出范围的悄悄变成「永远找不到」(1.5)或「到处都是」(-0.2)。"""
    from ocr_yolo_engine.templates.store import normalize_template_params

    with pytest.raises(ValueError, match="threshold 必须是 0 到 1 之间的数"):
        normalize_template_params({"threshold": bad})


def test_unknown_params_are_rejected_instead_of_silently_ignored():
    """拼错的参数名(treshold)以前被悄悄忽略,模板按默认门槛匹配,看起来像是「配置不生效」。"""
    from ocr_yolo_engine.templates.store import normalize_template_params

    with pytest.raises(ValueError) as caught:
        normalize_template_params({"treshold": 0.9})
    assert str(caught.value) == "不认识的参数 treshold(可用:threshold、scales)"

    with pytest.raises(ValueError, match="不认识的参数 method、nms"):
        normalize_template_params({"threshold": 0.9, "nms": 0.3, "method": "ccoeff"})


def test_list_specs_is_one_snapshot_of_every_registered_template():
    """列模板用的快照:名字与版本出自同一时刻。随后有模板被删,已经拿到的这份不受影响。"""
    store = TemplateStore(
        {
            "a": TemplateSpec(name="a", path="a.png", version="v1"),
            "b": TemplateSpec(name="b", path="b.png", version="v2"),
        }
    )

    snapshot = store.list_specs()
    store.unregister("a")
    store.register(TemplateSpec(name="c", path="c.png", version="v3"))

    assert [(s.name, s.version) for s in snapshot] == [("a", "v1"), ("b", "v2")]
    assert [(s.name, s.version) for s in store.list_specs()] == [("b", "v2"), ("c", "v3")]
