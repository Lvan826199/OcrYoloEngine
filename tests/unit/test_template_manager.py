"""托管模板注册表单元测试:真实临时目录 + 真实 PNG 字节,验证持久化与增删。"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from ocr_yolo_engine.errors import ConfigError, EngineError, ErrorCode
from ocr_yolo_engine.templates.manager import ManagedTemplateRegistry


def _png_bytes(w: int = 12, h: int = 12, color: int = 0) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_save_load_roundtrip_persists_across_instances(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    spec = reg.save_template("login_btn", "v1", {"threshold": 0.9}, _png_bytes())
    assert spec.name == "login_btn"
    assert spec.version == "v1"
    assert spec.params == {"threshold": 0.9}
    # 图片真实落盘且可读
    img = cv2.imread(spec.path, cv2.IMREAD_COLOR)
    assert img is not None and img.shape[:2] == (12, 12)

    # 新实例(模拟服务重启)load 出同样条目
    reloaded = ManagedTemplateRegistry(str(tmp_path / "managed")).load()
    assert "login_btn" in reloaded
    assert reloaded["login_btn"].version == "v1"
    assert reloaded["login_btn"].params == {"threshold": 0.9}


def test_save_same_name_updates_version(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    reg.save_template("icon", "v1", {}, _png_bytes(color=0))
    reg.save_template("icon", "v2", {}, _png_bytes(color=50))
    loaded = reg.load()
    assert loaded["icon"].version == "v2"


def test_delete_removes_entry_and_file(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    spec = reg.save_template("icon", "v1", {}, _png_bytes())
    reg.delete_template("icon")
    assert "icon" not in reg.load()
    assert cv2.imread(spec.path, cv2.IMREAD_COLOR) is None  # 文件已删


def test_delete_missing_raises_not_found(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    with pytest.raises(EngineError) as exc:
        reg.delete_template("missing")
    assert exc.value.code is ErrorCode.TEMPLATE_NOT_FOUND


def test_save_rejects_invalid_name(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    for bad in ("../evil", "a b", "中文名", "x" * 65, ""):
        with pytest.raises(EngineError) as exc:
            reg.save_template(bad, "v1", {}, _png_bytes())
        assert exc.value.code is ErrorCode.VALIDATION_ERROR


def test_save_rejects_undecodable_image(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    with pytest.raises(EngineError) as exc:
        reg.save_template("icon", "v1", {}, b"not-a-png")
    assert exc.value.code is ErrorCode.INVALID_IMAGE


def test_save_enforces_max_entries(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"), max_entries=2)
    reg.save_template("a", "v1", {}, _png_bytes())
    reg.save_template("b", "v1", {}, _png_bytes())
    with pytest.raises(EngineError) as exc:
        reg.save_template("c", "v1", {}, _png_bytes())
    assert exc.value.code is ErrorCode.TEMPLATE_CONFLICT
    # 更新已有条目不受数量上限影响
    reg.save_template("a", "v2", {}, _png_bytes())


def test_save_normalizes_and_persists_scales(tmp_path):
    """托管模板的 scales:保存时规范化,重启后原样读回。"""
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    spec = reg.save_template("icon", "v1", {"threshold": 0.95, "scales": [1]}, _png_bytes())
    assert spec.params == {"threshold": 0.95, "scales": [1.0]}
    reloaded = ManagedTemplateRegistry(str(tmp_path / "managed")).load()
    assert reloaded["icon"].params == {"threshold": 0.95, "scales": [1.0]}


def test_save_rejects_bad_scales(tmp_path):
    reg = ManagedTemplateRegistry(str(tmp_path / "managed"))
    with pytest.raises(EngineError) as exc:
        reg.save_template("icon", "v1", {"scales": [0]}, _png_bytes())
    assert exc.value.code is ErrorCode.VALIDATION_ERROR
    assert reg.load() == {}, "校验失败不得落盘"


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("templates: [不是, 映射\n", "不是合法的 YAML"),
        ("- a\n- b\n", "最外层应该是 templates"),
        ("templates:\n  - icon\n", "最外层应该是 templates"),
        ("templates:\n  icon: 图标.png\n", "模板 icon 的登记应该是键值结构"),
        ("templates:\n  icon:\n    version: v1\n", "模板 icon 缺少 path"),
        (
            "templates:\n  icon:\n    path: a.png\n    params:\n      threshold: 高\n",
            "模板 icon 的 params 非法",
        ),
    ],
)
def test_a_damaged_registry_is_reported_as_a_config_mistake(tmp_path, content, expected):
    """登记表由服务自己维护(原子写入),正常不会坏;被手工改坏、或磁盘出问题时,
    要说清是哪个文件、坏在哪——服务启动时据此只给一句说明,不给调用栈。"""
    managed = tmp_path / "managed"
    managed.mkdir()
    registry = managed / "registry.yaml"
    registry.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError) as caught:
        ManagedTemplateRegistry(str(managed)).load()

    assert "托管模板的登记表损坏" in str(caught.value)
    assert expected in str(caught.value)
    assert caught.value.path == str(registry)


def test_a_registry_that_is_not_utf8_is_reported_too(tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "registry.yaml").write_bytes("templates:\n  图标: {}\n".encode("gbk"))

    with pytest.raises(ConfigError, match="不是 UTF-8"):
        ManagedTemplateRegistry(str(managed)).load()


def test_an_empty_registry_file_means_no_templates(tmp_path):
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "registry.yaml").write_text("", encoding="utf-8")
    assert ManagedTemplateRegistry(str(managed)).load() == {}

    (managed / "registry.yaml").write_text("templates:\n", encoding="utf-8")
    assert ManagedTemplateRegistry(str(managed)).load() == {}
