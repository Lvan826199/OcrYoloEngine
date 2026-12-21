"""托管模板注册表:远程调用方经 API 上传的模板,独立于 configs yaml 的静态配置。

存储布局(settings.managed_templates_dir,默认 templates_store/managed,gitignore):
  <dir>/registry.yaml           # 登记表(原子写:临时文件 + 替换)
  <dir>/<name>/<version>.png    # 模板图

与静态配置的关系:装配时合并,**静态优先**;API 写入时若与静态同名直接 409
(静态条目属配置文件管理,API 不得覆盖,取舍见 ADR 0010)。
多副本部署注意:本注册表按"单写者"设计,多副本须各自目录或共享盘外加协调,部署文档已注明。
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from typing import Any

import cv2
import yaml

from ocr_yolo_engine.errors import ConfigError, EngineError, ErrorCode
from ocr_yolo_engine.image.loader import decode_image_bytes
from ocr_yolo_engine.templates.store import TemplateSpec, normalize_template_params

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class ManagedTemplateRegistry:
    def __init__(
        self,
        root_dir: str,
        max_entries: int = 500,
        max_image_pixels: int | None = None,
        allow_unchecked_formats: bool = False,
    ) -> None:
        self._root = root_dir
        self._registry_path = os.path.join(root_dir, "registry.yaml")
        self._max_entries = max_entries
        # 上传的模板图与请求图片用同一套限制:分辨率上限(None = 不限)、接受哪些格式。
        self._max_image_pixels = max_image_pixels
        self._allow_unchecked_formats = allow_unchecked_formats
        self._lock = threading.Lock()

    # ---------- 读 ----------

    def load(self) -> dict[str, TemplateSpec]:
        """读登记表。文件不存在或是空的 = 还没有托管模板。

        登记表由本类自己维护(原子写入),正常不会坏;被手工改坏、或磁盘出了问题时抛 ConfigError,
        点名坏在哪——服务启动时据此只给一句说明(和 models.yaml / templates.yaml 写错时一样)。
        """
        if not os.path.isfile(self._registry_path):
            return {}
        try:
            with open(self._registry_path, encoding="utf-8") as fh:
                data = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            where = getattr(exc, "problem_mark", None)
            line = f"(第 {where.line + 1} 行附近)" if where is not None else ""
            raise self._damaged(f"不是合法的 YAML{line}") from exc
        except UnicodeDecodeError as exc:
            raise self._damaged("不是 UTF-8 编码") from exc
        except OSError as exc:
            raise self._damaged(f"读不出来({exc})") from exc
        if data is None:
            return {}
        templates = data.get("templates", {}) if isinstance(data, dict) else None
        if templates is None and isinstance(data, dict):
            return {}  # 只写了 templates: 而没有内容
        if not isinstance(templates, dict):
            raise self._damaged("最外层应该是 templates: {模板名: {path, version, params}}")
        out: dict[str, TemplateSpec] = {}
        for raw_name, cfg in templates.items():
            name = str(raw_name)
            if not isinstance(cfg, dict):
                raise self._damaged(f"模板 {name} 的登记应该是键值结构(path / version / params)")
            if not isinstance(cfg.get("path"), str) or not cfg["path"]:
                raise self._damaged(f"模板 {name} 缺少 path(模板图片的路径)")
            try:
                params = normalize_template_params(cfg.get("params"))
            except ValueError as exc:
                raise self._damaged(f"模板 {name} 的 params 非法:{exc}") from exc
            out[name] = TemplateSpec(
                name=name,
                path=cfg["path"],
                version=str(cfg.get("version", "unknown")),
                params=params,
            )
        return out

    def _damaged(self, what: str) -> ConfigError:
        return ConfigError(
            f"托管模板的登记表损坏:{what}。这个文件由服务自己维护,一般不用手改;"
            "修不好的话可以把它删掉(经接口上传的模板要重新上传)",
            self._registry_path,
        )

    # ---------- 写 ----------

    def save_template(
        self, name: str, version: str, params: dict[str, Any], image_bytes: bytes
    ) -> TemplateSpec:
        if not _NAME_RE.match(name or ""):
            raise EngineError(
                ErrorCode.VALIDATION_ERROR,
                "模板名只允许字母/数字/下划线/连字符,长度 1~64",
                details={"template": name},
            )
        try:
            params = normalize_template_params(params)
        except ValueError as exc:
            raise EngineError(
                ErrorCode.VALIDATION_ERROR, f"模板参数非法:{exc}", details={"template": name}
            ) from exc
        try:
            img = decode_image_bytes(
                image_bytes,
                max_pixels=self._max_image_pixels,
                allow_unchecked_formats=self._allow_unchecked_formats,
            )
        except EngineError as exc:
            if exc.code is ErrorCode.INVALID_IMAGE:
                raise EngineError(
                    ErrorCode.INVALID_IMAGE,
                    "模板图无法解码",
                    details={"template": name, "reason": exc.message},
                ) from exc
            raise

        with self._lock:
            entries = self.load()
            if name not in entries and len(entries) >= self._max_entries:
                raise EngineError(
                    ErrorCode.TEMPLATE_CONFLICT,
                    f"托管模板数量已达上限 {self._max_entries},请清理后再上传",
                    details={"max_entries": self._max_entries},
                )
            tpl_dir = os.path.join(self._root, name)
            os.makedirs(tpl_dir, exist_ok=True)
            tpl_path = os.path.join(tpl_dir, f"{version}.png")
            ok, buf = cv2.imencode(".png", img)
            if not ok:  # pragma: no cover - imencode 对已解码图基本不会失败
                raise EngineError(ErrorCode.INTERNAL, "模板图 PNG 编码失败")
            with open(tpl_path, "wb") as fh:
                fh.write(buf.tobytes())

            spec = TemplateSpec(name=name, path=tpl_path, version=version, params=dict(params))
            entries[name] = spec
            self._write_registry(entries)
            return spec

    def delete_template(self, name: str) -> None:
        with self._lock:
            entries = self.load()
            if name not in entries:
                raise EngineError(
                    ErrorCode.TEMPLATE_NOT_FOUND,
                    f"托管模板 {name} 不存在",
                    details={"template": name},
                )
            spec = entries.pop(name)
            self._write_registry(entries)
            # 先改登记表再删文件:文件残留可容忍,登记表指向不存在文件不可容忍。
            try:
                os.remove(spec.path)
                os.rmdir(os.path.dirname(spec.path))
            except OSError:
                pass

    def _write_registry(self, entries: dict[str, TemplateSpec]) -> None:
        """原子写:临时文件 + os.replace,进程崩溃不会留下半个登记表。"""
        os.makedirs(self._root, exist_ok=True)
        payload = {
            "templates": {
                spec.name: {"path": spec.path, "version": spec.version, "params": spec.params}
                for spec in entries.values()
            }
        }
        fd, tmp = tempfile.mkstemp(dir=self._root, suffix=".yaml.tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                yaml.safe_dump(payload, fh, allow_unicode=True, sort_keys=True)
            os.replace(tmp, self._registry_path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise
