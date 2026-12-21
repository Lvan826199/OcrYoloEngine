"""ultralytics YOLO 识别器:从注册表取模型,输出类别+框+置信度;重依赖懒加载。"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.runtime import prepare_package_dll_directory


class _RegistryLike(Protocol):
    def get(self, name: str) -> Any: ...
    def spec(self, name: str) -> ModelSpec: ...


def boxes_to_numpy(boxes: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ultralytics Boxes → (xyxy, conf, cls) 三个 numpy 数组。

    先 .cpu() 再取数:GPU 推理时结果张量在显存里,直接 np.asarray 会抛 TypeError。
    """
    host = boxes.cpu().numpy()
    return np.asarray(host.xyxy), np.asarray(host.conf), np.asarray(host.cls)


class YoloRecognizer(Recognizer):
    uses_model_registry = True

    def __init__(self, registry: _RegistryLike) -> None:
        self._registry = registry

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        if not ctx.model:
            raise EngineError(ErrorCode.MODEL_NOT_FOUND, "yolo 推理缺少 model 参数")
        model = self._registry.get(ctx.model)
        classes = self._registry.spec(ctx.model).classes
        results = model.predict(rgb_to_bgr(image), conf=ctx.conf_threshold, verbose=False)
        out: list[RawDetection] = []
        for res in results:
            xyxy, conf, cls = boxes_to_numpy(res.boxes)
            for i in range(len(xyxy)):
                cls_idx = int(cls[i])
                label = classes.get(cls_idx, str(cls_idx))
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                out.append(
                    RawDetection(
                        source="yolo",
                        label=label,
                        text=None,
                        confidence=float(conf[i]),
                        bbox=[x1, y1, x2, y2],
                    )
                )
        return out


def load_yolo_model(spec: ModelSpec) -> Any:
    """生产用 loader_fn:懒加载 ultralytics 模型。注入到 ModelRegistry。"""
    # 懒加载,避免顶层导入 torch;ultralytics 未显式 re-export YOLO。
    # 装了 ultralytics 的环境会报 attr-defined,未装的环境则该 ignore 多余,
    # 故同时容忍 unused-ignore,使两类 mypy 环境均通过。
    try:
        prepare_package_dll_directory("torch")
        from ultralytics import YOLO  # type: ignore[attr-defined, unused-ignore]
    except ModuleNotFoundError as exc:
        raise EngineError(
            ErrorCode.DEPENDENCY_NOT_INSTALLED,
            "YOLO 依赖未安装,请先运行 uv sync --extra yolo",
            details={
                "method": "yolo",
                "package": "ultralytics",
                "install": "uv sync --extra yolo",
            },
        ) from exc

    return YOLO(spec.path)


def load_model_for_spec(spec: ModelSpec) -> Any:
    """生产用 loader_fn:按 spec.kind 分发到具体加载器。注入到 ModelRegistry。"""
    if spec.kind == "yolo_world":
        # 函数内取模块属性,保证测试可 monkeypatch、且不在顶层引入额外依赖面。
        from ocr_yolo_engine.recognizers import yolo_world

        return yolo_world.load_yolo_world_model(spec)
    return load_yolo_model(spec)
