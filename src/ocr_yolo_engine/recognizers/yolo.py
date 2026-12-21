"""ultralytics YOLO 识别器:从注册表取模型,输出类别+框+置信度;重依赖懒加载。"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, Protocol

import numpy as np

from ocr_yolo_engine.console import keep_output_encoding
from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.runtime import prepare_package_dll_directory

# 答复里「原因」一栏的长度上限:训练框架的报错可能很长,后面还跟着一串建议
_REASON_LIMIT = 300


class _RegistryLike(Protocol):
    def resolve(self, name: str) -> tuple[Any, ModelSpec]: ...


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
        # 实例与规格成对取:服务重新读取模型配置的那一刻,也不会出现旧权重配新类别表
        model, spec = self._registry.resolve(ctx.model)
        classes = spec.classes
        ctx.model_version = spec.version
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
        with keep_output_encoding():  # Windows 上它一被导入就把标准输出改成 UTF-8,导入完改回去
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

    return read_weights(YOLO, spec)


def read_weights(build: Callable[[str], Any], spec: ModelSpec) -> Any:
    """把权重文件读成模型;读不出来时说清是哪个模型、哪个文件、为什么。

    build 是训练框架的模型类(YOLO / YOLOWorld)。文件不存在、文件不完整、文件不是权重,
    框架抛的异常类型各不相同、还随版本变,这里不逐个认:都按「加载失败」答复,
    原因的第一行放进 details.reason;原始异常挂在 __cause__ 上,HTTP 服务据此把完整的调用栈
    记进日志(这里不记:命令行单图识别用的也是这个函数,它只该给一两行说明)。
    不这样做的话,这些情况都落到统一的 500「服务内部错误」,刚登记模型的人只能去翻日志。
    """
    try:
        return build(spec.path)
    except EngineError:
        raise  # 已经有明确说法的(如缺依赖),原样往上传
    except Exception as exc:  # noqa: BLE001 - 见上:异常类型取决于框架及其版本
        lines = str(exc).strip().splitlines()
        reason = f"{type(exc).__name__}: {lines[0].strip() if lines else ''}".rstrip(": ")
        # 「://」开头的是网址(框架会自己去下载),谈不上本机有没有这个文件
        if "://" not in spec.path and not os.path.exists(spec.path):
            message = f"模型 {spec.name} 的权重文件不存在:{spec.path}"
            if not os.path.isabs(spec.path):
                message += "(相对路径从服务的启动目录找起)"
        else:
            message = f"模型 {spec.name} 的权重文件加载失败:{spec.path}"
        raise EngineError(
            ErrorCode.MODEL_LOAD_FAILED,
            message,
            details={"model": spec.name, "path": spec.path, "reason": reason[:_REASON_LIMIT]},
        ) from exc


def load_model_for_spec(spec: ModelSpec) -> Any:
    """生产用 loader_fn:按 spec.kind 分发到具体加载器。注入到 ModelRegistry。"""
    if spec.kind == "yolo_world":
        # 函数内取模块属性,保证测试可 monkeypatch、且不在顶层引入额外依赖面。
        from ocr_yolo_engine.recognizers import yolo_world

        return yolo_world.load_yolo_world_model(spec)
    return load_yolo_model(spec)
