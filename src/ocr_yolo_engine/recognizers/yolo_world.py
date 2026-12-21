"""ultralytics YOLO-World 开放词汇识别器:文字提示零训练检测;重依赖懒加载。"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from ocr_yolo_engine.console import keep_output_encoding
from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.recognizers.yolo import boxes_to_numpy, read_weights
from ocr_yolo_engine.runtime import prepare_package_dll_directory

# 已生效提示词 memo 挂在模型实例的这个属性上:registry.reload() 换实例后自然失效。
_APPLIED_ATTR = "_oye_applied_classes"


class _RegistryLike(Protocol):
    def spec(self, name: str) -> ModelSpec: ...
    def resolve(self, name: str) -> tuple[Any, ModelSpec]: ...


def resolve_class_prompts(request_classes: list[str], spec: ModelSpec) -> list[str]:
    """提示词优先级:请求 classes > spec.default_classes > 报错。保序(下标即类别下标)。"""
    if request_classes:
        return list(request_classes)
    if spec.default_classes:
        return list(spec.default_classes)
    raise EngineError(
        ErrorCode.VALIDATION_ERROR,
        f"yolo_world 模型 {spec.name} 未登记 default_classes,请求必须提供 classes",
        details={"model": spec.name},
    )


class YoloWorldRecognizer(Recognizer):
    uses_model_registry = True

    def __init__(self, registry: _RegistryLike) -> None:
        self._registry = registry

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        if not ctx.model:
            raise EngineError(ErrorCode.MODEL_NOT_FOUND, "yolo_world 推理缺少 model 参数")
        # 先看提示词:请求没带、配置里也没有默认提示词时直接报错,不为这种请求加载模型
        resolve_class_prompts(ctx.classes, self._registry.spec(ctx.model))
        # 实例与规格成对取:默认提示词、版本号、权重出自同一份配置(服务运行中换配置时也一样)
        model, spec = self._registry.resolve(ctx.model)
        prompts = resolve_class_prompts(ctx.classes, spec)
        ctx.model_version = spec.version
        # set_classes 是模型实例的原地状态变更(CPU 实测 ~200ms/次),相同提示词跳过;
        # 它与 predict 同处一次 infer 调用,即同一把模型锁内(requires_serial_inference=True
        # 且执行器按模型名加锁),并发不同提示词不会串 label。取舍见 ADR 0007。
        if getattr(model, _APPLIED_ATTR, None) != tuple(prompts):
            model.set_classes(prompts)
            setattr(model, _APPLIED_ATTR, tuple(prompts))
        results = model.predict(rgb_to_bgr(image), conf=ctx.conf_threshold, verbose=False)
        out: list[RawDetection] = []
        for res in results:
            xyxy, conf, cls = boxes_to_numpy(res.boxes)
            for i in range(len(xyxy)):
                cls_idx = int(cls[i])
                label = prompts[cls_idx] if 0 <= cls_idx < len(prompts) else str(cls_idx)
                x1, y1, x2, y2 = (float(v) for v in xyxy[i])
                out.append(
                    RawDetection(
                        source="yolo_world",
                        label=label,
                        text=None,
                        confidence=float(conf[i]),
                        bbox=[x1, y1, x2, y2],
                    )
                )
        return out


def load_yolo_world_model(spec: ModelSpec) -> Any:
    """生产用 loader:懒加载 ultralytics YOLOWorld,经 load_model_for_spec 分发注入注册表。

    注意:首次 set_classes 依赖 CLIP 文本编码器(yolo extra 已显式声明,
    离线环境缺失时 ultralytics 会尝试联网 AutoUpdate 并可能失败)。
    """
    # 懒加载,避免顶层导入 torch;ignore 说明同 yolo.load_yolo_model。
    try:
        prepare_package_dll_directory("torch")
        with keep_output_encoding():  # Windows 上它一被导入就把标准输出改成 UTF-8,导入完改回去
            from ultralytics import YOLOWorld  # type: ignore[attr-defined, unused-ignore]
    except ModuleNotFoundError as exc:
        raise EngineError(
            ErrorCode.DEPENDENCY_NOT_INSTALLED,
            "YOLO 依赖未安装,请先运行 uv sync --extra yolo",
            details={
                "method": "yolo_world",
                "package": "ultralytics",
                "install": "uv sync --extra yolo",
            },
        ) from exc

    return read_weights(YOLOWorld, spec)
