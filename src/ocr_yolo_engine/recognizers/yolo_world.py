"""ultralytics YOLO-World 开放词汇识别器:文字提示零训练检测;重依赖懒加载。"""

from __future__ import annotations

import gc
import inspect
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ocr_yolo_engine.console import keep_output_encoding
from ocr_yolo_engine.errors import EngineError, ErrorCode, brief_reason
from ocr_yolo_engine.models.registry import ModelSpec
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.recognizers.yolo import boxes_to_numpy, read_weights
from ocr_yolo_engine.runtime import prepare_package_dll_directory

# 已生效提示词 memo 挂在模型实例的这个属性上:registry.reload() 换实例后自然失效。
_APPLIED_ATTR = "_oye_applied_classes"
# 文字编码器也留在模型实例上(同一个理由:模型被卸载、被挤出内存时,它跟着一起释放)。
# 包在元组里存:模型对象是 torch 的 Module,直接把另一个 Module 设成它的属性会被登记成子模块。
_ENCODER_ATTR = "_oye_text_encoder"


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


def _keeps_encoder_on_request(inner: Any) -> bool:
    """内层模型的 set_classes 有没有「把文字编码器留着」这个开关(cache_clip_model)。"""
    setter = getattr(inner, "set_classes", None)
    if not callable(setter):
        return False
    try:
        return "cache_clip_model" in inspect.signature(setter).parameters
    except (TypeError, ValueError):
        return False


def _encoder_dir() -> str | None:
    """ultralytics 放文字编码器的目录(它的设置项 weights_dir 下的 clip);问不到就不说。"""
    try:
        from ultralytics.utils import SETTINGS

        return str((Path(SETTINGS["weights_dir"]) / "clip").resolve())
    except Exception:  # noqa: BLE001 - 只是给错误信息多带一条线索,问不到不能再添一个错
        return None


def _encoder_load_error(exc: Exception) -> EngineError:
    """文字编码器建不出来。最常见的原因是第一次用时没能下载下来(离线、网络不通),所以把这件事
    说在前面,并说出文件该放在哪——那个目录由 ultralytics 的设置决定,操作的人未必知道。"""
    where = _encoder_dir()
    details: dict[str, Any] = {"method": "yolo_world", "reason": brief_reason(exc)}
    if where:
        details["dir"] = where
    put_it = f"拷到这个目录:{where}" if where else "拷到 ultralytics 权重目录的 clip 下"
    return EngineError(
        ErrorCode.MODEL_LOAD_FAILED,
        "开放词汇检测的文字编码器加载失败。第一次使用要联网下载(约 350 MB);"
        f"不能联网的机器,从能联网的机器上把 ViT-B-32.pt {put_it}",
        details=details,
    )


def apply_prompts(model: Any, prompts: list[str]) -> None:
    """把提示词设到开放词汇模型上;文字编码器加载一次,留着给下一次换提示词用。

    ultralytics 8.4.251 公开的 `YOLOWorld.set_classes` 每次都从磁盘重新加载文字编码器(约 350 MB 的
    CLIP)。真实模型上实测(yolov8s-worldv2,CPU,连续换 80 次):每次 3.13 秒;项目此前锁定的 8.4.60
    是加载一次留在模型里,0.25 秒。这里照公开接口的三步做(设提示词、改类别名、重置 predictor),
    只是设提示词那一步直接调内层模型、让它用留着的编码器:0.38 秒,检出与公开接口逐项一致。

    两处容易做错的地方,都是实测出来的:
    - 编码器不能留在内层模型上。重置 predictor 之后它会把内层模型整个拷贝一份,编码器挂在上面
      就被一起拷贝(每次多 0.25 秒)。所以用之前挂上去,用完摘下来,留在外层。
    - predictor 必须重置。只改提示词不重置,检出的还是上一组提示词的结果,而且不报错。

    重置 predictor 留下的是成环的垃圾(每次几十 MB),要等回收器跑到才释放:实测不管它时内存在
    1.0~1.5 GB 之间来回,换完回收一次则稳定在 1.03 GB(60 毫秒)。

    内层接口对不上(模型对象不是这个结构,或者将来的版本改了)时退回公开接口:慢,但结果一样。

    编码器建不出来时抛 MODEL_LOAD_FAILED(不记住,原因消除后下次照常加载);编码器已经在了、
    是别的地方出错,原样抛出。
    """
    inner: Any = getattr(model, "model", None)
    if not _keeps_encoder_on_request(inner):
        model.set_classes(prompts)
        return
    kept = getattr(model, _ENCODER_ATTR, None)
    if kept:
        inner.clip_model = kept[0]
    try:
        inner.set_classes(list(prompts), cache_clip_model=True)
    except Exception as exc:
        if getattr(inner, "clip_model", None) is None:
            raise _encoder_load_error(exc) from exc
        raise
    finally:
        encoder = getattr(inner, "clip_model", None)
        if encoder is not None:
            setattr(model, _ENCODER_ATTR, (encoder,))
            del inner.clip_model
    inner.names = list(prompts)
    model.predictor = None
    gc.collect()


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
        # 设提示词是模型实例的原地状态变更(CPU 实测约 0.4 秒,见 apply_prompts),相同提示词跳过;
        # 它与 predict 同处一次 infer 调用,即同一把模型锁内(requires_serial_inference=True
        # 且执行器按模型名加锁),并发不同提示词不会串 label。取舍见 ADR 0007。
        if getattr(model, _APPLIED_ATTR, None) != tuple(prompts):
            apply_prompts(model, prompts)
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
