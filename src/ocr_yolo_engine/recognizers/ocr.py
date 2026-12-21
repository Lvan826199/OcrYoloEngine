"""PaddleOCR 识别器:仅文字识别;重依赖懒加载。"""

from __future__ import annotations

import importlib.util
import logging
import os
import threading
from typing import Any, cast

import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode, brief_reason
from ocr_yolo_engine.recognizers.base import InferContext, RawDetection, Recognizer, rgb_to_bgr
from ocr_yolo_engine.runtime import preload_package_if_available, prepare_package_dll_directory
from ocr_yolo_engine.settings import Device, Settings, get_settings

logger = logging.getLogger(__name__)


def _dependency_error() -> EngineError:
    return EngineError(
        ErrorCode.DEPENDENCY_NOT_INSTALLED,
        "OCR 依赖未安装,请先运行 uv sync --extra ocr",
        details={"method": "ocr", "package": "paddleocr", "install": "uv sync --extra ocr"},
    )


def _load_error(exc: Exception) -> EngineError:
    """引擎建不起来。最常见的原因是第一次用时模型没能下载下来(离线、网络不通),所以把这件事说在前面。"""
    return EngineError(
        ErrorCode.MODEL_LOAD_FAILED,
        "文字识别(OCR)的模型加载失败。第一次使用要联网下载模型"
        "(约 17 MB,存在用户目录的 .paddleocr 下);"
        "不能联网的机器,先在能联网的机器上识别一次,再把这个目录拷过来",
        details={"method": "ocr", "reason": brief_reason(exc)},
    )


def ensure_ocr_installed() -> None:
    """只确认 paddleocr 装了(不导入它);没装时抛与进程内推理相同的 DEPENDENCY_NOT_INSTALLED。

    进程隔离模式下由服务进程在拉起 OCR 工作进程之前调用:依赖没装时不白起一个进程。
    """
    if importlib.util.find_spec("paddleocr") is None:
        raise _dependency_error()


def build_ocr_recognizer(device: str = "auto", cpu_threads: int = 0) -> OcrRecognizer:
    """OCR 工作进程里的识别器工厂:建识别器并立即加载引擎。

    加载放在这里而不是首次推理:依赖缺失、模型加载失败在工作进程握手阶段就报给服务进程。

    cpu_threads:推理线程数(OYE_OCR_WORKER_THREADS),0 = 不配置。
    """
    if cpu_threads <= 0 or os.name == "nt":
        # 与服务进程内相同的加载顺序(见 service/deps.build_context):先 torch,后 paddle。
        # - Windows:顺序反了会触发 torch 的 shm.dll 加载失败;
        # - 其他平台:加载顺序会改变 Paddle 的线程行为。实测 Linux(paddlepaddle 3.3)先加载
        #   torch 时,文字检测那一步是多线程的,不先加载则全程单线程——不配线程数时保持同样的
        #   顺序,OCR 放进工作进程前后单次推理耗时才一致。
        # 配了线程数就不预先加载 torch:实测先加载 torch 会让线程数配置白占 CPU 而不提速。
        preload_package_if_available("torch")
    recognizer = OcrRecognizer(
        settings=Settings(device=cast(Device, device)), cpu_threads=cpu_threads
    )
    recognizer.warm_up()
    return recognizer


def _self_check_image() -> np.ndarray:
    """自检用的小图:白底黑字,让文字检测、方向分类、文字识别三个模型各跑一遍。"""
    import cv2

    image = np.full((96, 320, 3), 255, dtype=np.uint8)
    cv2.putText(image, "OCR 2468", (16, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    return image


class OcrRecognizer(Recognizer):
    def __init__(
        self,
        engine: Any | None = None,
        settings: Settings | None = None,
        cpu_threads: int = 0,
    ) -> None:
        self._engine = engine
        self._settings = settings or get_settings()
        self._init_lock = threading.Lock()
        self._cpu_threads = cpu_threads
        # 实际生效的推理线程数配置;0 = 没配置,或当前 paddle 构建不支持而回退了。
        self.cpu_threads_applied = 0

    def _resolve_use_gpu(self) -> bool:
        if self._settings.device == "cuda":
            return True
        if self._settings.device == "cpu":
            return False
        try:
            import paddle

            return bool(
                paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            )
        except Exception:
            return False

    def _ensure_engine(self) -> Any:
        if self._engine is not None:
            return self._engine
        with self._init_lock:
            if self._engine is None:
                try:
                    prepare_package_dll_directory("torch")
                    from paddleocr import PaddleOCR  # 懒加载,避免顶层导入 paddle
                except ModuleNotFoundError as exc:
                    raise _dependency_error() from exc
                try:
                    self._engine = self._build_engine(PaddleOCR)
                except Exception as exc:  # noqa: BLE001 - 下载失败、目录写不了、模型文件损坏:
                    # 抛什么取决于 PaddleOCR 及其版本,这里不逐个认。不这样做的话都落到统一的
                    # 500「服务内部错误」。失败不记下来:原因消除之后,下一次请求照常加载。
                    raise _load_error(exc) from exc
        return self._engine

    def _build_engine(self, paddle_ocr: Any) -> Any:
        # show_log=False:PaddleOCR 默认把调试信息打到标准输出(加载时一行参数、每次识别三行
        # 各阶段耗时),服务的日志里因此每个文字识别请求多出三行不是 JSON 的内容。
        use_gpu = self._resolve_use_gpu()
        if self._cpu_threads > 0 and not use_gpu:
            # PaddleOCR 2.x 只在 enable_mkldnn 打开时才把 cpu_threads 交给 Paddle,两个要一起给。
            # 不是每个 paddle 构建都支持:有的构造时就报错(macOS 的 2.6.2 没有这组接口),有的
            # 到推理时才报错(Windows 上 3.3.1 的 OneDNN),所以建好后先用一张小图实际推理一次。
            try:
                engine = paddle_ocr(
                    use_angle_cls=True,
                    lang="ch",
                    use_gpu=False,
                    show_log=False,
                    enable_mkldnn=True,
                    cpu_threads=self._cpu_threads,
                )
                engine.ocr(_self_check_image(), cls=True)
            except Exception as exc:  # noqa: BLE001 - 任何失败都回退到默认配置,不让 OCR 不可用
                logger.warning(
                    "OCR 推理线程数配置(%d)在当前 paddle 构建上不可用,已回退到默认配置:%s: %s",
                    self._cpu_threads,
                    type(exc).__name__,
                    exc,
                )
            else:
                self.cpu_threads_applied = self._cpu_threads
                logger.info("OCR 推理线程数已配置为 %d", self._cpu_threads)
                return engine
        return paddle_ocr(use_angle_cls=True, lang="ch", use_gpu=use_gpu, show_log=False)

    def warm_up(self) -> None:
        """提前加载 OCR 引擎(默认是首次推理时才加载)。"""
        self._ensure_engine()

    def infer(self, image: np.ndarray, ctx: InferContext) -> list[RawDetection]:
        engine = self._ensure_engine()
        pages = engine.ocr(rgb_to_bgr(image), cls=True)
        out: list[RawDetection] = []
        for page in pages:
            if not page:
                continue
            for box, (text, conf) in page:
                if conf < ctx.conf_threshold:
                    continue
                xs = [p[0] for p in box]
                ys = [p[1] for p in box]
                out.append(
                    RawDetection(
                        source="ocr",
                        label=None,
                        text=text,
                        confidence=float(conf),
                        bbox=[float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))],
                    )
                )
        return out
