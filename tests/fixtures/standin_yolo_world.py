"""顶替 ultralytics 的开放词汇模型对象,给默认环境(不装 ultralytics)的用例用。

照着 ultralytics 8.4.251 的两层结构写(外层 YOLOWorld、内层 WorldModel),只模仿与提示词有关的几件事
——都是在真实模型上逐条试出来的:
- 内层没被要求留着文字编码器时,每次都新建一个;
- 换了提示词必须重建 predictor 才生效(它用的是重建那一刻拷贝的模型;只改提示词不重建,
  检出的还是上一组提示词的结果);
- 重建 predictor 时编码器要是还挂在内层模型上,会被一起拷贝(实测每次多 0.25 秒);
- 编码器建不出来(第一次用要联网下载约 350 MB)时,抛的是下载那一步的异常。
真实模型上的兜底见 tests/smoke/ 里名字带 yolo_world / text_encoder 的用例。
"""

from __future__ import annotations

import weakref
from typing import Any
from urllib.error import URLError

import numpy as np

# 真实运行里的原话:服务不能联网、编码器文件又不在位时,下载那一步抛的异常
ENCODER_DOWNLOAD_FAILURE = URLError(ConnectionRefusedError(61, "Connection refused"))
ENCODER_DOWNLOAD_REASON = "URLError: <urlopen error [Errno 61] Connection refused>"


class TextEncoderStandIn:
    """顶替文字编码器(真实的是约 350 MB 的 CLIP,从磁盘加载一次约 2.9 秒)。"""


class WorldModelStandIn:
    """顶替内层的 WorldModel。fail_build 不为空时,编码器建不出来(抛它)。"""

    def __init__(self) -> None:
        self.encoders_built = 0
        self.live: weakref.WeakSet[TextEncoderStandIn] = weakref.WeakSet()  # 还没被释放的编码器
        self.prompts: list[str] = []
        self.names: list[str] = []
        self.fail_build: BaseException | None = None

    def set_classes(self, text: list[str], batch: int = 80, cache_clip_model: bool = False) -> None:
        if cache_clip_model:
            if getattr(self, "clip_model", None) is None:
                self.clip_model = self._build()
        else:
            self._build()  # 用完就丢
        self.prompts = list(text)

    def _build(self) -> TextEncoderStandIn:
        if self.fail_build is not None:
            raise self.fail_build
        self.encoders_built += 1
        encoder = TextEncoderStandIn()
        self.live.add(encoder)
        return encoder


class YoloWorldStandIn:
    """顶替外层的 YOLOWorld:公开的 set_classes 不让内层留编码器,设完重置 predictor。"""

    def __init__(self) -> None:
        self.model: Any = WorldModelStandIn()
        self.predictor: dict[str, Any] | None = None
        # 每次推理记一条:(实际生效的提示词, 这次重建 predictor 时内层模型上是否挂着编码器)
        self.predicted: list[tuple[list[str], bool]] = []
        self.public_calls = 0

    def set_classes(self, classes: list[str]) -> None:
        self.public_calls += 1
        self.model.set_classes(classes)
        self.model.names = list(classes)
        self.predictor = None

    def predict(self, image: np.ndarray, conf: float, verbose: bool) -> list[Any]:
        copied_encoder = False
        if self.predictor is None:
            copied_encoder = getattr(self.model, "clip_model", None) is not None
            self.predictor = {"prompts": list(self.model.prompts)}
        self.predicted.append((self.predictor["prompts"], copied_encoder))
        return []
