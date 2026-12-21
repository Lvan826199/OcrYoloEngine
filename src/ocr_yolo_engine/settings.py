"""集中配置:环境变量(前缀 OYE_)+ 默认值。"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Literal["auto", "cpu", "cuda"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OYE_", env_file=".env", extra="ignore")

    device: Device = "auto"
    default_conf_threshold: float = Field(default=0.25, ge=0.0, le=1.0)

    models_config_path: str = "configs/models.yaml"
    templates_config_path: str = "configs/templates.yaml"
    # 托管模板(经 API 上传)的存储目录与数量上限;目录不入库,多副本部署须各自目录(单写者)。
    managed_templates_dir: str = "templates_store/managed"
    managed_templates_max: int = Field(default=500, ge=1)

    model_cache_size: int = Field(default=3, ge=1)
    # 结果缓存:size=0 时完全关闭(默认),核心管线零开销;ttl_s=0 表示不过期。
    result_cache_size: int = Field(default=0, ge=0)
    result_cache_ttl_s: int = Field(default=0, ge=0)
    max_workers: int = Field(default=4, ge=1)
    max_queue: int = Field(default=32, ge=0)
    request_timeout_s: int = Field(default=30, gt=0)
    # 模板匹配单请求内(模板 × 尺度)的并行度:0 = 自动(不超过 8 与 CPU 核数),1 = 关闭并行。
    template_workers: int = Field(default=0, ge=0)
    # OCR 工作进程数:0 = 在服务进程内推理(默认);N = 放进 N 个独立进程。PaddleOCR 推理
    # 全程占着 GIL,放进独立进程后不再拖慢同进程的其他请求,N 个进程还能真正并行。
    ocr_workers: int = Field(default=0, ge=0)
    # 每个 OCR 工作进程的推理线程数(仅 ocr_workers >= 1 且用 CPU 推理时有效):0 = 不配置(默认),
    # 单次推理的表现与在服务进程内相同;N = 让 Paddle 用 N 个线程。当前 paddle 构建不支持时
    # 自动回退到不配置。
    ocr_worker_threads: int = Field(default=0, ge=0)
    # 启动时预加载(只对 `ocr-yolo serve` 生效):打开端口之前,先把文字识别引擎、点了名的模型
    # 加载好,第一个请求不用再等;加载不了就不启动。默认都不预加载(第一次用到时才加载)。
    # preload_models 里写模型配置文件里登记的名字,个数不能超过 model_cache_size。见 ADR 0018。
    preload_ocr: bool = False
    preload_models: list[str] = Field(default_factory=list)

    max_image_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=4096 * 4096, gt=0)
    # 默认只解码能在解码前核对尺寸与结构的格式(PNG / JPEG / BMP / GIF / WebP)。
    # 设为 true 后其他格式(TIFF / JPEG 2000 / AVIF 等)也交给 OpenCV 解码:它们只受解码器
    # 自身上限的约束,实测 0.4 KB 的 TIFF 可以让解码器占 1 GB 内存——只在调用方可信时打开。
    allow_unchecked_image_formats: bool = False

    allowed_path_roots: list[str] = Field(default_factory=list)
    api_keys: list[str] = Field(default_factory=list)
    # 调用方归因:key -> 名称(如 {"k1": "agent-01"}),日志与 /metrics 按名归因;不入日志 key 本身。
    api_key_names: dict[str, str] = Field(default_factory=dict)

    @property
    def auth_enabled(self) -> bool:
        return len(self.api_keys) > 0

    @property
    def max_request_body_bytes(self) -> int:
        """整个请求体的字节上限,由图片字节上限推出,不单独配置。

        图片以 base64 放在 JSON 里时体积是原来的 4/3;再留 1 MiB 给其余字段
        (模板名、提示词、表单分隔符等)。超过这个数的请求体不会被接收进内存或临时文件。
        """
        return (self.max_image_bytes + 2) // 3 * 4 + 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
