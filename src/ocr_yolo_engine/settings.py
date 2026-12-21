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

    max_image_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    max_image_pixels: int = Field(default=4096 * 4096, gt=0)

    allowed_path_roots: list[str] = Field(default_factory=list)
    api_keys: list[str] = Field(default_factory=list)
    # 调用方归因:key -> 名称(如 {"k1": "agent-01"}),日志与 /metrics 按名归因;不入日志 key 本身。
    api_key_names: dict[str, str] = Field(default_factory=dict)

    @property
    def auth_enabled(self) -> bool:
        return len(self.api_keys) > 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
