"""依赖注入容器:装配 registry / template_store / executor / recognizers。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from ocr_yolo_engine.cache import LruResultCache, NullResultCache, ResultCache
from ocr_yolo_engine.concurrency.executor import InferenceExecutor
from ocr_yolo_engine.config_loader import load_model_specs, load_template_specs
from ocr_yolo_engine.models.registry import ModelRegistry
from ocr_yolo_engine.recognizers.base import Recognizer
from ocr_yolo_engine.recognizers.ocr import OcrRecognizer
from ocr_yolo_engine.recognizers.template import TemplateRecognizer
from ocr_yolo_engine.recognizers.yolo import YoloRecognizer, load_model_for_spec
from ocr_yolo_engine.recognizers.yolo_world import YoloWorldRecognizer
from ocr_yolo_engine.runtime import preload_package_if_available
from ocr_yolo_engine.schemas import Method
from ocr_yolo_engine.settings import Settings, get_settings
from ocr_yolo_engine.templates.manager import ManagedTemplateRegistry
from ocr_yolo_engine.templates.store import TemplateStore

logger = logging.getLogger(__name__)


@dataclass
class AppContext:
    settings: Settings
    registry: ModelRegistry
    template_store: TemplateStore
    executor: InferenceExecutor
    recognizers: dict[Method, Recognizer]
    # 结果缓存:默认 Null(关闭),确保手工构造 AppContext 的现有测试不破。
    cache: ResultCache = field(default_factory=NullResultCache)
    # 托管模板注册表(经 API 上传的模板);None = 远程模板管理未启用(手工构造的旧测试)。
    template_manager: ManagedTemplateRegistry | None = None


def build_context(settings: Settings | None = None) -> AppContext:
    settings = settings or get_settings()
    # Windows 下 OCR 先加载底层 DLL 后,再懒加载 torch/YOLO 会触发 shm.dll 失败。
    # 上下文入口先导入 torch,让 HTTP 服务与 CLI infer 的加载顺序保持一致。
    preload_package_if_available("torch")
    registry = ModelRegistry(
        load_model_specs(settings.models_config_path),
        loader_fn=load_model_for_spec,
        cache_size=settings.model_cache_size,
    )
    # 模板双来源:静态配置(configs yaml) + 托管注册表(API 上传);冲突静态优先(ADR 0010)。
    static_specs = load_template_specs(settings.templates_config_path)
    template_manager = ManagedTemplateRegistry(
        settings.managed_templates_dir, max_entries=settings.managed_templates_max
    )
    managed_specs = template_manager.load()
    for name in managed_specs.keys() & static_specs.keys():
        logger.warning("托管模板 %s 与静态配置同名,静态配置优先生效", name)
    template_store = TemplateStore(managed_specs | static_specs)
    executor = InferenceExecutor(
        max_workers=settings.max_workers,
        max_queue=settings.max_queue,
        timeout_s=settings.request_timeout_s,
    )
    recognizers: dict[Method, Recognizer] = {
        "ocr": OcrRecognizer(settings=settings),
        "yolo": YoloRecognizer(registry=registry),
        "yolo_world": YoloWorldRecognizer(registry=registry),
        "template": TemplateRecognizer(
            store=template_store, max_parallel=settings.template_workers
        ),
    }
    cache: ResultCache
    if settings.result_cache_size > 0:
        cache = LruResultCache(settings.result_cache_size, settings.result_cache_ttl_s)
    else:
        cache = NullResultCache()
    return AppContext(
        settings, registry, template_store, executor, recognizers, cache, template_manager
    )
