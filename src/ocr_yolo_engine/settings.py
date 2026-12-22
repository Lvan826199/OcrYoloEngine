"""集中配置:环境变量(前缀 OYE_)+ 默认值。"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal, get_args, get_origin

from pydantic import Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Literal["auto", "cpu", "cuda"]


class Settings(BaseSettings):
    # .env 按 utf-8-sig 读:带不带 BOM 都认。Windows 上不少工具存 UTF-8 时会加 BOM,按 utf-8 读的话
    # 它会粘在第一行的名字前面,第一行的配置项就被悄悄忽略了(第一行要是 OYE_API_KEYS,鉴权就没开)。
    model_config = SettingsConfigDict(
        env_prefix="OYE_", env_file=".env", env_file_encoding="utf-8-sig", extra="ignore"
    )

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


_ENV_PREFIX = "OYE_"
# pydantic-settings 说「这一项的值不是 JSON」时的原话(2.2 ~ 2.14 都是这个格式)
_UNPARSABLE = re.compile(r'field "(?P<field>\w+)" from source "(?P<source>\w+)"')
_SOURCES = {"EnvSettingsSource": "环境变量", "DotEnvSettingsSource": ".env 文件"}
_LIST_SHAPE = '["a", "b"]'
_DICT_SHAPE = '{"key": "名字"}'


def bad_settings_report() -> str | None:
    """配置项(环境变量、启动目录下的 .env)读不出来时,给操作的人看的说明;没问题返回 None。

    只有一处问题时第一行就是它;有几处时每处一行(各缩进两格,第一行为空)。
    不带写错的值,字典的键也不带:OYE_API_KEYS / OYE_API_KEY_NAMES 里放的是密钥,而 pydantic
    自己的报错里有 `input_value=…` 和 `api_key_names.<键>`。
    """
    try:
        Settings()
    except ValidationError as exc:
        problems = list(dict.fromkeys(_invalid(error) for error in exc.errors()))
        body = problems[0] if len(problems) == 1 else "".join(f"\n  {p}" for p in problems)
        # 这类错误里看不出值是从哪读来的,把两个来源都说出来
        return f"{body}\n  (配置项写在环境变量里,或者启动目录下的 .env 文件里)"
    except UnicodeDecodeError:
        # .env 是按 UTF-8 读的;旧版记事本存出来的是 GBK,带中文注释就读不出来
        return "启动目录下的 .env 文件不是 UTF-8 编码,读不出来(另存为 UTF-8 即可)"
    except ValueError as exc:
        # pydantic-settings 的 SettingsError:列表 / 字典类型的配置项要写成 JSON,写的不是。
        # 它在各版本里导出的位置不一样(2.2 在 sources 里,2.14 在顶层),共同点是 ValueError 的子类。
        described = _unparsable(str(exc))
        if described is None:
            raise  # 认不出来的错误不乱说,原样抛出
        return described
    return None


def _annotation(field: str) -> Any:
    info = Settings.model_fields.get(field)
    return info.annotation if info is not None else None


def _unparsable(message: str) -> str | None:
    found = _UNPARSABLE.search(message)
    if found is None or found["field"] not in Settings.model_fields:
        return None
    field = found["field"]
    where = _SOURCES.get(found["source"])
    shape = (
        f"列表要写成 {_LIST_SHAPE} 这样"
        if get_origin(_annotation(field)) is list
        else f"要写成 {_DICT_SHAPE} 这样"
    )
    source = f"({where})" if where else ""
    return f"{_ENV_PREFIX}{field.upper()}{source}的值不是合法的 JSON:{shape}"


def _invalid(error: Any) -> str:
    """pydantic 的一条校验错误 → 一句话。只用它的种类与约束,不用它带的输入值。"""
    loc = error["loc"]
    field = str(loc[0]) if loc else ""
    limits = error.get("ctx") or {}
    kind = error["type"]
    if kind == "literal_error" and get_origin(_annotation(field)) is Literal:
        what = f"只能是 {'、'.join(str(choice) for choice in get_args(_annotation(field)))} 之一"
    else:
        what = {
            "int_parsing": "要填整数",
            "float_parsing": "要填数字",
            "bool_parsing": "要填 true 或 false",
            "string_type": "要填字符串",
            "list_type": f"要写成 JSON 列表:{_LIST_SHAPE} 这样",
            "dict_type": f"要写成 JSON 对象:{_DICT_SHAPE} 这样",
            "greater_than_equal": f"不能小于 {limits.get('ge')}",
            "greater_than": f"要大于 {limits.get('gt')}",
            "less_than_equal": f"不能大于 {limits.get('le')}",
            "less_than": f"要小于 {limits.get('lt')}",
        }.get(kind, str(error["msg"]))  # 没列到的种类用 pydantic 的原话(里面不带值)
    name = f"{_ENV_PREFIX}{field.upper()}"
    return f"{name} 里的每一项都{what}" if len(loc) > 1 else f"{name} {what}"
