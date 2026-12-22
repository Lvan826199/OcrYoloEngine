import pytest
from pydantic import ValidationError

from ocr_yolo_engine.settings import Settings


def test_defaults_match_spec():
    s = Settings()
    assert s.device == "auto"
    assert s.default_conf_threshold == 0.25
    assert s.model_cache_size == 3
    assert s.max_workers == 4
    assert s.max_queue == 32
    assert s.request_timeout_s == 30
    assert s.max_image_bytes == 10 * 1024 * 1024
    assert s.max_image_pixels == 4096 * 4096
    assert s.allowed_path_roots == []
    assert s.api_keys == []
    assert s.template_workers == 0  # 0 = 按 CPU 核数自动
    assert s.ocr_workers == 0  # 0 = OCR 在服务进程内推理
    assert s.ocr_worker_threads == 0  # 0 = 不配置 OCR 工作进程的推理线程数


def test_env_override(monkeypatch):
    monkeypatch.setenv("OYE_DEVICE", "cpu")
    monkeypatch.setenv("OYE_MAX_WORKERS", "8")
    monkeypatch.setenv("OYE_API_KEYS", '["k1","k2"]')
    monkeypatch.setenv("OYE_TEMPLATE_WORKERS", "2")
    monkeypatch.setenv("OYE_OCR_WORKERS", "3")
    monkeypatch.setenv("OYE_OCR_WORKER_THREADS", "2")
    s = Settings()
    assert s.device == "cpu"
    assert s.max_workers == 8
    assert s.api_keys == ["k1", "k2"]
    assert s.template_workers == 2
    assert s.ocr_workers == 3
    assert s.ocr_worker_threads == 2


def test_auth_enabled_flag():
    assert Settings(api_keys=[]).auth_enabled is False
    assert Settings(api_keys=["k1"]).auth_enabled is True


@pytest.mark.parametrize(
    "kwargs",
    [
        {"default_conf_threshold": 1.5},
        {"model_cache_size": 0},
        {"result_cache_size": -1},
        {"result_cache_ttl_s": -1},
        {"max_workers": 0},
        {"max_queue": -1},
        {"request_timeout_s": 0},
        {"max_image_bytes": 0},
        {"max_image_pixels": 0},
        {"template_workers": -1},
        {"ocr_workers": -1},
        {"ocr_worker_threads": -1},
    ],
)
def test_invalid_runtime_limits_rejected(kwargs):
    with pytest.raises(ValidationError):
        Settings(**kwargs)


def test_dotenv_file_saved_with_a_byte_order_mark_is_read_in_full(monkeypatch, tmp_path):
    """Windows 上不少工具存 UTF-8 时会在文件开头加一个 BOM(旧版记事本、PowerShell 5 的
    `Out-File -Encoding utf8`)。改之前第一行的配置项因此被悄悄忽略——第一行要是
    OYE_API_KEYS,服务就在没有鉴权的情况下启动了,而且没有任何提示。"""
    (tmp_path / ".env").write_bytes(b"\xef\xbb\xbf" + b'OYE_API_KEYS=["k1"]\nOYE_MAX_WORKERS=7\n')
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.api_keys == ["k1"]
    assert settings.auth_enabled is True
    assert settings.max_workers == 7


def test_dotenv_file_without_a_byte_order_mark_still_reads(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text(
        '# 中文注释\nOYE_API_KEYS=["k1"]\nOYE_MAX_WORKERS=7\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)

    settings = Settings()

    assert settings.api_keys == ["k1"]
    assert settings.max_workers == 7
