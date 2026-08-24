import pytest

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.service.auth import verify_api_key
from ocr_yolo_engine.settings import Settings


def test_auth_disabled_allows_any():
    verify_api_key(None, Settings(api_keys=[]))


def test_auth_enabled_accepts_valid_key():
    verify_api_key("k1", Settings(api_keys=["k1", "k2"]))


def test_auth_enabled_rejects_missing_or_wrong():
    with pytest.raises(EngineError) as ei:
        verify_api_key(None, Settings(api_keys=["k1"]))
    assert ei.value.code is ErrorCode.UNAUTHORIZED
    assert ei.value.http_status == 401
    with pytest.raises(EngineError) as ei2:
        verify_api_key("bad", Settings(api_keys=["k1"]))
    assert ei2.value.code is ErrorCode.UNAUTHORIZED
    assert ei2.value.http_status == 401


def test_verify_api_key_resolves_caller_name():
    """归因:命中 api_key_names 返回调用方名;有 key 未命名返回 unnamed;关闭鉴权返回 anonymous。"""
    from ocr_yolo_engine.service.auth import verify_api_key

    s = Settings(api_keys=["k1", "k2"], api_key_names={"k1": "agent-01"})
    assert verify_api_key("k1", s) == "agent-01"
    assert verify_api_key("k2", s) == "unnamed"
    assert verify_api_key(None, Settings(api_keys=[])) == "anonymous"
