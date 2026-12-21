"""超大输入在被拒绝之前不吃内存:分辨率上限先于解码,字节上限先于读取。

「没有解码 / 没有读进内存」用 tracemalloc 的峰值来断言:OpenCV 解码出的图像、Python 读进来的
字节都记在它的账上(实测:解码一张 3000x2000 的图,峰值正好是图像本身的 18 MB)。
全部是真实图片文件与真实解码器,没有替身。
"""

from __future__ import annotations

import asyncio
import base64
import os
import sys
import tempfile
import tracemalloc
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import pytest
from starlette.datastructures import UploadFile

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.image.loader import decode_image_bytes, read_path_bytes
from ocr_yolo_engine.pipeline_runner import run_recognition
from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest
from ocr_yolo_engine.service.deps import build_context
from ocr_yolo_engine.service.routes import read_upload
from ocr_yolo_engine.settings import Settings
from ocr_yolo_engine.templates.manager import ManagedTemplateRegistry
from tests.conftest import TEMPLATE_NAME
from tests.fixtures.big_images import (
    apng_with_separate_default_image,
    patch_tiff_size,
    solid_png,
)

MB = 1024 * 1024
DEFAULT_MAX_PIXELS = 4096 * 4096


def _rejected(call: Callable[[], object]) -> tuple[EngineError, int]:
    """执行一次预期被拒绝的调用,返回 (错误, 期间新增内存的峰值字节数)。"""
    tracemalloc.start()
    try:
        with pytest.raises(EngineError) as caught:
            call()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return caught.value, peak


def _encode(ext: str, width: int, height: int, params: tuple[int, ...] = ()) -> bytes:
    rng = np.random.default_rng(width + height)
    image = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, image, list(params))
    assert ok
    return bytes(buf.tobytes())


def test_oversized_png_rejected_without_decoding():
    """6000x5000 的单色 PNG 只有几十 KB,解码要 90 MB:必须在解码之前拒绝。"""
    bomb = solid_png(6000, 5000)
    assert len(bomb) < 100 * 1024

    error, peak = _rejected(lambda: decode_image_bytes(bomb, max_pixels=DEFAULT_MAX_PIXELS))

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details == {"pixels": 30_000_000, "max_pixels": DEFAULT_MAX_PIXELS}
    assert peak < 1 * MB, f"拒绝一张超限图时新增内存峰值 {peak / MB:.1f} MB,说明它被解码了"


@pytest.mark.parametrize(
    ("ext", "params"),
    [
        (".png", ()),
        (".jpg", ()),
        (".bmp", ()),
        (".gif", ()),
        (".webp", (cv2.IMWRITE_WEBP_QUALITY, 80)),
        (".webp", (cv2.IMWRITE_WEBP_QUALITY, 101)),
    ],
    ids=["png", "jpeg", "bmp", "gif", "webp-lossy", "webp-lossless"],
)
def test_mainstream_formats_rejected_without_decoding(ext, params):
    data = _encode(ext, 1200, 900, params)  # 解码后 3.2 MB

    error, peak = _rejected(lambda: decode_image_bytes(data, max_pixels=1_000_000))

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details == {"pixels": 1_080_000, "max_pixels": 1_000_000}
    assert peak < 256 * 1024, f"新增内存峰值 {peak / MB:.2f} MB,说明它被解码了"


def test_image_exactly_at_the_limit_is_accepted():
    data = _encode(".png", 400, 300)
    assert decode_image_bytes(data, max_pixels=400 * 300).shape == (300, 400, 3)
    with pytest.raises(EngineError) as caught:
        decode_image_bytes(data, max_pixels=400 * 300 - 1)
    assert caught.value.code is ErrorCode.IMAGE_TOO_LARGE


def test_limit_is_checked_before_the_pixel_data_is_touched():
    """文件头声明 5000x4000、像素数据只有 3 行:超限时报「太大」;
    上限放宽到装得下时,才轮到解码器发现数据不全。"""
    data = solid_png(5000, 4000, rows=3)

    with pytest.raises(EngineError) as too_large:
        decode_image_bytes(data, max_pixels=DEFAULT_MAX_PIXELS)
    assert too_large.value.code is ErrorCode.IMAGE_TOO_LARGE

    with pytest.raises(EngineError) as broken:
        decode_image_bytes(data, max_pixels=10**9)
    assert broken.value.code is ErrorCode.INVALID_IMAGE


@pytest.mark.parametrize("ext", [".tiff", ".jp2", ".ppm", ".hdr"])
def test_formats_that_cannot_be_checked_are_not_decoded_by_default(ext):
    """解码前核对不了的格式默认不交给解码器(理由见 tests/unit/test_decode_memory.py):
    报错里写明接受哪些格式。显式放开之后照常解码。"""
    image = np.random.default_rng(1).integers(0, 255, (48, 64, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(ext, image.astype(np.float32) if ext == ".hdr" else image)
    assert ok
    data = bytes(buf.tobytes())

    error, peak = _rejected(lambda: decode_image_bytes(data, max_pixels=DEFAULT_MAX_PIXELS))

    assert error.code is ErrorCode.INVALID_IMAGE
    assert error.message == "不支持的图片格式:只接受 PNG / JPEG / BMP / GIF / WebP"
    assert error.details == {"accepted_formats": ["png", "jpeg", "bmp", "gif", "webp"]}
    assert peak < 64 * 1024
    allowed = decode_image_bytes(data, max_pixels=DEFAULT_MAX_PIXELS, allow_unchecked_formats=True)
    assert allowed.shape == (48, 64, 3)


def test_bytes_that_are_not_an_image_get_the_same_answer():
    with pytest.raises(EngineError) as caught:
        decode_image_bytes(b"this is not an image" * 10)
    assert caught.value.code is ErrorCode.INVALID_IMAGE
    assert caught.value.details == {"accepted_formats": ["png", "jpeg", "bmp", "gif", "webp"]}


def test_recognized_format_with_a_broken_header_is_not_handed_to_the_decoder():
    """认得出是 PNG / JPEG,但文件头读不全:解码器也解不出来,直接报「无法解码」。"""
    for data in (_encode(".png", 40, 30)[:20], _encode(".jpg", 40, 30)[:30]):
        with pytest.raises(EngineError) as caught:
            decode_image_bytes(data, max_pixels=DEFAULT_MAX_PIXELS)
        assert caught.value.code is ErrorCode.INVALID_IMAGE
        assert caught.value.message == "无法解码为图片"
        assert caught.value.details == {}


def test_unchecked_format_is_still_limited_after_decoding():
    """放开之后,这些格式仍然按解码后的实际尺寸校验。"""
    data = _encode(".tiff", 400, 300)
    with pytest.raises(EngineError) as caught:
        decode_image_bytes(data, max_pixels=1000, allow_unchecked_formats=True)
    assert caught.value.code is ErrorCode.IMAGE_TOO_LARGE
    assert caught.value.details == {"pixels": 120_000, "max_pixels": 1000}


def test_decoder_own_limit_is_reported_as_too_large():
    """声明 6 万 x 5 万(30 亿像素)的 TIFF:OpenCV 自己在分配内存之前就拒绝了(它的上限是
    2^30 像素)。这种拒绝要翻译成「图片太大」,不能当成未知异常冒出去。"""
    small = _encode(".tiff", 64, 48)
    data = patch_tiff_size(small, 60000, 50000)

    error, peak = _rejected(
        lambda: decode_image_bytes(
            data, max_pixels=DEFAULT_MAX_PIXELS, allow_unchecked_formats=True
        )
    )

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details == {"max_pixels": DEFAULT_MAX_PIXELS}
    assert peak < 1 * MB


def test_decoder_own_limit_without_a_configured_limit():
    with pytest.raises(EngineError) as caught:
        decode_image_bytes(solid_png(40000, 40000, rows=2))
    assert caught.value.code is ErrorCode.IMAGE_TOO_LARGE


def test_animated_png_is_decoded_as_its_default_image():
    """动画 PNG 交给解码器之前先去掉动画部分,解出来的是它的默认图像。

    用一张「默认图像(纯蓝)不属于动画、动画第一帧是纯绿」的动画 PNG 来分辨:OpenCV 直接解
    得到的是绿色的第一帧;经 `decode_image_bytes` 得到的是蓝色的默认图像。
    不让解码器碰动画帧,是因为帧数据损坏时它会段错误(见 test_decode_memory.py)。
    """
    blue, green, red = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)
    animation = cv2.Animation()
    animation.frames = [np.full((32, 48, 4), color, dtype=np.uint8) for color in (blue, green, red)]
    animation.durations = [50, 50, 50]
    ok, buf = cv2.imencodeanimation(".png", animation)
    assert ok
    apng = apng_with_separate_default_image(bytes(buf.tobytes()))
    unguarded = cv2.imdecode(np.frombuffer(apng, np.uint8), cv2.IMREAD_COLOR)
    assert (unguarded == green[:3]).all(), "对照前提:OpenCV 直接解出的是动画第一帧"

    decoded = decode_image_bytes(apng, max_pixels=DEFAULT_MAX_PIXELS)

    assert decoded.shape == (32, 48, 3)
    assert (decoded == blue[:3]).all()


def test_empty_bytes_are_an_invalid_image():
    with pytest.raises(EngineError) as caught:
        decode_image_bytes(b"")
    assert caught.value.code is ErrorCode.INVALID_IMAGE
    assert caught.value.message == "图片内容为空"


def test_oversized_file_is_rejected_without_reading_it(tmp_path):
    path = tmp_path / "huge.bin"
    path.write_bytes(bytes(8 * MB))

    error, peak = _rejected(lambda: read_path_bytes(str(path), [str(tmp_path)], max_bytes=1024))

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details == {"bytes": 8 * MB, "max_bytes": 1024}
    assert peak < 256 * 1024, f"新增内存峰值 {peak / MB:.2f} MB,说明文件被整个读进来了"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="只有 Linux 有 /proc 这类伪文件")
def test_file_whose_reported_size_is_wrong_is_still_not_read_whole():
    """文件系统报的大小不一定可信:/proc 下的文件报 0 字节,读起来却有内容(正在被写入的文件
    同理)。所以除了先看大小,读的时候也只读「上限 + 1」个字节。"""
    path = "/proc/self/status"
    assert os.path.getsize(path) == 0
    with open(path, "rb") as fh:
        assert len(fh.read()) > 100

    with pytest.raises(EngineError) as caught:
        read_path_bytes(path, ["/proc"], max_bytes=10)

    assert caught.value.code is ErrorCode.IMAGE_TOO_LARGE
    assert caught.value.details == {"bytes": 11, "max_bytes": 10}


def test_file_within_the_limit_is_read(tmp_path):
    path = tmp_path / "ok.png"
    data = _encode(".png", 40, 30)
    path.write_bytes(data)
    assert read_path_bytes(str(path), [str(tmp_path)], max_bytes=len(data)) == data


def _upload_of(size: int, *, declared: int | None) -> UploadFile:
    spooled = tempfile.SpooledTemporaryFile(max_size=64 * 1024)  # noqa: SIM115 - 交给 UploadFile 关闭
    spooled.write(bytes(size))
    spooled.seek(0)
    return UploadFile(spooled, size=declared, filename="upload.bin")


@pytest.mark.parametrize("declared", [8 * MB, None], ids=["带大小", "不带大小"])
def test_oversized_upload_is_rejected_without_reading_it(declared):
    """上传的文件已经被框架存到临时文件里了:超限时不能再整个读进内存。
    没有大小信息时,最多只读「上限 + 1」个字节就能下结论。"""
    upload = _upload_of(8 * MB, declared=declared)
    try:
        error, peak = _rejected(lambda: asyncio.run(read_upload(upload, max_bytes=1024)))
    finally:
        asyncio.run(upload.close())

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    # 有大小信息时报的是文件的实际大小(没有去读);没有时读到「上限 + 1」个字节就停
    assert error.details == {"bytes": declared or 1025, "max_bytes": 1024}
    assert peak < 256 * 1024, f"新增内存峰值 {peak / MB:.2f} MB,说明上传的文件被整个读进来了"


def test_upload_within_the_limit_is_read_in_full():
    upload = _upload_of(4096, declared=4096)
    try:
        assert asyncio.run(read_upload(upload, max_bytes=4096)) == bytes(4096)
    finally:
        asyncio.run(upload.close())


def test_pipeline_rejects_oversized_image_without_decoding():
    ctx = build_context(Settings(api_keys=[]))
    request = RecognizeRequest(
        image=ImageInput(base64=base64.b64encode(solid_png(6000, 5000)).decode()),
        methods=["template"],
        templates=[TEMPLATE_NAME],
    )
    try:
        error, peak = _rejected(lambda: run_recognition(ctx, request))
    finally:
        ctx.close()

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details == {"pixels": 30_000_000, "max_pixels": DEFAULT_MAX_PIXELS}
    assert peak < 2 * MB, f"新增内存峰值 {peak / MB:.1f} MB,说明超限图被解码了"


def test_template_upload_is_limited_like_request_images(tmp_path):
    """上传模板走的是另一条解码路径:同样要有分辨率上限,同样不能先解码。"""
    manager = ManagedTemplateRegistry(
        str(tmp_path / "managed"), max_image_pixels=DEFAULT_MAX_PIXELS
    )
    bomb = solid_png(6000, 5000)

    error, peak = _rejected(lambda: manager.save_template("big", "v1", {}, bomb))

    assert error.code is ErrorCode.IMAGE_TOO_LARGE
    assert error.details["pixels"] == 30_000_000
    assert peak < 1 * MB, f"新增内存峰值 {peak / MB:.1f} MB,说明超限的模板图被解码了"
    assert manager.load() == {}
    assert not any(Path(tmp_path / "managed").rglob("*.png"))


def test_template_upload_within_the_limit_still_works(tmp_path):
    manager = ManagedTemplateRegistry(
        str(tmp_path / "managed"), max_image_pixels=DEFAULT_MAX_PIXELS
    )
    spec = manager.save_template("ok", "v1", {}, _encode(".png", 40, 30))
    assert os.path.isfile(spec.path)
