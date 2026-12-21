"""图片来源加载与解码:base64 / 本地路径(白名单) / 原始字节。

大小限制都在「花钱」之前校验:字节上限先于读文件,格式与分辨率先于解码。
"""

from __future__ import annotations

import base64
import binascii
import os

import cv2
import numpy as np

from ocr_yolo_engine.errors import EngineError, ErrorCode
from ocr_yolo_engine.image.probe import (
    CHECKED_FORMATS,
    png_without_animation,
    probe_image_size,
    sniff_image_format,
)
from ocr_yolo_engine.preprocessing.pipeline import enforce_byte_limit

# OpenCV 自己的解码上限(环境变量 OPENCV_IO_MAX_IMAGE_PIXELS / _WIDTH / _HEIGHT)被触发时,
# 报错信息里带着这个常量名。它在分配图像内存之前就拒绝,对所有格式都有效。
_OPENCV_LIMIT_MARK = "CV_IO_MAX_IMAGE_"

ACCEPTED_FORMATS_TEXT = "PNG / JPEG / BMP / GIF / WebP"


def _too_many_pixels(max_pixels: int | None, pixels: int | None = None) -> EngineError:
    details: dict[str, int] = {}
    if pixels is not None:
        details["pixels"] = pixels
    if max_pixels is not None:
        details["max_pixels"] = max_pixels
    return EngineError(ErrorCode.IMAGE_TOO_LARGE, "图片分辨率超过上限", details=details)


def decode_image_bytes(
    data: bytes, *, max_pixels: int | None = None, allow_unchecked_formats: bool = False
) -> np.ndarray:
    """把图片字节解码为 BGR ndarray;解不出来抛 INVALID_IMAGE,分辨率超限抛 IMAGE_TOO_LARGE。

    解码器是照着文件里声明的数字分配内存的,所以交给它之前先核对(`image.probe`):

    1. 只有能在解码前核对的格式才解码(PNG / JPEG / BMP / GIF / WebP);结构有问题的直接拒绝,
       声明的像素数超过 max_pixels 的直接拒绝——都不解码、不占内存。动画 PNG 只解默认图像。
    2. allow_unchecked_formats 为真时,其他格式(TIFF / JPEG 2000 / AVIF 等)也交给 OpenCV:
       这时只有解码器自身的上限(见 `runtime.cap_opencv_decode_pixels`)把关,它管不到
       解码器内部的缓冲区(实测 0.4 KB 的 TIFF 可以让它占 1 GB),只该在调用方可信时打开。
    3. 解码之后按实际尺寸再校验一次。
    """
    if not data:
        raise EngineError(ErrorCode.INVALID_IMAGE, "图片内容为空")
    kind = sniff_image_format(data)
    if kind is not None:
        declared = probe_image_size(data)
        if declared is None:  # 文件头不完整或结构有问题:解码器也解不出来,不交给它
            raise EngineError(ErrorCode.INVALID_IMAGE, "无法解码为图片")
        if max_pixels is not None and declared[0] * declared[1] > max_pixels:
            raise _too_many_pixels(max_pixels, declared[0] * declared[1])
        if kind == "png":  # 动画 PNG 按静态图解码(只看默认图像),理由见该函数
            data = png_without_animation(data)
    elif not allow_unchecked_formats:
        raise EngineError(
            ErrorCode.INVALID_IMAGE,
            f"不支持的图片格式:只接受 {ACCEPTED_FORMATS_TEXT}",
            details={"accepted_formats": list(CHECKED_FORMATS)},
        )
    try:
        # 显式注解:不同 opencv 发行包的存根对返回值标注不一(Any/ndarray),统一收敛。
        img: np.ndarray | None = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        if _OPENCV_LIMIT_MARK in str(exc):
            raise _too_many_pixels(max_pixels) from exc
        raise EngineError(ErrorCode.INVALID_IMAGE, "无法解码为图片") from exc
    if img is None:
        raise EngineError(ErrorCode.INVALID_IMAGE, "无法解码为图片")
    if max_pixels is not None:
        height, width = img.shape[:2]
        if width * height > max_pixels:
            raise _too_many_pixels(max_pixels, width * height)
    return img


def load_from_base64(b64: str) -> np.ndarray:
    payload = b64.split(",", 1)[1] if b64.startswith("data:") else b64
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise EngineError(ErrorCode.INVALID_IMAGE, "base64 解码失败") from exc
    return decode_image_bytes(data)


def read_path_bytes(path: str, allowed_roots: list[str], max_bytes: int | None = None) -> bytes:
    """读取白名单内本地图片的原始字节(不解码)。

    max_bytes 不为 None 时先看文件大小,超限的文件不读;读的时候最多读「上限 + 1」个字节,
    文件在这之间变大了也不会被整个读进内存。
    """
    real = os.path.realpath(path)
    real_cmp = os.path.normcase(real)
    roots = [os.path.normcase(os.path.realpath(r)) for r in allowed_roots]
    if not any(real_cmp == r or real_cmp.startswith(r + os.sep) for r in roots):
        raise EngineError(
            ErrorCode.PATH_NOT_ALLOWED,
            "路径不在允许的根目录白名单内",
            details={"path": path},
        )
    if not os.path.isfile(real):
        raise EngineError(ErrorCode.INVALID_IMAGE, "文件不存在", details={"path": path})
    if max_bytes is None:
        with open(real, "rb") as fh:
            return fh.read()
    size = os.path.getsize(real)
    if size > max_bytes:
        raise EngineError(
            ErrorCode.IMAGE_TOO_LARGE,
            "图片字节数超过上限",
            details={"bytes": size, "max_bytes": max_bytes},
        )
    with open(real, "rb") as fh:
        data = fh.read(max_bytes + 1)
    enforce_byte_limit(data, max_bytes=max_bytes)
    return data


def load_from_path(
    path: str, allowed_roots: list[str], max_bytes: int | None = None
) -> tuple[bytes, np.ndarray]:
    """加载本地路径图片,返回 (原始字节, BGR 图像);字节上限在解码前校验。"""
    data = read_path_bytes(path, allowed_roots, max_bytes=max_bytes)
    return data, decode_image_bytes(data)
