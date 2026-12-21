"""一组真实的小图(各种格式与编码变体),以及随机改坏它们的办法。

给「改坏的文件不能让解码器多占内存、不能让别的异常漏出来」这类性质测试用。
改法偏向解码器会拿去分配内存的东西:往任意位置写一个很大的整数(大端 / 小端)、
改几个字节、翻一个比特、截断、把一段重复插入、删掉一段。
"""

from __future__ import annotations

import random
import zlib

import cv2
import numpy as np

WIDTH, HEIGHT = 37, 29


def _encode(ext: str, image: np.ndarray, params: tuple[int, ...] = ()) -> bytes:
    ok, buf = cv2.imencode(ext, image, list(params))
    assert ok, ext
    return bytes(buf.tobytes())


def sample_images() -> dict[str, bytes]:
    """变体名 -> 文件字节。全部由真实编码器写出,内容固定(同一个随机种子)。"""
    rng = np.random.default_rng(11)
    noise = rng.integers(0, 255, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    flat = np.full((HEIGHT, WIDTH, 3), (30, 160, 220), dtype=np.uint8)
    gray = noise[:, :, 0].copy()
    alpha = np.dstack([noise, np.full((HEIGHT, WIDTH), 128, dtype=np.uint8)])
    samples = {
        "png-rgb": _encode(".png", noise),
        "png-flat": _encode(".png", flat),
        "png-gray": _encode(".png", gray),
        "png-rgba": _encode(".png", alpha),
        "png-16bit": _encode(".png", noise.astype(np.uint16) * 257),
        "jpeg-baseline": _encode(".jpg", noise),
        "jpeg-progressive": _encode(".jpg", noise, (cv2.IMWRITE_JPEG_PROGRESSIVE, 1)),
        "jpeg-gray": _encode(".jpg", gray),
        "jpeg-restart": _encode(".jpg", noise, (cv2.IMWRITE_JPEG_RST_INTERVAL, 2)),
        "gif": _encode(".gif", noise),
        "gif-flat": _encode(".gif", flat),
        "bmp-24bit": _encode(".bmp", noise),
        "bmp-8bit": _encode(".bmp", gray),
        "bmp-32bit": _encode(".bmp", alpha),
        "webp-lossy": _encode(".webp", noise, (cv2.IMWRITE_WEBP_QUALITY, 80)),
        "webp-lossless": _encode(".webp", noise, (cv2.IMWRITE_WEBP_QUALITY, 101)),
        "webp-lossless-alpha": _encode(".webp", alpha, (cv2.IMWRITE_WEBP_QUALITY, 101)),
        "webp-lossy-alpha": _encode(".webp", alpha, (cv2.IMWRITE_WEBP_QUALITY, 80)),
    }
    for ext in (".gif", ".webp", ".png"):  # 多帧动画:解码器另有一套处理帧的逻辑
        animation = cv2.Animation()
        animation.frames = [alpha, alpha[::-1].copy(), alpha[:, ::-1].copy()]
        animation.durations = [50, 50, 50]
        ok, buf = cv2.imencodeanimation(ext, animation)
        assert ok, ext
        samples[f"animated-{ext[1:]}"] = bytes(buf.tobytes())
    return samples


_BIG_VALUES = (
    0x7FFFFFFF,
    0xFFFFFFFF,
    0x7FFFFFF0,
    0x10000000,
    0x01000000,
    0x00FFFFFF,
    0x00100000,
    0xFFFF,
    60000,
    0x8000,
    4096,
    1024,
    255,
    0,
)


_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def fix_png_checksums(data: bytearray) -> None:
    """把 PNG 每个块的校验和改对(就地)。不这么做的话,改坏的 PNG 几乎都死在校验这一步,
    解码器深处(解压、滤波、动画帧)的代码根本走不到。"""
    pos = 8
    while pos + 12 <= len(data):
        end = pos + 8 + int.from_bytes(data[pos : pos + 4], "big")
        if end + 4 > len(data):
            return
        data[end : end + 4] = zlib.crc32(bytes(data[pos + 4 : end])).to_bytes(4, "big")
        pos = end + 4


def corrupt(rnd: random.Random, base: bytes) -> bytes:
    """对 base 随机做 1~3 处改动,返回改坏后的字节。

    位置有三成落在开头 64 字节(各格式的文件头都在这里);PNG 有七成的机会在改完之后
    把各块的校验和重新算对。
    """
    data = bytearray(base)
    for _ in range(rnd.choice((1, 1, 1, 2, 3))):
        if not data:
            break
        kind = rnd.random()
        span = min(len(data), 64) if rnd.random() < 0.3 else len(data)
        pos = rnd.randrange(span)
        if kind < 0.30:  # 写一个大整数
            width = rnd.choice((4, 4, 2, 3))
            value = rnd.choice(_BIG_VALUES) & ((1 << (8 * width)) - 1)
            data[pos : pos + width] = value.to_bytes(width, rnd.choice(("big", "little")))
        elif kind < 0.60:  # 随机改 1~4 个字节
            width = rnd.choice((1, 1, 2, 4))
            data[pos : pos + width] = bytes(rnd.randrange(256) for _ in range(width))
        elif kind < 0.72:  # 翻一个比特
            data[pos] ^= 1 << rnd.randrange(8)
        elif kind < 0.80:  # 截断
            del data[pos:]
        elif kind < 0.90:  # 把一段重复插进去
            end = min(len(data), pos + rnd.choice((4, 8, 16, 64)))
            at = rnd.randrange(len(data) + 1)
            data[at:at] = data[pos:end]
        else:  # 删掉一段
            del data[pos : min(len(data), pos + rnd.choice((1, 2, 4, 8, 32)))]
    if data.startswith(_PNG_SIGNATURE) and rnd.random() < 0.7:
        fix_png_checksums(data)
    return bytes(data)
