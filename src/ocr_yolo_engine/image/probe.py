"""不解码,只看文件结构:认出格式、取出宽高、核对解码器会照着分配内存的那些字段。

为什么要有这一层:图片的文件大小和解码时占多少内存没有固定关系,而解码器是照着文件里
声明的数字去分配内存的。实测(OpenCV 4.13):

- 一张 137 KB 的单色 PNG(12000x12000)解码时占 800 多 MB;
- 一张 105 字节的 PNG,只是把数据块的长度字段写成 2 GB,解码器先分配 2 GB 再发现读不出来;
- 一张 0.4 KB 的 TIFF,图像只有 16x16,但声明了 16000x16000 的瓦片,解码器占 1 GB。

所以只有「这里认识、且核对过」的格式才交给解码器:PNG / JPEG / GIF / BMP / WebP(截图场景的
主流格式)。别的格式默认不解码(见 `image.loader.decode_image_bytes`)。

宽松程度向解码器看齐:解码器能容忍的结构(JPEG 段之间的杂质字节等)这里也认,否则这类文件
会被误拒;这里拒绝的,都是解码器本来也解不出来的文件(截断、块长度越界等)。
这两点都有对照真实解码器的测试守着(tests/unit/test_image_probe.py、test_decode_memory.py)。
"""

from __future__ import annotations

import struct

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# JPEG 里不带长度字段的标记:TEM(0x01)、RST0~RST7(0xD0~0xD7)、SOI(0xD8)
_JPEG_STANDALONE = frozenset({0x01, *range(0xD0, 0xD9)})
# 帧头 SOF0~SOF15,去掉同一区段里另有含义的 DHT(0xC4)、JPG(0xC8)、DAC(0xCC)
_JPEG_FRAME_HEADERS = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}


def _png(data: bytes) -> tuple[int, int] | None:
    # 签名 8 字节 + IHDR 块 25 字节(长度 4 + 类型 4 + 数据 13 + 校验 4)
    if len(data) < 33 or data[8:16] != b"\x00\x00\x00\rIHDR":
        return None
    width, height = struct.unpack_from(">II", data, 16)
    # 逐块核对长度字段:解码器按块头声明的长度先分配内存再读数据,声明的长度超出文件
    # 实际剩余的字节数时,一个字节被改坏就能让它去要几个 GB。这样的文件它本来也解不出来。
    size = len(data)
    pos = 33
    while pos + 8 <= size:
        (length,) = struct.unpack_from(">I", data, pos)
        if length > size - pos - 8:
            return None
        if data[pos + 4 : pos + 8] == b"IEND":
            break
        pos += 12 + length
    return width, height


def _gif(data: bytes) -> tuple[int, int] | None:
    if len(data) < 10:
        return None
    width, height = struct.unpack_from("<HH", data, 6)
    return width, height


def _bmp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 26:
        return None
    (header_size,) = struct.unpack_from("<I", data, 14)
    if header_size == 12:  # OS/2 的旧式信息头:宽高各 16 位
        width, height = struct.unpack_from("<HH", data, 18)
        return width, height
    if header_size < 16:
        return None
    width, height = struct.unpack_from("<ii", data, 18)
    return width, abs(height)  # 高度为负表示自上而下存储


def _jpeg(data: bytes) -> tuple[int, int] | None:
    """顺着标记段找第一个帧头(SOF)。扫描方式与 libjpeg 一致:段之间的非 0xFF 字节、
    连续的 0xFF、以及 0xFF 0x00 都跳过。"""
    size = len(data)
    pos = 2
    while True:
        pos = data.find(b"\xff", pos)
        if pos == -1:
            return None
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            return None
        marker = data[pos]
        pos += 1
        if marker == 0x00 or marker in _JPEG_STANDALONE:
            continue
        if marker in (0xD9, 0xDA):  # 图像结束 / 扫描段开始:之前没有帧头,解码器也读不了
            return None
        if pos + 2 > size:
            return None
        (length,) = struct.unpack_from(">H", data, pos)
        if marker in _JPEG_FRAME_HEADERS:
            if pos + 7 > size:
                return None
            height, width = struct.unpack_from(">HH", data, pos + 3)
            return width, height
        pos += max(length, 2)


def _webp(data: bytes) -> tuple[int, int] | None:
    if len(data) < 30:
        return None
    kind = data[12:16]
    if kind == b"VP8X":  # 扩展格式:画布宽高各 24 位,存的是减 1 后的值
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    if kind == b"VP8 ":  # 有损:3 字节帧标记 + 起始码 9D 01 2A + 宽高各 14 位
        if data[23:26] != b"\x9d\x01\x2a":
            return None
        width, height = struct.unpack_from("<HH", data, 26)
        return width & 0x3FFF, height & 0x3FFF
    if kind == b"VP8L":  # 无损:签名 0x2F + 宽高各 14 位(减 1 后的值)连着存
        if data[20] != 0x2F:
            return None
        (bits,) = struct.unpack_from("<I", data, 21)
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None


_PNG_ANIMATION_CHUNKS = (b"acTL", b"fcTL", b"fdAT")


def png_without_animation(data: bytes) -> bytes:
    """去掉动画 PNG(APNG)的动画块,剩下的是一张普通 PNG——它的默认图像,也就是不认识
    动画的解码器看到的那张图。不含动画块时原样返回。要求 data 已通过 `probe_image_size`。

    为什么不让解码器自己处理动画:OpenCV 4.13 读动画帧的那段代码遇到损坏的帧数据会直接
    段错误(第一帧取自 fdAT 块、且数据损坏时必现),整个进程退出。普通 PNG 不走那段代码。
    """
    size = len(data)
    pos = 33
    kept = [data[:pos]]
    dropped = False
    while pos + 8 <= size:
        kind = data[pos + 4 : pos + 8]
        end = min(pos + 12 + int.from_bytes(data[pos : pos + 4], "big"), size)
        if kind in _PNG_ANIMATION_CHUNKS:
            dropped = True
        else:
            kept.append(data[pos:end])
        pos = end
        if kind == b"IEND":
            break
    if not dropped:
        return data
    kept.append(data[pos:])
    return b"".join(kept)


_PROBES = {"png": _png, "jpeg": _jpeg, "gif": _gif, "bmp": _bmp, "webp": _webp}

# 能在解码前核对的格式,即默认接受的全部格式(顺序即报错信息里的顺序)
CHECKED_FORMATS = ("png", "jpeg", "bmp", "gif", "webp")


def sniff_image_format(data: bytes) -> str | None:
    """按文件开头的签名判断格式,不认识返回 None。判断依据与 OpenCV 选解码器时相同,
    所以这里说是 PNG 的文件,到了 OpenCV 手里也是交给 PNG 解码器。"""
    if data.startswith(_PNG_SIGNATURE):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if data.startswith(b"BM"):
        return "bmp"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    return None


def probe_image_size(data: bytes) -> tuple[int, int] | None:
    """返回文件声明的 (宽, 高)。不解码,不抛异常。

    返回 None 有两种情况,用 `sniff_image_format` 区分:格式不认识;或者格式认识,
    但文件头不完整、结构有问题(这样的文件解码器也解不出来,不必交给它)。

    带 EXIF 方向标记的 JPEG 解码后宽高可能互换,像素数不变。
    """
    kind = sniff_image_format(data)
    if kind is None:
        return None
    try:
        size = _PROBES[kind](data)
    except (struct.error, IndexError):  # 文件头被截断
        return None
    if size is None or size[0] <= 0 or size[1] <= 0:
        return None
    return size
