"""造「声明的分辨率很大」的真实图片文件,给输入上限的用例用。

- solid_png:逐行喂给 zlib,写出任意尺寸的单色 PNG——文件只有几十到几百 KB,生成它不需要
  先在内存里摆出整张图(12000x12000 的 BGR 图要 432 MB)。写出来的是完全合规的 PNG。
- patch_tiff_size:把一张真实 TIFF 文件头里的宽高改掉,模拟「文件头声明很大、数据其实很小」。
"""

from __future__ import annotations

import struct
import zlib


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(kind + payload)
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", crc)


def solid_png(width: int, height: int, *, rows: int | None = None) -> bytes:
    """8 位灰度、全黑的 PNG。rows 不为 None 时只写这么多行像素(文件头仍声明完整尺寸)。"""
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    compressor = zlib.compressobj(9)
    row = b"\x00" * (width + 1)  # 每行:1 字节滤波类型 + width 字节像素
    parts = [compressor.compress(row) for _ in range(height if rows is None else rows)]
    parts.append(compressor.flush())
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", b"".join(parts))
        + _png_chunk(b"IEND", b"")
    )


def patch_tiff_size(data: bytes, width: int, height: int) -> bytes:
    """改 TIFF 第一个目录里的 ImageWidth(256) 与 ImageLength(257),其余原样。"""
    buf = bytearray(data)
    endian = "<" if data[:2] == b"II" else ">"
    (offset,) = struct.unpack_from(endian + "I", buf, 4)
    (count,) = struct.unpack_from(endian + "H", buf, offset)
    patched = 0
    for index in range(count):
        entry = offset + 2 + index * 12
        tag, kind = struct.unpack_from(endian + "HH", buf, entry)
        if tag in (256, 257):
            value = width if tag == 256 else height
            if kind == 3:  # SHORT:放不下大数,改成 LONG
                struct.pack_into(endian + "H", buf, entry + 2, 4)
            struct.pack_into(endian + "I", buf, entry + 8, value)
            patched += 1
    if patched != 2:
        raise ValueError("没找到 ImageWidth / ImageLength 两个标签")
    return bytes(buf)


def png_chunks(png: bytes) -> list[tuple[int, bytes, int]]:
    """一张完整 PNG 里各个块的 (偏移, 类型, 数据长度)。"""
    found = []
    pos = 8
    while pos + 8 <= len(png):
        (length,) = struct.unpack_from(">I", png, pos)
        found.append((pos, png[pos + 4 : pos + 8], length))
        pos += 12 + length
    return found


def png_with_lying_chunk(png: bytes, index: int, declared: int) -> bytes:
    """把第 index 个块的长度字段改成 declared(其余字节不动)。

    OpenCV 4.13 的 PNG 读取器按这个字段先分配内存再读数据:写成 2 GB,一百来字节的文件
    就能让它去要 2 GB。
    """
    offset = png_chunks(png)[index][0]
    patched = bytearray(png)
    struct.pack_into(">I", patched, offset, declared)
    return bytes(patched)


def png_with_extra_chunk(
    png: bytes, kind: bytes, payload: bytes, *, declared: int | None = None
) -> bytes:
    """在第一个 IDAT 之前插入一个辅助块;declared 不为 None 时块头声明的长度写成它。"""
    position = next(offset for offset, chunk_kind, _ in png_chunks(png) if chunk_kind == b"IDAT")
    chunk = _png_chunk(kind, payload)
    if declared is not None:
        chunk = struct.pack(">I", declared) + chunk[4:]
    return png[:position] + chunk + png[position:]


def tiff_with_huge_tile(tile: int = 16000) -> bytes:
    """图像只有 16x16、却声明了 tile x tile 瓦片的 TIFF(不到 0.5 KB)。

    OpenCV 按瓦片尺寸分配缓冲区:16000x16000 时占 1 GB,而图像本身的尺寸通过任何像素上限。
    """
    data = bytes(256)  # 瓦片数据远少于一块瓦片,不影响解码器先把缓冲区分配出来
    entries = [
        (256, 4, 16),  # ImageWidth
        (257, 4, 16),  # ImageLength
        (258, 3, 8),  # BitsPerSample
        (259, 3, 1),  # Compression:不压缩
        (262, 3, 1),  # PhotometricInterpretation:黑为 0
        (277, 3, 1),  # SamplesPerPixel
        (284, 3, 1),  # PlanarConfiguration
        (322, 4, tile),  # TileWidth
        (323, 4, tile),  # TileLength
        (324, 4, 8 + 2 + 12 * 11 + 4),  # TileOffsets:紧跟在目录之后
        (325, 4, len(data)),  # TileByteCounts
    ]
    out = bytearray(b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", len(entries)))
    for tag, kind, value in entries:
        if kind == 3:
            out += struct.pack("<HHIHH", tag, kind, 1, value, 0)
        else:
            out += struct.pack("<HHII", tag, kind, 1, value)
    return bytes(out + struct.pack("<I", 0) + data)


def apng_with_separate_default_image(apng: bytes) -> bytes:
    """把一张标准的动画 PNG 改成「默认图像不属于动画」:去掉 IDAT 之前的 fcTL,于是 IDAT 只是
    给不认识动画的软件看的默认图像,动画的第一帧改由原来的第二帧担任。结构仍然合法
    (帧数、序号、校验和都重新算过)。"""
    out = [apng[:8]]
    sequence = 0
    seen_idat = False
    frames = sum(1 for _, kind, _ in png_chunks(apng) if kind == b"fcTL")
    for offset, kind, length in png_chunks(apng):
        payload = apng[offset + 8 : offset + 8 + length]
        if kind == b"IDAT":
            seen_idat = True
        if kind == b"fcTL" and not seen_idat:
            continue
        if kind == b"acTL":
            payload = struct.pack(">I", frames - 1) + payload[4:]
        if kind in (b"fcTL", b"fdAT"):
            payload = struct.pack(">I", sequence) + payload[4:]
            sequence += 1
        out.append(struct.pack(">I", len(payload)) + kind + payload)
        out.append(struct.pack(">I", zlib.crc32(kind + payload)))
    return b"".join(out)


def apng_with_broken_first_frame(apng: bytes, row: int = 3) -> bytes:
    """把一张标准的动画 PNG 改成「动画的第一帧在 fdAT 块里,而这一帧的数据解不出来」。

    做法:IDAT 之前的 fcTL 改个名字(于是 IDAT 只是不参与动画的默认图像,动画的第一帧改由后面的
    fcTL + fdAT 提供);再把第一个 fdAT 里第 row 行的「滤波类型」字节改成非法值(合法的只有 0~4)。
    文件结构、各块的长度与校验和都是对的,只是那一帧的像素数据解不出来。
    OpenCV 4.13 直接解这样的文件会段错误,整个进程退出(同类问题见 opencv/opencv#27744)。
    """
    width = struct.unpack(">I", apng[16:20])[0]
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[apng[25]]
    stride = 1 + width * channels * apng[24] // 8
    out = [apng[:8]]
    seen_idat = broken = False
    for offset, kind, length in png_chunks(apng):
        payload = apng[offset + 8 : offset + 8 + length]
        if kind == b"IDAT":
            seen_idat = True
        if kind == b"fcTL" and not seen_idat:
            kind = b"dcTL"
        if kind == b"fdAT" and not broken:
            pixels = bytearray(zlib.decompress(payload[4:]))
            pixels[row * stride] = 9
            payload = payload[:4] + zlib.compress(bytes(pixels))
            broken = True
        out.append(struct.pack(">I", len(payload)) + kind + payload)
        out.append(struct.pack(">I", zlib.crc32(kind + payload)))
    assert seen_idat and broken, "要求传入的是带 fdAT 帧的标准动画 PNG"
    return b"".join(out)
