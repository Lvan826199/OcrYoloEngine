"""文件头预检(probe_image_size):读到的宽高必须与 OpenCV 实际解码出来的一致。

全部用真实编码出来的图片(cv2.imencode / 入库的真实截图)对照真实解码结果;
个别 OpenCV 自己写不出来的变体(EXIF 方向、内嵌缩略图、自上而下的 BMP 等)在真实文件上
按格式规范改几个字节得到,并同样以 OpenCV 能解码、且尺寸一致为准。
"""

from __future__ import annotations

import random
import struct
from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr_yolo_engine.image.probe import (
    png_without_animation,
    probe_image_size,
    sniff_image_format,
)
from tests.fixtures.big_images import (
    apng_with_separate_default_image,
    png_chunks,
    png_with_extra_chunk,
    png_with_lying_chunk,
    solid_png,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
SIZES = [(1, 1), (37, 211), (640, 360), (1281, 721)]


def _picture(width: int, height: int, channels: int = 3, dtype: type = np.uint8) -> np.ndarray:
    """有渐变也有噪点的图:各编码器都会走到正常的压缩路径。"""
    rng = np.random.default_rng(width * 10007 + height)
    top = 65535 if dtype is np.uint16 else 255
    ramp = np.linspace(0, top, width, dtype=np.float64)[None, :, None]
    noise = rng.integers(0, top // 8 + 1, (height, width, channels))
    image = np.clip(ramp * 0.8 + noise, 0, top).astype(dtype)
    return image[:, :, 0] if channels == 1 else image


def _encode(ext: str, image: np.ndarray, params: tuple[int, ...] = ()) -> bytes:
    ok, buf = cv2.imencode(ext, image, list(params))
    assert ok, f"{ext} 编码失败"
    return bytes(buf.tobytes())


def _decoded_size(data: bytes) -> tuple[int, int]:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert image is not None, "对照前提:OpenCV 应能解码这个文件"
    return image.shape[1], image.shape[0]


# 各格式的常见变体:(用例名, 扩展名, 通道数, 位深, 编码参数)
VARIANTS: list[tuple[str, str, int, type, tuple[int, ...]]] = [
    ("png-bgr", ".png", 3, np.uint8, ()),
    ("png-gray", ".png", 1, np.uint8, ()),
    ("png-bgra", ".png", 4, np.uint8, ()),
    ("png-16bit", ".png", 1, np.uint16, ()),
    ("jpeg-baseline", ".jpg", 3, np.uint8, (cv2.IMWRITE_JPEG_QUALITY, 90)),
    ("jpeg-progressive", ".jpg", 3, np.uint8, (cv2.IMWRITE_JPEG_PROGRESSIVE, 1)),
    ("jpeg-optimized", ".jpg", 3, np.uint8, (cv2.IMWRITE_JPEG_OPTIMIZE, 1)),
    ("jpeg-restart", ".jpg", 3, np.uint8, (cv2.IMWRITE_JPEG_RST_INTERVAL, 4)),
    ("jpeg-gray", ".jpg", 1, np.uint8, ()),
    ("bmp-bgr", ".bmp", 3, np.uint8, ()),
    ("bmp-gray", ".bmp", 1, np.uint8, ()),
    ("bmp-bgra", ".bmp", 4, np.uint8, ()),
    ("webp-lossy", ".webp", 3, np.uint8, (cv2.IMWRITE_WEBP_QUALITY, 80)),
    ("webp-lossless", ".webp", 3, np.uint8, (cv2.IMWRITE_WEBP_QUALITY, 101)),
    ("webp-lossy-alpha", ".webp", 4, np.uint8, (cv2.IMWRITE_WEBP_QUALITY, 80)),
    ("webp-lossless-alpha", ".webp", 4, np.uint8, (cv2.IMWRITE_WEBP_QUALITY, 101)),
    ("gif", ".gif", 3, np.uint8, ()),
]


@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v[0])
def test_probe_matches_real_decode(variant, size):
    _, ext, channels, dtype, params = variant
    width, height = size
    data = _encode(ext, _picture(width, height, channels, dtype), params)

    assert probe_image_size(data) == (width, height)
    assert _decoded_size(data) == (width, height)


@pytest.mark.parametrize(
    "name", ["game_race.jpg", "game_menu.png", "golden_scene.png", "golden_patch.png"]
)
def test_probe_matches_decode_for_repo_screenshots(name):
    data = (FIXTURES / name).read_bytes()
    assert probe_image_size(data) == _decoded_size(data)


def _insert_after_soi(jpeg: bytes, extra: bytes) -> bytes:
    assert jpeg[:2] == b"\xff\xd8"
    return jpeg[:2] + extra + jpeg[2:]


def _segment(marker: int, payload: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def test_jpeg_exif_rotation_keeps_pixel_count():
    """带 EXIF 方向标记的照片:OpenCV 解码时会转 90 度,宽高互换,像素数不变。
    预检读的是文件头里的原始宽高——对「像素数是否超限」的判断没有影响。"""
    jpeg = _encode(".jpg", _picture(640, 360))
    tiff = b"II*\x00" + struct.pack("<IH", 8, 1) + struct.pack("<HHII", 0x0112, 3, 1, 6)
    rotated = _insert_after_soi(jpeg, _segment(0xE1, b"Exif\x00\x00" + tiff + bytes(4)))

    assert probe_image_size(rotated) == (640, 360)
    assert _decoded_size(rotated) == (360, 640)


def test_jpeg_embedded_thumbnail_is_not_mistaken_for_the_image():
    """应用数据段里塞着一整张小 JPEG(相机照片的缩略图就是这样):要按段长度跳过,
    不能把缩略图的尺寸当成整张图的。"""
    thumbnail = _encode(".jpg", _picture(64, 48), (cv2.IMWRITE_JPEG_QUALITY, 50))
    photo = _insert_after_soi(_encode(".jpg", _picture(800, 600)), _segment(0xE2, thumbnail))

    assert probe_image_size(photo) == (800, 600)
    assert _decoded_size(photo) == (800, 600)


def _insert_after_first_segment(jpeg: bytes, extra: bytes) -> bytes:
    """插在第一个标记段(JFIF 的 APP0)之后、下一个标记段之前。"""
    assert jpeg[:3] == b"\xff\xd8\xff"
    (length,) = struct.unpack_from(">H", jpeg, 4)
    cut = 4 + length
    return jpeg[:cut] + extra + jpeg[cut:]


@pytest.mark.parametrize(
    ("label", "extra"),
    [
        ("段之间的填充字节 FF", b"\xff\xff\xff"),
        ("段之间的杂质字节", b"\x12\x34\x56"),
        ("段之间的 FF 00", b"\xff\x00"),
        ("注释段", _segment(0xFE, "中文注释".encode())),
        ("长度为 2 的空段", _segment(0xEF, b"")),
    ],
)
def test_jpeg_tolerates_what_the_decoder_tolerates(label, extra):
    """解码器(libjpeg)能容忍的结构,预检也得认——否则这种文件会绕过解码前的校验。"""
    data = _insert_after_first_segment(_encode(".jpg", _picture(320, 200)), extra)

    assert _decoded_size(data) == (320, 200), f"对照前提:{label} 的文件应能解码"
    assert probe_image_size(data) == (320, 200)


def test_bmp_top_down_and_legacy_header():
    bottom_up = bytearray(_encode(".bmp", _picture(120, 80)))
    struct.pack_into("<i", bottom_up, 22, -80)  # 高度为负 = 自上而下存储
    top_down = bytes(bottom_up)
    assert probe_image_size(top_down) == (120, 80)
    assert _decoded_size(top_down) == (120, 80)

    # OS/2 的 12 字节信息头:宽高各 16 位
    row = (33 * 3 + 3) // 4 * 4
    pixels = bytes(row * 21)
    legacy = (
        b"BM"
        + struct.pack("<IHHI", 26 + len(pixels), 0, 0, 26)
        + struct.pack("<IHHHH", 12, 33, 21, 1, 24)
        + pixels
    )
    assert probe_image_size(legacy) == (33, 21)
    assert _decoded_size(legacy) == (33, 21)


def test_declared_size_is_read_without_decoding_pixel_data():
    """文件头声明 6 万 x 5 万(30 亿像素)、像素数据只有两行:预检照样读出声明的尺寸。"""
    assert probe_image_size(solid_png(60000, 50000, rows=2)) == (60000, 50000)


@pytest.mark.parametrize(
    ("label", "data"),
    [
        ("空", b""),
        ("不是图片", b"not-an-image"),
        ("只有 PNG 签名", b"\x89PNG\r\n\x1a\n"),
        ("只有 JPEG 起始标记", b"\xff\xd8"),
        ("JPEG 没有帧头就到了扫描段", b"\xff\xd8\xff\xda\x00\x08" + bytes(6)),
        ("JPEG 帧头宽度为 0", b"\xff\xd8\xff\xc0\x00\x0b\x08\x00\x10\x00\x00" + bytes(4)),
        ("RIFF 但不是 WebP", b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(24)),
        ("BMP 信息头长度不认识", b"BM" + bytes(12) + struct.pack("<I", 20) + bytes(40)),
    ],
)
def test_unrecognized_or_malformed_returns_none(label, data):
    assert probe_image_size(data) is None, label


@pytest.mark.parametrize("ext", [".tiff", ".jp2", ".ppm"])
def test_formats_outside_the_probe_list_return_none(ext):
    """预检只认截图场景的主流格式;其他格式返回 None(调用方默认不解码这些格式)。"""
    data = _encode(ext, _picture(64, 48))
    assert probe_image_size(data) is None
    assert _decoded_size(data) == (64, 48)


SAMPLES = {
    "png": lambda: _encode(".png", _picture(211, 37)),
    "jpeg": lambda: _encode(".jpg", _picture(211, 37)),
    "bmp": lambda: _encode(".bmp", _picture(211, 37)),
    "gif": lambda: _encode(".gif", _picture(211, 37)),
    "webp-lossy": lambda: _encode(".webp", _picture(211, 37), (cv2.IMWRITE_WEBP_QUALITY, 80)),
    "webp-lossless": lambda: _encode(".webp", _picture(211, 37), (cv2.IMWRITE_WEBP_QUALITY, 101)),
    "webp-alpha": lambda: _encode(".webp", _picture(211, 37, 4), (cv2.IMWRITE_WEBP_QUALITY, 80)),
}


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_truncated_file_never_raises_and_never_lies(kind):
    """文件被截断在任何位置:要么读不出(None),要么读出真实尺寸;不抛异常、不给错数。"""
    data = SAMPLES[kind]()
    answers = {probe_image_size(data[:length]) for length in range(min(len(data), 700) + 1)}

    assert answers <= {None, (211, 37)}
    assert probe_image_size(data) == (211, 37)


@pytest.mark.parametrize("kind", sorted(SAMPLES))
def test_corrupted_header_never_raises(kind):
    """文件头被随机改坏:结果只能是 None 或一对正整数,不能抛异常。"""
    data = SAMPLES[kind]()
    rng = random.Random(20261221)
    for _ in range(400):
        broken = bytearray(data)
        for _ in range(rng.randint(1, 4)):
            broken[rng.randrange(min(len(broken), 64))] = rng.randrange(256)
        answer = probe_image_size(bytes(broken))
        ok = answer is None or (len(answer) == 2 and answer[0] > 0 and answer[1] > 0)
        assert ok, f"{kind}: {answer!r}"


def _raw_decode(data: bytes) -> tuple[int, int] | None:
    """不经过任何检查,直接交给 OpenCV;解不出来返回 None。"""
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return None if image is None else (image.shape[1], image.shape[0])


def _safe_to_hand_to_the_raw_decoder(data: bytes, answer: tuple[int, int] | None) -> bool:
    """对照用例要把改坏的文件直接交给 OpenCV,有两类不能交:声明的图像很大的(它真会去分配),
    以及 PNG 里块长度写得很大的(它按这个长度分配,见 test_decode_memory.py)。"""
    if answer is not None:
        return answer[0] * answer[1] <= 4_000_000
    if sniff_image_format(data) == "png":
        return all(length < 32 * 1024 * 1024 for _, _, length in png_chunks(data))
    return True


def test_agrees_with_decoder_on_corrupted_headers():
    """文件头被改坏之后,预检与解码器的看法必须一致:

    - 预检放行的,解码出来的像素数不能比预检读到的多——否则超限的图会绕过解码前的校验;
    - 预检拒绝的(认得出格式、但读不出尺寸或结构不对),解码器也确实解不出来——否则就是误拒。
    """
    rng = random.Random(826)
    decoded_checked = 0
    rejected_checked = 0
    for kind in sorted(SAMPLES):
        data = SAMPLES[kind]()
        for _ in range(150):
            broken = bytearray(data)
            broken[rng.randrange(min(len(broken), 48))] = rng.randrange(256)
            candidate = bytes(broken)
            answer = probe_image_size(candidate)
            if not _safe_to_hand_to_the_raw_decoder(candidate, answer):
                continue
            decoded = _raw_decode(candidate)
            if answer is None:
                if sniff_image_format(candidate) is not None:
                    rejected_checked += 1
                    assert decoded is None, f"{kind}: 预检拒绝了,OpenCV 却解出了 {decoded}"
            elif decoded is not None:
                decoded_checked += 1
                covered = answer[0] * answer[1] >= decoded[0] * decoded[1]
                assert covered, f"{kind}: 预检 {answer},实际解码 {decoded}"
    assert decoded_checked > 100, f"对照前提:改坏后仍能解码的样本应足够多,实际 {decoded_checked}"
    assert rejected_checked > 50, f"对照前提:被预检拒绝的样本应足够多,实际 {rejected_checked}"


@pytest.mark.parametrize(
    ("ext", "expected"),
    [
        (".png", "png"),
        (".jpg", "jpeg"),
        (".bmp", "bmp"),
        (".gif", "gif"),
        (".webp", "webp"),
        (".tiff", None),
        (".jp2", None),
        (".ppm", None),
        (".ras", None),
    ],
)
def test_sniff_recognizes_exactly_the_formats_that_get_checked(ext, expected):
    data = _encode(ext, _picture(64, 48))
    assert sniff_image_format(data) == expected
    assert (probe_image_size(data) is not None) == (expected is not None)


def test_sniff_of_garbage_is_none():
    for data in (b"", b"\x89PNG", b"\xff\xd8", b"GIF90a" + bytes(20), b"RIFF" + bytes(4) + b"WAVE"):
        assert sniff_image_format(data) is None, data


_ACCEPTED_SIGNATURES = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"\xff\xd8\xff\xe0",
    b"GIF87a",
    b"GIF89a",
    b"BM",
    b"RIFF",
)


def test_other_formats_cannot_hide_behind_an_accepted_signature():
    """预检按文件开头的签名认格式,只核对它认出来的那种格式的结构。如果一个 TIFF 换上 PNG 的
    签名之后 OpenCV 仍然按 TIFF 解了它,核对就落空了。实测:换了签名的文件 OpenCV 一个都解不出来
    (它同样只按开头的签名选解码器,选中的解码器读不懂别的格式)。"""
    samples = {}
    for ext in (".tiff", ".jp2", ".avif", ".hdr", ".ppm", ".ras", ".pfm"):
        if not cv2.haveImageWriter(ext):
            continue  # 有的 OpenCV 构建不带这个格式
        source = _picture(64, 48)
        if ext in (".hdr", ".pfm"):
            source = source.astype(np.float32) / 255
        try:
            ok, buf = cv2.imencode(ext, source)
        except cv2.error:
            continue
        if ok:
            samples[ext] = bytes(buf.tobytes())
    assert len(samples) >= 4, f"对照前提:应有足够多的其他格式可用,实际 {sorted(samples)}"

    for ext, data in samples.items():
        assert sniff_image_format(data) is None and _raw_decode(data) is not None, ext
        disguised = [signature + data[len(signature) :] for signature in _ACCEPTED_SIGNATURES]
        disguised += [signature + data for signature in _ACCEPTED_SIGNATURES]
        disguised.append(b"RIFF" + data[4:8] + b"WEBP" + data[12:])
        recognized = 0
        for candidate in disguised:
            recognized += sniff_image_format(candidate) is not None
            assert _raw_decode(candidate) is None, f"{ext} 换上 {candidate[:8]!r} 后仍被解出来了"
        # 只有 RIFF、后面不是 WEBP 的那两个,预检同样不认;其余都被认成了接受的格式
        assert recognized == len(disguised) - 2


def test_png_every_chunk_must_fit_inside_the_file():
    """PNG 的每个块都声明了自己的数据长度;声明得比文件剩下的还多,这个文件就不交给解码器
    (OpenCV 按声明的长度先分配内存;这样的文件它也解不出来)。恰好放得下的不受影响。"""
    png = _encode(".png", _picture(64, 48))
    chunks = png_chunks(png)
    assert [kind for _, kind, _ in chunks][0] == b"IHDR" and chunks[-1][1] == b"IEND"
    assert probe_image_size(png) == (64, 48)

    for index, (offset, kind, length) in enumerate(chunks):
        remaining = len(png) - offset - 8
        for declared in (remaining + 1, length + 4096, 0x7FFFFFF0, 0xFFFFFFFF):
            lying = png_with_lying_chunk(png, index, declared)
            assert probe_image_size(lying) is None, f"{kind!r} 声明 {declared}"
    # 文件头块的长度只能是 13
    for declared in (0, 4, 12, 14):
        assert probe_image_size(png_with_lying_chunk(png, 0, declared)) is None


def test_png_checks_stop_at_the_end_chunk():
    """结束块(IEND)之后的字节解码器不看,预检也不看;文件在块与块之间截断的,交给解码器判断。"""
    png = _encode(".png", _picture(64, 48))
    assert probe_image_size(png + b"\xff" * 64) == (64, 48)
    assert _decoded_size(png + b"\xff" * 64) == (64, 48)
    without_end = png[: png_chunks(png)[-1][0]]
    assert probe_image_size(without_end) == (64, 48)
    assert _raw_decode(without_end) is None


def test_png_truncated_anywhere_is_rejected_by_the_decoder_too():
    """预检拒绝被截断的 PNG 不算误拒:OpenCV 对任何位置截断的 PNG 都解不出来。"""
    png = _encode(".png", _picture(64, 48))
    for length in range(len(png)):
        assert _raw_decode(png[:length]) is None, length


def _animation(ext: str, frames: list[np.ndarray]) -> bytes:
    animation = cv2.Animation()
    animation.frames = frames
    animation.durations = [50] * len(frames)
    ok, buf = cv2.imencodeanimation(ext, animation)
    assert ok
    return bytes(buf.tobytes())


@pytest.mark.parametrize("alpha", [255, 128, None], ids=["不透明", "半透明", "随机透明度"])
def test_animated_png_is_reduced_to_its_default_image(alpha):
    """动画 PNG 去掉动画块之后是一张普通 PNG;标准的动画 PNG 第一帧就是默认图像,
    所以解出来的图与 OpenCV 自己解动画得到的第一帧逐像素相同。"""
    rng = np.random.default_rng(3)
    frames = []
    for _ in range(3):
        bgr = rng.integers(0, 255, (29, 37, 3), dtype=np.uint8)
        opacity = rng.integers(0, 255, (29, 37), dtype=np.uint8) if alpha is None else alpha
        frames.append(np.dstack([bgr, np.broadcast_to(opacity, (29, 37)).astype(np.uint8)]))
    apng = _animation(".png", frames)
    assert {b"acTL", b"fcTL", b"fdAT"} <= {kind for _, kind, _ in png_chunks(apng)}
    assert probe_image_size(apng) == (37, 29)

    still = png_without_animation(apng)

    assert [kind for _, kind, _ in png_chunks(still)] == [b"IHDR", b"IDAT", b"IEND"]
    decoded = cv2.imdecode(np.frombuffer(still, np.uint8), cv2.IMREAD_COLOR)
    first_frame = cv2.imdecode(np.frombuffer(apng, np.uint8), cv2.IMREAD_COLOR)
    assert np.array_equal(decoded, first_frame)


def test_animated_png_with_a_separate_default_image_yields_the_default_image():
    """动画 PNG 可以带一张不属于动画的默认图像(给不认识动画的软件看的)。OpenCV 直接解这种
    文件得到的是动画的第一帧;去掉动画块之后得到的是默认图像。这是有意的取舍:
    换来的是损坏的动画帧数据不再能让解码器崩溃(见 test_decode_memory.py)。"""
    blue, green, red = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 255, 255)
    frames = [np.full((32, 48, 4), color, dtype=np.uint8) for color in (blue, green, red)]
    apng = apng_with_separate_default_image(_animation(".png", frames))
    kinds = [kind for _, kind, _ in png_chunks(apng)]
    assert kinds == [b"IHDR", b"acTL", b"IDAT", b"fcTL", b"fdAT", b"fcTL", b"fdAT", b"IEND"]

    as_opencv_sees_it = cv2.imdecode(np.frombuffer(apng, np.uint8), cv2.IMREAD_COLOR)
    still = cv2.imdecode(np.frombuffer(png_without_animation(apng), np.uint8), cv2.IMREAD_COLOR)

    assert (as_opencv_sees_it == green[:3]).all(), "对照前提:OpenCV 直接解出的是动画第一帧"
    assert (still == blue[:3]).all()


def test_plain_png_is_returned_as_is():
    png = _encode(".png", _picture(64, 48))
    assert png_without_animation(png) is png
    padded = png + b"trailing"
    assert png_without_animation(padded) is padded


def test_animation_chunks_are_dropped_wherever_they_appear():
    """没有 acTL 的孤立动画块、结束块之后的字节:前者去掉,后者原样保留。"""
    png = _encode(".png", _picture(64, 48))
    stray = png_with_extra_chunk(png, b"fdAT", b"\x00\x00\x00\x01" + b"junk")
    stray = png_with_extra_chunk(stray, b"fcTL", bytes(26)) + b"after-the-end"

    still = png_without_animation(stray)

    assert still == png + b"after-the-end"
