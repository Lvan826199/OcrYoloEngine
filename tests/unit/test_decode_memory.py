"""解码器内部的内存也要管住:交给它之前先核对文件结构。

解码器是照着文件里声明的数字去分配内存的,而且不只是「宽 x 高」这一处:
OpenCV 4.13 的 PNG 读取器按每个数据块声明的长度先分配、再读数据;TIFF 按声明的瓦片尺寸
分配缓冲区。一百来字节的文件就能让它去要 1~2 GB,文件头里的宽高却小得很。

所以 `decode_image_bytes` 只把核对过结构的文件交给解码器。这里用两种办法验证:
已知会出事的样本逐个验;再把各种格式的真实小图随机改坏几千次,看有没有哪一张能把内存顶上去。

每个用例都在全新的进程里解码(tests/fixtures/decode_runner.py),看进程峰值内存涨了多少——
解码器内部的缓冲区不走 Python 的分配器,tracemalloc 看不到。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from tests.fixtures.big_images import (
    apng_with_broken_first_frame,
    png_chunks,
    png_with_extra_chunk,
    png_with_lying_chunk,
    solid_png,
    tiff_with_huge_tile,
)

ROOT = Path(__file__).resolve().parents[2]
MB = 1024 * 1024
MAX_PIXELS = 1_000_000
# 上限内的图解码只占几 MB;给解码器、报错路径的一次性开销留足余量
GROWTH_LIMIT = 64 * MB


def _run(tmp_path: Path, task: dict[str, Any], *, expect_crash: bool = False) -> dict[str, Any]:
    task_file = tmp_path / "task.json"
    task_file.write_text(json.dumps(task), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith("OPENCV_IO_MAX_IMAGE_")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT), env.get("PYTHONPATH", "")])
    done = subprocess.run(
        [sys.executable, str(ROOT / "tests" / "fixtures" / "decode_runner.py"), str(task_file)],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        cwd=str(ROOT),
        check=False,
    )
    if expect_crash:
        return {"returncode": done.returncode}
    assert done.returncode == 0, done.stderr[-1500:]
    report: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    return report


def _write_samples(tmp_path: Path, samples: list[tuple[str, bytes]]) -> Path:
    directory = tmp_path / "samples"
    directory.mkdir()
    for index, (name, data) in enumerate(samples):
        (directory / f"{index:02d}-{name}").write_bytes(data)
    return directory


def _small_png() -> bytes:
    rng = np.random.default_rng(5)
    ok, buf = cv2.imencode(".png", rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
    assert ok
    return bytes(buf.tobytes())


def _assert_memory_stayed_flat(report: dict[str, Any]) -> None:
    growth = report["growth"]
    if growth is None:  # 这个平台取不到进程峰值内存:只验证结果
        return
    worst = report["worst"]
    assert growth < GROWTH_LIMIT, f"进程峰值内存涨了 {growth / MB:.0f} MB,最严重的样本:{worst}"


def test_files_that_lie_about_their_inner_sizes_never_reach_the_decoder(tmp_path):
    png = _small_png()
    kinds = [kind for _, kind, _ in png_chunks(png)]
    first_idat, iend = kinds.index(b"IDAT"), kinds.index(b"IEND")
    samples = [
        ("png-idat-2gb.png", png_with_lying_chunk(png, first_idat, 0x7FFFFFF0)),
        ("png-text-2gb.png", png_with_extra_chunk(png, b"tEXt", b"x" * 64, declared=0x7FFFFFF0)),
        ("png-iend-300mb.png", png_with_lying_chunk(png, iend, 300 * MB)),
        ("png-idat-over-4gb.png", png_with_lying_chunk(png, first_idat, 0xFFFFFFFF)),
        ("png-idat-one-byte-over.png", png_with_lying_chunk(png, iend - 1, len(png))),
        ("png-header-length.png", png_with_lying_chunk(png, 0, 4)),
        ("tiff-huge-tile.tiff", tiff_with_huge_tile()),
        ("png-12000x12000.png", solid_png(12000, 12000)),
        ("png-intact.png", png),
    ]
    assert len(samples[0][1]) == len(png) and len(samples[6][1]) < 512

    report = _run(
        tmp_path, {"samples_dir": str(_write_samples(tmp_path, samples)), "max_pixels": MAX_PIXELS}
    )

    assert report["outcomes"] == [
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "INVALID_IMAGE",
        "IMAGE_TOO_LARGE",
        "ok 64x48",
    ]
    _assert_memory_stayed_flat(report)


@pytest.mark.parametrize("sample", ["png-idat-300mb", "tiff-tile-8000"])
def test_the_same_tricks_do_blow_up_an_unguarded_decoder(tmp_path, sample):
    """对照:同样的手法(数字写小一点,免得真去要 2 GB)直接交给 OpenCV,内存确实被顶上去。

    这个用例是上一个用例的「地基」:哪天它失败了,说明所用的 OpenCV 不再照着这些字段分配内存,
    上面的样本也就不再说明问题,需要重新找样本(检查本身留着无妨)。
    """
    if sample == "png-idat-300mb":
        png = _small_png()
        first_idat = [kind for _, kind, _ in png_chunks(png)].index(b"IDAT")
        data = png_with_lying_chunk(png, first_idat, 300 * MB)
    else:
        data = tiff_with_huge_tile(8000)
    directory = _write_samples(tmp_path, [(sample, data)])

    report = _run(
        tmp_path, {"samples_dir": str(directory), "max_pixels": MAX_PIXELS, "raw_decoder": True}
    )

    assert report["outcomes"] == ["解码器返回空"]
    if report["growth"] is not None:
        # 判据就是上一个用例的反面:不加检查,涨幅超过带检查时允许的上限。
        # 实测涨幅(GitHub 的 Linux 与 Windows 机器、本机 macOS):PNG 约 300 MB,TIFF 约 244 MB。
        grew = report["growth"] / MB
        assert report["growth"] > GROWTH_LIMIT, f"只涨了 {grew:.0f} MB"


def _animated_png() -> bytes:
    rng = np.random.default_rng(9)
    animation = cv2.Animation()
    animation.frames = [rng.integers(0, 255, (29, 37, 4), dtype=np.uint8) for _ in range(3)]
    animation.durations = [50, 50, 50]
    ok, buf = cv2.imencodeanimation(".png", animation)
    assert ok
    return bytes(buf.tobytes())


def test_animated_png_that_crashes_the_decoder_is_decoded_as_a_still_image(tmp_path):
    """动画的第一帧在 fdAT 块里、而这一帧的数据解不出来的动画 PNG:OpenCV 4.13 直接解会段错误,
    整个进程退出(对照见下一个用例)。

    `decode_image_bytes` 先去掉动画块,解码器看到的是一张普通 PNG(默认图像):照常解出来。
    运行器在子进程里解码,真崩了的话子进程的退出码不为 0,本用例失败。
    """
    apng = _animated_png()
    samples = [("broken-first-frame.png", apng_with_broken_first_frame(apng)), ("intact.png", apng)]

    report = _run(
        tmp_path, {"samples_dir": str(_write_samples(tmp_path, samples)), "max_pixels": MAX_PIXELS}
    )

    assert report["outcomes"] == ["ok 37x29", "ok 37x29"]
    _assert_memory_stayed_flat(report)


@pytest.mark.skipif(
    os.environ.get("OYE_DEMONSTRATE_DECODER_CRASH") != "1",
    reason="会故意让一个子进程段错误(本机会留下一份系统崩溃报告);"
    "设 OYE_DEMONSTRATE_DECODER_CRASH=1 才运行",
)
def test_the_same_animated_png_does_crash_an_unguarded_decoder(tmp_path):
    """对照:上一个用例里的样本不加检查直接交给 OpenCV,解码进程确实崩溃(退出码不为 0)。

    哪天这个用例失败了,说明所用的 OpenCV 已经修好了这个问题;去掉动画块的做法留着无妨
    (动画 PNG 仍然按默认图像识别),上一个用例的样本则不再说明问题。
    """
    sample = apng_with_broken_first_frame(_animated_png())
    directory = _write_samples(tmp_path, [("broken-first-frame.png", sample)])

    crashed = _run(
        tmp_path,
        {"samples_dir": str(directory), "max_pixels": MAX_PIXELS, "raw_decoder": True},
        expect_crash=True,
    )

    assert crashed["returncode"] != 0


def test_random_corruption_cannot_make_the_decoder_grab_memory(tmp_path):
    """21 种真实小图(各格式、各编码变体、含多帧动画)各随机改坏 400 次:
    结果只能是「解码成功且在上限内」或两种业务错误之一,进程内存不能被任何一张顶上去,
    解码器也不能把进程带崩(那样子进程的退出码不为 0)。

    同样的改法不加防护直接交给 OpenCV 4.13,几百次之内就会出现「内存涨 4 GB」和段错误。"""
    report = _run(tmp_path, {"fuzz": {"seed": 20261221, "count": 400}, "max_pixels": MAX_PIXELS})

    outcomes = report["outcomes"]
    assert len(outcomes) == 21 * 400
    unexpected = sorted(
        {o for o in outcomes if not o.startswith("ok ")} - {"INVALID_IMAGE", "IMAGE_TOO_LARGE"}
    )
    assert unexpected == []
    decoded = [o for o in outcomes if o.startswith("ok ")]
    for outcome in set(decoded):
        width, height = (int(n) for n in outcome[3:].split("x"))
        assert width * height <= MAX_PIXELS, outcome
    # 两条路都要走到:改坏之后仍能解码的、被拒绝的,都得有相当数量
    assert len(decoded) > 2000
    assert outcomes.count("INVALID_IMAGE") > 2000
    assert outcomes.count("IMAGE_TOO_LARGE") > 20
    _assert_memory_stayed_flat(report)
