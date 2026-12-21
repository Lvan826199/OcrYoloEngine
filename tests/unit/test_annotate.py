"""draw_detections 单元测试:真实造图 + 真实 Detection,断言真实画框行为。"""

from __future__ import annotations

import numpy as np

from ocr_yolo_engine.preprocessing.annotate import caption_for, draw_detections
from ocr_yolo_engine.schemas import Detection


def _det(
    bbox: list[float],
    *,
    label: str | None,
    text: str | None,
    conf: float,
    source: str = "template",
) -> Detection:
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return Detection(
        source=source,
        label=label,
        text=text,
        confidence=conf,
        bbox=bbox,
        center=[cx, cy],
        bbox_norm=[0.0, 0.0, 0.0, 0.0],
        center_norm=[0.0, 0.0],
    )


def test_draw_detections_keeps_size_and_changes_pixels():
    """画框后图尺寸不变,且像素与原图不全等(确实画了东西),原图不被修改。"""
    img = np.full((80, 100, 3), 255, dtype=np.uint8)
    original = img.copy()
    dets = [
        _det([30.0, 40.0, 42.0, 52.0], label="patch", text=None, conf=0.97),
        _det([10.0, 10.0, 25.0, 25.0], label=None, text="abc", conf=0.55),
    ]

    out = draw_detections(img, dets)

    # 尺寸与输入一致。
    assert out.shape == img.shape
    # 确实画了东西:输出与原图不全等。
    assert not np.array_equal(out, img)
    # 原图未被修改(在副本上作业)。
    assert np.array_equal(img, original)


def test_draw_detections_empty_is_copy():
    """无检测时返回与原图等价的副本,但非同一对象。"""
    img = np.full((40, 40, 3), 128, dtype=np.uint8)
    out = draw_detections(img, [])
    assert np.array_equal(out, img)
    assert out is not img


def test_draw_detections_uses_text_when_no_label():
    """label 缺失时用 text 作为标注前缀,不报错且改变像素。"""
    img = np.full((60, 60, 3), 255, dtype=np.uint8)
    dets = [_det([5.0, 5.0, 30.0, 30.0], label=None, text="hello", conf=0.8)]
    out = draw_detections(img, dets)
    assert not np.array_equal(out, img)


# ---------------------------------------------------------------------------
# 画不出来的文字(中文等):写编号,不写一串问号
# ---------------------------------------------------------------------------

_BOX = [10.0, 30.0, 90.0, 50.0]


def test_caption_is_the_text_itself_when_the_font_can_draw_it():
    assert caption_for(_det(_BOX, label="patch", text=None, conf=0.97), 0) == "patch 0.97"
    assert (
        caption_for(_det(_BOX, label=None, text="Lv.5", conf=0.5, source="ocr"), 3) == "Lv.5 0.50"
    )
    assert caption_for(_det(_BOX, label=None, text=None, conf=0.8), 0) == "0.80"


def test_caption_is_a_reference_when_the_font_cannot_draw_the_text():
    """OpenCV 自带的字体只有 ASCII:中文会画成一串问号(每个字三个),标注图上等于没写。
    改成写「识别方式#下标」,对应返回结果里 method_results.<识别方式>.detections[下标]。"""
    assert caption_for(_det(_BOX, label=None, text="开始游戏", conf=0.98, source="ocr"), 3) == (
        "ocr#3 0.98"
    )
    assert caption_for(_det(_BOX, label="敌人", text=None, conf=0.9, source="yolo"), 0) == (
        "yolo#0 0.90"
    )
    # 中英混排、带换行等控制字符的,同样写编号
    assert caption_for(_det(_BOX, label=None, text="等级 Lv.5", conf=0.7, source="ocr"), 1) == (
        "ocr#1 0.70"
    )
    assert caption_for(_det(_BOX, label=None, text="a\nb", conf=0.7, source="ocr"), 2) == (
        "ocr#2 0.70"
    )


def test_chinese_text_is_drawn_as_its_reference():
    """真实画图:中文那一条画出来的像素,与文字写成「ocr#0」的那一条完全相同。"""
    img = np.full((80, 200, 3), 255, dtype=np.uint8)

    chinese = draw_detections(
        img, [_det(_BOX, label=None, text="开始游戏", conf=0.98, source="ocr")]
    )
    reference = draw_detections(
        img, [_det(_BOX, label=None, text="ocr#0", conf=0.98, source="ocr")]
    )

    assert np.array_equal(chinese, reference)
    question_marks = draw_detections(
        img, [_det(_BOX, label=None, text="?" * 12, conf=0.98, source="ocr")]
    )
    assert not np.array_equal(chinese, question_marks), "不该再是一串问号"


def test_the_reference_counts_within_each_method():
    """编号是这一条在它自己那种识别方式的结果列表里的下标(从 0 开始),不是画的先后顺序。"""
    img = np.full((120, 240, 3), 255, dtype=np.uint8)
    first_box, second_box = [10.0, 20.0, 60.0, 35.0], [10.0, 50.0, 60.0, 65.0]
    third_box = [10.0, 85.0, 60.0, 100.0]
    mixed = [
        _det(first_box, label="patch", text=None, conf=0.9, source="template"),
        _det(second_box, label=None, text="OK", conf=0.9, source="ocr"),
        _det(third_box, label=None, text="设置", conf=0.9, source="ocr"),
    ]
    expected = [
        mixed[0],
        mixed[1],
        _det(third_box, label=None, text="ocr#1", conf=0.9, source="ocr"),
    ]

    assert np.array_equal(draw_detections(img, mixed), draw_detections(img, expected))
