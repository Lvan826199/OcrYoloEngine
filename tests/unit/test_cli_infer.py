"""`ocr-yolo infer`:本地单图识别。

用真实的图片、真实的模板配置、真实的模板匹配跑命令行本身:
结果以 JSON 打到标准输出;出错时在标准错误里用一两行说清楚,不甩调用栈,标准输出保持为空
(接在后面的 jq 之类不会读到半截内容)。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ocr_yolo_engine import cli
from tests.fixtures.factory import make_blank_scene, write_png

ICON_AT = (100, 60)  # 场景图里图标的左上角;图标 12x12,中心在 (106, 66)


def _icon() -> np.ndarray:
    """一个有纹理的 12x12 图标(黑底、左上一块白、下方一道红条):位置只有一处能完全对上。"""
    icon = np.zeros((12, 12, 3), dtype=np.uint8)
    icon[2:6, 2:6] = 255
    icon[8:10, 3:11] = (0, 0, 255)
    return icon


@pytest.fixture
def workspace(tmp_path, monkeypatch) -> Path:
    """临时目录里一套真实的文件:登记为 patch 的模板图、一张在 ICON_AT 处画着这个图标的场景图。"""
    template = tmp_path / "patch.png"
    write_png(str(template), _icon())
    scene = make_blank_scene(160, 120)
    x, y = ICON_AT
    scene[y : y + 12, x : x + 12] = _icon()
    write_png(str(tmp_path / "scene.png"), scene)
    (tmp_path / "templates.yaml").write_text(
        f"templates:\n  patch:\n    path: {json.dumps(str(template))}\n"
        "    version: v1\n    params:\n      threshold: 0.9\n      scales: [1.0]\n",
        encoding="utf-8",
    )
    (tmp_path / "models.yaml").write_text("models: {}\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("这不是图片\n", encoding="utf-8")
    for key, value in _config_env(tmp_path).items():
        monkeypatch.setenv(key, value)
    return tmp_path


def _config_env(workdir: Path) -> dict[str, str]:
    return {
        "OYE_MODELS_CONFIG_PATH": str(workdir / "models.yaml"),
        "OYE_TEMPLATES_CONFIG_PATH": str(workdir / "templates.yaml"),
        "OYE_MANAGED_TEMPLATES_DIR": str(workdir / "managed"),
    }


def _centers(stdout: str) -> list[list[float]]:
    body = json.loads(stdout)
    return [d["center"] for d in body["method_results"]["template"]["detections"]]


def test_infer_prints_the_result_as_json(workspace, capsys):
    code = cli.main(
        ["infer", str(workspace / "scene.png"), "--methods", "template", "--templates", "patch"]
    )

    captured = capsys.readouterr()
    assert code == 0, captured.err
    centers = _centers(captured.out)
    assert len(centers) == 1
    assert centers[0] == pytest.approx([106, 66], abs=1)


def test_roi_limits_the_search_and_coordinates_stay_in_the_whole_image(workspace, capsys):
    """--roi x,y,w,h:只在这一块里找;返回的坐标仍然是整张图上的坐标。"""
    scene = str(workspace / "scene.png")
    common = ["--methods", "template", "--templates", "patch"]

    assert cli.main(["infer", scene, *common, "--roi", "80,40,60,60"]) == 0
    assert _centers(capsys.readouterr().out)[0] == pytest.approx([106, 66], abs=1)

    assert cli.main(["infer", scene, *common, "--roi", "0,0,60,60"]) == 0
    assert _centers(capsys.readouterr().out) == [], "图标不在这一块里,不该找到"


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("--roi=1,2,3", "--roi 要写成 x,y,w,h 四个整数"),
        ("--roi=a,b,c,d", "--roi 要写成 x,y,w,h 四个整数"),
        ("--roi=10,10,0,5", "--roi 要写成 x,y,w,h 四个整数"),
        ("--roi=-1,0,5,5", "--roi 要写成 x,y,w,h 四个整数"),
        ("--roi=", "--roi 要写成 x,y,w,h 四个整数"),
        ("--conf=1.5", "--conf 要是 0 到 1 之间的数"),
        ("--conf=high", "--conf 要是 0 到 1 之间的数"),
    ],
)
def test_malformed_option_values_are_usage_errors(workspace, capsys, option, expected):
    with pytest.raises(SystemExit) as stopped:
        cli.main(["infer", str(workspace / "scene.png"), option])

    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert expected in captured.err
    assert captured.out == ""


def test_classes_and_roi_reach_the_request():
    """--classes 是开放词汇检测(yolo_world)的提示词,顺序有意义,原样进请求。"""
    args = cli.build_parser().parse_args(
        ["infer", "shot.png", "--methods", "yolo_world", "--model", "world",
         "--classes", "red button, close icon", "--roi", "10,20,300,150", "--conf", "0.3"]
    )  # fmt: skip

    request = cli.build_infer_request(args)

    assert request.methods == ["yolo_world"]
    assert request.model == "world"
    assert request.classes == ["red button", "close icon"]
    assert (request.roi.x, request.roi.y, request.roi.w, request.roi.h) == (10, 20, 300, 150)
    assert request.conf_threshold == 0.3


def test_classes_and_roi_are_optional():
    args = cli.build_parser().parse_args(["infer", "shot.png", "--methods", "ocr"])

    request = cli.build_infer_request(args)

    assert request.classes is None and request.roi is None


@pytest.mark.parametrize(
    ("args", "code", "expected"),
    [
        pytest.param(
            ["nope.png", "--methods", "template", "--templates", "patch"],
            1,
            "识别失败(INVALID_IMAGE):文件不存在",
            id="图片不存在",
        ),
        pytest.param(
            ["notes.txt", "--methods", "template", "--templates", "patch"],
            1,
            "识别失败(INVALID_IMAGE):不支持的图片格式",
            id="不是图片",
        ),
        pytest.param(
            ["scene.png", "--methods", "template", "--templates", "nope"],
            1,
            "识别失败(TEMPLATE_NOT_FOUND):模板 nope 未注册",
            id="模板没登记",
        ),
        pytest.param(
            ["scene.png", "--methods", "yolo", "--model", "nope"],
            1,
            "识别失败(MODEL_NOT_FOUND):模型 nope 未注册",
            id="模型没登记",
        ),
        pytest.param(
            ["scene.png", "--methods", "yolo"],
            2,
            "参数有误:methods 含 yolo 时必须提供 model",
            id="缺模型名",
        ),
        pytest.param(
            ["scene.png", "--methods", "template"],
            2,
            "参数有误:methods 含 template 时必须提供 templates",
            id="缺模板名",
        ),
        pytest.param(
            ["scene.png", "--methods", "ocr,bogus"],
            2,
            "参数有误:--methods 里的 bogus 不是可用的识别方式"
            "(可用:ocr, yolo, yolo_world, template)",
            id="识别方式写错",
        ),
        pytest.param(
            ["scene.png", "--methods", ","],
            2,
            "参数有误:--methods 不能为空(可用:ocr, yolo, yolo_world, template)",
            id="识别方式为空",
        ),
    ],
)
def test_mistakes_are_explained_in_a_line_not_a_traceback(workspace, capsys, args, code, expected):
    image, *rest = args

    result = cli.main(["infer", str(workspace / image), *rest])

    captured = capsys.readouterr()
    assert result == code
    assert expected in captured.err
    assert "Traceback" not in captured.err
    assert len(captured.err.strip().splitlines()) <= 2, captured.err
    assert captured.out == ""


def test_details_say_which_file(workspace, capsys):
    missing = workspace / "nope.png"

    cli.main(["infer", str(missing), "--methods", "template", "--templates", "patch"])

    lines = capsys.readouterr().err.strip().splitlines()
    assert lines[0] == "识别失败(INVALID_IMAGE):文件不存在"
    assert lines[1].startswith("  详情:")
    assert json.loads(lines[1].removeprefix("  详情:")) == {"path": os.path.realpath(missing)}


def test_the_installed_command_behaves_the_same(workspace):
    """真的另起一个进程跑命令行:退出码、标准输出、标准错误与进程内的结果一致。"""
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        **_config_env(workspace),
        "PYTHONPATH": os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHONIOENCODING": "utf-8",
    }

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "ocr_yolo_engine.cli", "infer", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            cwd=workspace,
            timeout=120,
            stdin=subprocess.DEVNULL,
            check=False,
        )

    found = run(
        "scene.png", "--methods", "template", "--templates", "patch", "--roi", "80,40,60,60"
    )
    assert found.returncode == 0, found.stderr
    assert _centers(found.stdout)[0] == pytest.approx([106, 66], abs=1)

    failed = run("scene.png", "--methods", "template", "--templates", "nope")
    assert failed.returncode == 1
    assert failed.stderr.strip() == (
        '识别失败(TEMPLATE_NOT_FOUND):模板 nope 未注册\n  详情:{"template": "nope"}'
    )
    assert failed.stdout == ""


_CHATTY_RECOGNIZER = """
import ctypes
import logging
import os
import sys

from ocr_yolo_engine import cli
from ocr_yolo_engine.recognizers.template import TemplateRecognizer

real_infer = TemplateRecognizer.infer
c_library = ctypes.CDLL("ucrtbase" if os.name == "nt" else None)  # C 运行库:C 扩展的 printf 走它


def chatty_infer(self, image, ctx):
    print("noise: print")
    os.write(1, b"noise: file descriptor 1" + os.linesep.encode())
    c_library.puts(b"noise: C library buffer")
    library = logging.getLogger("chatty-library")
    library.addHandler(logging.StreamHandler(sys.stdout))
    library.warning("noise: logging handler bound to standard output")
    return real_infer(self, image, ctx)


TemplateRecognizer.infer = chatty_infer
sys.exit(cli.main(sys.argv[1:]))
"""


def test_only_the_result_goes_to_standard_output(workspace):
    """识别过程中底层库往标准输出写的东西不能混进结果:标准输出只有那一份 JSON,其余改道去标准错误。

    真实的例子是 PaddleOCR:加载时往标准输出打一行参数、每次识别再打三行耗时,`ocr-yolo infer`
    的结果因此不是合法 JSON(第一次使用下载模型时还有下载提示)。默认测试环境不装 PaddleOCR,
    这里给**真实的模板识别器**包一层:识别之前先用库常见的四种方式往标准输出各写一行
    (print、直接写 1 号文件描述符、识别时才建的写标准输出的日志处理器——PaddleOCR 是这一种、
    C 运行库的 puts——C 扩展的 printf 走的就是它,输出接着管道时先攒在 C 运行库自己的缓冲区里,
    不冲掉的话要等进程退出才写出去,正好落在结果后面),再照常做真实的模板匹配。
    被测的命令行与匹配都是真实的;真实 PaddleOCR 上的兜底见 tests/smoke/ 的
    test_cli_infer_with_real_ocr_prints_only_the_result。
    """
    root = Path(__file__).resolve().parents[2]
    script = workspace / "chatty_cli.py"
    script.write_text(_CHATTY_RECOGNIZER, encoding="utf-8")
    env = {
        **os.environ,
        **_config_env(workspace),
        "PYTHONPATH": os.pathsep.join([str(root / "src"), os.environ.get("PYTHONPATH", "")]),
        "PYTHONIOENCODING": "utf-8",
    }

    done = subprocess.run(
        [sys.executable, str(script), "infer", "scene.png"]
        + ["--methods", "template", "--templates", "patch"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=workspace,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    assert _centers(done.stdout)[0] == pytest.approx([106, 66], abs=1)
    for noise in (
        "noise: print",
        "noise: file descriptor 1",
        "noise: logging handler",
        "noise: C library buffer",
    ):
        assert noise in done.stderr
        assert noise not in done.stdout
