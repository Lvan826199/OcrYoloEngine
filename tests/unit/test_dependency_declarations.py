"""依赖声明防御守门:真实读 pyproject.toml 与 scripts/check.sh,防止平台化约束被回退。

背景(见 plan/2026-08-20-依赖声明平台化防御计划.md):torch/paddle 等 pin 是 Windows
实测结论,必须限定 sys_platform == 'win32',否则会在 Linux 上强行降级已验证环境;
check.sh 的 sync 必须 --inexact,否则会删掉环境里多装的 OCR/YOLO 栈。
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

_ROOT = Path(__file__).parents[2]


def _extras() -> dict[str, list[str]]:
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text("utf-8"))
    return dict(data["project"]["optional-dependencies"])


def _split(dep: str) -> tuple[str, str | None]:
    """返回 (约束部分, marker 部分或 None)。"""
    if ";" in dep:
        spec, marker = dep.split(";", 1)
        return spec.strip(), marker.strip()
    return dep.strip(), None


def test_windows_pins_are_platform_scoped():
    """Windows 实测 pin 必须带 win32 marker,且存在非 win32 的对应声明。"""
    extras = _extras()
    win_pinned = {
        "yolo": ["torch", "torchvision"],
        "ocr": ["paddlepaddle", "albumentations"],
    }
    for extra, packages in win_pinned.items():
        deps = [_split(d) for d in extras[extra]]
        for pkg in packages:
            entries = [(spec, marker) for spec, marker in deps if re.match(rf"{pkg}\b", spec)]
            assert entries, f"{extra} extra 应声明 {pkg}"
            win_entries = [e for e in entries if e[1] and "win32" in e[1]]
            assert win_entries, f"{pkg} 的 Windows pin 必须限定 sys_platform == 'win32'"
            # 上界 pin(如 <2.6)只允许出现在 win32 分支,防止再次约束全平台。
            # 注:非 win32 分支自身的实测上界(如 <2.11)不受此限,故只检查含 win32 上界区间。
            for spec, marker in entries:
                if "<" not in spec:
                    continue
                scoped = bool(marker and "win32" in marker)
                assert scoped, f"{pkg} 的上界约束 {spec!r} 必须带 sys_platform marker"


def test_non_windows_platforms_not_upper_pinned_to_windows_combo():
    """非 win32 平台必须有自己的声明分支(torch/paddlepaddle),不吃 Windows 上界。"""
    extras = _extras()
    for extra, pkg in (("yolo", "torch"), ("ocr", "paddlepaddle")):
        deps = [_split(d) for d in extras[extra]]
        non_win = [
            (spec, marker)
            for spec, marker in deps
            if re.match(rf"{pkg}\b", spec) and marker and "!=" in marker and "win32" in marker
        ]
        assert non_win, f"{extra} extra 应有 {pkg} 的非 win32 声明分支"


def test_lockfile_forks_platform_scoped_packages():
    """uv.lock 必须按平台分叉出两个版本(单版本=解析被归一,Linux 又会被降级到 Windows 组合)。

    uv 的 universal 解析只有在分支约束互斥时才分叉;此测试守住「分叉真实发生」这个结果,
    防止有人把非 win32 下界改回与 win32 上界兼容的区间。
    """
    lock = tomllib.loads((_ROOT / "uv.lock").read_text("utf-8"))
    versions: dict[str, set[str]] = {}
    for pkg in lock["package"]:
        if pkg["name"] in ("torch", "torchvision", "paddlepaddle"):
            versions.setdefault(pkg["name"], set()).add(pkg["version"])
    for name in ("torch", "torchvision", "paddlepaddle"):
        forked = len(versions.get(name, set())) >= 2
        assert forked, f"uv.lock 中 {name} 应按平台分叉出至少 2 个版本,实际:{versions.get(name)}"


def test_clip_git_reference_pins_commit():
    """clip 的 git 直接引用必须钉 40 位 commit,保证可复现。"""
    deps = _extras()["yolo"]
    clip = [d for d in deps if d.strip().startswith("clip")]
    assert clip, "yolo extra 应声明 clip(YOLO-World 的 set_classes 文本编码器依赖)"
    assert re.search(r"@[0-9a-f]{40}\b", clip[0]), "clip git 引用必须钉 40 位 commit"


def test_check_script_syncs_inexact():
    """check.sh 的 uv sync 必须 --inexact:exact 模式会删掉环境里多装的 OCR/YOLO 栈。"""
    content = (_ROOT / "scripts" / "check.sh").read_text("utf-8")
    sync_lines = [
        line
        for line in content.splitlines()
        if re.match(r"\s*uv sync\b", line)  # 只看真实命令行,排除 echo/注释
    ]
    assert sync_lines, "check.sh 应包含 uv sync 步骤"
    for line in sync_lines:
        assert "--inexact" in line, f"check.sh 的 sync 必须带 --inexact: {line.strip()!r}"


def _pinned_python() -> tuple[int, int]:
    """读仓库根的 .python-version(uv 据此选解释器),返回 (主, 次) 版本号。

    不固定时 uv 会挑机器上最新的 Python,而 OCR/YOLO 重依赖的预编译包总是晚于新 Python
    发布,全量安装会直接失败。
    """
    path = _ROOT / ".python-version"
    pinned = path.is_file()
    assert pinned, "仓库必须用 .python-version 固定解释器版本"
    match = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", path.read_text("utf-8").strip())
    assert match, ".python-version 应写成 3.11 或 3.11.9 这样的版本号"
    return int(match.group(1)), int(match.group(2))


def test_pinned_python_has_wheels_for_every_locked_heavy_dependency():
    """固定的 Python 版本,必须在锁文件里每个重依赖版本的预编译包覆盖范围内。

    真实读 uv.lock 里的 wheel 文件名(如 paddlepaddle-3.3.1-cp311-cp311-manylinux...whl):
    这些包没有源码分发,缺对应 cpXY 的 wheel 时 `uv sync --extra ocr --extra yolo` 必然失败
    (2026-12 实际发生:CI 机器自带 Python 3.14,paddlepaddle 3.3.1 只有 cp311~cp313)。
    """
    major, minor = _pinned_python()
    tag = f"cp{major}{minor}"
    lock = tomllib.loads((_ROOT / "uv.lock").read_text("utf-8"))
    checked = 0
    for pkg in lock["package"]:
        if pkg["name"] not in ("torch", "torchvision", "paddlepaddle"):
            continue
        tags = {
            found.group(1)
            for wheel in pkg.get("wheels", [])
            if (found := re.search(r"-(cp\d+)-", wheel["url"].rsplit("/", 1)[-1]))
        }
        label = f"{pkg['name']} {pkg['version']}"
        assert tags, f"{label} 在锁文件里应有预编译包"
        covered = tag in tags
        assert covered, f"固定的 Python {major}.{minor} 不在 {label} 的范围内:{sorted(tags)}"
        checked += 1
    assert checked >= 6, "应覆盖 torch/torchvision/paddlepaddle 各自的两个平台分叉"


def test_pinned_python_satisfies_requires_python():
    """固定版本不得低于 pyproject 声明的最低版本。"""
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text("utf-8"))
    floor = re.match(r">=\s*(\d+)\.(\d+)", data["project"]["requires-python"])
    assert floor, "requires-python 应以 >=X.Y 声明最低版本"
    assert _pinned_python() >= (int(floor.group(1)), int(floor.group(2)))


def test_docker_images_use_the_pinned_python():
    """两个镜像的解释器必须与 .python-version 一致。

    CPU 镜像靠基础镜像自带的 Python;GPU 基础镜像不带 Python,由 uv 下载——
    不显式指定时 uv 会下载最新版,与上面同一个原因导致镜像构建失败。
    """
    major, minor = _pinned_python()
    version = re.escape(f"{major}.{minor}")
    cpu = (_ROOT / "docker" / "Dockerfile.cpu").read_text("utf-8")
    cpu_base = re.search(rf"^FROM python:{version}(-|\s|$)", cpu, re.MULTILINE)
    assert cpu_base, f"Dockerfile.cpu 的基础镜像应为 python:{major}.{minor}-*"
    gpu = (_ROOT / "docker" / "Dockerfile.gpu").read_text("utf-8")
    gpu_pin = re.search(rf"\bUV_PYTHON={version}\b", gpu)
    assert gpu_pin, f"Dockerfile.gpu 必须设置 UV_PYTHON={major}.{minor}"


# ---------------------------------------------------------------------------
# yolo-cpu:与 yolo 相同,只是 Linux 上 torch / torchvision 取不带 CUDA 运行库的构建
# ---------------------------------------------------------------------------


def _uv_settings() -> dict:
    data = tomllib.loads((_ROOT / "pyproject.toml").read_text("utf-8"))
    return dict(data["tool"]["uv"])


def test_cpu_only_extra_lists_exactly_what_the_default_one_does():
    """yolo-cpu 与 yolo 装的是同一套东西,区别只在 Linux 上 torch / torchvision 从哪里取。
    两份清单要一起改:只改一份的话,CPU 镜像里跑的就不是冒烟测过的那套组合。"""
    extras = _extras()

    assert extras["yolo-cpu"] == extras["yolo"]


def test_cpu_only_extra_takes_torch_from_the_cpu_index_on_linux_only():
    """只有 Linux 上有「带 CUDA」与「只有 CPU」两种构建之分(PyPI 上 Linux 的 torch 带着 4 GB 多的
    CUDA 运行库);Windows 与 macOS 上 PyPI 的 torch 本来就是 CPU 构建,不用换地方取。"""
    uv = _uv_settings()

    assert [{"extra": "yolo"}, {"extra": "yolo-cpu"}] in uv["conflicts"]  # 两个不能同时装
    index = {entry["name"]: entry for entry in uv["index"]}["pytorch-cpu"]
    assert index["url"] == "https://download.pytorch.org/whl/cpu"
    assert index["explicit"] is True  # 只给下面点了名的两个包用,别的包不到那里找
    wanted = [{"index": "pytorch-cpu", "extra": "yolo-cpu", "marker": "sys_platform == 'linux'"}]
    assert uv["sources"]["torch"] == wanted
    assert uv["sources"]["torchvision"] == wanted


def test_lockfile_keeps_both_torch_builds_at_the_same_version():
    """锁文件里 Linux 上的 torch / torchvision 各有两份:PyPI 的(带 CUDA)与 CPU 构建(版本号带
    +cpu)。两份的版本号要相同:两个依赖组装出来的是同一个版本的两种构建,不是两个版本。"""
    lock = tomllib.loads((_ROOT / "uv.lock").read_text("utf-8"))
    for name in ("torch", "torchvision"):
        entries = [package for package in lock["package"] if package["name"] == name]
        versions = sorted(package["version"] for package in entries)
        cpu_only = [package for package in entries if package["version"].endswith("+cpu")]
        assert len(cpu_only) == 1, f"{name} 应当恰好有一份 CPU 构建,实际:{versions}"
        assert cpu_only[0]["source"] == {"registry": "https://download.pytorch.org/whl/cpu"}
        same = cpu_only[0]["version"].removesuffix("+cpu")
        assert same in versions, f"{name} 的 CPU 构建与默认的不是同一个版本:{versions}"
