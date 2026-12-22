"""Docker 构建上下文与开箱 demo 资产的守门测试。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_root_dockerignore_keeps_context_small_but_allows_demo_fixtures():
    """文档从仓库根目录 build,因此根 .dockerignore 才是实际生效的文件。"""
    ignore_path = ROOT / ".dockerignore"
    assert ignore_path.is_file()
    body = ignore_path.read_text(encoding="utf-8")

    assert "tests/**" in body
    assert "!tests/fixtures/golden_patch.png" in body
    assert "!tests/fixtures/golden_scene.png" in body
    assert not (ROOT / "docker" / ".dockerignore").exists()


def test_dockerfiles_copy_demo_template_assets():
    """示例模板配置指向 tests/fixtures/golden_patch.png,镜像里必须复制该小资产。"""
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        body = (ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "COPY tests/fixtures/golden_patch.png ./tests/fixtures/golden_patch.png" in body
        assert "COPY tests/fixtures/golden_scene.png ./tests/fixtures/golden_scene.png" in body


def _apt_packages(dockerfile: str) -> set[str]:
    """Dockerfile 里 `apt-get install` 装的包名。"""
    joined = dockerfile.replace("\\\n", " ")
    packages: set[str] = set()
    for line in joined.splitlines():
        if "apt-get install" not in line:
            continue
        arguments = line.split("apt-get install", 1)[1].split("&&", 1)[0]
        packages.update(word for word in arguments.split() if not word.startswith("-"))
    return packages


def test_images_install_git_when_a_dependency_comes_from_a_git_repository():
    """依赖里只要有从 git 仓库装的包,镜像里就得有 git——否则 `uv sync` 装不上,镜像构建不出来。

    v0.3.0 加入开放词汇检测时带进了这样一个包(clip),两个镜像从那时起就构建不出来,
    直到流水线第一次真的去构建才发现。真实的构建由 .github/workflows/docker.yml 核对;
    这条用例让同样的疏漏在默认测试里就露出来。
    """
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    no_longer_needed = "锁文件里已经没有 git 源的依赖,这条用例和镜像里的 git 可以去掉了"
    assert "source = { git = " in lock, no_longer_needed

    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        packages = _apt_packages((ROOT / "docker" / name).read_text(encoding="utf-8"))
        assert "git" in packages, f"{name} 没有安装 git"


def test_images_do_not_keep_the_install_cache():
    """安装依赖时 uv 默认把下载的包留在缓存里,镜像里每个包就存了两份(实测 CPU 镜像 27.7 GB,
    去掉缓存后 14.4 GB)。"""
    for name in ("Dockerfile.cpu", "Dockerfile.gpu"):
        body = (ROOT / "docker" / name).read_text(encoding="utf-8")
        assert "UV_NO_CACHE=1" in body.replace("\\\n", " "), f"{name} 安装依赖时留下了缓存"


def test_cpu_image_installs_the_cpu_only_torch_build():
    """CPU 镜像装 yolo-cpu:Linux 上 PyPI 的 torch 带着 4 GB 多的 CUDA 运行库,没有显卡的镜像里
    用不上。GPU 镜像装默认的 yolo。镜像里实际装的是哪种构建,由镜像构建的流水线核对
    (.github/workflows/docker.yml)。"""
    cpu = (ROOT / "docker" / "Dockerfile.cpu").read_text(encoding="utf-8")
    gpu = (ROOT / "docker" / "Dockerfile.gpu").read_text(encoding="utf-8")

    assert "RUN uv sync --frozen --no-dev --extra ocr --extra yolo-cpu\n" in cpu
    assert "RUN uv sync --frozen --no-dev --extra ocr --extra yolo\n" in gpu
