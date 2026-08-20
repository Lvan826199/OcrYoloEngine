"""OcrYoloEngine:面向自动化测试的视觉识别服务。"""

from importlib.metadata import PackageNotFoundError, version

try:
    # 版本号单点来源:pyproject.toml(经安装元数据读取),避免多处硬编码漂移。
    __version__ = version("ocr-yolo-engine")
except PackageNotFoundError:  # pragma: no cover - 仅未安装场景(如源码目录裸导入)
    __version__ = "0.0.0"
