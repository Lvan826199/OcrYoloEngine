"""MCP 装配薄层:唯一 import mcp SDK 的地方(mcp 2.x 的 MCPServer)。

只做「装饰器注册 + 参数转发」,业务逻辑全部在 tools.py;
不暴露 unload/reload 等运维破坏性操作(取舍见 ADR 0008)。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ocr_yolo_engine.mcp_server import tools
from ocr_yolo_engine.schemas import Method
from ocr_yolo_engine.service.deps import AppContext

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查用,运行时懒加载
    from mcp.server.mcpserver import MCPServer


def build_server(ctx: AppContext) -> MCPServer:
    """把纯业务工具函数注册成 MCP 工具;ctx 由闭包注入,不出现在工具入参 schema 里。"""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(
        name="ocr-yolo-engine",
        instructions=(
            "视觉识别服务:给截图找文字和目标的坐标(只负责看,不负责点)。"
            "图片优先用 image_path 传本地路径(需在启动时用 --allow-root 加入白名单);"
            "image_base64 仅用于图片不在磁盘上的场景。"
            "返回里的 center 是目标中心点像素坐标,自动化点击用它。"
        ),
    )

    @server.tool()
    def ocr(
        image_path: str | None = None,
        image_base64: str | None = None,
        roi: dict[str, int] | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """文字识别(OCR):找出截图里的所有文字和坐标。图片优先传 image_path(本地路径),
        image_base64 仅在图片无落盘时使用;roi 可限定只识别 {x,y,w,h} 矩形区域。"""
        return tools.tool_ocr(
            ctx,
            image_path=image_path,
            image_base64=image_base64,
            roi=roi,
            conf_threshold=conf_threshold,
        )

    @server.tool()
    def detect(
        model: str,
        image_path: str | None = None,
        image_base64: str | None = None,
        roi: dict[str, int] | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """目标检测(YOLO):用已登记的模型找特定目标(用 list_models 查可用模型名)。
        图片优先传 image_path;返回每个目标的类别、坐标与置信度。"""
        return tools.tool_detect(
            ctx,
            model=model,
            image_path=image_path,
            image_base64=image_base64,
            roi=roi,
            conf_threshold=conf_threshold,
        )

    @server.tool()
    def detect_open(
        classes: list[str],
        model: str = "yolov8s-world",
        image_path: str | None = None,
        image_base64: str | None = None,
        roi: dict[str, int] | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """开放词汇检测(YOLO-World):用文字描述要找什么(classes,英文效果最好,
        如 ["red button", "health bar"]),无需训练。图片优先传 image_path;
        返回的 label 就是传入的提示词。"""
        return tools.tool_detect_open(
            ctx,
            classes=classes,
            model=model,
            image_path=image_path,
            image_base64=image_base64,
            roi=roi,
            conf_threshold=conf_threshold,
        )

    @server.tool()
    def match(
        templates: list[str],
        image_path: str | None = None,
        image_base64: str | None = None,
        roi: dict[str, int] | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """模板匹配:按已登记的模板图在截图中找相同图标(用 list_templates 查可用模板名)。
        图片优先传 image_path;适合找固定不变的图标。"""
        return tools.tool_match(
            ctx,
            templates=templates,
            image_path=image_path,
            image_base64=image_base64,
            roi=roi,
            conf_threshold=conf_threshold,
        )

    @server.tool()
    def recognize(
        methods: list[Method],
        model: str | None = None,
        templates: list[str] | None = None,
        classes: list[str] | None = None,
        merge: str = "none",
        image_path: str | None = None,
        image_base64: str | None = None,
        roi: dict[str, int] | None = None,
        conf_threshold: float | None = None,
    ) -> dict[str, Any]:
        """多方式混合识别:一次同时跑 ocr / yolo / yolo_world / template 中的多种。
        图片优先传 image_path;merge 可选 none/priority/dedup/concat。"""
        return tools.tool_recognize(
            ctx,
            methods=methods,
            model=model,
            templates=templates,
            classes=classes,
            merge=merge,
            image_path=image_path,
            image_base64=image_base64,
            roi=roi,
            conf_threshold=conf_threshold,
        )

    @server.tool()
    def list_models() -> dict[str, Any]:
        """查看已登记的检测模型(名称与版本),detect/detect_open 的 model 参数从这里选。"""
        return tools.tool_list_models(ctx)

    @server.tool()
    def list_templates() -> dict[str, Any]:
        """查看已登记的模板(名称与版本),match 的 templates 参数从这里选。"""
        return tools.tool_list_templates(ctx)

    return server
