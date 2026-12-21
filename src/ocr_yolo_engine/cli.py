"""CLI:serve 启动服务;infer 本地单图推理。重依赖懒加载。"""

from __future__ import annotations

import argparse
import os
import sys

from ocr_yolo_engine.console import make_stdout_safe, print_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ocr-yolo", description="OcrYoloEngine 视觉识别服务")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="启动 HTTP 服务")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)

    infer = sub.add_parser("infer", help="本地单图推理")
    infer.add_argument("image", help="本地图片路径")
    infer.add_argument("--methods", default="ocr", help="逗号分隔:ocr,yolo,yolo_world,template")
    infer.add_argument("--model", default=None)
    infer.add_argument("--templates", default=None, help="逗号分隔模板名")
    infer.add_argument("--conf", type=float, default=None)

    mcp = sub.add_parser("mcp", help="以 MCP stdio 服务运行(供 AI Agent 调用)")
    mcp.add_argument(
        "--allow-root",
        action="append",
        default=[],
        dest="allow_root",
        help="允许 image_path 读取的目录白名单,可重复;不配置则拒绝一切路径(只能传 base64)",
    )
    return parser


def _find_free_port(host: str, start: int, max_tries: int = 10) -> int | None:
    """从 start 开始找一个没被占用的端口,最多尝试 max_tries 个;都被占返回 None。"""
    import socket

    for offset in range(max_tries):
        port = start + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host if host != "0.0.0.0" else "127.0.0.1", port))
                return port
            except OSError:
                continue
    return None


def _cap_decoder(command: str) -> None:
    """在加载 OpenCV 之前,把它的解码像素上限设成与服务的分辨率上限一致。"""
    from ocr_yolo_engine.runtime import OPENCV_PIXEL_LIMIT_ENV, cap_opencv_decode_pixels
    from ocr_yolo_engine.settings import Settings

    if not cap_opencv_decode_pixels(Settings().max_image_pixels) and (
        OPENCV_PIXEL_LIMIT_ENV not in os.environ
    ):  # pragma: no cover - 只在别的代码抢先加载了 OpenCV 时出现
        print(
            f"提示:{command} 启动时 OpenCV 已经加载,它自己的解码像素上限未能设置。"
            "默认配置不受影响;放开了其他图片格式(OYE_ALLOW_UNCHECKED_IMAGE_FORMATS)的,"
            f"请在启动前设置环境变量 {OPENCV_PIXEL_LIMIT_ENV}",
            file=sys.stderr,
        )


def _cmd_serve(args: argparse.Namespace) -> int:
    _cap_decoder("serve")  # 必须先于下面这些会加载 OpenCV 的导入

    import uvicorn  # 懒加载

    from ocr_yolo_engine.service.app import create_app

    port = _find_free_port(args.host, args.port)
    if port is None:
        print(f"端口 {args.port} 起的 10 个端口都被占用，请用 --port 指定其他端口", file=sys.stderr)
        return 1
    if port != args.port:
        print(f"端口 {args.port} 已被占用，自动切换到 {port}")
    browse_host = "localhost" if args.host == "0.0.0.0" else args.host
    print(f"浏览器打开 http://{browse_host}:{port}/docs 查看接口文档")
    uvicorn.run(create_app(), host=args.host, port=port)
    return 0


def _cmd_infer(args: argparse.Namespace) -> int:
    from ocr_yolo_engine.observability.logging import bind_caller, bind_request_id, new_request_id
    from ocr_yolo_engine.pipeline_runner import run_recognition
    from ocr_yolo_engine.schemas import ImageInput, RecognizeRequest
    from ocr_yolo_engine.service.deps import build_context
    from ocr_yolo_engine.settings import Settings

    bind_request_id(new_request_id())
    bind_caller("cli")

    root = os.path.dirname(os.path.realpath(args.image)) or "."
    # 单次推理没有「别的请求」可被拖慢:OCR 一律在本进程内跑,不另起工作进程。
    ctx = build_context(Settings(allowed_path_roots=[root], ocr_workers=0))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    templates = [t.strip() for t in args.templates.split(",")] if args.templates else None
    req = RecognizeRequest(
        image=ImageInput(path=os.path.realpath(args.image)),
        methods=methods,
        model=args.model,
        templates=templates,
        conf_threshold=args.conf,
    )
    resp = run_recognition(ctx, req)
    print_json(resp.model_dump())
    ctx.close()
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    """MCP stdio 服务:stdout 是协议通道,本函数内严禁 print,提示一律走 stderr。"""
    _cap_decoder("mcp")  # 必须先于下面这些会加载 OpenCV 的导入

    from ocr_yolo_engine.mcp_server.server import build_server
    from ocr_yolo_engine.observability.logging import setup_logging
    from ocr_yolo_engine.service.deps import build_context
    from ocr_yolo_engine.settings import Settings

    setup_logging()  # StreamHandler 默认输出 stderr,不污染 stdio 协议帧
    roots = [os.path.realpath(r) for r in args.allow_root]
    if not roots:
        print(
            "提示:未配置 --allow-root,image_path 将拒绝一切路径(仅 image_base64 可用)",
            file=sys.stderr,
        )
    ctx = build_context(Settings(allowed_path_roots=roots))
    server = build_server(ctx)
    try:
        server.run(transport="stdio")
    finally:
        # 客户端断开即退,不留孤儿推理线程与工作进程(对齐 serve 的 lifespan 与 infer 的收尾)。
        ctx.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    make_stdout_safe()  # 帮助与提示都是中文:输出编码写不出时转义,不能因此崩掉
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "infer":
        return _cmd_infer(args)
    if args.command == "mcp":
        return _cmd_mcp(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
