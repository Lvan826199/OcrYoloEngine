"""MCP 服务封装:把识别能力做成 MCP 工具供 AI Agent 调用(stdio)。

双层结构:`tools.py` 是零 SDK 依赖的纯业务函数(可直接用真实 AppContext 测试);
`server.py` 是唯一 import mcp SDK 的装配薄层(懒加载,不装 mcp extra 不影响其余功能)。
"""
