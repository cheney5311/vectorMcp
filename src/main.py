#!/usr/bin/env python3
"""
产业级 MCP + Skills 智能体服务

主入口文件，调用 mcp.server 模块启动服务。

支持的运行模式:
- mcp: 标准 MCP 协议（stdio）
- http: HTTP API 服务
- agent: 智能体交互模式
- full: 完整模式（MCP + HTTP + Agent）

使用示例:
    # MCP 模式（默认）
    python src/main.py
    
    # HTTP 服务模式
    python src/main.py --mode http --host 0.0.0.0 --port 8080
    
    # 智能体交互模式
    python src/main.py --mode agent
    
    # 完整模式
    python src/main.py --mode full --enable-langgraph
    
    # 启用认证和限流
    python src/main.py --mode http --enable-auth --enable-rate-limit --api-key YOUR_KEY
"""

import sys
from pathlib import Path
from mcp.server import main as server_main

# 添加 src 目录到路径（确保模块可以被正确导入）
src_path = Path(__file__).parent
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))


def main():
    """
    主入口函数
    
    委托给 mcp.server 模块处理所有逻辑
    """
    server_main()


if __name__ == "__main__":
    main()
