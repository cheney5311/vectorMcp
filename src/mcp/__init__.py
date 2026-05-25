"""
MCP 控制平面模块 (MCP Control Plane)

实现 Model Context Protocol 服务器：
- 标准 MCP 协议
- API 网关
- HTTP 服务
- 智能体集成
- 技能调用
"""

__version__ = "1.0.0"

from .server import (
    MCPServer,
    create_server,
    run_server,
)
from .protocol import (
    MCPRequest,
    MCPResponse,
    MCPError,
    MCPErrorCode,
    ToolDefinition,
    ToolParameter,
    PromptDefinition,
    PromptArgument,
    ResourceDefinition,
    ServerCapabilities,
    ServerInfo,
)
from .gateway import (
    Gateway,
    GatewayRequest,
    GatewayResponse,
    Router,
    Route,
    Middleware,
    AuthMiddleware,
    RateLimitMiddleware,
    LoggingMiddleware,
    AuthProvider,
    APIKeyAuthProvider,
    JWTAuthProvider,
    AuthType,
    AuthContext,
    AuthCredential,
    RateLimiter,
    MultiLevelRateLimiter,
    RateLimitConfig,
    get_gateway,
)

__all__ = [
    # Server
    "MCPServer",
    "create_server",
    "run_server",
    # Protocol
    "MCPRequest",
    "MCPResponse",
    "MCPError",
    "MCPErrorCode",
    "ToolDefinition",
    "ToolParameter",
    "PromptDefinition",
    "PromptArgument",
    "ResourceDefinition",
    "ServerCapabilities",
    "ServerInfo",
    # Gateway
    "Gateway",
    "GatewayRequest",
    "GatewayResponse",
    "Router",
    "Route",
    "Middleware",
    "AuthMiddleware",
    "RateLimitMiddleware",
    "LoggingMiddleware",
    "AuthProvider",
    "APIKeyAuthProvider",
    "JWTAuthProvider",
    "AuthType",
    "AuthContext",
    "AuthCredential",
    "RateLimiter",
    "MultiLevelRateLimiter",
    "RateLimitConfig",
    "get_gateway",
]
