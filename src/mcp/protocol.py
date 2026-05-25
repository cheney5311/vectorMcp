"""
MCP 协议定义

实现 Model Context Protocol 的核心数据结构。
增强版本支持：
- 生产级错误处理（追踪、重试、详细信息）
- 请求验证和上下文管理
- 工具元数据（版本、权限、缓存）
- 提示词模板处理
- 资源访问控制
- 监控集成
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, TypeVar, Union, cast
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, IntEnum
from typing import Any, Dict, List, Optional, TypeVar, Union, cast

from pydantic import BaseModel, Field, field_validator

# 尝试导入项目内部模块
try:
    from common.utils import (
        generate_id, 
        generate_request_id, 
        generate_trace_id,
        hash_dict
    )
except ImportError:
    # 如果导入失败，提供简单实现
    import uuid
    def generate_id(prefix: str = "", length: int = 12) -> str:
        uid = uuid.uuid4().hex[:length]
        return f"{prefix}-{uid}" if prefix else uid
    
    def generate_request_id() -> str:
        return generate_id("req", 16)
    
    def generate_trace_id() -> str:
        return generate_id("trace", 16)
    
    def hash_dict(d: dict) -> str:
        import json
        s = json.dumps(d, sort_keys=True, default=str)
        return hashlib.sha256(s.encode()).hexdigest()[:16]

try:
    from common.types import ErrorCode as CommonErrorCode
except ImportError:
    CommonErrorCode = None


# ========== 类型变量 ==========
T = TypeVar('T')


# ========== MCP 错误码 ==========

class MCPErrorCode(IntEnum):
    """
    MCP 错误码
    
    遵循 JSON-RPC 2.0 错误码规范：
    - -32700 到 -32600: 预留给 JSON-RPC
    - -32099 到 -32000: 服务器自定义错误
    """
    # JSON-RPC 标准错误
    PARSE_ERROR = -32700           # 解析错误
    INVALID_REQUEST = -32600       # 无效请求
    METHOD_NOT_FOUND = -32601      # 方法未找到
    INVALID_PARAMS = -32602        # 无效参数
    INTERNAL_ERROR = -32603        # 内部错误
    
    # MCP 服务器错误 (-32099 到 -32000)
    SERVER_ERROR = -32099          # 服务器通用错误
    SERVER_NOT_INITIALIZED = -32098  # 服务器未初始化
    SERVER_BUSY = -32097           # 服务器繁忙
    
    # 工具相关错误 (-32001 到 -32010)
    TOOL_NOT_FOUND = -32001        # 工具未找到
    TOOL_EXECUTION_ERROR = -32002  # 工具执行错误
    TOOL_TIMEOUT = -32003          # 工具执行超时
    TOOL_INVALID_INPUT = -32004    # 工具输入无效
    TOOL_PERMISSION_DENIED = -32005 # 工具权限不足
    TOOL_DISABLED = -32006         # 工具已禁用
    TOOL_RATE_LIMITED = -32007     # 工具调用频率限制
    
    # 认证授权错误 (-32011 到 -32020)
    AUTHENTICATION_ERROR = -32011  # 认证错误
    AUTHORIZATION_ERROR = -32012   # 授权错误
    TOKEN_EXPIRED = -32013         # 令牌过期
    TOKEN_INVALID = -32014         # 令牌无效
    SESSION_EXPIRED = -32015       # 会话过期
    
    # 资源相关错误 (-32021 到 -32030)
    RESOURCE_NOT_FOUND = -32021    # 资源未找到
    RESOURCE_ACCESS_DENIED = -32022 # 资源访问拒绝
    RESOURCE_UNAVAILABLE = -32023  # 资源不可用
    RESOURCE_CONFLICT = -32024     # 资源冲突
    
    # 提示词相关错误 (-32031 到 -32040)
    PROMPT_NOT_FOUND = -32031      # 提示词未找到
    PROMPT_INVALID_ARGS = -32032   # 提示词参数无效
    PROMPT_TEMPLATE_ERROR = -32033 # 提示词模板错误
    
    # 限流熔断错误 (-32041 到 -32050)
    RATE_LIMIT_ERROR = -32041      # 速率限制
    CIRCUIT_BREAKER_OPEN = -32042  # 熔断器打开
    QUEUE_FULL = -32043            # 队列已满
    
    # 超时错误 (-32051 到 -32060)
    TIMEOUT_ERROR = -32051         # 通用超时
    CONNECTION_TIMEOUT = -32052    # 连接超时
    READ_TIMEOUT = -32053          # 读取超时
    
    # 系统错误 (-32061 到 -32070)
    OUT_OF_MEMORY = -32061         # 内存不足
    DISK_FULL = -32062             # 磁盘已满
    SERVICE_UNAVAILABLE = -32063   # 服务不可用
    
    @property
    def message(self) -> str:
        """获取错误码的默认消息"""
        messages = {
            self.PARSE_ERROR: "Parse error",
            self.INVALID_REQUEST: "Invalid request",
            self.METHOD_NOT_FOUND: "Method not found",
            self.INVALID_PARAMS: "Invalid params",
            self.INTERNAL_ERROR: "Internal error",
            self.SERVER_ERROR: "Server error",
            self.SERVER_NOT_INITIALIZED: "Server not initialized",
            self.SERVER_BUSY: "Server busy",
            self.TOOL_NOT_FOUND: "Tool not found",
            self.TOOL_EXECUTION_ERROR: "Tool execution error",
            self.TOOL_TIMEOUT: "Tool execution timeout",
            self.TOOL_INVALID_INPUT: "Tool invalid input",
            self.TOOL_PERMISSION_DENIED: "Tool permission denied",
            self.TOOL_DISABLED: "Tool disabled",
            self.TOOL_RATE_LIMITED: "Tool rate limited",
            self.AUTHENTICATION_ERROR: "Authentication error",
            self.AUTHORIZATION_ERROR: "Authorization error",
            self.TOKEN_EXPIRED: "Token expired",
            self.TOKEN_INVALID: "Token invalid",
            self.SESSION_EXPIRED: "Session expired",
            self.RESOURCE_NOT_FOUND: "Resource not found",
            self.RESOURCE_ACCESS_DENIED: "Resource access denied",
            self.RESOURCE_UNAVAILABLE: "Resource unavailable",
            self.RESOURCE_CONFLICT: "Resource conflict",
            self.PROMPT_NOT_FOUND: "Prompt not found",
            self.PROMPT_INVALID_ARGS: "Prompt invalid arguments",
            self.PROMPT_TEMPLATE_ERROR: "Prompt template error",
            self.RATE_LIMIT_ERROR: "Rate limit exceeded",
            self.CIRCUIT_BREAKER_OPEN: "Circuit breaker open",
            self.QUEUE_FULL: "Queue full",
            self.TIMEOUT_ERROR: "Request timeout",
            self.CONNECTION_TIMEOUT: "Connection timeout",
            self.READ_TIMEOUT: "Read timeout",
            self.OUT_OF_MEMORY: "Out of memory",
            self.DISK_FULL: "Disk full",
            self.SERVICE_UNAVAILABLE: "Service unavailable"
        }
        return messages.get(self, "Unknown error")
    
    @property
    def should_retry(self) -> bool:
        """是否应该重试"""
        return self in {
            self.INTERNAL_ERROR,
            self.SERVER_ERROR,
            self.SERVER_BUSY,
            self.TOOL_TIMEOUT,
            self.TOOL_RATE_LIMITED,
            self.RESOURCE_UNAVAILABLE,
            self.RATE_LIMIT_ERROR,
            self.CIRCUIT_BREAKER_OPEN,
            self.QUEUE_FULL,
            self.TIMEOUT_ERROR,
            self.CONNECTION_TIMEOUT,
            self.READ_TIMEOUT,
            self.SERVICE_UNAVAILABLE
        }
    
    @property
    def http_status(self) -> int:
        """对应的 HTTP 状态码"""
        status_map = {
            self.PARSE_ERROR: 400,
            self.INVALID_REQUEST: 400,
            self.METHOD_NOT_FOUND: 404,
            self.INVALID_PARAMS: 400,
            self.INTERNAL_ERROR: 500,
            self.AUTHENTICATION_ERROR: 401,
            self.AUTHORIZATION_ERROR: 403,
            self.TOKEN_EXPIRED: 401,
            self.TOKEN_INVALID: 401,
            self.TOOL_NOT_FOUND: 404,
            self.RESOURCE_NOT_FOUND: 404,
            self.PROMPT_NOT_FOUND: 404,
            self.RATE_LIMIT_ERROR: 429,
            self.TOOL_RATE_LIMITED: 429,
            self.TIMEOUT_ERROR: 408,
            self.SERVICE_UNAVAILABLE: 503,
        }
        return status_map.get(self, 500)
    
    @classmethod
    def from_common_error(cls, code: Any) -> "MCPErrorCode":
        """从通用错误码转换"""
        if CommonErrorCode is None:
            return cls.INTERNAL_ERROR
        
        mapping = {
            "PARAM_ERROR": cls.INVALID_PARAMS,
            "VALIDATION_ERROR": cls.INVALID_PARAMS,
            "NOT_FOUND": cls.RESOURCE_NOT_FOUND,
            "AUTH_ERROR": cls.AUTHENTICATION_ERROR,
            "PERMISSION_DENIED": cls.AUTHORIZATION_ERROR,
            "FORBIDDEN": cls.AUTHORIZATION_ERROR,
            "TOKEN_EXPIRED": cls.TOKEN_EXPIRED,
            "TOKEN_INVALID": cls.TOKEN_INVALID,
            "TIMEOUT": cls.TIMEOUT_ERROR,
            "LIMIT_ERROR": cls.RATE_LIMIT_ERROR,
            "SKILL_ERROR": cls.TOOL_EXECUTION_ERROR,
        }
        
        code_str = str(code.value) if hasattr(code, 'value') else str(code)
        return mapping.get(code_str, cls.INTERNAL_ERROR)


class MCPError(BaseModel):
    """
    MCP 错误
    
    生产级错误模型，支持：
    - 追踪 ID（关联分布式追踪）
    - 时间戳（精确错误发生时间）
    - 详细信息（调试用）
    - 重试提示（是否可重试）
    - 结构化数据（附加错误上下文）
    """
    code: int
    message: str
    data: Optional[Any] = None
    
    # 生产级扩展字段
    trace_id: Optional[str] = Field(default=None, description="追踪ID")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="错误发生时间"
    )
    detail: Optional[str] = Field(default=None, description="详细错误信息（调试用）")
    retryable: bool = Field(default=False, description="是否可重试")
    retry_after: Optional[int] = Field(default=None, description="建议重试等待时间（秒）")
    
    @classmethod
    def from_code(
        cls,
        code: MCPErrorCode,
        message: Optional[str] = None,
        data: Optional[Any] = None,
        trace_id: Optional[str] = None,
        detail: Optional[str] = None,
        retry_after: Optional[int] = None
    ) -> "MCPError":
        """从错误码创建错误"""
        return cls(
            code=code.value,
            message=message or code.message,
            data=data,
            trace_id=trace_id,
            detail=detail,
            retryable=code.should_retry,
            retry_after=retry_after if code.should_retry else None
        )
    
    @classmethod
    def parse_error(cls, detail: Optional[str] = None) -> "MCPError":
        """解析错误"""
        return cls.from_code(MCPErrorCode.PARSE_ERROR, detail=detail)
    
    @classmethod
    def invalid_request(cls, detail: Optional[str] = None) -> "MCPError":
        """无效请求"""
        return cls.from_code(MCPErrorCode.INVALID_REQUEST, detail=detail)
    
    @classmethod
    def method_not_found(cls, method: str) -> "MCPError":
        """方法未找到"""
        return cls.from_code(
            MCPErrorCode.METHOD_NOT_FOUND, 
            message=f"Method not found: {method}",
            data={"method": method}
        )
    
    @classmethod
    def invalid_params(cls, detail: str, param_name: Optional[str] = None) -> "MCPError":
        """参数无效"""
        data = {"param": param_name} if param_name else None
        return cls.from_code(MCPErrorCode.INVALID_PARAMS, detail=detail, data=data)
    
    @classmethod
    def internal_error(cls, detail: Optional[str] = None, trace_id: Optional[str] = None) -> "MCPError":
        """内部错误"""
        return cls.from_code(MCPErrorCode.INTERNAL_ERROR, detail=detail, trace_id=trace_id)
    
    @classmethod
    def tool_not_found(cls, tool_name: str) -> "MCPError":
        """工具未找到"""
        return cls.from_code(
            MCPErrorCode.TOOL_NOT_FOUND,
            message=f"Tool not found: {tool_name}",
            data={"tool": tool_name}
        )
    
    @classmethod
    def tool_execution_error(
        cls, 
        tool_name: str, 
        detail: str, 
        trace_id: Optional[str] = None
    ) -> "MCPError":
        """工具执行错误"""
        return cls.from_code(
            MCPErrorCode.TOOL_EXECUTION_ERROR,
            message=f"Tool execution failed: {tool_name}",
            detail=detail,
            data={"tool": tool_name},
            trace_id=trace_id
        )
    
    @classmethod
    def rate_limit(cls, retry_after: int = 60) -> "MCPError":
        """速率限制"""
        return cls.from_code(
            MCPErrorCode.RATE_LIMIT_ERROR,
            retry_after=retry_after,
            data={"retry_after": retry_after}
        )
    
    @classmethod
    def timeout(cls, timeout_seconds: float, operation: Optional[str] = None) -> "MCPError":
        """超时错误"""
        msg = f"Operation timed out after {timeout_seconds}s"
        if operation:
            msg = f"{operation} timed out after {timeout_seconds}s"
        return cls.from_code(
            MCPErrorCode.TIMEOUT_ERROR,
            message=msg,
            data={"timeout": timeout_seconds, "operation": operation}
        )
    
    @classmethod
    def authentication_error(cls, detail: Optional[str] = None) -> "MCPError":
        """认证错误"""
        return cls.from_code(MCPErrorCode.AUTHENTICATION_ERROR, detail=detail)
    
    @classmethod
    def authorization_error(cls, resource: Optional[str] = None, action: Optional[str] = None) -> "MCPError":
        """授权错误"""
        data = {}
        if resource:
            data["resource"] = resource
        if action:
            data["action"] = action
        return cls.from_code(
            MCPErrorCode.AUTHORIZATION_ERROR,
            data=data if data else None
        )
    
    def to_dict(self, include_internal: bool = False) -> dict:
        """
        转换为字典
        
        Args:
            include_internal: 是否包含内部调试信息
        """
        result = {
            "code": self.code,
            "message": self.message
        }
        if self.data is not None:
            result["data"] = self.data
        if self.trace_id:
            result["trace_id"] = self.trace_id
        if self.retryable:
            result["retryable"] = True
            if self.retry_after:
                result["retry_after"] = self.retry_after
        if include_internal and self.detail:
            result["detail"] = self.detail
        return result


# ========== 请求上下文 ==========

@dataclass
class RequestContext:
    """
    请求上下文
    
    携带请求的元数据，用于追踪、审计和访问控制
    """
    request_id: str = field(default_factory=generate_request_id)
    trace_id: str = field(default_factory=generate_trace_id)
    tenant_id: str = "default"
    user_id: Optional[str] = None
    session_id: Optional[str] = None
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    roles: List[str] = field(default_factory=list)
    permissions: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    timeout: float = 30.0  # 请求超时（秒）
    priority: int = 5  # 优先级 1-10
    extra: Dict[str, Any] = field(default_factory=dict)
    
    def has_permission(self, permission: str) -> bool:
        """检查是否有权限"""
        return permission in self.permissions or "admin" in self.roles
    
    def has_role(self, role: str) -> bool:
        """检查是否有角色"""
        return role in self.roles
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "client_ip": self.client_ip,
            "timestamp": self.timestamp.isoformat(),
            "timeout": self.timeout,
            "priority": self.priority
        }


class MCPRequest(BaseModel):
    """
    MCP 请求
    
    增强版本支持：
    - 请求 ID 和追踪 ID
    - 请求上下文
    - 参数验证
    - 超时控制
    """
    jsonrpc: str = "2.0"
    id: Optional[Union[int, str]] = None
    method: str
    params: Optional[Dict[str, Any]] = None
    
    # 生产级扩展
    request_id: str = Field(default_factory=generate_request_id)
    trace_id: Optional[str] = Field(default=None, description="分布式追踪ID")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="请求时间戳"
    )
    timeout: Optional[float] = Field(default=None, description="请求超时（秒）")
    context: Optional[Dict[str, Any]] = Field(default=None, description="请求上下文")
    
    @field_validator('method')
    @classmethod
    def validate_method(cls, v: str) -> str:
        """验证方法名"""
        if not v or not v.strip():
            raise ValueError("Method name cannot be empty")
        # MCP 方法名格式：category/action 或 category.action
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_./]*$', v):
            raise ValueError(f"Invalid method name format: {v}")
        return v
    
    def get_param(self, name: str, default: Any = None) -> Any:
        """获取参数值"""
        if self.params is None:
            return default
        return self.params.get(name, default)
    
    def require_param(self, name: str) -> Any:
        """获取必需参数，如果不存在则抛出异常"""
        params = self.params
        # pylint: disable=unsupported-membership-test
        if params is None or (isinstance(params, dict) and name not in params):
            raise ValueError(f"Required parameter missing: {name}")
        
        return params.get(name)
    
    def validate_params(self, schema: Dict[str, Any]) -> List[str]:
        """
        验证参数
        
        Args:
            schema: JSON Schema 格式的参数定义
            
        Returns:
            验证错误列表（空列表表示验证通过）
        """
        errors = []
        params = self.params or {}
        
        # 检查必需参数
        required = schema.get("required", [])
        for name in required:
            if name not in params:
                errors.append(f"Missing required parameter: {name}")
        
        # 检查参数类型
        properties = schema.get("properties", {})
        for name, value in params.items():
            if name in properties:
                prop = properties[name]
                expected_type = prop.get("type")
                if expected_type:
                    if not self._check_type(value, expected_type):
                        errors.append(
                            f"Parameter '{name}' should be {expected_type}, "
                            f"got {type(value).__name__}"
                        )
                # 检查枚举值
                enum_values = prop.get("enum")
                if enum_values and value not in enum_values:
                    errors.append(
                        f"Parameter '{name}' must be one of {enum_values}"
                    )
        
        return errors
    
    def _check_type(self, value: Any, expected: str) -> bool:
        """检查值类型"""
        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict,
            "null": type(None)
        }
        expected_types = type_map.get(expected)
        if expected_types is None:
            return True
        return isinstance(value, expected_types)
    
    def get_context(self) -> RequestContext:
        """获取请求上下文"""
        ctx = RequestContext(
            request_id=self.request_id,
            trace_id=self.trace_id or generate_trace_id()
        )
        if self.timeout:
            ctx.timeout = self.timeout
        
        context = getattr(self, "context", None)
        if context:
            ctx.tenant_id = context.get("tenant_id", "default")
            ctx.user_id = context.get("user_id")
            ctx.session_id = context.get("session_id")
            ctx.roles = context.get("roles", [])
            ctx.permissions = context.get("permissions", [])
            ctx.extra = {k: v for k, v in context.items() 
                        if k not in {"tenant_id", "user_id", "session_id", "roles", "permissions"}}
        return ctx
    
    def with_trace(self, trace_id: str) -> "MCPRequest":
        """设置追踪 ID"""
        self.trace_id = trace_id
        return self
    
    def with_timeout(self, timeout: float) -> "MCPRequest":
        """设置超时"""
        self.timeout = timeout
        return self
    
    def to_dict(self) -> dict:
        """转换为标准 JSON-RPC 格式"""
        result = {
            "jsonrpc": self.jsonrpc,
            "method": self.method
        }
        if self.id is not None:
            result["id"] = self.id
        if self.params:
            result["params"] = self.params
        return result
    
    def to_full_dict(self) -> dict:
        """转换为完整字典（包含扩展字段）"""
        result = self.to_dict()
        result["request_id"] = self.request_id
        if self.trace_id:
            result["trace_id"] = self.trace_id
        result["timestamp"] = self.timestamp
        if self.timeout:
            result["timeout"] = self.timeout
        if self.context:
            result["context"] = self.context
        return result


@dataclass
class ResponseMetrics:
    """响应指标"""
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    duration_ms: float = 0.0
    tokens_used: Dict[str, int] = field(default_factory=dict)
    cost: float = 0.0
    retry_count: int = 0
    cache_hit: bool = False
    
    def finish(self):
        """完成计时"""
        self.end_time = datetime.now()
        self.duration_ms = (self.end_time - self.start_time).total_seconds() * 1000
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "duration_ms": self.duration_ms,
            "tokens_used": self.tokens_used if self.tokens_used else None,
            "cost": self.cost if self.cost > 0 else None,
            "retry_count": self.retry_count if self.retry_count > 0 else None,
            "cache_hit": self.cache_hit if self.cache_hit else None
        }


class MCPResponse(BaseModel):
    """
    MCP 响应
    
    增强版本支持：
    - 响应指标（耗时、token 消耗等）
    - 追踪关联
    - 缓存信息
    - 分页结果
    """
    jsonrpc: str = "2.0"
    id: Optional[Union[int, str]] = None
    result: Optional[Any] = None
    error: Optional[MCPError] = None
    
    # 生产级扩展
    request_id: Optional[str] = Field(default=None, description="关联的请求ID")
    trace_id: Optional[str] = Field(default=None, description="追踪ID")
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="响应时间戳"
    )
    duration_ms: Optional[float] = Field(default=None, description="处理耗时（毫秒）")
    server_version: Optional[str] = Field(default=None, description="服务器版本")
    
    # 额外元数据
    meta: Optional[Dict[str, Any]] = Field(default=None, description="响应元数据")
    
    @property
    def is_success(self) -> bool:
        """是否成功"""
        return self.error is None
    
    @property
    def is_error(self) -> bool:
        """是否错误"""
        return self.error is not None
    
    @classmethod
    def success(
        cls, 
        req_id: Optional[Union[int, str]], 
        result: Any,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        duration_ms: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None
    ) -> "MCPResponse":
        """创建成功响应"""
        return cls(
            id=req_id, 
            result=result,
            request_id=request_id,
            trace_id=trace_id,
            duration_ms=duration_ms,
            meta=meta
        )
    
    @classmethod
    def create_error_response(
        cls,
        req_id: Optional[Union[int, str]],
        code: MCPErrorCode,
        message: str,
        data: Optional[Any] = None,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        detail: Optional[str] = None
    ) -> "MCPResponse":
        """创建错误响应"""
        err = MCPError.from_code(
            code, 
            message=message, 
            data=data, 
            trace_id=trace_id,
            detail=detail
        )
        return cls(
            id=req_id,
            error=err,
            request_id=request_id,
            trace_id=trace_id
        )
    
    @classmethod
    def from_error(
        cls,
        req_id: Optional[Union[int, str]],
        error: MCPError,
        request_id: Optional[str] = None
    ) -> "MCPResponse":
        """从错误对象创建响应"""
        return cls(
            id=req_id,
            error=error,
            request_id=request_id,
            trace_id=error.trace_id
        )
    
    @classmethod
    def from_request(
        cls,
        request: MCPRequest,
        result: Optional[Any] = None,
        error: Optional[MCPError] = None,
        duration_ms: Optional[float] = None
    ) -> "MCPResponse":
        """从请求创建响应"""
        return cls(
            id=request.id,
            result=result,
            error=error,
            request_id=request.request_id,
            trace_id=request.trace_id,
            duration_ms=duration_ms
        )
    
    @classmethod
    def from_exception(
        cls,
        req_id: Optional[Union[int, str]],
        exc: Exception,
        request_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        include_traceback: bool = False
    ) -> "MCPResponse":
        """从异常创建错误响应"""
        import traceback
        
        detail = None
        if include_traceback:
            detail = traceback.format_exc()
        
        error = MCPError.from_code(
            MCPErrorCode.INTERNAL_ERROR,
            message=str(exc),
            trace_id=trace_id,
            detail=detail
        )
        return cls(
            id=req_id,
            error=error,
            request_id=request_id,
            trace_id=trace_id
        )
    
    def with_meta(self, key: str, value: Any) -> "MCPResponse":
        """添加元数据"""
        if self.meta is None:
            self.meta = {}
        self.meta[key] = value
        return self
    
    def with_pagination(
        self, 
        total: int, 
        page: int, 
        page_size: int,
        has_next: bool = False
    ) -> "MCPResponse":
        """添加分页信息"""
        return self.with_meta("pagination", {
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": (total + page_size - 1) // page_size if page_size > 0 else 0,
            "has_next": has_next,
            "has_prev": page > 1
        })
    
    def with_cache_info(self, hit: bool, ttl: Optional[int] = None) -> "MCPResponse":
        """添加缓存信息"""
        cache_info = {"hit": hit}
        if ttl is not None:
            cache_info["ttl"] = ttl
        return self.with_meta("cache", cache_info)
    
    def to_dict(self, include_internal: bool = False) -> dict:
        """
        转换为 JSON-RPC 格式
        
        Args:
            include_internal: 是否包含内部信息（调试用）
        """
        result = {
            "jsonrpc": self.jsonrpc
        }
        
        if self.id is not None:
            result["id"] = self.id
        
        if self.error:
            result["error"] = self.error.to_dict(include_internal=include_internal)
        elif self.result is not None:
            result["result"] = self.result
        else:
            # 没有 result 也没有 error，返回 null result
            result["result"] = None
        
        return result
    
    def to_full_dict(self) -> dict:
        """转换为完整字典（包含扩展字段）"""
        result = self.to_dict()
        
        if self.request_id:
            result["request_id"] = self.request_id
        if self.trace_id:
            result["trace_id"] = self.trace_id
        result["timestamp"] = self.timestamp
        if self.duration_ms is not None:
            result["duration_ms"] = self.duration_ms
        if self.server_version:
            result["server_version"] = self.server_version
        if self.meta:
            result["meta"] = self.meta
        
        return result


# ========== Tool 定义 ==========

class ToolCategory(str, Enum):
    """工具分类"""
    GENERAL = "general"           # 通用工具
    DATA = "data"                 # 数据处理
    FILE = "file"                 # 文件操作
    NETWORK = "network"           # 网络请求
    DATABASE = "database"         # 数据库操作
    AI = "ai"                     # AI/ML 相关
    UTILITY = "utility"           # 实用工具
    SYSTEM = "system"             # 系统操作
    CUSTOM = "custom"             # 自定义


class ToolParameter(BaseModel):
    """
    工具参数
    
    增强版本支持：
    - 更多类型定义
    - 格式验证
    - 示例值
    - 安全配置
    """
    name: str = Field(..., description="参数名称")
    type: str = Field(default="string", description="参数类型")
    description: str = Field(default="", description="参数描述")
    required: bool = Field(default=True, description="是否必需")
    default: Optional[Any] = Field(default=None, description="默认值")
    enum: Optional[List[str]] = Field(default=None, description="枚举值")
    
    # 增强字段
    format: Optional[str] = Field(default=None, description="格式（如 email, uri, date-time）")
    pattern: Optional[str] = Field(default=None, description="正则表达式模式")
    min_length: Optional[int] = Field(default=None, description="最小长度")
    max_length: Optional[int] = Field(default=None, description="最大长度")
    minimum: Optional[float] = Field(default=None, description="最小值")
    maximum: Optional[float] = Field(default=None, description="最大值")
    examples: Optional[List[Any]] = Field(default=None, description="示例值")
    sensitive: bool = Field(default=False, description="是否敏感数据")
    
    def to_json_schema(self) -> dict:
        """转换为 JSON Schema 格式"""
        schema = {
            "type": self.type,
            "description": self.description
        }
        
        if self.enum:
            schema["enum"] = self.enum
        if self.default is not None:
            schema["default"] = self.default
        if self.format:
            schema["format"] = self.format
        if self.pattern:
            schema["pattern"] = self.pattern
        if self.min_length is not None:
            schema["minLength"] = self.min_length
        if self.max_length is not None:
            schema["maxLength"] = self.max_length
        if self.minimum is not None:
            schema["minimum"] = self.minimum
        if self.maximum is not None:
            schema["maximum"] = self.maximum
        if self.examples:
            schema["examples"] = self.examples
        
        return schema
    
    def validate_value(self, value: Any) -> List[str]:
        """
        验证参数值
        
        Returns:
            验证错误列表（空列表表示通过）
        """
        errors = []
        
        # 类型检查
        type_map = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict
        }
        
        expected = type_map.get(self.type)
        if expected and not isinstance(value, expected):
            errors.append(f"Expected {self.type}, got {type(value).__name__}")
            return errors  # 类型错误后不继续验证
        
        # 字符串验证
        if isinstance(value, str):
            if self.min_length is not None and len(value) < self.min_length:
                errors.append(f"Length must be at least {self.min_length}")
            if self.max_length is not None and len(value) > self.max_length:
                errors.append(f"Length must be at most {self.max_length}")
            if self.pattern:
                if not re.match(self.pattern, value):
                    errors.append(f"Value does not match pattern: {self.pattern}")
        
        # 数值验证
        if isinstance(value, (int, float)):
            if self.minimum is not None and value < self.minimum:
                errors.append(f"Value must be at least {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                errors.append(f"Value must be at most {self.maximum}")
        
        # 枚举验证
        if self.enum and value not in self.enum:
            errors.append(f"Value must be one of: {self.enum}")
        
        return errors


@dataclass
class ToolMetadata:
    """
    工具元数据
    
    描述工具的版本、权限、配置等信息
    """
    version: str = "1.0.0"
    author: str = ""
    category: ToolCategory = ToolCategory.GENERAL
    tags: List[str] = field(default_factory=list)
    
    # 权限配置
    required_permissions: List[str] = field(default_factory=list)
    required_roles: List[str] = field(default_factory=list)
    
    # 执行配置
    timeout: float = 30.0         # 执行超时（秒）
    max_retries: int = 3          # 最大重试次数
    retry_delay: float = 1.0      # 重试延迟（秒）
    rate_limit: Optional[float] = None  # 速率限制（QPS）
    
    # 缓存配置
    cacheable: bool = False       # 是否可缓存
    cache_ttl: int = 300          # 缓存 TTL（秒）
    cache_key_params: List[str] = field(default_factory=list)  # 缓存键参数
    
    # 状态
    enabled: bool = True          # 是否启用
    deprecated: bool = False      # 是否已弃用
    deprecation_message: str = "" # 弃用消息
    
    # 文档
    documentation_url: Optional[str] = None
    examples: List[Dict[str, Any]] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "version": self.version,
            "author": self.author,
            "category": self.category.value,
            "tags": self.tags,
            "required_permissions": self.required_permissions,
            "required_roles": self.required_roles,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "cacheable": self.cacheable,
            "cache_ttl": self.cache_ttl if self.cacheable else None,
            "enabled": self.enabled,
            "deprecated": self.deprecated,
            "deprecation_message": self.deprecation_message if self.deprecated else None,
            "documentation_url": self.documentation_url,
            "examples": self.examples if self.examples else None
        }


class ToolDefinition(BaseModel):
    """
    工具定义
    
    增强版本支持：
    - 丰富的元数据
    - 参数验证
    - 权限控制
    - 缓存配置
    """
    name: str = Field(..., description="工具名称")
    description: str = Field(default="", description="工具描述")
    parameters: List[ToolParameter] = Field(default_factory=list, description="参数列表")
    
    # 增强字段
    version: str = Field(default="1.0.0", description="版本号")
    category: str = Field(default="general", description="分类")
    tags: List[str] = Field(default_factory=list, description="标签")
    
    # 权限
    required_permissions: List[str] = Field(default_factory=list, description="所需权限")
    required_roles: List[str] = Field(default_factory=list, description="所需角色")
    
    # 配置
    timeout: float = Field(default=30.0, description="超时时间（秒）")
    cacheable: bool = Field(default=False, description="是否可缓存")
    cache_ttl: int = Field(default=300, description="缓存TTL（秒）")
    
    # 状态
    enabled: bool = Field(default=True, description="是否启用")
    deprecated: bool = Field(default=False, description="是否弃用")
    deprecation_message: Optional[str] = Field(default=None, description="弃用说明")
    
    # 文档
    examples: List[Dict[str, Any]] = Field(default_factory=list, description="使用示例")
    
    @field_validator('name')
    @classmethod
    def validate_name(cls, v: str) -> str:
        """验证工具名称"""
        if not v or not v.strip():
            raise ValueError("Tool name cannot be empty")
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_-]*$', v):
            raise ValueError(f"Invalid tool name format: {v}")
        if len(v) > 64:
            raise ValueError("Tool name too long (max 64 chars)")
        return v
    
    def get_required_params(self) -> List[str]:
        """获取必需参数名列表"""
        return [p.name for p in self.parameters if p.required]
    
    def get_optional_params(self) -> List[str]:
        """获取可选参数名列表"""
        return [p.name for p in self.parameters if not p.required]
    
    def get_param(self, name: str) -> Optional[ToolParameter]:
        """获取参数定义"""
        for p in self.parameters:
            if p.name == name:
                return p
        return None
    
    def validate_input(self, params: Dict[str, Any]) -> List[str]:
        """
        验证输入参数
        
        Args:
            params: 输入参数字典
            
        Returns:
            验证错误列表
        """
        errors = []
        
        # 检查必需参数
        for required_name in self.get_required_params():
            if required_name not in params:
                errors.append(f"Missing required parameter: {required_name}")
        
        # 验证每个参数
        for name, value in params.items():
            param = self.get_param(name)
            if param:
                param_errors = param.validate_value(value)
                for err in param_errors:
                    errors.append(f"Parameter '{name}': {err}")
            # 未定义的参数不报错（允许扩展）
        
        return errors
    
    def generate_cache_key(self, params: Dict[str, Any]) -> str:
        """生成缓存键"""
        if not self.cacheable:
            return ""
        
        # 提取用于缓存键的参数
        key_data = {"tool": self.name, "version": self.version}
        for p in self.parameters:
            if p.name in params:
                key_data[p.name] = params[p.name]
        
        return hash_dict(key_data)
    
    def check_permission(self, user_permissions: List[str], user_roles: List[str]) -> bool:
        """
        检查权限
        
        Args:
            user_permissions: 用户权限列表
            user_roles: 用户角色列表
            
        Returns:
            是否有权限
        """
        # 检查角色
        if self.required_roles:
            if not any(r in user_roles for r in self.required_roles):
                if "admin" not in user_roles:  # admin 角色绕过
                    return False
        
        # 检查权限
        if self.required_permissions:
            if not all(p in user_permissions for p in self.required_permissions):
                return False
        
        return True
    
    def to_mcp_format(self) -> dict:
        """转换为MCP格式"""
        properties = {}
        required = []
        
        params = list(self.parameters) if self.parameters else []
        for param in params:
            properties[param.name] = param.to_json_schema()
            
            if param.required:
                required.append(param.name)
        
        result = {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }
        
        # 添加元数据
        if self.version != "1.0.0":
            result["version"] = self.version
        if self.tags:
            result["tags"] = self.tags
        if self.deprecated:
            result["deprecated"] = True
            if self.deprecation_message:
                result["deprecationMessage"] = self.deprecation_message
        
        return result
    
    def to_full_dict(self) -> dict:
        """转换为完整字典（包含所有配置）"""
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "category": self.category,
            "tags": self.tags,
            "parameters": [p.model_dump() for p in self.parameters],
            "required_permissions": self.required_permissions,
            "required_roles": self.required_roles,
            "timeout": self.timeout,
            "cacheable": self.cacheable,
            "cache_ttl": self.cache_ttl if self.cacheable else None,
            "enabled": self.enabled,
            "deprecated": self.deprecated,
            "deprecation_message": self.deprecation_message,
            "examples": self.examples
        }
    
    @classmethod
    def create(
        cls,
        name: str,
        description: str = "",
        parameters: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> "ToolDefinition":
        """
        便捷创建方法
        
        Args:
            name: 工具名称
            description: 描述
            parameters: 参数定义列表（字典格式）
            **kwargs: 其他配置
        """
        params = []
        if parameters:
            for p in parameters:
                params.append(ToolParameter(**p))
        
        return cls(
            name=name,
            description=description,
            parameters=params,
            **kwargs
        )


# ========== Prompt 定义 ==========

class PromptSource(str, Enum):
    """提示词来源"""
    STATIC = "static"       # 静态模板
    FILE = "file"           # 文件加载
    URL = "url"             # URL 加载
    DATABASE = "database"   # 数据库
    DYNAMIC = "dynamic"     # 动态生成


class PromptArgument(BaseModel):
    """
    提示词参数
    
    支持类型验证、默认值和示例
    """
    name: str = Field(..., description="参数名称")
    description: str = Field(default="", description="参数描述")
    required: bool = Field(default=False, description="是否必需")
    
    # 增强字段
    type: str = Field(default="string", description="参数类型")
    default: Optional[str] = Field(default=None, description="默认值")
    enum: Optional[List[str]] = Field(default=None, description="枚举值")
    pattern: Optional[str] = Field(default=None, description="正则模式")
    examples: Optional[List[str]] = Field(default=None, description="示例值")
    sensitive: bool = Field(default=False, description="是否敏感")
    
    def validate_value(self, value: Any) -> Optional[str]:
        """
        验证参数值
        
        Returns:
            错误消息（None 表示通过）
        """
        if value is None:
            if self.required:
                return f"Parameter '{self.name}' is required"
            return None
        
        # 类型检查
        if self.type == "string" and not isinstance(value, str):
            return f"Parameter '{self.name}' must be a string"
        if self.type == "number" and not isinstance(value, (int, float)):
            return f"Parameter '{self.name}' must be a number"
        if self.type == "boolean" and not isinstance(value, bool):
            return f"Parameter '{self.name}' must be a boolean"
        
        # 枚举检查
        if self.enum and value not in self.enum:
            return f"Parameter '{self.name}' must be one of: {self.enum}"
        
        # 模式检查
        if self.pattern and isinstance(value, str):
            if not re.match(self.pattern, value):
                return f"Parameter '{self.name}' does not match pattern"
        
        return None
    
    def to_mcp_format(self) -> dict:
        """转换为 MCP 格式"""
        result = {
            "name": self.name,
            "description": self.description,
            "required": self.required
        }
        if self.default is not None:
            result["default"] = self.default
        if self.enum:
            result["enum"] = self.enum
        return result


@dataclass
class PromptMessage:
    """提示词消息"""
    role: str  # system, user, assistant
    content: str
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {"role": self.role, "content": self.content}


class PromptDefinition(BaseModel):
    """
    提示词定义
    
    增强版本支持：
    - 模板处理（变量替换、条件渲染）
    - 多来源（静态、文件、URL）
    - 消息序列
    - 版本管理
    """
    name: str = Field(..., description="提示词名称")
    description: str = Field(default="", description="描述")
    arguments: List[PromptArgument] = Field(default_factory=list, description="参数列表")
    
    # 增强字段
    version: str = Field(default="1.0.0", description="版本号")
    source: PromptSource = Field(default=PromptSource.STATIC, description="来源类型")
    template: Optional[str] = Field(default=None, description="模板内容")
    source_path: Optional[str] = Field(default=None, description="来源路径（文件/URL）")
    
    # 消息序列支持
    messages: List[Dict[str, str]] = Field(default_factory=list, description="消息序列")
    
    # 配置
    tags: List[str] = Field(default_factory=list, description="标签")
    category: str = Field(default="general", description="分类")
    cacheable: bool = Field(default=True, description="是否可缓存")
    cache_ttl: int = Field(default=3600, description="缓存 TTL（秒）")
    
    # 状态
    enabled: bool = Field(default=True, description="是否启用")
    
    @field_validator('name')
    @classmethod
    def validate_name(cls, v: str) -> str:
        """验证提示词名称"""
        if not v or not v.strip():
            raise ValueError("Prompt name cannot be empty")
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_-]*$', v):
            raise ValueError(f"Invalid prompt name format: {v}")
        return v
    
    def get_required_args(self) -> List[str]:
        """获取必需参数名列表"""
        return [a.name for a in self.arguments if a.required]
    
    def get_optional_args(self) -> List[str]:
        """获取可选参数名列表"""
        return [a.name for a in self.arguments if not a.required]
    
    def validate_arguments(self, args: Dict[str, Any]) -> List[str]:
        """
        验证参数
        
        Returns:
            错误列表
        """
        errors = []
        
        # 检查必需参数
        for arg in self.arguments:
            if arg.required and arg.name not in args:
                errors.append(f"Missing required argument: {arg.name}")
        
        # 验证每个参数
        for name, value in args.items():
            for arg in self.arguments:
                if arg.name == name:
                    error = arg.validate_value(value)
                    if error:
                        errors.append(error)
                    break
        
        return errors
    
    def render(self, args: Optional[Dict[str, Any]] = None) -> str:
        """
        渲染提示词
        
        Args:
            args: 参数字典
            
        Returns:
            渲染后的内容
        """
        args = args or {}
        
        # 添加默认值
        full_args = {}
        for arg in self.arguments:
            if arg.name in args:
                full_args[arg.name] = args[arg.name]
            elif arg.default is not None:
                full_args[arg.name] = arg.default
        
        template = self.template or ""
        
        # 简单变量替换：{var_name}
        def replace_var(match: re.Match) -> str:
            var_name = match.group(1)
            return str(full_args.get(var_name, match.group(0)))
        
        rendered = re.sub(r'\{(\w+)\}', replace_var, template)
        
        return rendered
    
    def render_messages(self, args: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
        """
        渲染消息序列
        
        Args:
            args: 参数字典
            
        Returns:
            渲染后的消息列表
        """
        args = args or {}
        full_args = {}
        for arg in self.arguments:
            if arg.name in args:
                full_args[arg.name] = args[arg.name]
            elif arg.default is not None:
                full_args[arg.name] = arg.default
        
        rendered_messages = []
        for msg in self.messages:
            content = msg.get("content", "")
            
            # 变量替换
            def replace_var(match: re.Match) -> str:
                var_name = match.group(1)
                return str(full_args.get(var_name, match.group(0)))
            
            rendered_content = re.sub(r'\{(\w+)\}', replace_var, content)
            rendered_messages.append({
                "role": msg.get("role", "user"),
                "content": rendered_content
            })
        
        # 如果没有 messages 但有 template，创建单条用户消息
        if not rendered_messages and self.template:
            rendered_messages.append({
                "role": "user",
                "content": self.render(args)
            })
        
        return rendered_messages
    
    def generate_cache_key(self, args: Dict[str, Any]) -> str:
        """生成缓存键"""
        if not self.cacheable:
            return ""
        key_data = {
            "prompt": self.name,
            "version": self.version,
            "args": args
        }
        return hash_dict(key_data)
    
    def to_mcp_format(self) -> dict:
        """转换为MCP格式"""
        args = list(self.arguments) if self.arguments else []
        return {
            "name": self.name,
            "description": self.description,
            "arguments": [arg.to_mcp_format() for arg in args]
        }
    
    def to_full_dict(self) -> dict:
        """转换为完整字典"""
        return {
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "source": getattr(self, "source").value,
            "arguments": [a.model_dump() for a in self.arguments],
            "template": self.template,
            "source_path": self.source_path,
            "messages": self.messages,
            "tags": self.tags,
            "category": self.category,
            "cacheable": self.cacheable,
            "cache_ttl": self.cache_ttl if self.cacheable else None,
            "enabled": self.enabled
        }
    
    @classmethod
    def create(
        cls,
        name: str,
        template: str,
        description: str = "",
        arguments: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> "PromptDefinition":
        """
        便捷创建方法
        
        Args:
            name: 提示词名称
            template: 模板内容
            description: 描述
            arguments: 参数定义（字典格式）
        """
        args = []
        if arguments:
            for a in arguments:
                args.append(PromptArgument(**a))
        
        return cls(
            name=name,
            template=template,
            description=description,
            arguments=args,
            **kwargs
        )
    
    @classmethod
    def create_with_messages(
        cls,
        name: str,
        messages: List[Dict[str, str]],
        description: str = "",
        arguments: Optional[List[Dict[str, Any]]] = None,
        **kwargs
    ) -> "PromptDefinition":
        """
        创建带消息序列的提示词
        
        Args:
            name: 提示词名称
            messages: 消息列表 [{"role": "user", "content": "..."}, ...]
            description: 描述
            arguments: 参数定义
        """
        args = []
        if arguments:
            for a in arguments:
                args.append(PromptArgument(**a))
        
        return cls(
            name=name,
            messages=messages,
            description=description,
            arguments=args,
            source=PromptSource.STATIC,
            **kwargs
        )


# ========== Resource 定义 ==========

class ResourceType(str, Enum):
    """资源类型"""
    FILE = "file"           # 文件
    URL = "url"             # URL
    DATABASE = "database"   # 数据库
    API = "api"             # API 接口
    MEMORY = "memory"       # 内存数据
    STREAM = "stream"       # 流数据
    CUSTOM = "custom"       # 自定义

    @property
    def description(self) -> str:
        """获取资源类型描述"""
        descriptions = {
            self.FILE: "File system resource (local or remote)",
            self.URL: "Web resource accessible via URL",
            self.DATABASE: "Structured database content",
            self.API: "Application Programming Interface endpoint",
            self.MEMORY: "In-memory volatile data",
            self.STREAM: "Continuous data stream",
            self.CUSTOM: "Custom defined resource type"
        }
        return descriptions.get(self, "Unknown resource type")

    @property
    def is_local(self) -> bool:
        """是否通常为本地资源"""
        return self in {self.FILE, self.MEMORY, self.DATABASE}

    @property
    def is_remote(self) -> bool:
        """是否通常为远程资源"""
        return self in {self.URL, self.API}

    @classmethod
    def from_str(cls, value: str) -> "ResourceType":
        """从字符串创建 (不区分大小写)"""
        if not value:
            return cls.CUSTOM
        try:
            return cls(value.lower())
        except ValueError:
            return cls.CUSTOM


class AccessLevel(str, Enum):
    """访问级别"""
    PUBLIC = "public"       # 公开
    PROTECTED = "protected" # 受保护（需认证）
    PRIVATE = "private"     # 私有（需授权）
    RESTRICTED = "restricted" # 受限（特殊权限）

    @property
    def description(self) -> str:
        """获取描述"""
        descriptions = {
            self.PUBLIC: "Publicly accessible, no authentication required",
            self.PROTECTED: "Protected resource, authentication required",
            self.PRIVATE: "Private resource, specific authorization required",
            self.RESTRICTED: "Restricted resource, elevated privileges required"
        }
        return descriptions.get(self, "Unknown access level")

    @property
    def requires_authentication(self) -> bool:
        """是否需要认证"""
        return self != self.PUBLIC

    @property
    def requires_authorization(self) -> bool:
        """是否需要特定授权"""
        return self in {self.PRIVATE, self.RESTRICTED}

    @classmethod
    def from_str(cls, value: str) -> "AccessLevel":
        """从字符串创建"""
        if not value:
            return cls.PRIVATE # 默认为私有
        try:
            return cls(value.lower())
        except ValueError:
            return cls.PRIVATE


class ResourceDefinition(BaseModel):
    """
    资源定义
    
    增强版本支持：
    - 访问控制
    - 缓存配置
    - 版本管理
    - 内容元数据
    """
    uri: str = Field(..., description="资源 URI")
    name: str = Field(..., description="资源名称")
    description: str = Field(default="", description="描述")
    mime_type: str = Field(default="text/plain", description="MIME 类型")
    
    # 增强字段
    resource_type: ResourceType = Field(default=ResourceType.FILE, description="资源类型")
    version: str = Field(default="1.0.0", description="版本")
    size: Optional[int] = Field(default=None, description="大小（字节）")
    encoding: str = Field(default="utf-8", description="编码")
    
    # 访问控制
    access_level: AccessLevel = Field(default=AccessLevel.PROTECTED, description="访问级别")
    required_permissions: List[str] = Field(default_factory=list, description="所需权限")
    required_roles: List[str] = Field(default_factory=list, description="所需角色")
    allowed_tenants: List[str] = Field(default_factory=list, description="允许的租户")
    
    # 缓存配置
    cacheable: bool = Field(default=True, description="是否可缓存")
    cache_ttl: int = Field(default=300, description="缓存 TTL（秒）")
    etag: Optional[str] = Field(default=None, description="ETag")
    last_modified: Optional[str] = Field(default=None, description="最后修改时间")
    
    # 状态
    enabled: bool = Field(default=True, description="是否启用")
    readonly: bool = Field(default=True, description="是否只读")
    
    # 元数据
    tags: List[str] = Field(default_factory=list, description="标签")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="元数据")
    
    @field_validator('uri')
    @classmethod
    def validate_uri(cls, v: str) -> str:
        """验证 URI"""
        if not v or not v.strip():
            raise ValueError("URI cannot be empty")
        # 简单 URI 格式检查
        if not re.match(r'^[a-zA-Z][a-zA-Z0-9+.-]*:', v):
            # 如果不是标准 URI，检查是否是相对路径
            if not v.startswith('/') and not v.startswith('./'):
                raise ValueError(f"Invalid URI format: {v}")
        return v
    
    def check_access(
        self, 
        user_permissions: List[str], 
        user_roles: List[str],
        tenant_id: str = "default",
        is_authenticated: bool = False
    ) -> bool:
        """
        检查访问权限
        
        Args:
            user_permissions: 用户权限
            user_roles: 用户角色
            tenant_id: 租户 ID
            is_authenticated: 是否已认证
            
        Returns:
            是否有访问权限
        """
        # 公开资源
        if self.access_level == AccessLevel.PUBLIC:
            return True
        
        # 需要认证
        if not is_authenticated:
            return False
        
        # admin 角色绕过
        if "admin" in user_roles:
            return True
        
        # 租户检查
        if self.allowed_tenants and tenant_id not in self.allowed_tenants:
            return False
        
        # 角色检查
        if self.required_roles:
            if not any(r in user_roles for r in self.required_roles):
                return False
        
        # 权限检查
        if self.required_permissions:
            if not all(p in user_permissions for p in self.required_permissions):
                return False
        
        return True
    
    def generate_etag(self, content: Union[str, bytes]) -> str:
        """生成 ETag"""
        if isinstance(content, str):
            content = content.encode('utf-8')
        return hashlib.md5(content).hexdigest()
    
    def is_modified(self, if_none_match: Optional[str] = None, if_modified_since: Optional[str] = None) -> bool:
        """
        检查资源是否已修改（用于条件请求）
        
        Args:
            if_none_match: 客户端的 If-None-Match 头
            if_modified_since: 客户端的 If-Modified-Since 头
            
        Returns:
            是否已修改
        """
        # ETag 检查
        if if_none_match and self.etag:
            if if_none_match == self.etag:
                return False
        
        # 修改时间检查
        last_modified = getattr(self, "last_modified", None)
        if if_modified_since and last_modified:
            try:
                client_time = datetime.fromisoformat(if_modified_since.replace('Z', '+00:00'))
                server_time = datetime.fromisoformat(last_modified.replace('Z', '+00:00'))
                if client_time >= server_time:
                    return False
            except (ValueError, TypeError):
                pass
        
        return True
    
    def to_mcp_format(self) -> dict:
        """转换为MCP格式"""
        result = {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mimeType": self.mime_type
        }
        if self.size is not None:
            result["size"] = self.size
        return result
    
    def to_dict(self) -> dict:
        """转换为完整字典"""
        return {
            "uri": self.uri,
            "name": self.name,
            "description": self.description,
            "mime_type": self.mime_type,
            "resource_type": self.resource_type.value if hasattr(self.resource_type, "value") else str(self.resource_type),
            "version": self.version,
            "size": self.size,
            "encoding": self.encoding,
            "access_level": self.access_level.value if hasattr(self.access_level, "value") else str(self.access_level),
            "required_permissions": self.required_permissions,
            "required_roles": self.required_roles,
            "allowed_tenants": self.allowed_tenants,
            "cacheable": self.cacheable,
            "cache_ttl": self.cache_ttl if self.cacheable else None,
            "etag": self.etag,
            "last_modified": self.last_modified,
            "enabled": self.enabled,
            "readonly": self.readonly,
            "tags": self.tags,
            "metadata": self.metadata
        }

    def to_full_dict(self) -> dict:
        """别名：转换为完整字典"""
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> "ResourceDefinition":
        """从字典创建"""
        if not data:
            raise ValueError("Data cannot be empty")
            
        # 处理 resource_type
        resource_type = data.get("resource_type", ResourceType.FILE)
        if isinstance(resource_type, str):
            resource_type = ResourceType.from_str(resource_type)
            
        # 处理 access_level
        access_level = data.get("access_level", AccessLevel.PROTECTED)
        if isinstance(access_level, str):
            access_level = AccessLevel.from_str(access_level)
            
        return cls(
            uri=data["uri"],
            name=data["name"],
            description=data.get("description", ""),
            mime_type=data.get("mime_type", "text/plain"),
            resource_type=resource_type,
            version=data.get("version", "1.0.0"),
            size=data.get("size"),
            encoding=data.get("encoding", "utf-8"),
            access_level=access_level,
            required_permissions=data.get("required_permissions", []),
            required_roles=data.get("required_roles", []),
            allowed_tenants=data.get("allowed_tenants", []),
            cacheable=bool(data.get("cacheable", True)),
            cache_ttl=int(data.get("cache_ttl", 300)),
            etag=data.get("etag"),
            last_modified=data.get("last_modified"),
            enabled=bool(data.get("enabled", True)),
            readonly=bool(data.get("readonly", True)),
            tags=data.get("tags", []),
            metadata=data.get("metadata", {})
        )
    
    @classmethod
    def create(
        cls,
        uri: str,
        name: str,
        description: str = "",
        mime_type: str = "text/plain",
        **kwargs
    ) -> "ResourceDefinition":
        """便捷创建方法"""
        return cls(
            uri=uri,
            name=name,
            description=description,
            mime_type=mime_type,
            **kwargs
        )
    
    @classmethod
    def create_file(
        cls,
        path: str,
        name: Optional[str] = None,
        description: str = "",
        mime_type: str = "application/octet-stream"
    ) -> "ResourceDefinition":
        """创建文件资源"""
        import os
        return cls(
            uri=f"file://{path}",
            name=name or os.path.basename(path),
            description=description,
            mime_type=mime_type,
            resource_type=ResourceType.FILE
        )
    
    @classmethod
    def create_api(
        cls,
        endpoint: str,
        name: str,
        description: str = "",
        method: str = "GET"
    ) -> "ResourceDefinition":
        """创建 API 资源"""
        return cls(
            uri=endpoint,
            name=name,
            description=description,
            mime_type="application/json",
            resource_type=ResourceType.API,
            metadata={"method": method}
        )


# ========== 服务器信息 ==========

class ServerCapabilities(BaseModel):
    """
    服务器能力
    
    描述 MCP 服务器支持的功能
    """
    # 基础能力
    tools: bool = Field(default=True, description="支持工具调用")
    prompts: bool = Field(default=True, description="支持提示词")
    resources: bool = Field(default=True, description="支持资源")
    logging: bool = Field(default=True, description="支持日志")
    
    # 增强能力
    streaming: bool = Field(default=False, description="支持流式响应")
    batch: bool = Field(default=False, description="支持批量请求")
    subscriptions: bool = Field(default=False, description="支持订阅")
    
    # 认证能力
    authentication: bool = Field(default=True, description="支持认证")
    authorization: bool = Field(default=True, description="支持授权")
    
    # 可观测性
    metrics: bool = Field(default=False, description="支持指标")
    tracing: bool = Field(default=False, description="支持追踪")
    
    # 功能细节
    tool_config: Dict[str, Any] = Field(default_factory=dict, description="工具配置")
    prompt_config: Dict[str, Any] = Field(default_factory=dict, description="提示词配置")
    resource_config: Dict[str, Any] = Field(default_factory=dict, description="资源配置")
    
    def to_mcp_format(self) -> dict:
        """转换为 MCP 协议格式"""
        caps = {}
        
        if self.tools:
            caps["tools"] = self.tool_config if self.tool_config else {}
        if self.prompts:
            caps["prompts"] = self.prompt_config if self.prompt_config else {}
        if self.resources:
            caps["resources"] = self.resource_config if self.resource_config else {}
        if self.logging:
            caps["logging"] = {}
            
        # 增强能力
        if self.streaming:
            caps["streaming"] = {}
        if self.batch:
            caps["batch"] = {}
        if self.subscriptions:
            caps["subscriptions"] = {}
        
        # 扩展/实验性能力
        experimental = {}
        if self.metrics:
            experimental["metrics"] = True
        if self.tracing:
            experimental["tracing"] = True
        
        if experimental:
            caps["experimental"] = experimental
        
        return caps

    def to_dict(self) -> dict:
        """转换为完整字典"""
        return {
            "tools": self.tools,
            "prompts": self.prompts,
            "resources": self.resources,
            "logging": self.logging,
            "streaming": self.streaming,
            "batch": self.batch,
            "subscriptions": self.subscriptions,
            "authentication": self.authentication,
            "authorization": self.authorization,
            "metrics": self.metrics,
            "tracing": self.tracing,
            "tool_config": self.tool_config,
            "prompt_config": self.prompt_config,
            "resource_config": self.resource_config
        }
    
    def to_full_dict(self) -> dict:
        """别名：转换为完整字典"""
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> "ServerCapabilities":
        """从字典创建"""
        if not data:
            return cls()
        return cls(
            tools=bool(data.get("tools", True)),
            prompts=bool(data.get("prompts", True)),
            resources=bool(data.get("resources", True)),
            logging=bool(data.get("logging", True)),
            streaming=bool(data.get("streaming", False)),
            batch=bool(data.get("batch", False)),
            subscriptions=bool(data.get("subscriptions", False)),
            authentication=bool(data.get("authentication", True)),
            authorization=bool(data.get("authorization", True)),
            metrics=bool(data.get("metrics", False)),
            tracing=bool(data.get("tracing", False)),
            tool_config=data.get("tool_config", {}),
            prompt_config=data.get("prompt_config", {}),
            resource_config=data.get("resource_config", {})
        )


class ServerInfo(BaseModel):
    """
    服务器信息
    
    描述 MCP 服务器的基本信息
    """
    name: str = Field(default="mcp-agent-server", description="服务器名称")
    version: str = Field(default="1.0.0", description="版本号")
    
    # 增强字段
    description: str = Field(default="", description="描述")
    author: str = Field(default="", description="作者")
    homepage: Optional[str] = Field(default=None, description="主页 URL")
    documentation: Optional[str] = Field(default=None, description="文档 URL")
    
    # 环境信息
    environment: str = Field(default="production", description="环境")
    instance_id: str = Field(default_factory=lambda: generate_id("inst", 8), description="实例 ID")
    started_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="启动时间"
    )
    
    # 能力
    capabilities: Optional[ServerCapabilities] = Field(default=None, description="能力")
    
    @property
    def uptime(self) -> float:
        """运行时间（秒）"""
        try:
            start_time = datetime.fromisoformat(self.started_at)
            return (datetime.now() - start_time).total_seconds()
        except (ValueError, TypeError):
            return 0.0

    def to_mcp_format(self) -> dict:
        """转换为 MCP 协议格式"""
        result = {
            "name": self.name,
            "version": self.version
        }
        # 虽然 MCP 规范只定义了 name 和 version，
        # 但有些客户端可能支持 description
        if self.description:
            result["description"] = self.description
        
        return result

    def to_dict(self) -> dict:
        """转换为完整字典"""
        result = {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "author": self.author,
            "homepage": self.homepage,
            "documentation": self.documentation,
            "environment": self.environment,
            "instance_id": self.instance_id,
            "started_at": self.started_at,
            "uptime": self.uptime
        }
        
        if self.capabilities:
            result["capabilities"] =  getattr(self, "capabilities").to_dict()
            
        return result
    
    def to_full_dict(self) -> dict:
        """别名：转换为完整字典"""
        return self.to_dict()

    @classmethod
    def from_dict(cls, data: dict) -> "ServerInfo":
        """从字典创建"""
        if not data:
            raise ValueError("Data cannot be empty")
            
        capabilities = None
        if "capabilities" in data:
            if isinstance(data["capabilities"], dict):
                capabilities = ServerCapabilities.from_dict(data["capabilities"])
            elif isinstance(data["capabilities"], ServerCapabilities):
                capabilities = data["capabilities"]
        
        return cls(
            name=data.get("name", "mcp-agent-server"),
            version=data.get("version", "1.0.0"),
            description=data.get("description", ""),
            author=data.get("author", ""),
            homepage=data.get("homepage"),
            documentation=data.get("documentation"),
            environment=data.get("environment", "production"),
            instance_id=data.get("instance_id") or generate_id("inst", 8),
            started_at=data.get("started_at") or datetime.now().isoformat(),
            capabilities=capabilities
        )