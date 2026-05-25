"""
公共类型定义

定义跨模块共享的类型、枚举和基础数据模型。
本模块不应依赖项目内其他业务模块，以避免循环引用。
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, Field


# ========== 通用枚举 ==========

class ExecutionStatus(str, Enum):
    """执行状态"""
    PENDING = "pending"      # 等待中
    QUEUED = "queued"        # 排队中
    RUNNING = "running"      # 执行中
    SUCCESS = "success"      # 成功
    COMPLETED = "completed"  # 完成（兼容）
    FAILED = "failed"        # 失败
    CANCELLED = "cancelled"  # 取消
    TIMEOUT = "timeout"      # 超时
    RETRYING = "retrying"    # 重试中
    SKIPPED = "skipped"      # 跳过

    @property
    def is_finished(self) -> bool:
        """是否已结束"""
        return self in {
            ExecutionStatus.SUCCESS,
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
            ExecutionStatus.TIMEOUT,
            ExecutionStatus.SKIPPED
        }

    @property
    def is_success(self) -> bool:
        """是否成功"""
        return self in {ExecutionStatus.SUCCESS, ExecutionStatus.COMPLETED}


class ErrorCode(str, Enum):
    """
    统一错误码

    格式：[模块]_[错误类型]
    """
    # 通用错误
    SUCCESS = "SUCCESS"              # 成功
    UNKNOWN_ERROR = "UNKNOWN_ERROR"  # 未知错误
    PARAM_ERROR = "PARAM_ERROR"      # 参数错误
    VALIDATION_ERROR = "VALIDATION_ERROR" # 验证错误
    NOT_FOUND = "NOT_FOUND"          # 未找到
    ALREADY_EXISTS = "ALREADY_EXISTS" # 已存在
    
    # 系统错误
    SYS_ERROR = "SYS_ERROR"          # 系统内部错误
    TIMEOUT = "TIMEOUT"              # 超时
    NETWORK_ERROR = "NETWORK_ERROR"  # 网络错误
    DB_ERROR = "DB_ERROR"            # 数据库错误
    IO_ERROR = "IO_ERROR"            # IO错误
    
    # 业务错误
    BIZ_ERROR = "BIZ_ERROR"          # 通用业务错误
    STATE_ERROR = "STATE_ERROR"      # 状态错误
    LIMIT_ERROR = "LIMIT_ERROR"      # 限流/配额错误
    RES_ERROR = "RES_ERROR"          # 资源不足
    
    # 权限安全
    AUTH_ERROR = "AUTH_ERROR"        # 认证错误
    PERMISSION_DENIED = "PERMISSION_DENIED" # 权限不足
    FORBIDDEN = "FORBIDDEN"          # 禁止访问
    TOKEN_EXPIRED = "TOKEN_EXPIRED"  # 令牌过期
    TOKEN_INVALID = "TOKEN_INVALID"  # 令牌无效

    # 技能/AI
    SKILL_ERROR = "SKILL_ERROR"      # 技能执行错误
    MODEL_ERROR = "MODEL_ERROR"      # 模型调用错误
    CONTEXT_LENGTH_EXCEEDED = "CONTEXT_LENGTH_EXCEEDED" # 上下文超长

    @property
    def should_retry(self) -> bool:
        """是否应该重试"""
        return self in {
            ErrorCode.TIMEOUT,
            ErrorCode.NETWORK_ERROR,
            ErrorCode.SYS_ERROR,
            ErrorCode.DB_ERROR,
            ErrorCode.RES_ERROR,
            ErrorCode.MODEL_ERROR
        }


class Priority(int, Enum):
    """优先级"""
    LOW = 1
    NORMAL = 5
    HIGH = 8
    URGENT = 10


class HttpMethod(str, Enum):
    """HTTP 方法"""
    GET = "GET"
    POST = "POST"
    PUT = "PUT"
    DELETE = "DELETE"
    PATCH = "PATCH"
    HEAD = "HEAD"
    OPTIONS = "OPTIONS"


# ========== 通用模型 ==========

class ErrorInfo(BaseModel):
    """错误信息"""
    code: ErrorCode
    message: str
    detail: Optional[str] = None
    trace_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    retryable: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(
        cls, 
        code: ErrorCode, 
        message: str, 
        detail: Optional[str] = None,
        trace_id: Optional[str] = None,
        retryable: Optional[bool] = None
    ) -> "ErrorInfo":
        """创建错误信息"""
        if retryable is None:
            retryable = code.should_retry
        return cls(
            code=code, 
            message=message, 
            detail=detail, 
            trace_id=trace_id,
            retryable=retryable
        )


class ExecutionMetrics(BaseModel):
    """执行指标"""
    start_time: str = ""
    end_time: str = ""
    duration_seconds: float = 0.0
    retry_count: int = 0
    tokens_used: dict[str, int] = Field(default_factory=dict)
    cost: float = 0.0
    cpu_time: float = 0.0
    memory_peak: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def start(cls) -> "ExecutionMetrics":
        """开始计时"""
        return cls(start_time=datetime.now().isoformat())

    def finish(self):
        """结束计时"""
        self.end_time = datetime.now().isoformat()
        if self.start_time:
            start = datetime.fromisoformat(self.start_time)
            end = datetime.fromisoformat(self.end_time)
            self.duration_seconds = (end - start).total_seconds()


# ========== API 与分页模型 ==========

T = TypeVar("T")

class ApiResponse(BaseModel, Generic[T]):
    """
    标准 API 响应
    """
    code: ErrorCode = ErrorCode.SUCCESS
    message: str = "success"
    data: Optional[T] = None
    error: Optional[ErrorInfo] = None
    request_id: Optional[str] = None
    trace_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())

    @property
    def is_success(self) -> bool:
        return self.code == ErrorCode.SUCCESS

    @classmethod
    def success(
        cls, 
        data: T, 
        message: str = "success", 
        request_id: Optional[str] = None
    ) -> "ApiResponse[T]":
        """创建成功响应"""
        return cls(
            code=ErrorCode.SUCCESS,
            message=message,
            data=data,
            request_id=request_id
        )

    @classmethod
    def fail(
        cls, 
        code: ErrorCode, 
        message: str, 
        error: Optional[ErrorInfo] = None,
        request_id: Optional[str] = None
    ) -> "ApiResponse[T]":
        """创建失败响应"""
        return cls(
            code=code,
            message=message,
            data=None,
            error=error,
            request_id=request_id
        )


class PageParams(BaseModel):
    """分页请求参数"""
    page: int = Field(default=1, ge=1, description="页码，从1开始")
    page_size: int = Field(default=20, ge=1, le=1000, description="每页大小")
    sort_by: Optional[str] = Field(default=None, description="排序字段")
    sort_order: Optional[str] = Field(default="desc", pattern="^(asc|desc)$", description="排序方式")
    search: Optional[str] = Field(default=None, description="搜索关键词")
    filters: dict[str, Any] = Field(default_factory=dict, description="过滤条件")

    @property
    def offset(self) -> int:
        """获取偏移量"""
        return (self.page - 1) * self.page_size


class PageResult(BaseModel, Generic[T]):
    """分页响应结果"""
    items: list[T]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool = False
    has_prev: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def create(
        cls, 
        items: list[T], 
        total: int, 
        page: int, 
        page_size: int,
        metadata: Optional[dict] = None
    ) -> "PageResult[T]":
        """创建分页结果"""
        total_pages = (total + page_size - 1) // page_size if page_size > 0 else 0
        return cls(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            total_pages=total_pages,
            has_next=page < total_pages,
            has_prev=page > 1,
            metadata=metadata or {}
        )


class Message(BaseModel):
    """通用消息"""
    role: str  # system, user, assistant, tool
    content: str
    name: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    tool_call_id: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class ToolCall(BaseModel):
    """工具调用"""
    id: str
    name: str
    arguments: dict[str, Any]


class ToolResult(BaseModel):
    """工具结果"""
    tool_call_id: str
    name: str
    result: Any
    error: Optional[ErrorInfo] = None
    metrics: Optional[ExecutionMetrics] = None
    status: ExecutionStatus = ExecutionStatus.SUCCESS
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ========== 上下文相关 ==========

@dataclass
class TenantContext:
    """
    租户上下文
    
    用于在系统中传递租户、用户、会话等身份信息
    """
    tenant_id: str = "default"
    user_id: Optional[str] = None
    username: Optional[str] = None
    session_id: Optional[str] = None
    request_id: Optional[str] = None
    trace_id: Optional[str] = None
    roles: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @classmethod
    def create(cls, tenant_id: str = "default", **kwargs) -> "TenantContext":
        """创建上下文"""
        return cls(tenant_id=tenant_id, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "username": self.username,
            "session_id": self.session_id,
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "roles": self.roles,
            "client_ip": self.client_ip,
            "user_agent": self.user_agent,
            "metadata": self.metadata
        }


@dataclass
class ExecutionContext:
    """
    执行上下文
    
    用于控制任务执行，包括超时、重试、优先级等
    """
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tenant: TenantContext = field(default_factory=TenantContext)
    parent_id: Optional[str] = None
    workflow_id: Optional[str] = None
    node_id: Optional[str] = None
    
    # 控制参数
    timeout: float = 60.0
    priority: Priority = Priority.NORMAL
    enable_retry: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # 状态
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    start_time: float = field(default_factory=lambda: datetime.now().timestamp())
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def create_child(self, task_id: Optional[str] = None) -> "ExecutionContext":
        """创建子上下文"""
        child_id = task_id or str(uuid.uuid4())
        return ExecutionContext(
            task_id=child_id,
            tenant=self.tenant,
            parent_id=self.task_id,
            workflow_id=self.workflow_id,
            node_id=self.node_id,
            timeout=self.timeout,
            priority=self.priority,
            enable_retry=self.enable_retry,
            max_retries=self.max_retries,
            retry_delay=self.retry_delay,
            trace_id=self.trace_id,
            span_id=self.span_id, # 应该生成新的 span_id，但这里保持基础传递
            metadata=self.metadata.copy()
        )

    @property
    def duration(self) -> float:
        """执行时长（秒）"""
        return datetime.now().timestamp() - self.start_time

    @property
    def remaining_time(self) -> float:
        """剩余时间（秒）"""
        elapsed = self.duration
        remaining = self.timeout - elapsed
        return max(0.0, remaining)


# ========== 事件模型 ==========

class EventType(str, Enum):
    """事件类型"""
    # 系统事件
    SYSTEM_START = "system.start"
    SYSTEM_STOP = "system.stop"
    HEALTH_CHECK = "system.health_check"
    
    # 任务事件
    TASK_CREATED = "task.created"
    TASK_STARTED = "task.started"
    TASK_COMPLETED = "task.completed"
    TASK_FAILED = "task.failed"
    TASK_CANCELLED = "task.cancelled"
    
    # 审计事件
    AUDIT_LOG = "audit.log"
    SECURITY_ALERT = "security.alert"


class BaseEvent(BaseModel):
    """
    基础事件模型
    
    遵循 CloudEvents 规范的部分字段
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: str
    source: str
    specversion: str = "1.0"
    time: str = Field(default_factory=lambda: datetime.now().isoformat())
    datacontenttype: str = "application/json"
    data: dict[str, Any]
    trace_id: Optional[str] = None
    
    @classmethod
    def create(
        cls, 
        type: str, 
        source: str, 
        data: dict[str, Any], 
        trace_id: Optional[str] = None
    ) -> "BaseEvent":
        """创建事件"""
        return cls(
            type=type,
            source=source,
            data=data,
            trace_id=trace_id
        )

