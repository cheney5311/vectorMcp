"""
技能模型定义 - 生产级 Agent Skills 通信协议

遵循文档规范：
- 标准化入参格式（标识信息、业务参数、上下文、控制参数）
- 标准化出参格式（标识回传、执行状态、结果/错误、执行信息）
- 通用错误码规范
- 幂等性支持
- 批量请求支持
- 异步任务支持
"""

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Optional, Union

from pydantic import BaseModel, Field


# ========== 错误码枚举 ==========

class ErrorCode(str, Enum):
    """
    通用错误码规范

    - SUCCESS: 成功
    - PARAM_ERROR: 参数错误（入参缺失/格式错误/范围错误）- 不重试
    - RES_ERROR: 资源错误（文件不存在/连接失败/权限不足）- 按需重试
    - NOT_FOUND: 资源未找到 - 不重试
    - TIMEOUT: 执行超时 - 可重试或触发熔断
    - EXECUTION_ERROR: 执行错误 - 按需重试
    - BIZ_ERROR: 业务错误（业务逻辑校验失败）- 不重试
    - SYS_ERROR: 系统错误（内部崩溃/依赖服务异常）- 可重试
    - RATE_LIMIT: 速率限制 - 延迟重试
    - LIMIT_ERROR: 限流错误（调用限额/资源限制）- 延迟重试或降级
    - AUTH_ERROR: 认证错误 - 不重试
    - SYSTEM_ERROR: 系统错误（兼容别名）- 可重试
    """
    SUCCESS = "SUCCESS"
    PARAM_ERROR = "PARAM_ERROR"
    RES_ERROR = "RES_ERROR"
    NOT_FOUND = "NOT_FOUND"
    TIMEOUT = "TIMEOUT"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    BIZ_ERROR = "BIZ_ERROR"
    SYS_ERROR = "SYS_ERROR"
    RATE_LIMIT = "RATE_LIMIT"
    LIMIT_ERROR = "LIMIT_ERROR"
    AUTH_ERROR = "AUTH_ERROR"
    SYSTEM_ERROR = "SYSTEM_ERROR"

    @property
    def should_retry(self) -> bool:
        """是否应该重试"""
        return self in {
            ErrorCode.RES_ERROR,
            ErrorCode.TIMEOUT,
            ErrorCode.SYS_ERROR,
            ErrorCode.RATE_LIMIT,
            ErrorCode.SYSTEM_ERROR,
            ErrorCode.EXECUTION_ERROR
        }

    @property
    def description(self) -> str:
        """错误码描述"""
        descriptions = {
            ErrorCode.SUCCESS: "成功",
            ErrorCode.PARAM_ERROR: "参数校验失败",
            ErrorCode.RES_ERROR: "资源访问失败",
            ErrorCode.NOT_FOUND: "资源未找到",
            ErrorCode.TIMEOUT: "执行超时",
            ErrorCode.EXECUTION_ERROR: "执行错误",
            ErrorCode.BIZ_ERROR: "业务逻辑错误",
            ErrorCode.SYS_ERROR: "系统内部错误",
            ErrorCode.RATE_LIMIT: "速率限制",
            ErrorCode.LIMIT_ERROR: "限流控制触发",
            ErrorCode.AUTH_ERROR: "认证失败",
            ErrorCode.SYSTEM_ERROR: "系统错误",
        }
        return descriptions.get(self, "未知错误")


# ========== 上下文模型 ==========

class SkillContext(BaseModel):
    """
    技能执行上下文 - 简化版本

    适用于简单场景，提供基本的上下文信息
    """
    tenant_id: str = Field(default="public", description="租户ID")
    user_id: Optional[str] = Field(default=None, description="用户ID")
    session_id: Optional[str] = Field(default=None, description="会话ID")
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()), description="请求ID")
    trace_id: Optional[str] = Field(default=None, description="链路追踪ID")

    # 执行控制
    timeout: float = Field(default=30.0, description="超时时间（秒）")
    enable_retry: bool = Field(default=True, description="是否启用重试")
    max_retries: int = Field(default=3, description="最大重试次数")
    priority: int = Field(default=5, ge=1, le=10, description="优先级")

    # 元数据
    metadata: dict[str, Any] = Field(default_factory=dict, description="扩展元数据")

    def to_context_params(self) -> "SkillContextParams":
        """转换为标准化上下文参数"""
        return SkillContextParams(
            user_id=self.user_id,
            session_id=self.session_id,
            trace_id=self.trace_id,
            extra=self.metadata
        )


class SkillContextParams(BaseModel):
    """
    标准化上下文参数

    用于MCP传入的上下文数据，符合协议规范
    """
    user_name: Optional[str] = Field(default=None, description="用户名")
    user_id: Optional[str] = Field(default=None, description="用户ID")
    session_id: Optional[str] = Field(default=None, description="会话ID")
    biz_type: Optional[str] = Field(default=None, description="业务类型")
    trace_id: Optional[str] = Field(default=None, description="链路追踪ID")
    extra: dict[str, Any] = Field(default_factory=dict, description="扩展上下文")

    def to_skill_context(self, tenant_id: str = "public") -> SkillContext:
        """转换为技能执行上下文"""
        return SkillContext(
            tenant_id=tenant_id,
            user_id=self.user_id,
            session_id=self.session_id,
            trace_id=self.trace_id,
            metadata=self.extra
        )


class SkillControlParams(BaseModel):
    """控制参数"""
    timeout: float = Field(default=30.0, description="执行超时时间（秒）")
    retry_times: int = Field(default=2, ge=0, le=5, description="允许重试次数")
    async_mode: bool = Field(default=False, description="是否异步执行")
    priority: int = Field(default=5, ge=1, le=10, description="执行优先级")


# ========== 错误信息模型 ==========

class SkillError(BaseModel):
    """
    技能错误 - 简化版本

    用于简单场景的错误信息
    """
    code: ErrorCode = Field(..., description="错误码")
    message: str = Field(..., description="错误消息")
    detail: Optional[str] = Field(default=None, description="详细信息")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="时间戳")

    def to_error_info(self) -> "SkillErrorInfo":
        """转换为标准化错误信息"""
        return SkillErrorInfo(
            code=self.code,
            msg=self.message,
            detail=self.detail
        )


class SkillErrorInfo(BaseModel):
    """
    标准化错误信息

    符合协议规范的错误信息格式
    """
    code: ErrorCode = Field(..., description="错误码")
    msg: str = Field(..., description="错误描述")
    detail: Optional[str] = Field(default=None, description="详细错误栈（生产环境可关闭）")

    @classmethod
    def param_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """参数错误"""
        return cls(code=ErrorCode.PARAM_ERROR, msg=msg, detail=detail)

    @classmethod
    def res_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """资源错误"""
        return cls(code=ErrorCode.RES_ERROR, msg=msg, detail=detail)

    @classmethod
    def timeout_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """超时错误"""
        return cls(code=ErrorCode.TIMEOUT, msg=msg, detail=detail)

    @classmethod
    def biz_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """业务错误"""
        return cls(code=ErrorCode.BIZ_ERROR, msg=msg, detail=detail)

    @classmethod
    def sys_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """系统错误"""
        return cls(code=ErrorCode.SYS_ERROR, msg=msg, detail=detail)

    @classmethod
    def limit_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """限流错误"""
        return cls(code=ErrorCode.LIMIT_ERROR, msg=msg, detail=detail)

    @classmethod
    def not_found(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """未找到错误"""
        return cls(code=ErrorCode.NOT_FOUND, msg=msg, detail=detail)

    @classmethod
    def auth_error(cls, msg: str, detail: Optional[str] = None) -> "SkillErrorInfo":
        """认证错误"""
        return cls(code=ErrorCode.AUTH_ERROR, msg=msg, detail=detail)

    def to_skill_error(self) -> SkillError:
        """转换为简化版错误"""
        return SkillError(
            code=self.code,
            message=self.msg,
            detail=self.detail
        )


# ========== 执行指标模型 ==========

class SkillMetrics(BaseModel):
    """
    技能执行指标

    记录执行耗时、重试次数等指标
    """
    execute_time: float = Field(default=0.0, description="执行耗时（秒）")
    start_time: str = Field(default="", description="开始时间")
    end_time: str = Field(default="", description="结束时间")
    retry_count: int = Field(default=0, description="重试次数")
    queue_time: float = Field(default=0.0, description="排队等待时间（秒）")

    # 兼容字段（映射）
    @property
    def duration_ms(self) -> float:
        """执行耗时（毫秒）- 兼容属性"""
        return self.execute_time * 1000

    @property
    def queue_time_ms(self) -> float:
        """排队时间（毫秒）- 兼容属性"""
        return self.queue_time * 1000

    @classmethod
    def create(cls) -> "SkillMetrics":
        """创建执行指标（开始计时）"""
        return cls(
            start_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            execute_time=0.0,
            end_time=""
        )

    @classmethod
    def from_times(
        cls,
        start_time: str,
        end_time: str,
        duration_ms: float,
        retry_count: int = 0,
        queue_time_ms: float = 0.0
    ) -> "SkillMetrics":
        """从时间信息创建指标"""
        return cls(
            start_time=start_time,
            end_time=end_time,
            execute_time=duration_ms / 1000,
            retry_count=retry_count,
            queue_time=queue_time_ms / 1000
        )

    def finish(self, start_timestamp: float) -> None:
        """完成执行指标"""
        self.execute_time = round(time.time() - start_timestamp, 3)
        self.end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "execute_time": self.execute_time,
            "duration_ms": self.duration_ms,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "retry_count": self.retry_count,
            "queue_time": self.queue_time
        }


# ========== 请求模型 ==========

class SkillRequest(BaseModel):
    """
    标准化技能请求

    包含标识信息、业务参数、上下文、控制参数四大模块
    支持两种使用方式：
    1. 完整协议模式（task_id, request_id 必传）
    2. 简化模式（自动生成 ID）
    """
    # 标识信息
    skill_id: str = Field(..., description="技能唯一标识")
    task_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="MCP分配的全局任务ID，用于幂等/链路追踪"
    )
    tenant_id: str = Field(default="public", description="租户ID，用于租户隔离")
    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="单次请求ID，链路追踪用"
    )

    # 业务参数（自定义，需在元数据中声明Schema）
    params: dict[str, Any] = Field(default_factory=dict, description="技能核心业务参数")

    # 上下文数据（可选，支持两种格式）
    context: Optional[Union[SkillContextParams, SkillContext]] = Field(
        default=None,
        description="上下文数据"
    )

    # 控制参数（可选）
    control: Optional[SkillControlParams] = Field(default=None, description="控制参数")

    # 幂等键（兼容）
    idempotency_key: Optional[str] = Field(default=None, description="幂等键")

    class Config:
        """配置"""
        json_schema_extra = {
            "example": {
                "skill_id": "text_summary",
                "task_id": "task-001",
                "tenant_id": "tenant-001",
                "request_id": "req-001",
                "params": {
                    "text": "要摘要的文本内容",
                    "max_length": 200
                },
                "context": {
                    "user_id": "user-001",
                    "trace_id": "trace-001"
                },
                "control": {
                    "timeout": 30.0,
                    "retry_times": 2
                }
            }
        }

    def get_timeout(self) -> float:
        """获取超时时间"""
        ctrl = self.control
        if ctrl is not None and isinstance(ctrl, SkillControlParams):
            return float(getattr(ctrl, 'timeout', 30.0))
        ctx = self.context
        if ctx is not None and isinstance(ctx, SkillContext):
            return float(getattr(ctx, 'timeout', 30.0))
        return 30.0

    def get_retry_times(self) -> int:
        """获取重试次数"""
        ctrl = self.control
        if ctrl is not None and isinstance(ctrl, SkillControlParams):
            return int(getattr(ctrl, 'retry_times', 2))
        ctx = self.context
        if ctx is not None and isinstance(ctx, SkillContext):
            return int(getattr(ctx, 'max_retries', 2))
        return 2

    def get_priority(self) -> int:
        """获取优先级"""
        ctrl = self.control
        if ctrl is not None and isinstance(ctrl, SkillControlParams):
            return int(getattr(ctrl, 'priority', 5))
        ctx = self.context
        if ctx is not None and isinstance(ctx, SkillContext):
            return int(getattr(ctx, 'priority', 5))
        return 5

    def get_trace_id(self) -> Optional[str]:
        """获取链路追踪ID"""
        ctx = self.context
        if ctx is not None and isinstance(ctx, (SkillContext, SkillContextParams)):
            return getattr(ctx, 'trace_id', None)
        return None

    def get_user_id(self) -> Optional[str]:
        """获取用户ID"""
        ctx = self.context
        if ctx is not None and isinstance(ctx, (SkillContext, SkillContextParams)):
            return getattr(ctx, 'user_id', None)
        return None

    def get_idempotency_key(self) -> str:
        """获取幂等键"""
        if self.idempotency_key:
            return self.idempotency_key
        return f"{self.tenant_id}:{self.skill_id}:{self.task_id}"


# ========== 响应模型 ==========

class SkillResponse(BaseModel):
    """
    标准化技能响应

    包含标识回传、执行状态、结果/错误、执行信息
    """
    # 标识回传
    skill_id: str = Field(..., description="技能ID")
    task_id: str = Field(default="", description="任务ID")
    tenant_id: str = Field(default="public", description="租户ID")
    request_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="请求ID"
    )

    # 执行状态
    status: str = Field(default="success", description="执行状态：success/fail")

    # 成功结果
    result: Optional[Any] = Field(default=None, description="成功结果")

    # 失败信息（支持两种格式）
    error: Optional[Union[SkillErrorInfo, SkillError]] = Field(
        default=None,
        description="失败信息"
    )

    # 执行指标
    metrics: SkillMetrics = Field(default_factory=SkillMetrics, description="执行指标")

    # 时间戳
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(),
        description="响应时间戳"
    )

    @property
    def is_success(self) -> bool:
        """是否成功"""
        return self.status == "success"

    @property
    def should_retry(self) -> bool:
        """是否应该重试"""
        if self.is_success:
            return False
        err = self.error
        if err is not None:
            err_code = getattr(err, "code", None)
            if err_code is not None and hasattr(err_code, "should_retry"):
                return err_code.should_retry
        return False

    @classmethod
    def success_response(
        cls,
        skill_id: str,
        result: Any,
        request_id: Optional[str] = None,
        metrics: Optional[SkillMetrics] = None,
        task_id: str = "",
        tenant_id: str = "public"
    ) -> "SkillResponse":
        """创建成功响应（简化版）"""
        return cls(
            skill_id=skill_id,
            task_id=task_id,
            tenant_id=tenant_id,
            request_id=request_id or str(uuid.uuid4()),
            status="success",
            result=result,
            metrics=metrics or SkillMetrics()
        )

    @classmethod
    def error_response(
        cls,
        skill_id: str,
        error_code: ErrorCode,
        message: str,
        detail: Optional[str] = None,
        request_id: Optional[str] = None,
        task_id: str = "",
        tenant_id: str = "public"
    ) -> "SkillResponse":
        """创建错误响应（简化版）"""
        return cls(
            skill_id=skill_id,
            task_id=task_id,
            tenant_id=tenant_id,
            request_id=request_id or str(uuid.uuid4()),
            status="fail",
            error=SkillError(
                code=error_code,
                message=message,
                detail=detail
            )
        )

    @classmethod
    def success(
        cls,
        request: "SkillRequest",
        result: Any,
        metrics: Optional["SkillMetrics"] = None
    ) -> "SkillResponse":
        """从请求创建成功响应（生产协议）"""
        return cls(
            skill_id=request.skill_id,
            task_id=request.task_id,
            tenant_id=request.tenant_id,
            request_id=request.request_id,
            status="success",
            result=result,
            error=None,
            metrics=metrics or SkillMetrics()
        )

    @classmethod
    def fail(
        cls,
        request: "SkillRequest",
        error: Union["SkillErrorInfo", "SkillError"],
        metrics: Optional["SkillMetrics"] = None
    ) -> "SkillResponse":
        """从请求创建失败响应（生产协议）"""
        return cls(
            skill_id=request.skill_id,
            task_id=request.task_id,
            tenant_id=request.tenant_id,
            request_id=request.request_id,
            status="fail",
            result=None,
            error=error,
            metrics=metrics or SkillMetrics()
        )

    def get_error_code(self) -> Optional[ErrorCode]:
        """获取错误码"""
        err = self.error
        if err is not None and isinstance(err, (SkillErrorInfo, SkillError)):
            code = getattr(err, 'code', None)
            return code if isinstance(code, ErrorCode) else None
        return None

    def get_error_message(self) -> Optional[str]:
        """获取错误消息"""
        err = self.error
        if err is not None:
            if isinstance(err, SkillErrorInfo):
                return err.msg
            if isinstance(err, SkillError):
                return err.message
        return None


# ========== 幂等性支持 ==========

@dataclass
class IdempotencyRecord:
    """幂等性记录"""
    task_id: str
    request_id: str
    tenant_id: str
    skill_id: str
    response: Optional[SkillResponse] = None
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None

    @property
    def is_completed(self) -> bool:
        """是否已完成"""
        return self.response is not None

    @property
    def is_expired(self) -> bool:
        """是否已过期"""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at


class IdempotencyManager:
    """
    幂等性管理器

    基于taskId判断是否已执行，防止重复调用
    生产环境应对接Redis/数据库实现分布式去重
    """

    def __init__(self, ttl_seconds: int = 3600):
        """
        初始化

        Args:
            ttl_seconds: 记录过期时间（秒）
        """
        self._records: dict[str, IdempotencyRecord] = {}
        self._ttl_seconds = ttl_seconds

    def _make_key(self, request: SkillRequest) -> str:
        """生成幂等键"""
        return request.get_idempotency_key()

    def check(self, request: SkillRequest) -> Optional[SkillResponse]:
        """
        检查是否重复请求

        Returns:
            如果已有完成的响应，返回缓存的响应；否则返回None
        """
        key = self._make_key(request)
        record = self._records.get(key)

        if record is None:
            return None

        # 检查过期
        if record.is_expired:
            del self._records[key]
            return None

        # 返回缓存的响应
        return record.response

    def start(self, request: SkillRequest) -> bool:
        """
        开始执行（标记进行中）

        Returns:
            True表示可以执行，False表示已有进行中的请求
        """
        key = self._make_key(request)

        # 检查是否已存在
        if key in self._records:
            record = self._records[key]
            if not record.is_expired:
                return False  # 已有进行中或已完成的请求
            # 过期记录，删除后继续
            del self._records[key]

        # 创建新记录
        self._records[key] = IdempotencyRecord(
            task_id=request.task_id,
            request_id=request.request_id,
            tenant_id=request.tenant_id,
            skill_id=request.skill_id,
            expires_at=datetime.now() + timedelta(seconds=self._ttl_seconds)
        )
        return True

    def complete(self, request: SkillRequest, response: SkillResponse) -> None:
        """完成执行（保存响应）"""
        key = self._make_key(request)
        if key in self._records:
            self._records[key].response = response

    def cleanup(self) -> None:
        """清理过期记录"""
        expired_keys = [
            key for key, record in self._records.items()
            if record.is_expired
        ]
        for key in expired_keys:
            del self._records[key]

    def clear(self) -> None:
        """清空所有记录"""
        self._records.clear()

    def get_record(self, request: SkillRequest) -> Optional[IdempotencyRecord]:
        """获取幂等记录"""
        key = self._make_key(request)
        return self._records.get(key)

    @property
    def record_count(self) -> int:
        """获取记录数量"""
        return len(self._records)


# ========== 批量请求支持 ==========

class BatchSkillRequest(BaseModel):
    """批量技能请求"""
    batch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="批次ID"
    )
    tenant_id: str = Field(default="public", description="租户ID")
    requests: list[SkillRequest] = Field(..., description="请求列表")
    parallel: bool = Field(default=True, description="是否并行执行")
    fail_fast: bool = Field(default=False, description="遇到失败是否立即停止")

    # 兼容字段
    @property
    def stop_on_error(self) -> bool:
        """遇到错误是否停止（兼容属性）"""
        return self.fail_fast

    @classmethod
    def create(
        cls,
        requests: list[SkillRequest],
        parallel: bool = True,
        fail_fast: bool = False,
        tenant_id: str = "public"
    ) -> "BatchSkillRequest":
        """创建批量请求"""
        return cls(
            requests=requests,
            parallel=parallel,
            fail_fast=fail_fast,
            tenant_id=tenant_id
        )


class BatchSkillResponse(BaseModel):
    """批量技能响应"""
    batch_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="批次ID"
    )
    tenant_id: str = Field(default="public", description="租户ID")
    total_count: int = Field(default=0, description="总请求数")
    success_count: int = Field(default=0, description="成功数")
    fail_count: int = Field(default=0, description="失败数")
    responses: list[SkillResponse] = Field(default_factory=list, description="响应列表")
    total_time: float = Field(default=0.0, description="总耗时（秒）")

    # 兼容字段
    @property
    def total(self) -> int:
        """总数（兼容属性）"""
        return self.total_count

    @property
    def failed_count(self) -> int:
        """失败数（兼容属性）"""
        return self.fail_count

    @property
    def duration_ms(self) -> float:
        """耗时（毫秒）（兼容属性）"""
        return self.total_time * 1000

    @property
    def request_id(self) -> str:
        """请求ID（兼容属性）"""
        return self.batch_id

    def add_response(self, response: SkillResponse) -> None:
        """添加响应"""
        responses = getattr(self, 'responses', [])
        if isinstance(responses, list):
            responses.append(response)
        self.total_count += 1
        if response.is_success:
            self.success_count += 1
        else:
            self.fail_count += 1

    @classmethod
    def create(
        cls,
        batch_id: Optional[str] = None,
        tenant_id: str = "public"
    ) -> "BatchSkillResponse":
        """创建批量响应"""
        return cls(
            batch_id=batch_id or str(uuid.uuid4()),
            tenant_id=tenant_id
        )


# ========== 异步任务支持 ==========

class AsyncTaskStatus(str, Enum):
    """异步任务状态"""
    PENDING = "pending"      # 等待执行
    RUNNING = "running"      # 执行中
    SUCCESS = "success"      # 成功
    FAILED = "failed"        # 失败
    CANCELLED = "cancelled"  # 已取消

    @property
    def is_terminal(self) -> bool:
        """是否为终态"""
        return self in {
            AsyncTaskStatus.SUCCESS,
            AsyncTaskStatus.FAILED,
            AsyncTaskStatus.CANCELLED
        }


class AsyncTaskInfo(BaseModel):
    """异步任务信息"""
    task_id: str = Field(..., description="任务ID")
    skill_id: str = Field(..., description="技能ID")
    tenant_id: str = Field(default="public", description="租户ID")
    status: AsyncTaskStatus = Field(default=AsyncTaskStatus.PENDING, description="任务状态")
    progress: float = Field(default=0.0, ge=0, le=100, description="进度百分比")
    result: Optional[Any] = Field(default=None, description="执行结果")
    error: Optional[SkillErrorInfo] = Field(default=None, description="错误信息")
    created_at: str = Field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        description="创建时间"
    )
    started_at: Optional[str] = Field(default=None, description="开始时间")
    completed_at: Optional[str] = Field(default=None, description="完成时间")
    callback_url: Optional[str] = Field(default=None, description="回调URL")

    # 元数据
    metadata: dict[str, Any] = Field(default_factory=dict, description="元数据")

    def start(self) -> None:
        """标记开始执行"""
        self.status = AsyncTaskStatus.RUNNING
        self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def complete(self, result: Any) -> None:
        """标记完成"""
        self.status = AsyncTaskStatus.SUCCESS
        self.result = result
        self.progress = 100.0
        self.completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def fail(self, error: Union[SkillErrorInfo, str]) -> None:
        """标记失败"""
        self.status = AsyncTaskStatus.FAILED
        if isinstance(error, str):
            self.error = SkillErrorInfo.sys_error(error)
        else:
            self.error = error
        self.completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def cancel(self) -> None:
        """标记取消"""
        self.status = AsyncTaskStatus.CANCELLED
        self.completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def update_progress(self, progress: float) -> None:
        """更新进度"""
        self.progress = max(0.0, min(100.0, progress))

    @property
    def is_completed(self) -> bool:
        """是否已完成"""
        return self.status.is_terminal

    @classmethod
    def create(
        cls,
        skill_id: str,
        tenant_id: str = "public",
        callback_url: Optional[str] = None,
        task_id: Optional[str] = None
    ) -> "AsyncTaskInfo":
        """创建异步任务"""
        return cls(
            task_id=task_id or str(uuid.uuid4()),
            skill_id=skill_id,
            tenant_id=tenant_id,
            callback_url=callback_url
        )


# ========== 工厂函数 ==========

def create_request(
    skill_id: str,
    params: Optional[dict[str, Any]] = None,
    tenant_id: str = "public",
    timeout: float = 30.0,
    max_retries: int = 2
) -> SkillRequest:
    """
    创建技能请求的便捷函数

    Args:
        skill_id: 技能ID
        params: 业务参数
        tenant_id: 租户ID
        timeout: 超时时间
        max_retries: 最大重试次数

    Returns:
        SkillRequest 实例
    """
    return SkillRequest(
        skill_id=skill_id,
        params=params or {},
        tenant_id=tenant_id,
        control=SkillControlParams(
            timeout=timeout,
            retry_times=max_retries
        )
    )


def create_success_response(
    request: SkillRequest,
    result: Any,
    duration_seconds: float = 0.0
) -> SkillResponse:
    """
    创建成功响应的便捷函数

    Args:
        request: 原始请求
        result: 执行结果
        duration_seconds: 执行耗时（秒）

    Returns:
        SkillResponse 实例
    """
    metrics = SkillMetrics.create()
    metrics.execute_time = duration_seconds
    metrics.end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return SkillResponse.success(request, result, metrics)


def create_error_response(
    request: SkillRequest,
    error_code: ErrorCode,
    message: str,
    detail: Optional[str] = None
) -> SkillResponse:
    """
    创建错误响应的便捷函数

    Args:
        request: 原始请求
        error_code: 错误码
        message: 错误消息
        detail: 详细信息

    Returns:
        SkillResponse 实例
    """
    error = SkillErrorInfo(code=error_code, msg=message, detail=detail)
    return SkillResponse.fail(request, error)


# ========== 类型别名（向后兼容）==========

# 为确保向后兼容，提供别名
StandardSkillRequest = SkillRequest
StandardSkillResponse = SkillResponse
StandardSkillMetrics = SkillMetrics
