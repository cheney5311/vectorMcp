"""
技能注册中心 - 生产级技能管理

支持：
- 技能元数据管理
- 版本控制
- 租户隔离
- 动态注册/注销
- 技能状态管理
- 技能执行反馈
- 监控与审计集成
- 健康检查
- 参数验证
- 执行超时与重试
"""

import asyncio
import functools
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class SkillRegistryConfig(BaseModel):
    """技能注册中心配置"""
    # 租户配置
    enable_tenant_isolation: bool = Field(default=True, description="启用租户隔离")
    default_tenant_id: str = Field(default="public", description="默认租户ID")

    # 执行配置
    default_timeout: float = Field(default=60.0, description="默认超时时间")
    default_max_retries: int = Field(default=3, description="默认最大重试次数")
    retry_delay: float = Field(default=1.0, description="重试延迟（秒）")

    # 健康检查
    health_check_failures_threshold: int = Field(default=5, description="连续失败阈值")
    auto_recover_enabled: bool = Field(default=True, description="自动恢复")

    # 监控配置
    enable_monitoring: bool = Field(default=True, description="启用监控")
    enable_audit: bool = Field(default=True, description="启用审计日志")

    # 持久化配置
    enable_persistence: bool = Field(default=False, description="启用持久化")
    persistence_path: str = Field(default="./data/skills", description="持久化路径")

    # 缓存配置
    enable_cache: bool = Field(default=True, description="启用缓存")
    cache_ttl_seconds: int = Field(default=300, description="缓存TTL")

    # 执行历史
    max_execution_history: int = Field(default=10000, description="最大执行历史数")


# ========== 枚举定义 ==========

class SkillCategory(str, Enum):
    """技能分类"""
    TEXT = "text"           # 文本处理
    DATA = "data"           # 数据处理
    FILE = "file"           # 文件处理
    API = "api"             # API调用
    DATABASE = "database"   # 数据库操作
    CODE = "code"           # 代码处理
    AI = "ai"               # AI能力
    UTILITY = "utility"     # 工具类
    SYSTEM = "system"       # 系统类
    CUSTOM = "custom"       # 自定义


class SkillStatus(str, Enum):
    """技能状态"""
    ACTIVE = "active"           # 活跃
    INACTIVE = "inactive"       # 非活跃
    DEPRECATED = "deprecated"   # 已弃用
    TESTING = "testing"         # 测试中
    MAINTENANCE = "maintenance" # 维护中


class ExecutionStatus(str, Enum):
    """执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


class SkillPriority(str, Enum):
    """技能优先级"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


# ========== 数据模型 ==========

class SkillParameter(BaseModel):
    """技能参数定义 - 增强版"""
    name: str = Field(..., description="参数名")
    type: str = Field(..., description="参数类型")  # string, integer, number, boolean, array, object
    description: str = Field(default="", description="参数描述")
    required: bool = Field(default=True, description="是否必需")
    default: Optional[Any] = Field(default=None, description="默认值")
    enum: Optional[list[str]] = Field(default=None, description="枚举值")

    # 增强验证规则
    min_value: Optional[float] = Field(default=None, description="最小值（数值类型）")
    max_value: Optional[float] = Field(default=None, description="最大值（数值类型）")
    min_length: Optional[int] = Field(default=None, description="最小长度（字符串/数组）")
    max_length: Optional[int] = Field(default=None, description="最大长度（字符串/数组）")
    pattern: Optional[str] = Field(default=None, description="正则表达式（字符串）")

    # 元信息
    examples: list[Any] = Field(default_factory=list, description="示例值")
    deprecated: bool = Field(default=False, description="是否已弃用")
    sensitive: bool = Field(default=False, description="是否敏感参数")

    def validate_value(self, value: Any) -> tuple[bool, Optional[str]]:
        """
        验证参数值

        Returns:
            (是否有效, 错误信息)
        """
        # 检查必需参数
        if value is None:
            if self.required and self.default is None:
                return False, f"Parameter '{self.name}' is required"
            return True, None

        # 类型检查
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict
        }
        expected_type = type_map.get(self.type)
        if expected_type and not isinstance(value, expected_type):
            return False, f"Parameter '{self.name}' must be type {self.type}, got {type(value).__name__}"

        # 枚举检查
        if self.enum and value not in self.enum:
            return False, f"Parameter '{self.name}' must be one of {self.enum}, got {value}"

        # 数值范围检查
        if isinstance(value, (int, float)):
            if self.min_value is not None and value < self.min_value:
                return False, f"Parameter '{self.name}' must be >= {self.min_value}, got {value}"
            if self.max_value is not None and value > self.max_value:
                return False, f"Parameter '{self.name}' must be <= {self.max_value}, got {value}"

        # 字符串长度检查
        if isinstance(value, str):
            if self.min_length is not None and len(value) < self.min_length:
                return False, f"Parameter '{self.name}' length must be >= {self.min_length}, got {len(value)}"
            if self.max_length is not None and len(value) > self.max_length:
                return False, f"Parameter '{self.name}' length must be <= {self.max_length}, got {len(value)}"
            # 正则表达式检查
            if self.pattern:
                if not re.match(self.pattern, value):
                    return False, f"Parameter '{self.name}' must match pattern {self.pattern}"

        # 数组长度检查
        if isinstance(value, list):
            if self.min_length is not None and len(value) < self.min_length:
                return False, f"Parameter '{self.name}' must have at least {self.min_length} items"
            if self.max_length is not None and len(value) > self.max_length:
                return False, f"Parameter '{self.name}' must have at most {self.max_length} items"

        return True, None

    def get_effective_value(self, value: Any) -> Any:
        """获取有效值（考虑默认值）"""
        if value is None:
            return self.default
        return value

    def to_json_schema(self) -> dict:
        """转换为 JSON Schema 格式"""
        schema: dict[str, Any] = {
            "type": self.type,
            "description": self.description
        }

        if self.enum:
            schema["enum"] = self.enum
        if self.default is not None:
            schema["default"] = self.default
        if self.min_value is not None:
            schema["minimum"] = self.min_value
        if self.max_value is not None:
            schema["maximum"] = self.max_value
        if self.min_length is not None:
            schema["minLength"] = self.min_length
        if self.max_length is not None:
            schema["maxLength"] = self.max_length
        if self.pattern:
            schema["pattern"] = self.pattern
        if self.examples:
            schema["examples"] = self.examples

        return schema


class SkillMetadata(BaseModel):
    """技能元数据"""
    skill_id: str = Field(..., description="技能ID")
    name: str = Field(..., description="技能名称")
    description: str = Field(default="", description="技能描述")
    version: str = Field(default="1.0.0", description="版本")

    # 分类和标签
    category: SkillCategory = SkillCategory.CUSTOM
    tags: list[str] = Field(default_factory=list)
    priority: SkillPriority = Field(default=SkillPriority.NORMAL, description="优先级")

    # 参数定义
    parameters: list[SkillParameter] = Field(default_factory=list)
    output_schema: dict = Field(default_factory=dict, description="输出Schema")

    # 执行配置
    timeout: float = Field(default=60.0, description="超时时间（秒）")
    max_retries: int = Field(default=3, description="最大重试次数")
    retry_delay: float = Field(default=1.0, description="重试延迟（秒）")
    requires_approval: bool = Field(default=False, description="是否需要审批")
    idempotent: bool = Field(default=False, description="是否幂等")

    # 资源配置
    resource_requirements: dict = Field(default_factory=dict, description="资源要求")
    concurrency_limit: Optional[int] = Field(default=None, description="并发限制")
    rate_limit: Optional[float] = Field(default=None, description="速率限制（次/秒）")

    # 权限和隔离
    is_public: bool = Field(default=True, description="是否公开")
    tenant_id: str = Field(default="public", description="租户ID")
    required_permissions: list[str] = Field(default_factory=list, description="所需权限")

    # 依赖
    dependencies: list[str] = Field(default_factory=list, description="依赖的技能ID")

    # 元信息
    author: str = Field(default="", description="作者")
    documentation_url: Optional[str] = Field(default=None, description="文档URL")
    source_url: Optional[str] = Field(default=None, description="源码URL")

    # 时间戳
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now().isoformat())

    def validate_parameters(self, params: dict) -> tuple[bool, list[str]]:
        """
        验证参数

        Returns:
            (是否有效, 错误列表)
        """
        errors = []

        for param in self.parameters:
            value = params.get(param.name)

            # 使用默认值
            if value is None:
                value = param.default

            valid, error = param.validate_value(value)
            if not valid and error:
                errors.append(error)

        return len(errors) == 0, errors

    def get_parameter(self, name: str) -> Optional[SkillParameter]:
        """获取参数定义"""
        for param in self.parameters:
            if param.name == name:
                return param
        return None

    def to_json_schema(self) -> dict:
        """转换为JSON Schema格式"""
        properties = {}
        required = []

        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)

        return {
            "type": "object",
            "properties": properties,
            "required": required
        }

    def to_openai_tool(self) -> dict:
        """转换为 OpenAI 工具格式"""
        return {
            "type": "function",
            "function": {
                "name": self.skill_id,
                "description": self.description or self.name,
                "parameters": self.to_json_schema()
            }
        }

    def matches_version(self, version_pattern: str) -> bool:
        """检查版本是否匹配"""
        if version_pattern == "*":
            return True
        if version_pattern.startswith("^"):
            # 主版本匹配
            major = version_pattern[1:].split(".")[0]
            return str(self.version).split(".")[0] == major
        if version_pattern.startswith("~"):
            # 次版本匹配
            parts = version_pattern[1:].split(".")
            my_parts = str(self.version).split(".")
            return parts[0] == my_parts[0] and parts[1] == my_parts[1]
        return self.version == version_pattern


@dataclass
class SkillExecution:
    """技能执行记录"""
    execution_id: str
    skill_id: str
    tenant_id: str
    task_id: str

    # 输入/输出
    input_params: dict
    output_result: Any = None

    # 状态
    status: ExecutionStatus = ExecutionStatus.PENDING
    error_message: Optional[str] = None
    error_type: Optional[str] = None

    # 时间
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    execution_time_ms: float = 0.0
    queue_time_ms: float = 0.0

    # 重试信息
    retry_count: int = 0
    max_retries: int = 0

    # 追踪
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    parent_execution_id: Optional[str] = None

    # 元数据
    user_id: Optional[str] = None
    client_ip: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    # 回调
    callbacks: dict = field(default_factory=dict)  # on_success, on_failure, on_complete

    def mark_running(self) -> None:
        """标记为运行中"""
        self.status = ExecutionStatus.RUNNING
        self.start_time = datetime.now()

    def mark_success(self, result: Any) -> None:
        """标记为成功"""
        self.status = ExecutionStatus.SUCCESS
        self.output_result = result
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time_ms = (self.end_time - self.start_time).total_seconds() * 1000

    def mark_failed(self, error: str, error_type: Optional[str] = None) -> None:
        """标记为失败"""
        self.status = ExecutionStatus.FAILED
        self.error_message = error
        self.error_type = error_type
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time_ms = (self.end_time - self.start_time).total_seconds() * 1000

    def mark_timeout(self) -> None:
        """标记为超时"""
        self.status = ExecutionStatus.TIMEOUT
        self.error_message = "Execution timed out"
        self.end_time = datetime.now()
        if self.start_time:
            self.execution_time_ms = (self.end_time - self.start_time).total_seconds() * 1000

    def mark_retrying(self) -> None:
        """标记为重试中"""
        self.status = ExecutionStatus.RETRYING
        self.retry_count += 1

    def is_terminal(self) -> bool:
        """是否为终态"""
        return self.status in [
            ExecutionStatus.SUCCESS,
            ExecutionStatus.FAILED,
            ExecutionStatus.TIMEOUT,
            ExecutionStatus.CANCELLED
        ]

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "execution_id": self.execution_id,
            "skill_id": self.skill_id,
            "tenant_id": self.tenant_id,
            "task_id": self.task_id,
            "input_params": self.input_params,
            "output_result": self.output_result,
            "status": self.status.value,
            "error_message": self.error_message,
            "error_type": self.error_type,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "execution_time_ms": self.execution_time_ms,
            "retry_count": self.retry_count,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "user_id": self.user_id,
            "metadata": self.metadata
        }


@dataclass
class RegisteredSkill:
    """已注册的技能 """
    metadata: SkillMetadata
    handler: Callable
    status: SkillStatus = SkillStatus.ACTIVE

    # 统计
    total_calls: int = 0
    success_calls: int = 0
    failed_calls: int = 0
    timeout_calls: int = 0
    total_duration: float = 0.0
    min_duration: float = float('inf')
    max_duration: float = 0.0

    # 健康状态
    is_healthy: bool = True
    consecutive_failures: int = 0
    last_failure_time: Optional[datetime] = None
    last_success_time: Optional[datetime] = None
    last_execution_time: Optional[datetime] = None

    # 熔断器状态
    circuit_open: bool = False
    circuit_open_time: Optional[datetime] = None
    circuit_half_open_requests: int = 0

    # 速率限制
    current_concurrency: int = 0
    last_request_time: Optional[datetime] = None
    request_timestamps: list = field(default_factory=list)

    @property
    def avg_duration(self) -> float:
        """平均执行时间"""
        if self.success_calls == 0:
            return 0.0
        return self.total_duration / self.success_calls

    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.total_calls == 0:
            return 1.0
        return self.success_calls / self.total_calls

    @property
    def failure_rate(self) -> float:
        """失败率"""
        if self.total_calls == 0:
            return 0.0
        return self.failed_calls / self.total_calls

    @property
    def p99_duration(self) -> float:
        """P99延迟（简化估算）"""
        # 简化实现，实际应使用直方图
        return self.max_duration

    def record_execution(self, duration: float, success: bool) -> None:
        """记录执行"""
        self.total_calls += 1
        self.last_execution_time = datetime.now()

        if success:
            self.success_calls += 1
            self.total_duration += duration
            self.min_duration = min(self.min_duration, duration)
            self.max_duration = max(self.max_duration, duration)
            self.consecutive_failures = 0
            self.last_success_time = datetime.now()
            self.is_healthy = True

            # 熔断器半开状态下成功，关闭熔断器
            if self.circuit_open:
                self.circuit_half_open_requests += 1
                if self.circuit_half_open_requests >= 3:  # 3次成功后关闭
                    self.circuit_open = False
                    self.circuit_half_open_requests = 0
        else:
            self.failed_calls += 1
            self.consecutive_failures += 1
            self.last_failure_time = datetime.now()

            # 连续失败检查
            if self.consecutive_failures >= 5:
                self.is_healthy = False
                # 打开熔断器
                self.circuit_open = True
                self.circuit_open_time = datetime.now()
                self.circuit_half_open_requests = 0

    def record_timeout(self) -> None:
        """记录超时"""
        self.timeout_calls += 1
        self.record_execution(self.metadata.timeout, False)

    def can_execute(self) -> tuple[bool, Optional[str]]:
        """检查是否可以执行"""
        # 检查状态
        if self.status != SkillStatus.ACTIVE:
            return False, f"Skill is {self.status.value}"

        # 检查健康状态
        if not self.is_healthy:
            return False, "Skill is unhealthy due to consecutive failures"

        # 检查熔断器
        if self.circuit_open:
            # 检查是否可以尝试半开
            if self.circuit_open_time:
                elapsed = (datetime.now() - self.circuit_open_time).total_seconds()
                if elapsed < 30:  # 30秒冷却期
                    return False, "Circuit breaker is open"

        # 检查并发限制
        if self.metadata.concurrency_limit:
            if self.current_concurrency >= self.metadata.concurrency_limit:
                return False, f"Concurrency limit ({self.metadata.concurrency_limit}) reached"

        # 检查速率限制
        if self.metadata.rate_limit:
            now = datetime.now()
            # 清理过期的时间戳
            self.request_timestamps = [
                ts for ts in self.request_timestamps
                if (now - ts).total_seconds() < 1.0
            ]
            if len(self.request_timestamps) >= self.metadata.rate_limit:
                return False, f"Rate limit ({self.metadata.rate_limit}/s) exceeded"

        return True, None

    def acquire(self) -> bool:
        """获取执行许可"""
        can_exec, _ = self.can_execute()
        if can_exec:
            self.current_concurrency += 1
            self.request_timestamps.append(datetime.now())
            self.last_request_time = datetime.now()
            return True
        return False

    def release(self) -> None:
        """释放执行许可"""
        if self.current_concurrency > 0:
            self.current_concurrency -= 1

    def reset_health(self) -> None:
        """重置健康状态"""
        self.is_healthy = True
        self.consecutive_failures = 0
        self.circuit_open = False
        self.circuit_open_time = None
        self.circuit_half_open_requests = 0

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "skill_id": self.metadata.skill_id,
            "status": self.status.value,
            "total_calls": self.total_calls,
            "success_calls": self.success_calls,
            "failed_calls": self.failed_calls,
            "timeout_calls": self.timeout_calls,
            "success_rate": self.success_rate,
            "failure_rate": self.failure_rate,
            "avg_duration_ms": self.avg_duration * 1000,
            "min_duration_ms": self.min_duration * 1000 if self.min_duration != float('inf') else 0,
            "max_duration_ms": self.max_duration * 1000,
            "is_healthy": self.is_healthy,
            "consecutive_failures": self.consecutive_failures,
            "circuit_open": self.circuit_open,
            "current_concurrency": self.current_concurrency,
            "last_execution_time": self.last_execution_time.isoformat() if self.last_execution_time else None
        }


# ========== 技能注册中心 ==========

class SkillRegistry:
    """
    技能注册中心 - 生产级实现

    生产级特性：
    - 租户隔离
    - 版本管理
    - 动态注册/注销
    - 执行反馈与统计
    - 健康检查
    - 监控与审计集成
    - 执行历史记录
    - 持久化支持
    """

    def __init__(self, config: Optional[SkillRegistryConfig] = None):
        """初始化"""
        self._config = config or SkillRegistryConfig()

        # 技能存储: tenant_id -> skill_id -> skill
        self._skills: dict[str, dict[str, RegisteredSkill]] = {}

        # 执行记录
        self._executions: dict[str, SkillExecution] = {}
        self._execution_history: list[str] = []  # 执行ID列表，按时间排序

        # 锁
        self._lock = asyncio.Lock()
        self._execution_lock = asyncio.Lock()

        # 监控集成
        self._monitoring: Optional[Any] = None
        if self._config.enable_monitoring:
            try:
                from common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError:
                logger.warning("Monitoring module not available")

        # 状态
        self._running = False
        self._persist_task: Optional[asyncio.Task] = None

        # 统计
        self._stats = {
            "total_registrations": 0,
            "total_unregistrations": 0,
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0
        }

        logger.info(
            "Skill registry initialized (tenant_isolation=%s, monitoring=%s)",
            self._config.enable_tenant_isolation,
            self._config.enable_monitoring
        )

    @property
    def config(self) -> SkillRegistryConfig:
        """获取配置"""
        return self._config

    async def start(self) -> None:
        """启动注册中心"""
        if self._running:
            return

        self._running = True

        # 加载持久化数据
        if self._config.enable_persistence:
            await self._load_from_disk()

        # 启动持久化任务
        if self._config.enable_persistence:
            self._persist_task = asyncio.create_task(self._persist_loop())

        # 注册健康检查
        if self._monitoring:
            self._monitoring.health.register("skill_registry", self._health_check_func)

        logger.info("Skill registry started")

    async def stop(self) -> None:
        """停止注册中心"""
        if not self._running:
            return

        self._running = False

        # 停止后台任务
        if self._persist_task:
            self._persist_task.cancel()
            try:
                await self._persist_task
            except asyncio.CancelledError:
                pass

        # 保存持久化数据
        if self._config.enable_persistence:
            await self._save_to_disk()

        logger.info("Skill registry stopped")

    async def _persist_loop(self) -> None:
        """持久化循环"""
        while self._running:
            try:
                await asyncio.sleep(60)  # 每分钟保存一次
                await self._save_to_disk()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Persist loop error: %s", e)

    async def _save_to_disk(self) -> None:
        """保存到磁盘"""
        try:
            Path(self._config.persistence_path).mkdir(parents=True, exist_ok=True)

            # 保存技能元数据（不保存handler）
            skills_data = {}
            async with self._lock:
                for tid, tenant_skills in self._skills.items():
                    skills_data[tid] = {
                        sid: {
                            "metadata": reg_skill.metadata.model_dump(),
                            "status": reg_skill.status.value,
                            "stats": reg_skill.get_stats()
                        }
                        for sid, reg_skill in tenant_skills.items()
                    }

            path = os.path.join(self._config.persistence_path, "skills.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({
                    "version": "1.0",
                    "timestamp": datetime.now().isoformat(),
                    "skills": skills_data
                }, f, indent=2, ensure_ascii=False)

            logger.debug("Saved skill registry to %s", path)
        except Exception as e:
            logger.error("Failed to save skill registry: %s", e)

    async def _load_from_disk(self) -> None:
        """从磁盘加载"""
        try:
            path = os.path.join(self._config.persistence_path, "skills.json")
            if not os.path.exists(path):
                return

            with open(path, "r", encoding="utf-8") as f:
                _data = json.load(f)  # 保留供未来使用

            # 只恢复统计信息，不恢复技能（需要重新注册）
            logger.info("Loaded skill registry metadata from %s", path)
        except Exception as e:
            logger.error("Failed to load skill registry: %s", e)

    def _health_check_func(self):
        """健康检查函数"""
        try:
            from common.monitoring import HealthCheck, HealthStatus

            # 统计健康技能
            total_skills = 0
            healthy_skills = 0
            unhealthy_skills = []

            for tenant_skills in self._skills.values():
                for skill_id, reg_skill in tenant_skills.items():
                    total_skills += 1
                    if reg_skill.is_healthy:
                        healthy_skills += 1
                    else:
                        unhealthy_skills.append(skill_id)

            if unhealthy_skills:
                return HealthCheck(
                    name="skill_registry",
                    status=HealthStatus.DEGRADED,
                    message=f"Unhealthy skills: {unhealthy_skills}",
                    details={
                        "total_skills": total_skills,
                        "healthy_skills": healthy_skills,
                        "unhealthy_skills": unhealthy_skills
                    }
                )

            return HealthCheck(
                name="skill_registry",
                status=HealthStatus.HEALTHY,
                message="All skills healthy",
                details={
                    "total_skills": total_skills,
                    "healthy_skills": healthy_skills
                }
            )
        except Exception as e:
            from common.monitoring import HealthCheck, HealthStatus
            return HealthCheck(
                name="skill_registry",
                status=HealthStatus.UNHEALTHY,
                message=str(e)
            )

    @asynccontextmanager
    async def _trace_operation(self, operation: str, **tags):
        """追踪操作"""
        span = None
        start_time = time.time()

        if self._monitoring:
            # start_trace 是一个异步方法，需要等待其完成
            span = await self._monitoring.tracer.start_trace(f"skill_registry.{operation}")
            
            if span:  # 如果span为None（比如由于采样），则跳过添加标签
                for key, value in tags.items():
                    span.add_tag(key, str(value))

        try:
            yield span

            if self._monitoring:
                await self._monitoring.tracer.finish_span(span, "ok")
                duration = time.time() - start_time
                await self._monitoring.metrics.histogram_observe(
                    "skill_registry_operation_duration_seconds",
                    duration,
                    labels={"operation": operation}
                )
        except Exception as e:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            raise

    # ========== 技能注册 ==========

    async def register(
        self,
        metadata: SkillMetadata,
        handler: Callable,
        replace_existing: bool = False
    ) -> bool:
        """
        注册技能

        Args:
            metadata: 技能元数据
            handler: 技能处理函数
            replace_existing: 是否替换已存在的技能

        Returns:
            是否注册成功
        """
        async with self._trace_operation("register", skill_id=metadata.skill_id):
            async with self._lock:
                tenant_id = metadata.tenant_id
                skill_id = metadata.skill_id

                # 确保租户字典存在
                if tenant_id not in self._skills:
                    self._skills[tenant_id] = {}

                # 检查是否已存在
                if skill_id in self._skills[tenant_id]:
                    existing = self._skills[tenant_id][skill_id]

                    if not replace_existing:
                        # 版本比较
                        if existing.metadata.version >= metadata.version:
                            logger.warning(
                                "Skill %s already registered with version %s (new: %s)",
                                skill_id, existing.metadata.version, metadata.version
                            )
                            return False

                    logger.info(
                        "Replacing skill %s (old version: %s, new version: %s)",
                        skill_id, existing.metadata.version, metadata.version
                    )

                # 注册技能
                self._skills[tenant_id][skill_id] = RegisteredSkill(
                    metadata=metadata,
                    handler=handler
                )

                self._stats["total_registrations"] += 1

                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    from common.monitoring import AuditAction
                    await self._monitoring.audit.log(
                        action=AuditAction.SKILL_REGISTER,
                        tenant_id=tenant_id,
                        resource_type="skill",
                        resource_id=skill_id,
                        details={
                            "name": metadata.name,
                            "version": metadata.version,
                            "category": metadata.category.value
                        }
                    )

                # 记录指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "skill_registrations_total",
                        labels={"tenant_id": tenant_id, "category": metadata.category.value}
                    )

                logger.info(
                    "Registered skill: %s (version=%s, tenant=%s, category=%s)",
                    skill_id, metadata.version, tenant_id, metadata.category.value
                )
                return True

    async def unregister(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> bool:
        """注销技能"""
        tenant_id = tenant_id or self._config.default_tenant_id

        async with self._trace_operation("unregister", skill_id=skill_id):
            async with self._lock:
                if tenant_id in self._skills and skill_id in self._skills[tenant_id]:
                    del self._skills[tenant_id][skill_id]
                    self._stats["total_unregistrations"] += 1

                    # 审计日志
                    if self._monitoring and self._config.enable_audit:
                        from common.monitoring import AuditAction
                        await self._monitoring.audit.log(
                            action=AuditAction.SKILL_UNREGISTER,
                            tenant_id=tenant_id,
                            resource_type="skill",
                            resource_id=skill_id
                        )

                    logger.info("Unregistered skill: %s (tenant=%s)", skill_id, tenant_id)
                    return True
                return False

    async def update_status(
        self,
        skill_id: str,
        status: SkillStatus,
        tenant_id: Optional[str] = None
    ) -> bool:
        """更新技能状态"""
        tenant_id = tenant_id or self._config.default_tenant_id

        async with self._lock:
            reg_skill = self._get_skill_internal(skill_id, tenant_id)
            if reg_skill:
                old_status = reg_skill.status
                reg_skill.status = status
                reg_skill.metadata.updated_at = datetime.now().isoformat()
                logger.info(
                    "Updated skill %s status: %s -> %s",
                    skill_id, old_status.value, status.value
                )
                return True
            return False

    # ========== 技能查询 ==========

    def _get_skill_internal(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> Optional[RegisteredSkill]:
        """获取技能（内部方法，不加锁）"""
        tenant_id = tenant_id or self._config.default_tenant_id

        # 先查租户特定的技能
        if tenant_id in self._skills and skill_id in self._skills[tenant_id]:
            return self._skills[tenant_id][skill_id]

        # 再查公共技能
        if tenant_id != "public" and "public" in self._skills:
            if skill_id in self._skills["public"]:
                return self._skills["public"][skill_id]

        return None

    def get(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> Optional[RegisteredSkill]:
        """获取技能"""
        return self._get_skill_internal(skill_id, tenant_id)

    async def get_async(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> Optional[RegisteredSkill]:
        """获取技能（异步版本）"""
        async with self._lock:
            return self._get_skill_internal(skill_id, tenant_id)

    def get_metadata(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> Optional[SkillMetadata]:
        """获取技能元数据"""
        reg_skill = self._get_skill_internal(skill_id, tenant_id)
        return reg_skill.metadata if reg_skill else None

    def list_skills(
        self,
        category: Optional[SkillCategory] = None,
        tags: Optional[list[str]] = None,
        tenant_id: Optional[str] = None,
        include_inactive: bool = False,
        include_deprecated: bool = False,
        priority: Optional[SkillPriority] = None
    ) -> list[SkillMetadata]:
        """
        列出技能

        Args:
            category: 按分类过滤
            tags: 按标签过滤
            tenant_id: 按租户过滤
            include_inactive: 是否包含非活跃技能
            include_deprecated: 是否包含已弃用技能
            priority: 按优先级过滤
        """
        tenant_id = tenant_id or self._config.default_tenant_id
        result = []

        # 收集公共技能和租户技能
        tenants_to_check = ["public"]
        if tenant_id != "public":
            tenants_to_check.append(tenant_id)

        for tid in tenants_to_check:
            if tid not in self._skills:
                continue

            for reg_skill in self._skills[tid].values():
                # 状态过滤
                if not include_inactive and reg_skill.status != SkillStatus.ACTIVE:
                    if not (include_deprecated and reg_skill.status == SkillStatus.DEPRECATED):
                        continue

                metadata = reg_skill.metadata

                # 分类过滤
                if category and metadata.category != category:
                    continue

                # 标签过滤
                if tags and not any(tag in metadata.tags for tag in tags):
                    continue

                # 优先级过滤
                if priority and metadata.priority != priority:
                    continue

                # 租户过滤
                if self._config.enable_tenant_isolation:
                    if not metadata.is_public and metadata.tenant_id != tenant_id:
                        continue

                result.append(metadata)

        # 按优先级排序
        priority_order = {
            SkillPriority.CRITICAL: 0,
            SkillPriority.HIGH: 1,
            SkillPriority.NORMAL: 2,
            SkillPriority.LOW: 3
        }
        result.sort(key=lambda m: priority_order.get(m.priority, 2))

        return result

    def search(
        self,
        query: str,
        tenant_id: Optional[str] = None,
        limit: int = 10
    ) -> list[SkillMetadata]:
        """搜索技能"""
        query_lower = query.lower()
        skills = self.list_skills(tenant_id=tenant_id, include_inactive=True)

        results = []
        for metadata in skills:
            score = 0

            # 在ID中搜索
            if query_lower in metadata.skill_id.lower():
                score += 3

            # 在名称中搜索
            if query_lower in metadata.name.lower():
                score += 2

            # 在描述中搜索
            if query_lower in metadata.description.lower():
                score += 1

            # 在标签中搜索
            if any(query_lower in tag.lower() for tag in metadata.tags):
                score += 1

            if score > 0:
                results.append((score, metadata))

        # 按相关性排序
        results.sort(key=lambda x: x[0], reverse=True)

        return [m for _, m in results[:limit]]

    # ========== 技能执行 ==========

    async def execute(
        self,
        skill_id: str,
        params: dict[str, Any],
        tenant_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None
    ) -> SkillExecution:
        """
        执行技能

        Args:
            skill_id: 技能ID
            params: 执行参数
            tenant_id: 租户ID
            task_id: 任务ID
            user_id: 用户ID
            trace_id: 追踪ID
            timeout: 超时时间（覆盖默认）
            max_retries: 最大重试次数（覆盖默认）

        Returns:
            执行记录
        """
        tenant_id = tenant_id or self._config.default_tenant_id
        execution_id = str(uuid.uuid4())
        task_id = task_id or str(uuid.uuid4())

        # 创建执行记录
        execution = SkillExecution(
            execution_id=execution_id,
            skill_id=skill_id,
            tenant_id=tenant_id,
            task_id=task_id,
            input_params=params,
            trace_id=trace_id,
            user_id=user_id
        )

        async with self._trace_operation("execute", skill_id=skill_id, tenant_id=tenant_id):
            # 获取技能
            reg_skill = self._get_skill_internal(skill_id, tenant_id)

            if not reg_skill:
                execution.mark_failed(f"Skill not found: {skill_id}", "NOT_FOUND")
                await self._save_execution(execution)
                return execution

            # 检查是否可以执行
            can_exec, reason = reg_skill.can_execute()
            if not can_exec:
                execution.mark_failed(reason or "Cannot execute", "BLOCKED")
                await self._save_execution(execution)
                return execution

            # 验证参数
            valid, errors = reg_skill.metadata.validate_parameters(params)
            if not valid:
                execution.mark_failed(f"Parameter validation failed: {errors}", "VALIDATION_ERROR")
                await self._save_execution(execution)
                return execution

            # 设置执行参数
            exec_timeout = timeout or reg_skill.metadata.timeout
            exec_max_retries = max_retries if max_retries is not None else reg_skill.metadata.max_retries
            execution.max_retries = exec_max_retries

            # 获取执行许可
            if not reg_skill.acquire():
                execution.mark_failed("Failed to acquire execution permit", "RATE_LIMITED")
                await self._save_execution(execution)
                return execution

            try:
                # 执行（带重试）
                await self._execute_with_retry(
                    execution, reg_skill, params, exec_timeout, exec_max_retries
                )
            finally:
                reg_skill.release()

            # 保存执行记录
            await self._save_execution(execution)

            # 更新统计
            self._stats["total_executions"] += 1
            if execution.status == ExecutionStatus.SUCCESS:
                self._stats["successful_executions"] += 1
            else:
                self._stats["failed_executions"] += 1

            # 记录指标
            if self._monitoring:
                status_label = "success" if execution.status == ExecutionStatus.SUCCESS else "failure"
                await self._monitoring.metrics.counter_inc(
                    "skill_executions_total",
                    labels={
                        "skill_id": skill_id,
                        "tenant_id": tenant_id,
                        "status": status_label
                    }
                )
                await self._monitoring.metrics.histogram_observe(
                    "skill_execution_duration_seconds",
                    execution.execution_time_ms / 1000,
                    labels={"skill_id": skill_id}
                )

            # 审计日志
            if self._monitoring and self._config.enable_audit:
                from common.monitoring import AuditAction
                await self._monitoring.audit.log(
                    action=AuditAction.SKILL_EXECUTE,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    resource_type="skill",
                    resource_id=skill_id,
                    details={
                        "execution_id": execution_id,
                        "status": execution.status.value,
                        "execution_time_ms": execution.execution_time_ms,
                        "retry_count": execution.retry_count
                    },
                    success=execution.status == ExecutionStatus.SUCCESS,
                    error_message=execution.error_message,
                    trace_id=trace_id
                )

            return execution

    async def _execute_with_retry(
        self,
        execution: SkillExecution,
        reg_skill: RegisteredSkill,
        params: dict,
        timeout: float,
        max_retries: int
    ) -> None:
        """带重试的执行"""
        last_error = None

        for attempt in range(max_retries + 1):
            if attempt > 0:
                execution.mark_retrying()
                await asyncio.sleep(self._config.retry_delay * attempt)  # 指数退避

            execution.mark_running()
            start_time = time.time()

            try:
                # 执行
                handler = reg_skill.handler
                if asyncio.iscoroutinefunction(handler):
                    result = await asyncio.wait_for(
                        handler(**params),
                        timeout=timeout
                    )
                else:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(handler, **params),
                        timeout=timeout
                    )

                # 成功
                execution.mark_success(result)
                reg_skill.record_execution(time.time() - start_time, True)

                logger.info(
                    "Skill %s executed successfully (attempt=%d, time=%.2fms)",
                    reg_skill.metadata.skill_id, attempt + 1, execution.execution_time_ms
                )
                return

            except asyncio.TimeoutError:
                last_error = f"Timeout after {timeout}s"
                reg_skill.record_timeout()
                logger.warning(
                    "Skill %s timeout (attempt=%d)",
                    reg_skill.metadata.skill_id, attempt + 1
                )

            except Exception as e:
                last_error = str(e)
                reg_skill.record_execution(time.time() - start_time, False)
                logger.warning(
                    "Skill %s failed (attempt=%d): %s",
                    reg_skill.metadata.skill_id, attempt + 1, e
                )

        # 所有重试都失败
        if "Timeout" in (last_error or ""):
            execution.mark_timeout()
        else:
            execution.mark_failed(last_error or "Unknown error", "EXECUTION_ERROR")

    async def _save_execution(self, execution: SkillExecution) -> None:
        """保存执行记录"""
        async with self._execution_lock:
            self._executions[execution.execution_id] = execution
            self._execution_history.append(execution.execution_id)

            # 限制历史记录数量
            while len(self._execution_history) > self._config.max_execution_history:
                old_id = self._execution_history.pop(0)
                if old_id in self._executions:
                    del self._executions[old_id]

    # ========== 执行查询 ==========

    async def get_execution(self, execution_id: str) -> Optional[SkillExecution]:
        """获取执行记录"""
        async with self._execution_lock:
            return self._executions.get(execution_id)

    async def list_executions(
        self,
        skill_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        status: Optional[ExecutionStatus] = None,
        user_id: Optional[str] = None,
        limit: int = 100
    ) -> list[SkillExecution]:
        """列出执行记录"""
        async with self._execution_lock:
            executions = list(self._executions.values())

        # 过滤
        if skill_id:
            executions = [e for e in executions if e.skill_id == skill_id]
        if tenant_id:
            executions = [e for e in executions if e.tenant_id == tenant_id]
        if status:
            executions = [e for e in executions if e.status == status]
        if user_id:
            executions = [e for e in executions if e.user_id == user_id]

        # 按时间排序
        executions.sort(
            key=lambda e: e.start_time or datetime.min,
            reverse=True
        )

        return executions[:limit]

    # ========== 统计与健康检查 ==========

    def get_stats(self, skill_id: str, tenant_id: Optional[str] = None) -> Optional[dict]:
        """获取技能统计"""
        reg_skill = self._get_skill_internal(skill_id, tenant_id)
        if not reg_skill:
            return None
        return reg_skill.get_stats()

    def get_all_stats(self, tenant_id: Optional[str] = None) -> list[dict]:
        """获取所有技能统计"""
        skills = self.list_skills(tenant_id=tenant_id, include_inactive=True)
        stats_list = []
        for m in skills:
            stat = self.get_stats(m.skill_id, tenant_id)
            if stat:
                stats_list.append(stat)
        return stats_list

    async def get_registry_stats(self) -> dict:
        """获取注册中心统计"""
        async with self._lock:
            total_skills = sum(len(skills) for skills in self._skills.values())
            healthy_skills = sum(
                1 for skills in self._skills.values()
                for s in skills.values() if s.is_healthy
            )
            active_skills = sum(
                1 for skills in self._skills.values()
                for s in skills.values()
                if s.status == SkillStatus.ACTIVE
            )

        return {
            "total_skills": total_skills,
            "healthy_skills": healthy_skills,
            "active_skills": active_skills,
            "total_executions": len(self._executions),
            "tenants": list(self._skills.keys()),
            "skills_by_category": self._count_by_category(),
            "skills_by_status": self._count_by_status(),
            "operations": self._stats.copy()
        }

    def _count_by_category(self) -> dict:
        """按类别统计"""
        counts: dict[str, int] = {}
        for skills_dict in self._skills.values():
            for reg_skill in skills_dict.values():
                cat = reg_skill.metadata.category.value
                counts[cat] = counts.get(cat, 0) + 1
        return counts

    def _count_by_status(self) -> dict:
        """按状态统计"""
        counts: dict[str, int] = {}
        for skills_dict in self._skills.values():
            for reg_skill in skills_dict.values():
                status = reg_skill.status.value
                counts[status] = counts.get(status, 0) + 1
        return counts

    async def health_check(self) -> dict:
        """健康检查"""
        try:
            stats = await self.get_registry_stats()
            unhealthy = stats["total_skills"] - stats["healthy_skills"]

            return {
                "healthy": unhealthy == 0,
                "status": "healthy" if unhealthy == 0 else "degraded",
                "total_skills": stats["total_skills"],
                "healthy_skills": stats["healthy_skills"],
                "unhealthy_skills": unhealthy,
                "active_skills": stats["active_skills"],
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {
                "healthy": False,
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

    async def reset_skill_health(
        self,
        skill_id: str,
        tenant_id: Optional[str] = None
    ) -> bool:
        """重置技能健康状态"""
        reg_skill = self._get_skill_internal(skill_id, tenant_id)
        if reg_skill:
            reg_skill.reset_health()
            logger.info("Reset health for skill: %s", skill_id)
            return True
        return False

    @property
    def count(self) -> int:
        """技能数量"""
        return sum(len(skills) for skills in self._skills.values())


# ========== 装饰器 ==========

def skill(
    skill_id: str,
    name: str,
    description: str = "",
    category: SkillCategory = SkillCategory.CUSTOM,
    parameters: Optional[list[SkillParameter]] = None,
    tags: Optional[list[str]] = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    requires_approval: bool = False,
    priority: SkillPriority = SkillPriority.NORMAL,
    tenant_id: str = "public",
    is_public: bool = True,
    idempotent: bool = False,
    concurrency_limit: Optional[int] = None,
    rate_limit: Optional[float] = None,
    author: str = "",
    version: str = "1.0.0",
    dependencies: Optional[list[str]] = None,
    required_permissions: Optional[list[str]] = None,
    auto_register: bool = False
):
    """
    技能装饰器 - 生产级增强版

    使用示例:
        @skill(
            skill_id="text_summary",
            name="文本摘要",
            description="提取文本摘要",
            category=SkillCategory.TEXT,
            parameters=[
                SkillParameter(name="text", type="string", description="文本内容"),
                SkillParameter(name="max_length", type="integer", default=200)
            ],
            tags=["nlp", "text"],
            timeout=30.0,
            max_retries=2,
            priority=SkillPriority.HIGH
        )
        async def text_summary(text: str, max_length: int = 200) -> dict:
            ...

    Args:
        skill_id: 技能唯一标识
        name: 技能名称
        description: 技能描述
        category: 技能分类
        parameters: 参数定义列表
        tags: 标签列表
        timeout: 执行超时时间（秒）
        max_retries: 最大重试次数
        requires_approval: 是否需要审批
        priority: 优先级
        tenant_id: 租户ID
        is_public: 是否公开
        idempotent: 是否幂等
        concurrency_limit: 并发限制
        rate_limit: 速率限制（次/秒）
        author: 作者
        version: 版本
        dependencies: 依赖的技能ID列表
        required_permissions: 所需权限列表
        auto_register: 是否自动注册到全局注册中心
    """
    def decorator(func: Callable) -> Callable:
        # 创建元数据
        metadata = SkillMetadata(
            skill_id=skill_id,
            name=name,
            description=description,
            category=category,
            parameters=parameters or [],
            tags=tags or [],
            timeout=timeout,
            max_retries=max_retries,
            requires_approval=requires_approval,
            priority=priority,
            tenant_id=tenant_id,
            is_public=is_public,
            idempotent=idempotent,
            concurrency_limit=concurrency_limit,
            rate_limit=rate_limit,
            author=author,
            version=version,
            dependencies=dependencies or [],
            required_permissions=required_permissions or []
        )

        # 添加元数据到函数
        func._skill_metadata = metadata  # type: ignore  # pylint: disable=protected-access
        func._skill_id = skill_id  # type: ignore  # pylint: disable=protected-access

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return await asyncio.to_thread(func, *args, **kwargs)

        wrapper._skill_metadata = metadata  # type: ignore  # pylint: disable=protected-access
        wrapper._skill_id = skill_id  # type: ignore  # pylint: disable=protected-access
        wrapper.metadata = metadata  # type: ignore  # 向后兼容
        wrapper.skill_id = skill_id  # type: ignore  # 向后兼容

        # 自动注册
        if auto_register:
            _pending_registrations.append((metadata, wrapper))

        return wrapper

    return decorator


def create_skill_parameter(
    name: str,
    param_type: str,
    description: str = "",
    required: bool = True,
    default: Any = None,
    enum: Optional[list[str]] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    pattern: Optional[str] = None,
    examples: Optional[list[Any]] = None
) -> SkillParameter:
    """
    创建技能参数的便捷函数

    Args:
        name: 参数名
        param_type: 参数类型 (string, integer, number, boolean, array, object)
        description: 参数描述
        required: 是否必需
        default: 默认值
        enum: 枚举值列表
        min_value: 最小值（数值类型）
        max_value: 最大值（数值类型）
        min_length: 最小长度（字符串/数组）
        max_length: 最大长度（字符串/数组）
        pattern: 正则表达式（字符串）
        examples: 示例值列表
    """
    return SkillParameter(
        name=name,
        type=param_type,
        description=description,
        required=required,
        default=default,
        enum=enum,
        min_value=min_value,
        max_value=max_value,
        min_length=min_length,
        max_length=max_length,
        pattern=pattern,
        examples=examples or []
    )


# 简化的参数创建函数
def string_param(
    name: str,
    description: str = "",
    required: bool = True,
    default: Optional[str] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    pattern: Optional[str] = None,
    enum: Optional[list[str]] = None
) -> SkillParameter:
    """创建字符串参数"""
    return create_skill_parameter(
        name=name,
        param_type="string",
        description=description,
        required=required,
        default=default,
        min_length=min_length,
        max_length=max_length,
        pattern=pattern,
        enum=enum
    )


def int_param(
    name: str,
    description: str = "",
    required: bool = True,
    default: Optional[int] = None,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None
) -> SkillParameter:
    """创建整数参数"""
    return create_skill_parameter(
        name=name,
        param_type="integer",
        description=description,
        required=required,
        default=default,
        min_value=min_value,
        max_value=max_value
    )


def float_param(
    name: str,
    description: str = "",
    required: bool = True,
    default: Optional[float] = None,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None
) -> SkillParameter:
    """创建浮点数参数"""
    return create_skill_parameter(
        name=name,
        param_type="number",
        description=description,
        required=required,
        default=default,
        min_value=min_value,
        max_value=max_value
    )


def bool_param(
    name: str,
    description: str = "",
    required: bool = False,
    default: bool = False
) -> SkillParameter:
    """创建布尔参数"""
    return create_skill_parameter(
        name=name,
        param_type="boolean",
        description=description,
        required=required,
        default=default
    )


def array_param(
    name: str,
    description: str = "",
    required: bool = True,
    default: Optional[list] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None
) -> SkillParameter:
    """创建数组参数"""
    return create_skill_parameter(
        name=name,
        param_type="array",
        description=description,
        required=required,
        default=default,
        min_length=min_length,
        max_length=max_length
    )


def object_param(
    name: str,
    description: str = "",
    required: bool = True,
    default: Optional[dict] = None
) -> SkillParameter:
    """创建对象参数"""
    return create_skill_parameter(
        name=name,
        param_type="object",
        description=description,
        required=required,
        default=default
    )


# ========== 全局实例 ==========

_skill_registry: Optional[SkillRegistry] = None
_pending_registrations: list[tuple[SkillMetadata, Callable]] = []


def get_skill_registry() -> SkillRegistry:
    """获取技能注册中心"""
    global _skill_registry  # pylint: disable=global-statement
    if _skill_registry is None:
        _skill_registry = SkillRegistry()
    return _skill_registry


def init_skill_registry(config: Optional[SkillRegistryConfig] = None) -> SkillRegistry:
    """初始化技能注册中心"""
    global _skill_registry  # pylint: disable=global-statement
    _skill_registry = SkillRegistry(config=config)
    return _skill_registry


async def start_skill_registry() -> None:
    """启动技能注册中心"""
    registry = get_skill_registry()
    await registry.start()

    # 注册待处理的技能
    for metadata, handler in _pending_registrations:
        await registry.register(metadata, handler)
    _pending_registrations.clear()


async def stop_skill_registry() -> None:
    """停止技能注册中心"""
    registry = get_skill_registry()
    await registry.stop()


# ========== 便捷函数 ==========

async def register_skill(
    metadata: SkillMetadata,
    handler: Callable
) -> bool:
    """注册技能"""
    registry = get_skill_registry()
    return await registry.register(metadata, handler)


async def unregister_skill(
    skill_id: str,
    tenant_id: Optional[str] = None
) -> bool:
    """注销技能"""
    registry = get_skill_registry()
    return await registry.unregister(skill_id, tenant_id)


async def register_decorated_skill(func: Callable) -> bool:
    """注册装饰器标记的技能"""
    # 检查新旧属性名
    metadata = getattr(func, '_skill_metadata', None) or getattr(func, 'metadata', None)

    if metadata is None:
        raise ValueError("Function is not decorated with @skill")

    registry = get_skill_registry()
    return await registry.register(metadata, func)


async def execute_skill(
    skill_id: str,
    params: dict[str, Any],
    tenant_id: Optional[str] = None,
    **kwargs
) -> SkillExecution:
    """执行技能"""
    registry = get_skill_registry()
    return await registry.execute(skill_id, params, tenant_id=tenant_id, **kwargs)


def get_skill(
    skill_id: str,
    tenant_id: Optional[str] = None
) -> Optional[RegisteredSkill]:
    """获取技能"""
    registry = get_skill_registry()
    return registry.get(skill_id, tenant_id)


def get_skill_metadata(
    skill_id: str,
    tenant_id: Optional[str] = None
) -> Optional[SkillMetadata]:
    """获取技能元数据"""
    registry = get_skill_registry()
    return registry.get_metadata(skill_id, tenant_id)


def list_skills(
    category: Optional[SkillCategory] = None,
    tags: Optional[list[str]] = None,
    tenant_id: Optional[str] = None,
    include_inactive: bool = False
) -> list[SkillMetadata]:
    """列出技能"""
    registry = get_skill_registry()
    return registry.list_skills(
        category=category,
        tags=tags,
        tenant_id=tenant_id,
        include_inactive=include_inactive
    )


def search_skills(
    query: str,
    tenant_id: Optional[str] = None,
    limit: int = 10
) -> list[SkillMetadata]:
    """搜索技能"""
    registry = get_skill_registry()
    return registry.search(query, tenant_id, limit)


def get_skill_stats(
    skill_id: str,
    tenant_id: Optional[str] = None
) -> Optional[dict]:
    """获取技能统计"""
    registry = get_skill_registry()
    return registry.get_stats(skill_id, tenant_id)


async def get_registry_stats() -> dict:
    """获取注册中心统计"""
    registry = get_skill_registry()
    return await registry.get_registry_stats()


async def skill_registry_health_check() -> dict:
    """健康检查"""
    registry = get_skill_registry()
    return await registry.health_check()


# ========== 批量操作 ==========

async def register_skills_from_module(module) -> int:
    """从模块中注册所有装饰器标记的技能"""
    count = 0

    for name in dir(module):
        obj = getattr(module, name)
        if callable(obj) and (hasattr(obj, '_skill_metadata') or hasattr(obj, 'metadata')):
            try:
                await register_decorated_skill(obj)
                count += 1
            except Exception as e:
                logger.warning("Failed to register skill %s: %s", name, e)

    return count


async def register_skills_batch(
    skills: list[tuple[SkillMetadata, Callable]]
) -> dict:
    """批量注册技能"""
    results = {"success": 0, "failed": 0, "errors": []}

    for metadata, handler in skills:
        try:
            success = await register_skill(metadata, handler)
            if success:
                results["success"] += 1
            else:
                results["failed"] += 1
        except Exception as e:
            results["failed"] += 1
            results["errors"].append({
                "skill_id": metadata.skill_id,
                "error": str(e)
            })

    return results


# ========== 工具函数 ==========

def get_skills_as_openai_tools(
    tenant_id: Optional[str] = None,
    category: Optional[SkillCategory] = None
) -> list[dict]:
    """获取技能列表作为 OpenAI 工具格式"""
    skills = list_skills(category=category, tenant_id=tenant_id)
    return [s.to_openai_tool() for s in skills]


def get_skill_openai_tool(
    skill_id: str,
    tenant_id: Optional[str] = None
) -> Optional[dict]:
    """获取单个技能的 OpenAI 工具格式"""
    metadata = get_skill_metadata(skill_id, tenant_id)
    return metadata.to_openai_tool() if metadata else None


def validate_skill_params(
    skill_id: str,
    params: dict[str, Any],
    tenant_id: Optional[str] = None
) -> tuple[bool, list[str]]:
    """验证技能参数"""
    metadata = get_skill_metadata(skill_id, tenant_id)
    if not metadata:
        return False, [f"Skill not found: {skill_id}"]
    return metadata.validate_parameters(params)
