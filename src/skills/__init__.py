"""
技能服务模块 (Skills Service)

提供原子化、可复用、可编排的技能执行能力：
- 技能注册与发现
- 技能执行与调度
- 熔断与降级
- 内置技能库
- 技能扩展接口
"""

__version__ = "1.0.0"

# 使用生产级实现
from .registry import (
    SkillRegistry,
    SkillMetadata,
    SkillParameter,
    SkillCategory,
    SkillStatus,
    RegisteredSkill,
    SkillExecution,
    skill,
    get_skill_registry,
)
from .executor import (
    SkillExecutor,
    SkillExecutionError,
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerState,
    CircuitState,
    RetryConfig,
    RetryStrategy,
    ConcurrencyLimiter,
    ExecutorConfig,
    get_skill_executor,
    init_skill_executor,
    execute_skill,
    execute_skill_batch,
    submit_async_skill,
    get_async_skill_task,
)
from .models import (
    SkillRequest,
    SkillResponse,
    SkillMetrics,
    SkillErrorInfo,
    SkillContextParams,
    SkillControlParams,
    ErrorCode,
    BatchSkillRequest,
    BatchSkillResponse,
    AsyncTaskInfo,
    AsyncTaskStatus,
    IdempotencyManager,
    SkillContext,
    SkillError,
    IdempotencyRecord,
    create_request,
    create_success_response,
    create_error_response,
)

__all__ = [
    # Registry
    "SkillRegistry",
    "SkillMetadata",
    "SkillParameter",
    "SkillCategory",
    "SkillStatus",
    "RegisteredSkill",
    "SkillExecution",
    "skill",
    "get_skill_registry",
    # Executor
    "SkillExecutor",
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerState",
    "CircuitState",
    "RetryConfig",
    "RetryStrategy",
    "ConcurrencyLimiter",
    "get_skill_executor",
    # Models
    "SkillRequest",
    "SkillResponse",
    "SkillMetrics",
    "SkillErrorInfo",
    "SkillContextParams",
    "SkillControlParams",
    "ErrorCode",
    "BatchSkillRequest",
    "BatchSkillResponse",
    "AsyncTaskInfo",
    "AsyncTaskStatus",
    "IdempotencyManager",
    "IdempotencyRecord",
    "SkillContext",
    "SkillError",
    "create_request",
    "create_success_response",
    "create_error_response",
]
