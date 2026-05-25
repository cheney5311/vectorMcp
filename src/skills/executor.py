"""
技能执行引擎 - 生产级技能执行管理

核心功能：
- 幂等性控制：基于 taskId 防止重复执行
- 超时控制：多层超时机制
- 重试机制：指数退避重试
- 熔断降级：基于失败率熔断
- 执行指标：统计执行耗时、成功率
- 资源限制：CPU/内存/并发控制
- 异步任务：支持异步任务提交和查询
"""

import asyncio
import logging
import random
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

from .models import (
    ErrorCode,
    SkillRequest,
    SkillResponse,
    SkillMetrics,
    SkillErrorInfo,
    BatchSkillRequest,
    BatchSkillResponse,
    IdempotencyManager,
    AsyncTaskInfo,
    AsyncTaskStatus,
)
from .registry import (
    SkillRegistry,
    RegisteredSkill,
    SkillStatus,
    get_skill_registry
)

logger = logging.getLogger(__name__)


# ========== 执行状态 ==========

class ExecutionStatus(str, Enum):
    """执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


@dataclass
class ExecutionResult:
    """执行结果"""
    request_id: str
    skill_id: str
    status: ExecutionStatus
    result: Optional[Any] = None
    error: Optional[str] = None
    error_code: Optional[ErrorCode] = None
    error_info: Optional[SkillErrorInfo] = None
    
    start_time: float = 0.0
    end_time: float = 0.0
    retry_count: int = 0
    tenant_id: str = "public"
    
    @property
    def duration_ms(self) -> float:
        """执行时间（毫秒）"""
        return (self.end_time - self.start_time) * 1000
    
    @property
    def is_success(self) -> bool:
        """是否成功"""
        return self.status == ExecutionStatus.SUCCESS
    
    def to_response(self, request: Optional[SkillRequest] = None) -> SkillResponse:
        """转换为响应"""
        metrics = SkillMetrics(
            start_time=datetime.fromtimestamp(self.start_time).isoformat() if self.start_time else "",
            end_time=datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else "",
            duration_ms=self.duration_ms,
            retry_count=self.retry_count
        )
        
        if self.status == ExecutionStatus.SUCCESS:
            if request:
                return SkillResponse.success(request, self.result, metrics)
            return SkillResponse.create_success_response(
                skill_id=self.skill_id,
                result=self.result,
                request_id=self.request_id,
                metrics=metrics
            )
        else:
            error = self.error_info or SkillErrorInfo.sys_error(
                self.error or "Unknown error"
            )
            if request:
                return SkillResponse.fail(request, error, metrics)
            return SkillResponse.create_error_response(
                skill_id=self.skill_id,
                error=error,
                request_id=self.request_id
            )


# ========== 执行器配置 ==========

@dataclass
class ExecutorConfig:
    """执行器配置"""
    # 并发控制
    max_concurrent_executions: int = 100
    max_concurrent_per_skill: int = 20
    max_concurrent_per_tenant: int = 50

    # 超时控制
    default_timeout: float = 30.0
    max_timeout: float = 300.0

    # 重试配置
    enable_retry: bool = True
    max_retries: int = 3
    base_retry_delay: float = 1.0
    max_retry_delay: float = 30.0
    retry_jitter: bool = True

    # 熔断配置
    enable_circuit_breaker: bool = True
    circuit_failure_threshold: int = 5
    circuit_success_threshold: int = 3
    circuit_timeout_seconds: float = 60.0
    circuit_half_open_max_calls: int = 3

    # 幂等性配置
    enable_idempotency: bool = True
    idempotency_ttl_seconds: int = 3600

    # 生产环境配置
    hide_error_details: bool = True
    enable_metrics: bool = True
    enable_audit_log: bool = True


# ========== 熔断器 ==========

class CircuitState(str, Enum):
    """熔断器状态"""
    CLOSED = "closed"        # 正常运行
    OPEN = "open"            # 熔断打开
    HALF_OPEN = "half_open"  # 半开状态（探测恢复）


@dataclass
class CircuitBreakerConfig:
    """熔断器配置"""
    failure_threshold: int = 5           # 失败次数阈值
    success_threshold: int = 3           # 恢复所需成功次数
    timeout_seconds: float = 60.0        # 熔断超时时间
    half_open_max_calls: int = 3         # 半开状态最大调用数


@dataclass
class CircuitBreakerState:
    """熔断器状态数据"""
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    half_open_calls: int = 0
    
    # 统计
    total_calls: int = 0
    total_successes: int = 0
    total_failures: int = 0


class CircuitBreaker:
    """
    熔断器
    
    当技能连续失败达到阈值时，触发熔断，暂时屏蔽调用。
    支持多租户隔离。
    
    状态转换：
    - CLOSED -> OPEN: 失败次数达到阈值
    - OPEN -> HALF_OPEN: 等待恢复时间后
    - HALF_OPEN -> CLOSED: 测试请求成功达到阈值
    - HALF_OPEN -> OPEN: 测试请求失败
    """

    def __init__(self, config: Optional[CircuitBreakerConfig] = None):
        self._config = config or CircuitBreakerConfig()
        self._breakers: dict[str, CircuitBreakerState] = {}
        self._lock = asyncio.Lock()

    def _get_key(self, skill_id: str, tenant_id: str) -> str:
        """生成熔断器键"""
        return f"{tenant_id}:{skill_id}"

    async def can_execute(self, skill_id: str, tenant_id: str = "public") -> bool:
        """检查是否可以执行"""
        async with self._lock:
            key = self._get_key(skill_id, tenant_id)
            state = self._breakers.get(key)

            if state is None:
                return True

            state.total_calls += 1

            if state.state == CircuitState.CLOSED:
                return True

            if state.state == CircuitState.OPEN:
                # 检查是否超时，可以进入半开状态
                if state.last_failure_time:
                    elapsed = (datetime.now() - state.last_failure_time).total_seconds()
                    if elapsed >= self._config.timeout_seconds:
                        state.state = CircuitState.HALF_OPEN
                        state.half_open_calls = 0
                        state.success_count = 0
                        logger.info(
                            "Circuit breaker for %s entering half-open state",
                            skill_id
                        )
                        return True
                return False

            # 半开状态：允许有限调用
            if state.state == CircuitState.HALF_OPEN:
                if state.half_open_calls < self._config.half_open_max_calls:
                    state.half_open_calls += 1
                    return True
                return False

            return True

    async def record_success(self, skill_id: str, tenant_id: str = "public"):
        """记录成功"""
        async with self._lock:
            key = self._get_key(skill_id, tenant_id)
            state = self._breakers.get(key)

            if state is None:
                return

            state.total_successes += 1

            if state.state == CircuitState.HALF_OPEN:
                state.success_count += 1
                if state.success_count >= self._config.success_threshold:
                    # 恢复正常
                    state.state = CircuitState.CLOSED
                    state.failure_count = 0
                    state.success_count = 0
                    logger.info("Circuit breaker for %s recovered", skill_id)

            elif state.state == CircuitState.CLOSED:
                # 重置失败计数
                state.failure_count = 0

    async def record_failure(self, skill_id: str, tenant_id: str = "public"):
        """记录失败"""
        async with self._lock:
            key = self._get_key(skill_id, tenant_id)

            if key not in self._breakers:
                self._breakers[key] = CircuitBreakerState()

            state = self._breakers[key]
            state.failure_count += 1
            state.total_failures += 1
            state.last_failure_time = datetime.now()

            if state.state == CircuitState.HALF_OPEN:
                # 半开状态下失败，重新熔断
                state.state = CircuitState.OPEN
                logger.warning(
                    "Circuit breaker for %s re-opened after failure in half-open state",
                    skill_id
                )

            elif state.state == CircuitState.CLOSED:
                if state.failure_count >= self._config.failure_threshold:
                    state.state = CircuitState.OPEN
                    logger.warning(
                        "Circuit breaker for %s opened after %d failures",
                        skill_id, state.failure_count
                    )

    async def get_state(self, skill_id: str, tenant_id: str = "public") -> CircuitState:
        """获取熔断器状态"""
        async with self._lock:
            key = self._get_key(skill_id, tenant_id)
            state = self._breakers.get(key)
            return state.state if state else CircuitState.CLOSED

    async def reset(self, skill_id: str, tenant_id: str = "public"):
        """重置熔断器"""
        async with self._lock:
            key = self._get_key(skill_id, tenant_id)
            if key in self._breakers:
                self._breakers[key] = CircuitBreakerState()
                logger.info("Circuit breaker for %s reset", skill_id)

    def get_stats(self, skill_id: str, tenant_id: str = "public") -> Optional[dict]:
        """获取熔断器统计"""
        key = self._get_key(skill_id, tenant_id)
        state = self._breakers.get(key)
        if state:
            return {
                "skill_id": skill_id,
                "tenant_id": tenant_id,
                "state": state.state.value,
                "failure_count": state.failure_count,
                "success_count": state.success_count,
                "total_calls": state.total_calls,
                "total_successes": state.total_successes,
                "total_failures": state.total_failures,
                "last_failure_time": (
                    state.last_failure_time.isoformat() 
                    if state.last_failure_time else None
                )
            }
        return None


# ========== 重试策略 ==========

@dataclass
class RetryConfig:
    """重试配置"""
    max_retries: int = 3                # 最大重试次数
    base_delay: float = 1.0             # 基础延迟（秒）
    max_delay: float = 30.0             # 最大延迟（秒）
    exponential_base: float = 2.0       # 指数基数
    jitter: bool = True                 # 是否添加抖动


class RetryStrategy:
    """重试策略"""

    def __init__(self, config: Optional[RetryConfig] = None):
        self._config = config or RetryConfig()

    def get_delay(self, attempt: int) -> float:
        """计算延迟时间（指数退避）"""
        delay = self._config.base_delay * (self._config.exponential_base ** attempt)
        delay = min(delay, self._config.max_delay)

        if self._config.jitter:
            # 添加随机抖动（0.5-1.5倍）
            delay *= 0.5 + random.random()

        return delay

    def should_retry(
        self, 
        attempt: int, 
        error: Optional[SkillErrorInfo] = None,
        error_code: Optional[ErrorCode] = None
    ) -> bool:
        """判断是否应该重试"""
        if attempt >= self._config.max_retries:
            return False

        if error is None and error_code is None:
            return False

        # 根据错误码判断是否重试
        if error:
            return error.code.should_retry
        if error_code:
            return error_code.should_retry

        return False


# ========== 并发控制 ==========

class ConcurrencyLimiter:
    """
    并发限制器
    
    提供信号量级别的并发控制
    """

    def __init__(self, max_concurrent: int = 100, name: str = ""):
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_concurrent = max_concurrent
        self._current = 0
        self._lock = asyncio.Lock()
        self._name = name
        
        # 统计
        self._total_acquired = 0
        self._total_released = 0
        self._total_rejected = 0

    async def acquire(self, timeout: Optional[float] = None) -> bool:
        """获取许可"""
        try:
            if timeout:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=timeout)
            else:
                await self._semaphore.acquire()
            
            async with self._lock:
                self._current += 1
                self._total_acquired += 1
            return True
        except asyncio.TimeoutError:
            async with self._lock:
                self._total_rejected += 1
            return False

    async def release(self):
        """释放许可"""
        async with self._lock:
            self._current -= 1
            self._total_released += 1
        self._semaphore.release()

    @property
    def current(self) -> int:
        """当前并发数"""
        return self._current

    @property
    def available(self) -> int:
        """可用许可数"""
        return self._max_concurrent - self._current

    @property
    def is_at_capacity(self) -> bool:
        """是否达到容量上限"""
        return self._current >= self._max_concurrent

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "name": self._name,
            "max_concurrent": self._max_concurrent,
            "current": self._current,
            "available": self.available,
            "total_acquired": self._total_acquired,
            "total_released": self._total_released,
            "total_rejected": self._total_rejected
        }

    async def __aenter__(self):
        await self.acquire()
        return self

    async def __aexit__(self, *args):
        await self.release()


# ========== 技能执行器 ==========

class SkillExecutor:
    """
    技能执行器
    
    生产级特性：
    - 幂等性控制：基于 taskId 防止重复执行
    - 超时控制：多层超时机制
    - 重试机制：指数退避重试
    - 熔断降级：基于失败率熔断
    - 并发限制：全局/技能/租户三级并发控制
    - 执行指标统计
    - 异步任务支持
    """

    def __init__(
        self,
        registry: Optional[SkillRegistry] = None,
        config: Optional[ExecutorConfig] = None
    ):
        self._registry = registry or get_skill_registry()
        self._config = config or ExecutorConfig()

        # 幂等性管理
        self._idempotency = IdempotencyManager(
            ttl_seconds=self._config.idempotency_ttl_seconds
        ) if self._config.enable_idempotency else None

        # 熔断器
        self._circuit_breaker = CircuitBreaker(
            CircuitBreakerConfig(
                failure_threshold=self._config.circuit_failure_threshold,
                success_threshold=self._config.circuit_success_threshold,
                timeout_seconds=self._config.circuit_timeout_seconds,
                half_open_max_calls=self._config.circuit_half_open_max_calls
            )
        ) if self._config.enable_circuit_breaker else None

        # 重试策略
        self._retry_strategy = RetryStrategy(
            RetryConfig(
                max_retries=self._config.max_retries,
                base_delay=self._config.base_retry_delay,
                max_delay=self._config.max_retry_delay,
                jitter=self._config.retry_jitter
            )
        )

        # 并发控制
        self._global_limiter = ConcurrencyLimiter(
            self._config.max_concurrent_executions,
            name="global"
        )
        self._skill_limiters: dict[str, ConcurrencyLimiter] = {}
        self._tenant_limiters: dict[str, ConcurrencyLimiter] = {}

        # 异步任务存储
        self._async_tasks: dict[str, AsyncTaskInfo] = {}

        # 执行统计
        self._total_executions = 0
        self._successful_executions = 0
        self._failed_executions = 0
        self._total_execution_time = 0.0

        self._lock = asyncio.Lock()

        logger.info("Skill executor initialized with config: %s", self._config)

    def _get_skill_limiter(self, skill_id: str) -> ConcurrencyLimiter:
        """获取技能级别的并发限制器"""
        if skill_id not in self._skill_limiters:
            self._skill_limiters[skill_id] = ConcurrencyLimiter(
                self._config.max_concurrent_per_skill,
                name=f"skill:{skill_id}"
            )
        return self._skill_limiters[skill_id]

    def _get_tenant_limiter(self, tenant_id: str) -> ConcurrencyLimiter:
        """获取租户级别的并发限制器"""
        if tenant_id not in self._tenant_limiters:
            self._tenant_limiters[tenant_id] = ConcurrencyLimiter(
                self._config.max_concurrent_per_tenant,
                name=f"tenant:{tenant_id}"
            )
        return self._tenant_limiters[tenant_id]

    async def _check_idempotency(self, request: SkillRequest) -> Optional[SkillResponse]:
        """检查幂等性"""
        if not self._idempotency:
            return None
            
        cached_response = self._idempotency.check(request)
        if cached_response:
            logger.info(
                "Idempotent request detected, returning cached response: %s",
                request.task_id
            )
            return cached_response

        if not self._idempotency.start(request):
            error = SkillErrorInfo.biz_error(
                "重复请求，任务正在执行中",
                f"task_id: {request.task_id}"
            )
            return SkillResponse.fail(request, error, SkillMetrics.create())
        return None

    async def _check_circuit_breaker(self, request: SkillRequest, tenant_id: str) -> Optional[SkillResponse]:
        """检查熔断器"""
        if not self._circuit_breaker:
            return None
            
        can_execute = await self._circuit_breaker.can_execute(
            request.skill_id, tenant_id
        )
        if not can_execute:
            error = SkillErrorInfo.limit_error(
                "服务熔断中，请稍后重试",
                f"skill_id: {request.skill_id}"
            )
            return SkillResponse.fail(request, error, SkillMetrics.create())
        return None

    async def _check_concurrency(self, request: SkillRequest) -> Optional[SkillResponse]:
        """检查并发限制"""
        try:
            await asyncio.wait_for(
                self._acquire_permits(request),
                timeout=5.0
            )
            return None
        except asyncio.TimeoutError:
            error = SkillErrorInfo.limit_error(
                "系统繁忙，请稍后重试",
                "并发限制超时"
            )
            return SkillResponse.fail(request, error, SkillMetrics.create())

    async def _get_and_validate_skill(
        self, 
        request: SkillRequest, 
        tenant_id: str
    ) -> tuple[Optional[RegisteredSkill], Optional[SkillResponse]]:
        """获取并验证技能"""
        reg_skill = await self._registry.get_skill(
            request.skill_id, tenant_id
        )
        if not reg_skill:
            error = SkillErrorInfo.param_error(
                f"技能不存在: {request.skill_id}"
            )
            return None, SkillResponse.fail(request, error, SkillMetrics.create())

        # 检查技能状态
        if reg_skill.metadata.status != SkillStatus.ACTIVE:
            error = SkillErrorInfo.res_error(
                f"技能不可用: {reg_skill.metadata.status.value}"
            )
            return None, SkillResponse.fail(request, error, SkillMetrics.create())

        # 参数验证
        validation_errors = self._validate_params(reg_skill, request.params)
        if validation_errors:
            error = SkillErrorInfo.param_error(
                f"参数验证失败: {', '.join(validation_errors)}"
            )
            return None, SkillResponse.fail(request, error, SkillMetrics.create())
            
        return reg_skill, None

    async def execute(self, request: SkillRequest) -> SkillResponse:
        """
        执行技能
        
        完整执行流程：
        1. 幂等性检查
        2. 熔断检查
        3. 并发限制检查
        4. 参数验证
        5. 执行技能（带超时和重试）
        6. 记录结果
        """
        start_time = time.time()
        metrics = SkillMetrics.create()
        tenant_id = request.tenant_id or "public"

        # 1. 幂等性检查
        idempotency_resp = await self._check_idempotency(request)
        if idempotency_resp:
            if idempotency_resp.status == "fail":
                metrics.finish(start_time)
                # Re-wrap to ensure metrics are correct if needed, though fail() creates new metrics
                # Here we just return what _check_idempotency returned
            return idempotency_resp

        try:
            # 2. 熔断检查
            circuit_resp = await self._check_circuit_breaker(request, tenant_id)
            if circuit_resp:
                metrics.finish(start_time)
                # Ensure metrics in response match current execution context if needed
                self._complete_execution(request, circuit_resp, start_time, False)
                return circuit_resp

            # 3. 并发限制检查
            concurrency_resp = await self._check_concurrency(request)
            if concurrency_resp:
                metrics.finish(start_time)
                self._complete_execution(request, concurrency_resp, start_time, False)
                return concurrency_resp

            try:
                # 4. 获取并验证技能
                reg_skill, validation_resp = await self._get_and_validate_skill(request, tenant_id)
                if validation_resp:
                    metrics.finish(start_time)
                    self._complete_execution(request, validation_resp, start_time, False)
                    return validation_resp

                # 6. 执行技能（带重试）
                # Note: reg_skill is not None here if validation_resp is None
                response = await self._execute_with_retry(
                    request, reg_skill, metrics, start_time
                )

                # 记录熔断器结果
                if self._circuit_breaker:
                    if response.is_success:
                        await self._circuit_breaker.record_success(
                            request.skill_id, tenant_id
                        )
                    else:
                        await self._circuit_breaker.record_failure(
                            request.skill_id, tenant_id
                        )

                self._complete_execution(
                    request, response, start_time, response.is_success
                )
                return response

            finally:
                # 释放并发许可
                await self._release_permits(request)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Unexpected error executing skill: %s", e)
            error = SkillErrorInfo.sys_error(
                "系统内部错误",
                str(e) if not self._config.hide_error_details else None
            )
            metrics.finish(start_time)
            response = SkillResponse.fail(request, error, metrics)
            self._complete_execution(request, response, start_time, False)
            return response

    async def _acquire_permits(self, request: SkillRequest):
        """获取并发许可"""
        tenant_id = request.tenant_id or "public"
        await self._global_limiter.acquire()
        await self._get_skill_limiter(request.skill_id).acquire()
        await self._get_tenant_limiter(tenant_id).acquire()

    async def _release_permits(self, request: SkillRequest):
        """释放并发许可"""
        tenant_id = request.tenant_id or "public"
        await self._global_limiter.release()
        await self._get_skill_limiter(request.skill_id).release()
        await self._get_tenant_limiter(tenant_id).release()

    def _validate_params(
        self,
        reg_skill: RegisteredSkill,
        params: dict[str, Any]
    ) -> list[str]:
        """验证参数"""
        errors = []
        for param in reg_skill.metadata.input_schema:
            value = params.get(param.name, param.default)
            valid, error = param.validate(value)
            if not valid:
                errors.append(error or f"Parameter '{param.name}' validation failed")
        return errors

    async def _execute_with_retry(
        self,
        request: SkillRequest,
        reg_skill: RegisteredSkill,
        metrics: SkillMetrics,
        start_time: float
    ) -> SkillResponse:
        """带重试的执行"""
        max_retries = request.get_retry_times() if self._config.enable_retry else 0
        timeout = min(request.get_timeout(), self._config.max_timeout)

        last_error: Optional[SkillErrorInfo] = None
        attempt = 0

        while attempt <= max_retries:
            if attempt > 0:
                # 计算重试延迟
                delay = self._retry_strategy.get_delay(attempt - 1)
                logger.info(
                    "Retrying skill %s (attempt %d/%d) after %.2fs",
                    request.skill_id, attempt, max_retries, delay
                )
                await asyncio.sleep(delay)
                metrics.retry_count = attempt

            try:
                # 执行技能
                result = await self._execute_handler(
                    reg_skill.handler, request.params, timeout
                )

                # 成功
                metrics.finish(start_time)
                return SkillResponse.success(request, result, metrics)

            except asyncio.TimeoutError:
                last_error = SkillErrorInfo.timeout_error(
                    f"执行超时（{timeout}秒）"
                )
                logger.warning(
                    "Skill %s timed out (attempt %d)",
                    request.skill_id, attempt + 1
                )

            except SkillExecutionError as e:
                last_error = e.error_info
                logger.warning(
                    "Skill %s execution error: %s (attempt %d)",
                    request.skill_id, e.error_info.msg, attempt + 1
                )

            except Exception as e:  # pylint: disable=broad-exception-caught
                last_error = SkillErrorInfo.sys_error(
                    "技能执行失败",
                    str(e) if not self._config.hide_error_details else None
                )
                logger.error(
                    "Skill %s unexpected error: %s (attempt %d)",
                    request.skill_id, e, attempt + 1
                )

            # 检查是否应该重试
            if not self._retry_strategy.should_retry(attempt, last_error):
                break

            attempt += 1

        # 所有重试失败
        metrics.finish(start_time)
        return SkillResponse.fail(
            request, 
            last_error or SkillErrorInfo.sys_error("未知错误"), 
            metrics
        )

    async def _execute_handler(
        self,
        handler: Callable,
        params: dict[str, Any],
        timeout: float
    ) -> Any:
        """执行处理器"""
        if asyncio.iscoroutinefunction(handler):
            return await asyncio.wait_for(
                handler(**params),
                timeout=timeout
            )
        else:
            return await asyncio.wait_for(
                asyncio.to_thread(handler, **params),
                timeout=timeout
            )

    def _complete_execution(
        self,
        request: SkillRequest,
        response: SkillResponse,
        start_time: float,
        success: bool
    ):
        """完成执行"""
        # 更新统计
        self._total_executions += 1
        execution_time = time.time() - start_time

        if success:
            self._successful_executions += 1
            self._total_execution_time += execution_time
        else:
            self._failed_executions += 1

        # 保存幂等性记录
        if self._idempotency:
            self._idempotency.complete(request, response)

        logger.info(
            "Skill execution completed: %s, status=%s, time=%.3fs",
            request.skill_id, response.status, execution_time
        )

    async def execute_batch(
        self,
        batch_request: BatchSkillRequest
    ) -> BatchSkillResponse:
        """
        批量执行技能
        
        Args:
            batch_request: 批量请求
        
        Returns:
            批量响应
        """
        start_time = time.time()
        batch_response = BatchSkillResponse(batch_id=batch_request.batch_id)

        if batch_request.parallel:
            # 并行执行
            tasks = [
                self.execute(request)
                for request in batch_request.requests
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # 处理结果
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    error = SkillErrorInfo.sys_error(str(result))
                    resp = SkillResponse.fail(batch_request.requests[i], error)
                    batch_response.add_response(resp)
                else:
                    batch_response.add_response(result)
        else:
            # 串行执行
            for request in batch_request.requests:
                resp = await self.execute(request)
                batch_response.add_response(resp)

                if batch_request.stop_on_error and not resp.is_success:
                    break

        batch_response.duration_ms = (time.time() - start_time) * 1000
        return batch_response


    # ========== 异步任务支持 ==========

    async def submit_async(self, request: SkillRequest) -> str:
        """
        提交异步任务
        
        Args:
            request: 技能请求
        
        Returns:
            任务ID
        """
        task_id = request.task_id or str(uuid.uuid4())
        tenant_id = request.tenant_id or "public"

        # 创建任务信息
        task_info = AsyncTaskInfo(
            task_id=task_id,
            skill_id=request.skill_id,
            tenant_id=tenant_id,
            status=AsyncTaskStatus.PENDING,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        self._async_tasks[task_id] = task_info

        # 在后台执行
        asyncio.create_task(self._run_async_task(request, task_info))

        logger.info("Async task submitted: %s", task_id)
        return task_id

    async def _run_async_task(self, request: SkillRequest, task_info: AsyncTaskInfo):
        """运行异步任务"""
        task_info.status = AsyncTaskStatus.RUNNING
        task_info.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        try:
            response = await self.execute(request)

            if response.is_success:
                task_info.status = AsyncTaskStatus.SUCCESS
                task_info.result = response.result
            else:
                task_info.status = AsyncTaskStatus.FAILED
                task_info.error = response.error

        except Exception as e:  # pylint: disable=broad-exception-caught
            task_info.status = AsyncTaskStatus.FAILED
            task_info.error = SkillErrorInfo.sys_error(str(e))
            logger.error("Async task %s failed: %s", task_info.task_id, e)

        task_info.completed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        task_info.progress = 100.0

    async def get_async_task(self, task_id: str) -> Optional[AsyncTaskInfo]:
        """获取异步任务状态"""
        return self._async_tasks.get(task_id)

    async def cancel_async_task(self, task_id: str) -> bool:
        """取消异步任务"""
        task_info = self._async_tasks.get(task_id)
        if task_info and task_info.status == AsyncTaskStatus.PENDING:
            task_info.status = AsyncTaskStatus.CANCELLED
            logger.info("Async task cancelled: %s", task_id)
            return True
        return False

    async def list_async_tasks(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[AsyncTaskStatus] = None,
        limit: int = 100
    ) -> list[AsyncTaskInfo]:
        """列出异步任务"""
        tasks = list(self._async_tasks.values())
        
        if tenant_id:
            tasks = [t for t in tasks if t.tenant_id == tenant_id]
        if status:
            tasks = [t for t in tasks if t.status == status]
        
        # 按创建时间倒序
        tasks.sort(key=lambda t: t.created_at or "", reverse=True)
        return tasks[:limit]

    async def cleanup_async_tasks(self, max_age_seconds: float = 86400) -> int:
        """清理过期的异步任务"""
        now = datetime.now()
        expired = []
        
        for task_id, task_info in self._async_tasks.items():
            if task_info.completed_at:
                try:
                    completed = datetime.strptime(
                        task_info.completed_at, "%Y-%m-%d %H:%M:%S"
                    )
                    if (now - completed).total_seconds() > max_age_seconds:
                        expired.append(task_id)
                except ValueError:
                    pass
        
        for task_id in expired:
            del self._async_tasks[task_id]
        
        logger.info("Cleaned up %d expired async tasks", len(expired))
        return len(expired)

    # ========== 统计信息 ==========

    def get_stats(self) -> dict[str, Any]:
        """获取执行器统计"""
        return {
            "total_executions": self._total_executions,
            "successful_executions": self._successful_executions,
            "failed_executions": self._failed_executions,
            "success_rate": (
                self._successful_executions / self._total_executions
                if self._total_executions > 0 else 0.0
            ),
            "average_execution_time": (
                self._total_execution_time / self._successful_executions
                if self._successful_executions > 0 else 0.0
            ),
            "concurrent": {
                "global": self._global_limiter.get_stats(),
                "skills": {
                    k: v.get_stats() 
                    for k, v in self._skill_limiters.items()
                },
                "tenants": {
                    k: v.get_stats() 
                    for k, v in self._tenant_limiters.items()
                }
            },
            "async_tasks": {
                "total": len(self._async_tasks),
                "pending": sum(
                    1 for t in self._async_tasks.values()
                    if t.status == AsyncTaskStatus.PENDING
                ),
                "running": sum(
                    1 for t in self._async_tasks.values()
                    if t.status == AsyncTaskStatus.RUNNING
                ),
                "completed": sum(
                    1 for t in self._async_tasks.values()
                    if t.status in {AsyncTaskStatus.SUCCESS, AsyncTaskStatus.FAILED}
                ),
            }
        }

    def get_circuit_breaker_status(
        self, 
        skill_id: str, 
        tenant_id: str = "public"
    ) -> Optional[dict]:
        """获取熔断器状态"""
        if self._circuit_breaker:
            return self._circuit_breaker.get_stats(skill_id, tenant_id)
        return None


# ========== 自定义异常 ==========

class SkillExecutionError(Exception):
    """技能执行错误"""

    def __init__(self, error_info: SkillErrorInfo):
        self.error_info = error_info
        super().__init__(error_info.msg)

    @classmethod
    def param_error(cls, msg: str, detail: Optional[str] = None) -> "SkillExecutionError":
        """参数错误"""
        return cls(SkillErrorInfo.param_error(msg, detail))

    @classmethod
    def res_error(cls, msg: str, detail: Optional[str] = None) -> "SkillExecutionError":
        """资源错误"""
        return cls(SkillErrorInfo.res_error(msg, detail))

    @classmethod
    def biz_error(cls, msg: str, detail: Optional[str] = None) -> "SkillExecutionError":
        """业务错误"""
        return cls(SkillErrorInfo.biz_error(msg, detail))

    @classmethod
    def sys_error(cls, msg: str, detail: Optional[str] = None) -> "SkillExecutionError":
        """系统错误"""
        return cls(SkillErrorInfo.sys_error(msg, detail))

    @classmethod
    def timeout_error(cls, msg: str, detail: Optional[str] = None) -> "SkillExecutionError":
        """超时错误"""
        return cls(SkillErrorInfo.timeout_error(msg, detail))


# ========== 全局实例 ==========

_executor: Optional[SkillExecutor] = None


def get_skill_executor() -> SkillExecutor:
    """获取技能执行器"""
    global _executor  # pylint: disable=global-statement
    if _executor is None:
        _executor = SkillExecutor()
    return _executor


def init_skill_executor(
    registry: Optional[SkillRegistry] = None,
    config: Optional[ExecutorConfig] = None
) -> SkillExecutor:
    """初始化技能执行器"""
    global _executor  # pylint: disable=global-statement
    _executor = SkillExecutor(registry, config)
    return _executor


async def execute_skill(request: SkillRequest) -> SkillResponse:
    """便捷函数：执行技能"""
    return await get_skill_executor().execute(request)


async def execute_skill_batch(batch_request: BatchSkillRequest) -> BatchSkillResponse:
    """便捷函数：批量执行技能"""
    return await get_skill_executor().execute_batch(batch_request)


async def submit_async_skill(request: SkillRequest) -> str:
    """便捷函数：提交异步技能"""
    return await get_skill_executor().submit_async(request)


async def get_async_skill_task(task_id: str) -> Optional[AsyncTaskInfo]:
    """便捷函数：获取异步任务"""
    return await get_skill_executor().get_async_task(task_id)
