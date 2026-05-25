"""
Agent SDK 客户端模块 - 支持多种AI提供商

生产级特性：
1. 多提供商支持（OpenAI、Anthropic、Kimi）
2. 重试机制（指数退避）
3. 速率限制（令牌桶）
4. 响应缓存（LRU + TTL）
5. 流式响应
6. 健康检查
7. 监控集成（指标、追踪）
8. 故障转移
"""

import asyncio
import hashlib
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Optional

from pydantic import BaseModel

try:
    from common.config import get_config
    config = get_config()
except ImportError:
    config = None  # type: ignore

try:
    from common.monitoring import get_monitoring, HealthCheck, HealthStatus
    monitoring = get_monitoring()
except ImportError:
    monitoring = None  # type: ignore

logger = logging.getLogger(__name__)


# ========== 错误类型定义 ==========

class ClientErrorType(str, Enum):
    """客户端错误类型"""
    RATE_LIMIT = "rate_limit"          # 速率限制
    TIMEOUT = "timeout"                 # 超时
    AUTHENTICATION = "authentication"   # 认证错误
    INVALID_REQUEST = "invalid_request" # 无效请求
    SERVER_ERROR = "server_error"       # 服务器错误
    NETWORK_ERROR = "network_error"     # 网络错误
    UNKNOWN = "unknown"                 # 未知错误


class AgentClientError(Exception):
    """Agent客户端异常基类"""

    def __init__(
        self,
        message: str,
        error_type: ClientErrorType = ClientErrorType.UNKNOWN,
        provider: Optional[str] = None,
        retryable: bool = False,
        original_error: Optional[Exception] = None
    ):
        super().__init__(message)
        self.error_type = error_type
        self.provider = provider
        self.retryable = retryable
        self.original_error = original_error


class RateLimitError(AgentClientError):
    """速率限制错误"""

    def __init__(self, message: str, retry_after: Optional[float] = None, **kwargs):
        super().__init__(message, ClientErrorType.RATE_LIMIT, retryable=True, **kwargs)
        self.retry_after = retry_after


class ClientTimeoutError(AgentClientError):
    """超时错误"""

    def __init__(self, message: str, **kwargs):
        super().__init__(message, ClientErrorType.TIMEOUT, retryable=True, **kwargs)


# 为兼容性保留别名
TimeoutError = ClientTimeoutError  # pylint: disable=redefined-builtin


# ========== 消息模型 ==========

class AgentMessage(BaseModel):
    """Agent消息模型"""

    role: str
    content: str
    tool_calls: Optional[list[dict]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None  # 工具名称（用于工具响应）
    metadata: Optional[dict] = None  # 元数据


class AgentResponse(BaseModel):
    """Agent响应模型"""

    content: str
    finish_reason: str
    usage: Optional[dict] = None
    tool_calls: Optional[list[dict]] = None
    model: Optional[str] = None  # 使用的模型
    provider: Optional[str] = None  # 提供商
    latency_ms: Optional[float] = None  # 延迟（毫秒）
    request_id: Optional[str] = None  # 请求ID
    cached: bool = False  # 是否来自缓存


class StreamChunk(BaseModel):
    """流式响应块"""

    content: str = ""
    finish_reason: Optional[str] = None
    tool_calls: Optional[list[dict]] = None
    is_final: bool = False


# ========== 配置模型 ==========

@dataclass
class RetryConfig:
    """重试配置"""
    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 60.0
    exponential_base: float = 2.0
    jitter: bool = True  # 添加随机抖动
    retryable_errors: list[ClientErrorType] = field(default_factory=lambda: [
        ClientErrorType.RATE_LIMIT,
        ClientErrorType.TIMEOUT,
        ClientErrorType.SERVER_ERROR,
        ClientErrorType.NETWORK_ERROR
    ])


@dataclass
class RateLimitConfig:
    """速率限制配置"""
    requests_per_minute: int = 60
    tokens_per_minute: int = 100000
    burst_multiplier: float = 1.5  # 突发流量倍数


@dataclass
class CacheConfig:
    """缓存配置"""
    enabled: bool = True
    max_size: int = 1000
    ttl_seconds: int = 3600  # 1小时
    cache_key_include_temperature: bool = True


@dataclass
class ClientConfig:
    """客户端配置"""
    timeout: float = 60.0
    retry: RetryConfig = field(default_factory=RetryConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    enable_monitoring: bool = True
    enable_tracing: bool = True


# ========== 速率限制器 ==========

class TokenBucketRateLimiter:
    """
    令牌桶速率限制器

    支持请求数和token数双重限制
    """

    def __init__(self, rl_config: RateLimitConfig):
        self._config = rl_config

        # 请求桶
        self._request_tokens = float(rl_config.requests_per_minute)
        self._request_capacity = rl_config.requests_per_minute * rl_config.burst_multiplier

        # Token桶
        self._token_tokens = float(rl_config.tokens_per_minute)
        self._token_capacity = rl_config.tokens_per_minute * rl_config.burst_multiplier

        self._last_refill = time.time()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int = 1000) -> float:
        """
        获取令牌

        Args:
            estimated_tokens: 预估使用的token数

        Returns:
            等待时间（秒），0表示无需等待
        """
        async with self._lock:
            self._refill()

            # 检查请求限制
            if self._request_tokens < 1:
                wait_time = (1 - self._request_tokens) / (
                    self._config.requests_per_minute / 60
                )
                return wait_time

            # 检查token限制
            if self._token_tokens < estimated_tokens:
                wait_time = (estimated_tokens - self._token_tokens) / (
                    self._config.tokens_per_minute / 60
                )
                return wait_time

            # 消耗令牌
            self._request_tokens -= 1
            self._token_tokens -= estimated_tokens

            return 0.0

    def _refill(self):
        """补充令牌"""
        now = time.time()
        elapsed = now - self._last_refill
        self._last_refill = now

        # 补充请求令牌
        self._request_tokens = min(
            self._request_capacity,
            self._request_tokens + elapsed * (self._config.requests_per_minute / 60)
        )

        # 补充token令牌
        self._token_tokens = min(
            self._token_capacity,
            self._token_tokens + elapsed * (self._config.tokens_per_minute / 60)
        )

    async def wait_and_acquire(self, estimated_tokens: int = 1000) -> None:
        """等待并获取令牌"""
        while True:
            wait_time = await self.acquire(estimated_tokens)
            if wait_time <= 0:
                return
            logger.debug("Rate limiter waiting %.2fs", wait_time)
            await asyncio.sleep(wait_time)


# ========== 响应缓存 ==========

class ResponseCache:
    """
    LRU响应缓存

    支持TTL过期和容量限制
    """

    def __init__(self, cache_config: CacheConfig):
        self._config = cache_config
        self._cache: OrderedDict[str, tuple[AgentResponse, float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    def _make_key(
        self,
        messages: list[AgentMessage],
        model: str,
        temperature: Optional[float] = None
    ) -> str:
        """生成缓存键"""
        key_parts = [
            model,
            json.dumps([m.model_dump() for m in messages], sort_keys=True)
        ]

        if self._config.cache_key_include_temperature and temperature is not None:
            key_parts.append(str(temperature))

        key_str = "|".join(key_parts)
        return hashlib.md5(key_str.encode()).hexdigest()

    async def get(
        self,
        messages: list[AgentMessage],
        model: str,
        temperature: Optional[float] = None
    ) -> Optional[AgentResponse]:
        """获取缓存"""
        if not self._config.enabled:
            return None

        key = self._make_key(messages, model, temperature)

        async with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None

            response, timestamp = self._cache[key]

            # 检查是否过期
            if time.time() - timestamp > self._config.ttl_seconds:
                del self._cache[key]
                self._misses += 1
                return None

            # 移到末尾（LRU）
            self._cache.move_to_end(key)
            self._hits += 1

            # 标记为缓存命中
            cached_response = response.model_copy()
            cached_response.cached = True
            return cached_response

    async def set(
        self,
        messages: list[AgentMessage],
        model: str,
        response: AgentResponse,
        temperature: Optional[float] = None
    ) -> None:
        """设置缓存"""
        if not self._config.enabled:
            return

        key = self._make_key(messages, model, temperature)

        async with self._lock:
            # 移除旧条目
            if key in self._cache:
                del self._cache[key]

            # 检查容量
            while len(self._cache) >= self._config.max_size:
                self._cache.popitem(last=False)

            self._cache[key] = (response, time.time())

    @property
    def stats(self) -> dict:
        """缓存统计"""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(hit_rate, 4),
            "size": len(self._cache),
            "max_size": self._config.max_size
        }

    async def clear(self) -> None:
        """清除缓存"""
        async with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0


# ========== 重试执行器 ==========

class RetryExecutor:
    """重试执行器"""

    def __init__(self, retry_config: RetryConfig):
        self._config = retry_config

    async def execute(
        self,
        func: Callable,
        *args,
        **kwargs
    ) -> Any:
        """
        执行函数，失败时自动重试

        Args:
            func: 要执行的异步函数
            *args, **kwargs: 函数参数

        Returns:
            函数返回值

        Raises:
            最后一次失败的异常
        """
        last_error: Optional[Exception] = None
        delay = self._config.initial_delay

        for attempt in range(self._config.max_retries + 1):
            try:
                return await func(*args, **kwargs)

            except AgentClientError as e:
                last_error = e

                # 检查是否可重试
                if not e.retryable or e.error_type not in self._config.retryable_errors:
                    raise

                # 检查是否还有重试次数
                if attempt >= self._config.max_retries:
                    raise

                # 处理速率限制的特殊等待时间
                if isinstance(e, RateLimitError):
                    retry_after = getattr(e, "retry_after", None)
                    if retry_after is not None:
                        wait_time = retry_after
                    else:
                        wait_time = delay
                else:
                    wait_time = delay
                    if self._config.jitter:
                        import random
                        wait_time *= (0.5 + random.random())

                logger.warning(
                    "Retry attempt %d/%d after %.2fs: %s",
                    attempt + 1, self._config.max_retries, wait_time, e
                )

                await asyncio.sleep(wait_time)

                # 指数退避
                delay = min(
                    delay * self._config.exponential_base,
                    self._config.max_delay
                )

            except Exception as e:
                # 其他异常，包装后重新抛出
                last_error = e

                if attempt >= self._config.max_retries:
                    raise AgentClientError(
                        str(e),
                        error_type=ClientErrorType.UNKNOWN,
                        retryable=False,
                        original_error=e
                    ) from e

                logger.warning(
                    "Retry attempt %d/%d after %.2fs: %s",
                    attempt + 1, self._config.max_retries, delay, e
                )

                await asyncio.sleep(delay)
                delay = min(delay * self._config.exponential_base, self._config.max_delay)

        raise last_error or RuntimeError("Unexpected retry loop exit")


# ========== 熔断器 ==========

class CircuitState(Enum):
    """熔断器状态"""
    CLOSED = "closed"        # 正常运行
    OPEN = "open"            # 熔断打开（拒绝请求）
    HALF_OPEN = "half_open"  # 半开状态（探测恢复）


@dataclass
class CircuitBreakerConfig:
    """熔断器配置"""
    failure_threshold: int = 5           # 失败次数阈值
    success_threshold: int = 3           # 恢复所需成功次数
    timeout_seconds: float = 60.0        # 熔断超时时间
    half_open_max_calls: int = 3         # 半开状态最大调用数


class CircuitBreaker:
    """
    熔断器
    
    当连续失败达到阈值时，触发熔断，暂时拒绝请求
    """
    
    def __init__(self, name: str, cb_config: Optional[CircuitBreakerConfig] = None):
        self.name = name
        self._config = cb_config or CircuitBreakerConfig()
        
        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = asyncio.Lock()
    
    @property
    def state(self) -> CircuitState:
        """获取当前状态"""
        return self._state
    
    @property
    def is_open(self) -> bool:
        """熔断器是否打开"""
        return self._state == CircuitState.OPEN
    
    async def can_execute(self) -> bool:
        """检查是否可以执行"""
        async with self._lock:
            if self._state == CircuitState.CLOSED:
                return True
            
            if self._state == CircuitState.OPEN:
                # 检查是否超时，可以进入半开状态
                if self._last_failure_time:
                    elapsed = time.time() - self._last_failure_time
                    if elapsed >= self._config.timeout_seconds:
                        self._state = CircuitState.HALF_OPEN
                        self._half_open_calls = 0
                        self._success_count = 0
                        logger.info("Circuit breaker %s entering half-open state", self.name)
                        return True
                return False
            
            # 半开状态，限制调用数
            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_calls < self._config.half_open_max_calls:
                    self._half_open_calls += 1
                    return True
                return False
            
            return False
    
    async def record_success(self):
        """记录成功"""
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self._config.success_threshold:
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    logger.info("Circuit breaker %s closed (recovered)", self.name)
            elif self._state == CircuitState.CLOSED:
                # 重置连续失败计数
                self._failure_count = 0
    
    async def record_failure(self):
        """记录失败"""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            
            if self._state == CircuitState.HALF_OPEN:
                # 半开状态失败，立即打开熔断器
                self._state = CircuitState.OPEN
                logger.warning("Circuit breaker %s opened (half-open failure)", self.name)
            elif self._state == CircuitState.CLOSED:
                if self._failure_count >= self._config.failure_threshold:
                    self._state = CircuitState.OPEN
                    logger.warning(
                        "Circuit breaker %s opened (threshold reached: %d failures)",
                        self.name, self._failure_count
                    )
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "last_failure_time": self._last_failure_time
        }
    
    async def reset(self):
        """重置熔断器"""
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._last_failure_time = None
            self._half_open_calls = 0


# ========== 基础客户端 ==========

class BaseAgentClient(ABC):
    """Agent客户端基类"""

    def __init__(self, client_config: Optional[ClientConfig] = None):
        self._config = client_config or ClientConfig()
        self._rate_limiter = TokenBucketRateLimiter(self._config.rate_limit)
        self._cache = ResponseCache(self._config.cache)
        self._retry_executor = RetryExecutor(self._config.retry)

        # 熔断器
        self._circuit_breaker = CircuitBreaker(
            name=f"agent_client_{self.__class__.__name__}",
            cb_config=CircuitBreakerConfig(
                failure_threshold=5,
                success_threshold=3,
                timeout_seconds=60.0
            )
        )

        # 健康状态
        self._healthy = True
        self._last_error: Optional[str] = None
        self._last_error_time: Optional[float] = None
        self._total_requests = 0
        self._failed_requests = 0
        self._total_latency = 0.0
        
        # 详细统计
        self._requests_by_model: dict[str, int] = {}
        self._errors_by_type: dict[str, int] = {}
        self._total_tokens_used = 0
        self._estimated_cost = 0.0

    @property
    @abstractmethod
    def provider(self) -> str:
        """提供商名称"""

    @property
    @abstractmethod
    def model(self) -> str:
        """默认模型"""

    @abstractmethod
    async def _do_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AgentResponse:
        """执行聊天请求（子类实现）"""

    @abstractmethod
    async def _do_stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """执行流式聊天请求（子类实现）"""

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        use_cache: bool = True,
        validate_input: bool = True,
        **kwargs
    ) -> AgentResponse:
        """
        发送聊天请求

        Args:
            messages: 消息列表
            tools: 工具定义
            use_cache: 是否使用缓存
            validate_input: 是否验证输入
            **kwargs: 其他参数

        Returns:
            Agent响应
        """
        request_id = str(uuid.uuid4())[:8]
        model = kwargs.get("model", self.model)
        temperature = kwargs.get("temperature")

        start_time = time.time()
        
        # 输入验证
        if validate_input:
            self._validate_messages(messages)

        # 检查熔断器
        if not await self._circuit_breaker.can_execute():
            raise AgentClientError(
                f"Circuit breaker is open for {self.provider}",
                error_type=ClientErrorType.SERVER_ERROR,
                provider=self.provider,
                retryable=True
            )

        # 检查缓存
        if use_cache and not tools:  # 有工具调用时不使用缓存
            cached = await self._cache.get(messages, model, temperature)
            if cached:
                logger.debug("Cache hit for request %s", request_id)
                return cached

        # 速率限制
        estimated_tokens = self._estimate_tokens(messages)
        await self._rate_limiter.wait_and_acquire(estimated_tokens)

        # 记录追踪
        span = None
        if monitoring and self._config.enable_tracing:
            span = monitoring.tracer.start_trace(f"agent_chat_{self.provider}")
            span.add_tag("provider", self.provider)
            span.add_tag("model", model)
            span.add_tag("request_id", request_id)
            span.add_tag("estimated_tokens", str(estimated_tokens))

        try:
            # 执行请求（带重试）
            async def _execute():
                return await asyncio.wait_for(
                    self._do_chat(messages, tools, **kwargs),
                    timeout=self._config.timeout
                )

            response = await self._retry_executor.execute(_execute)

            # 设置元数据
            latency_ms = (time.time() - start_time) * 1000
            response.latency_ms = latency_ms
            response.request_id = request_id
            response.provider = self.provider
            response.model = model

            # 更新统计
            self._total_requests += 1
            self._total_latency += latency_ms
            self._healthy = True
            self._last_error = None
            
            # 更新模型统计
            self._requests_by_model[model] = self._requests_by_model.get(model, 0) + 1
            
            # 更新 token 使用和成本估算
            if response.usage:
                total_tokens = response.usage.get("total_tokens", 0)
                self._total_tokens_used += total_tokens
                self._estimated_cost += self._estimate_cost(model, response.usage)
            
            # 记录熔断器成功
            await self._circuit_breaker.record_success()

            # 设置缓存
            if use_cache and not tools and response.finish_reason == "stop":
                await self._cache.set(messages, model, response, temperature)

            # 记录指标
            if monitoring and self._config.enable_monitoring:
                await monitoring.metrics.counter_inc(
                    "agent_client_requests_total",
                    labels={"provider": self.provider, "model": model, "status": "success"}
                )
                await monitoring.metrics.histogram_observe(
                    "agent_client_latency_seconds",
                    latency_ms / 1000,
                    labels={"provider": self.provider, "model": model}
                )
                if response.usage:
                    await monitoring.metrics.counter_inc(
                        "agent_client_tokens_total",
                        labels={"provider": self.provider, "model": model},
                        value=response.usage.get("total_tokens", 0)
                    )

            if span:
                await monitoring.tracer.finish_span(span, "ok")

            return response

        except asyncio.TimeoutError as e:
            self._failed_requests += 1
            self._healthy = False
            self._last_error = "Timeout"
            self._last_error_time = time.time()
            self._errors_by_type["timeout"] = self._errors_by_type.get("timeout", 0) + 1
            
            await self._circuit_breaker.record_failure()

            if span:
                await monitoring.tracer.finish_span(span, "error", str(e))

            raise TimeoutError(
                f"Request timeout after {self._config.timeout}s",
                provider=self.provider
            ) from e

        except AgentClientError as e:
            self._failed_requests += 1
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            self._errors_by_type[e.error_type.value] = self._errors_by_type.get(e.error_type.value, 0) + 1
            
            await self._circuit_breaker.record_failure()

            if span:
                await monitoring.tracer.finish_span(span, "error", str(e))

            # 记录失败指标
            if monitoring and self._config.enable_monitoring:
                await monitoring.metrics.counter_inc(
                    "agent_client_requests_total",
                    labels={"provider": self.provider, "model": model, "status": "error"}
                )

            raise

        except Exception as e:
            self._failed_requests += 1
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            self._errors_by_type["unknown"] = self._errors_by_type.get("unknown", 0) + 1
            
            await self._circuit_breaker.record_failure()

            if span:
                await monitoring.tracer.finish_span(span, "error", str(e))

            # 记录失败指标
            if monitoring and self._config.enable_monitoring:
                await monitoring.metrics.counter_inc(
                    "agent_client_requests_total",
                    labels={"provider": self.provider, "model": model, "status": "error"}
                )

            raise
    
    def _validate_messages(self, messages: list[AgentMessage]):
        """验证消息列表"""
        if not messages:
            raise AgentClientError(
                "Messages list cannot be empty",
                error_type=ClientErrorType.INVALID_REQUEST,
                provider=self.provider
            )
        
        for i, msg in enumerate(messages):
            if not msg.role:
                raise AgentClientError(
                    f"Message {i} has no role",
                    error_type=ClientErrorType.INVALID_REQUEST,
                    provider=self.provider
                )
            if msg.role not in ("system", "user", "assistant", "tool"):
                raise AgentClientError(
                    f"Invalid role '{msg.role}' in message {i}",
                    error_type=ClientErrorType.INVALID_REQUEST,
                    provider=self.provider
                )
    
    def _estimate_tokens(self, messages: list[AgentMessage]) -> int:
        """估算 token 数量"""
        # 简单估算：每 4 个字符约 1 个 token
        total_chars = sum(len(m.content) for m in messages)
        # 加上消息开销
        overhead = len(messages) * 10
        return (total_chars // 4) + overhead + 500  # 预留输出空间
    
    def _estimate_cost(self, model: str, usage: dict) -> float:
        """估算成本（美元）"""
        # 简化的成本估算（实际应根据模型定价）
        input_tokens = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        output_tokens = usage.get("completion_tokens", usage.get("output_tokens", 0))
        
        # 默认价格（每 1000 tokens）
        prices = {
            "gpt-4o": {"input": 0.005, "output": 0.015},
            "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
            "claude-sonnet-4-20250514": {"input": 0.003, "output": 0.015},
            "claude-3-opus": {"input": 0.015, "output": 0.075},
        }
        
        price = prices.get(model, {"input": 0.001, "output": 0.002})
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1000
        return round(cost, 6)

    async def stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        validate_input: bool = True,
        on_chunk: Optional[Callable[[StreamChunk], None]] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """
        流式聊天

        Args:
            messages: 消息列表
            tools: 工具定义
            validate_input: 是否验证输入
            on_chunk: 每个 chunk 的回调函数
            **kwargs: 其他参数

        Yields:
            StreamChunk
        """
        request_id = str(uuid.uuid4())[:8]
        model = kwargs.get("model", self.model)
        
        # 输入验证
        if validate_input:
            self._validate_messages(messages)
        
        # 检查熔断器
        if not await self._circuit_breaker.can_execute():
            yield StreamChunk(
                content=f"Error: Circuit breaker is open for {self.provider}",
                finish_reason="error",
                is_final=True
            )
            return
        
        # 速率限制
        estimated_tokens = self._estimate_tokens(messages)
        await self._rate_limiter.wait_and_acquire(estimated_tokens)

        start_time = time.time()
        chunk_count = 0
        total_content = ""
        
        # 记录追踪
        span = None
        if monitoring and self._config.enable_tracing:
            span = monitoring.tracer.start_trace(f"agent_stream_{self.provider}")
            span.add_tag("provider", self.provider)
            span.add_tag("model", model)
            span.add_tag("request_id", request_id)

        try:
            async for chunk in self._do_stream_chat(messages, tools, **kwargs):
                chunk_count += 1
                total_content += chunk.content
                
                # 调用回调
                if on_chunk:
                    try:
                        on_chunk(chunk)
                    except Exception as cb_error:
                        logger.warning("Stream chunk callback error: %s", cb_error)
                
                yield chunk
                
                if chunk.is_final:
                    break

            # 更新统计
            latency_ms = (time.time() - start_time) * 1000
            self._total_requests += 1
            self._total_latency += latency_ms
            self._requests_by_model[model] = self._requests_by_model.get(model, 0) + 1
            self._healthy = True
            self._last_error = None
            
            # 估算 token 使用
            estimated_output_tokens = len(total_content) // 4
            self._total_tokens_used += estimated_tokens + estimated_output_tokens
            
            await self._circuit_breaker.record_success()
            
            # 记录指标
            if monitoring and self._config.enable_monitoring:
                await monitoring.metrics.counter_inc(
                    "agent_client_stream_requests_total",
                    labels={"provider": self.provider, "model": model, "status": "success"}
                )
                await monitoring.metrics.histogram_observe(
                    "agent_client_stream_latency_seconds",
                    latency_ms / 1000,
                    labels={"provider": self.provider, "model": model}
                )
            
            if span:
                span.add_tag("chunk_count", str(chunk_count))
                await monitoring.tracer.finish_span(span, "ok")

        except asyncio.TimeoutError as e:
            self._failed_requests += 1
            self._healthy = False
            self._last_error = "Stream timeout"
            self._last_error_time = time.time()
            self._errors_by_type["timeout"] = self._errors_by_type.get("timeout", 0) + 1
            
            await self._circuit_breaker.record_failure()
            
            if span:
                await monitoring.tracer.finish_span(span, "error", str(e))
            
            yield StreamChunk(
                content=f"Error: Stream timeout after receiving {chunk_count} chunks",
                finish_reason="error",
                is_final=True
            )

        except Exception as e:
            self._failed_requests += 1
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            self._errors_by_type["stream_error"] = self._errors_by_type.get("stream_error", 0) + 1
            
            await self._circuit_breaker.record_failure()
            
            if span:
                await monitoring.tracer.finish_span(span, "error", str(e))
            
            # 记录失败指标
            if monitoring and self._config.enable_monitoring:
                await monitoring.metrics.counter_inc(
                    "agent_client_stream_requests_total",
                    labels={"provider": self.provider, "model": model, "status": "error"}
                )
            
            yield StreamChunk(
                content=f"Error: {str(e)}",
                finish_reason="error",
                is_final=True
            )

    async def complete(self, prompt: str, **kwargs) -> str:
        """简单文本补全"""
        messages = [AgentMessage(role="user", content=prompt)]
        response = await self.chat(messages, **kwargs)
        return response.content

    def health_check(self) -> HealthCheck:
        """健康检查"""
        if not self._healthy:
            return HealthCheck(
                name=f"agent_client_{self.provider}",
                status=HealthStatus.UNHEALTHY,
                message=self._last_error or "Client unhealthy",
                details={
                    "total_requests": self._total_requests,
                    "failed_requests": self._failed_requests
                }
            )

        success_rate = 1.0
        if self._total_requests > 0:
            success_rate = 1 - (self._failed_requests / self._total_requests)

        if success_rate < 0.9:
            status = HealthStatus.DEGRADED
        else:
            status = HealthStatus.HEALTHY

        return HealthCheck(
            name=f"agent_client_{self.provider}",
            status=status,
            message="Client operational",
            details={
                "total_requests": self._total_requests,
                "failed_requests": self._failed_requests,
                "success_rate": round(success_rate, 4),
                "avg_latency_ms": round(
                    self._total_latency / max(1, self._total_requests), 2
                ),
                "cache_stats": self._cache.stats
            }
        )

    @property
    def is_healthy(self) -> bool:
        """是否健康"""
        return self._healthy

    # ========== 批量请求 ==========
    
    async def chat_batch(
        self,
        requests: list[dict],
        max_concurrent: int = 5,
        **kwargs
    ) -> list[dict]:
        """
        批量发送聊天请求
        
        Args:
            requests: 请求列表，每项包含 {"messages": list, "tools": list (optional)}
            max_concurrent: 最大并发数
            **kwargs: 其他共享参数
        
        Returns:
            结果列表，每项包含 {"success": bool, "response": AgentResponse, "error": str}
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def execute_one(request: dict, index: int) -> dict:
            async with semaphore:
                try:
                    messages = request.get("messages", [])
                    tools = request.get("tools")
                    merged_kwargs = {**kwargs, **request.get("kwargs", {})}
                    
                    response = await self.chat(messages, tools, **merged_kwargs)
                    return {
                        "index": index,
                        "success": True,
                        "response": response
                    }
                except Exception as e:
                    return {
                        "index": index,
                        "success": False,
                        "error": str(e),
                        "error_type": type(e).__name__
                    }
        
        tasks = [execute_one(req, i) for i, req in enumerate(requests)]
        results = await asyncio.gather(*tasks)
        
        # 按原始顺序排序
        results.sort(key=lambda x: x["index"])
        return results

    # ========== 公共统计方法 ==========

    def get_stats(self) -> dict[str, Any]:
        """获取客户端统计信息"""
        return {
            "provider": self.provider,
            "model": self.model,
            "total_requests": self._total_requests,
            "failed_requests": self._failed_requests,
            "avg_latency_ms": round(
                self._total_latency / max(1, self._total_requests), 2
            ),
            "success_rate": round(
                1 - self._failed_requests / max(1, self._total_requests), 4
            ),
            "requests_by_model": dict(self._requests_by_model),
            "errors_by_type": dict(self._errors_by_type),
            "total_tokens_used": self._total_tokens_used,
            "estimated_cost_usd": round(self._estimated_cost, 4),
            "cache": self._cache.stats,
            "circuit_breaker": self._circuit_breaker.get_stats(),
            "is_healthy": self._healthy,
            "last_error": self._last_error,
            "last_error_time": self._last_error_time
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self._total_requests = 0
        self._failed_requests = 0
        self._total_latency = 0.0
        self._requests_by_model.clear()
        self._errors_by_type.clear()
        self._total_tokens_used = 0
        self._estimated_cost = 0.0
        self._last_error = None
        self._last_error_time = None

    async def clear_cache(self) -> None:
        """清除缓存"""
        await self._cache.clear()
    
    async def reset_circuit_breaker(self) -> None:
        """重置熔断器"""
        await self._circuit_breaker.reset()


# ========== OpenAI 客户端 ==========

class OpenAIAgentClient(BaseAgentClient):
    """OpenAI Agent客户端"""

    def __init__(self, client_config: Optional[ClientConfig] = None):
        super().__init__(client_config)

        try:
            # pylint: disable=import-outside-toplevel
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                api_key=config.openai.api_key if config else None,
                base_url=config.openai.base_url if config else None
            )
            self._model = config.openai.model if config else "gpt-4o"
            logger.info("OpenAI client initialized with model: %s", self._model)
        except ImportError as exc:
            raise ImportError(
                "openai package is required. Install with: pip install openai"
            ) from exc

    @property
    def provider(self) -> str:
        return "openai"

    @property
    def model(self) -> str:
        return self._model

    async def _do_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AgentResponse:
        """执行OpenAI聊天请求"""
        openai_messages = []
        for msg in messages:
            message_dict = {"role": msg.role, "content": msg.content}
            if msg.name:
                message_dict["name"] = msg.name
            if msg.tool_call_id:
                message_dict["tool_call_id"] = msg.tool_call_id
            openai_messages.append(message_dict)

        request_params = {
            "model": kwargs.get("model", self._model),
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
        }

        if tools:
            request_params["tools"] = tools
            request_params["tool_choice"] = kwargs.get("tool_choice", "auto")

        try:
            response = await self._client.chat.completions.create(**request_params)
        except Exception as e:
            error_str = str(e).lower()
            if "rate limit" in error_str or "429" in error_str:
                raise RateLimitError(str(e), provider=self.provider) from e
            elif "timeout" in error_str:
                raise TimeoutError(str(e), provider=self.provider) from e
            elif "401" in error_str or "authentication" in error_str:
                raise AgentClientError(
                    str(e),
                    ClientErrorType.AUTHENTICATION,
                    provider=self.provider
                ) from e
            raise AgentClientError(
                str(e),
                ClientErrorType.SERVER_ERROR,
                provider=self.provider,
                retryable=True,
                original_error=e
            ) from e

        choice = response.choices[0]
        tool_calls = None

        if choice.message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments
                    }
                }
                for tc in choice.message.tool_calls
            ]

        return AgentResponse(
            content=choice.message.content or "",
            finish_reason=choice.finish_reason or "stop",
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            } if response.usage else None,
            tool_calls=tool_calls,
            model=response.model
        )

    async def _do_stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """执行OpenAI流式请求"""
        openai_messages = [
            {"role": msg.role, "content": msg.content}
            for msg in messages
        ]

        request_params = {
            "model": kwargs.get("model", self._model),
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", 0.7),
            "max_tokens": kwargs.get("max_tokens", 4096),
            "stream": True
        }

        if tools:
            request_params["tools"] = tools
            request_params["tool_choice"] = kwargs.get("tool_choice", "auto")

        stream = await self._client.chat.completions.create(**request_params)

        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta
                finish_reason = chunk.choices[0].finish_reason

                yield StreamChunk(
                    content=delta.content or "",
                    finish_reason=finish_reason,
                    is_final=finish_reason is not None
                )


# ========== Anthropic 客户端 ==========

class AnthropicAgentClient(BaseAgentClient):
    """Anthropic Agent客户端"""

    def __init__(self, client_config: Optional[ClientConfig] = None):
        super().__init__(client_config)

        try:
            # pylint: disable=import-outside-toplevel
            from anthropic import AsyncAnthropic

            self._client = AsyncAnthropic(
                api_key=config.anthropic.api_key if config else None
            )
            self._model = config.anthropic.model if config else "claude-sonnet-4-20250514"
            logger.info("Anthropic client initialized with model: %s", self._model)
        except ImportError as exc:
            raise ImportError(
                "anthropic package is required. Install with: pip install anthropic"
            ) from exc

    @property
    def provider(self) -> str:
        return "anthropic"

    @property
    def model(self) -> str:
        return self._model

    async def _do_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AgentResponse:
        """执行Anthropic聊天请求"""
        anthropic_messages = []
        system_prompt = None

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                anthropic_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })

        request_params = {
            "model": kwargs.get("model", self._model),
            "messages": anthropic_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
        }

        if system_prompt:
            request_params["system"] = system_prompt

        if tools:
            anthropic_tools = []
            for tool in tools:
                if tool.get("type") == "function":
                    func = tool["function"]
                    anthropic_tools.append({
                        "name": func["name"],
                        "description": func.get("description", ""),
                        "input_schema": func.get(
                            "parameters", {"type": "object", "properties": {}}
                        )
                    })
            request_params["tools"] = anthropic_tools

        try:
            response = await self._client.messages.create(**request_params)
        except Exception as e:
            error_str = str(e).lower()
            if "rate limit" in error_str or "429" in error_str:
                raise RateLimitError(str(e), provider=self.provider) from e
            elif "timeout" in error_str:
                raise TimeoutError(str(e), provider=self.provider) from e
            raise AgentClientError(
                str(e),
                ClientErrorType.SERVER_ERROR,
                provider=self.provider,
                retryable=True,
                original_error=e
            ) from e

        content = ""
        tool_calls = []

        for block in response.content:
            if block.type == "text":
                content += block.text
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input)
                    }
                })

        return AgentResponse(
            content=content,
            finish_reason=response.stop_reason or "stop",
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            } if response.usage else None,
            tool_calls=tool_calls if tool_calls else None,
            model=response.model
        )

    async def _do_stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """执行Anthropic流式请求"""
        anthropic_messages = []
        system_prompt = None

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            else:
                anthropic_messages.append({
                    "role": msg.role,
                    "content": msg.content
                })

        request_params = {
            "model": kwargs.get("model", self._model),
            "messages": anthropic_messages,
            "max_tokens": kwargs.get("max_tokens", 4096),
        }

        if system_prompt:
            request_params["system"] = system_prompt

        async with self._client.messages.stream(**request_params) as stream:
            async for text in stream.text_stream:
                yield StreamChunk(content=text)

        yield StreamChunk(finish_reason="stop", is_final=True)


# ========== Kimi 客户端适配器 ==========

class KimiAgentClientAdapter(BaseAgentClient):
    """
    Kimi Agent客户端适配器

    将 KimiAgentClient 适配为统一的 BaseAgentClient 接口
    支持：
    - Kimi Agent SDK 原生能力
    - CLI 回退模式
    - 工具调用
    - 流式响应
    """

    def __init__(self, client_config: Optional[ClientConfig] = None):
        super().__init__(client_config)

        try:
            # pylint: disable=import-outside-toplevel
            from .kimi_client import KimiAgentClient, KimiConfig

            # 从全局配置获取 Kimi 配置
            kimi_cfg = KimiConfig()
            if config and hasattr(config, 'kimi'):
                kimi_cfg = KimiConfig(
                    cli_path=config.kimi.cli_path,
                    working_dir=config.kimi.working_dir,
                    debug=config.kimi.debug,
                    timeout=config.kimi.timeout
                )

            self._kimi_client = KimiAgentClient(config=kimi_cfg)
            self._model = "kimi-agent"

            if self._kimi_client.is_available:
                logger.info("Kimi Agent SDK client initialized (SDK mode)")
            else:
                logger.info("Kimi Agent client initialized (CLI fallback mode)")

        except ImportError as exc:
            raise ImportError(
                "kimi_client module is required for Kimi support"
            ) from exc

    @property
    def provider(self) -> str:
        return "kimi"

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_sdk_available(self) -> bool:
        """检查 Kimi SDK 是否可用"""
        return self._kimi_client.is_available

    def register_tool(self, name: str, handler, description: str = ""):
        """
        注册自定义工具到 Kimi Agent

        Args:
            name: 工具名称
            handler: 工具处理函数
            description: 工具描述
        """
        self._kimi_client.register_tool(name, handler, description)

    async def _do_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AgentResponse:
        """执行 Kimi 聊天请求"""
        # pylint: disable=import-outside-toplevel
        from .kimi_client import KimiMessage

        # 转换消息格式
        history = []
        system_prompt = None
        user_message = ""

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            elif msg.role == "user":
                user_message = msg.content
            else:
                history.append(KimiMessage(role=msg.role, content=msg.content))

        # 如果有工具定义，注册为临时工具
        if tools:
            for tool in tools:
                if tool.get("type") == "function":
                    func = tool["function"]
                    tool_name = func["name"]
                    # 注册一个占位处理器，实际执行由上层处理
                    if not self._kimi_client.has_tool(tool_name):
                        # pylint: disable=cell-var-from-loop
                        async def placeholder_handler(**args):
                            return {"status": "pending", "tool": tool_name, "args": args}
                        self._kimi_client.register_tool(
                            tool_name,
                            placeholder_handler,
                            func.get("description", "")
                        )

        try:
            response = await self._kimi_client.chat(
                message=user_message,
                history=history if history else None,
                system_prompt=system_prompt,
                **kwargs
            )

            # 转换工具调用格式
            tool_calls = None
            if response.tool_calls:
                tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in response.tool_calls
                ]

            # 检查是否为错误响应
            if response.finish_reason == "error":
                raise AgentClientError(
                    response.content,
                    ClientErrorType.SERVER_ERROR,
                    provider=self.provider,
                    retryable=True
                )

            return AgentResponse(
                content=response.content,
                finish_reason=response.finish_reason,
                tool_calls=tool_calls,
                model=self._model
            )

        except AgentClientError:
            raise
        except Exception as e:
            error_str = str(e).lower()
            if "timeout" in error_str:
                raise TimeoutError(str(e), provider=self.provider) from e
            raise AgentClientError(
                str(e),
                ClientErrorType.SERVER_ERROR,
                provider=self.provider,
                retryable=True,
                original_error=e
            ) from e

    async def _do_stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """执行 Kimi 流式请求"""
        # pylint: disable=import-outside-toplevel
        from .kimi_client import KimiMessage

        # 转换消息格式
        history = []
        system_prompt = None
        user_message = ""

        for msg in messages:
            if msg.role == "system":
                system_prompt = msg.content
            elif msg.role == "user":
                user_message = msg.content
            else:
                history.append(KimiMessage(role=msg.role, content=msg.content))

        try:
            async for text in self._kimi_client.stream_chat(
                message=user_message,
                history=history if history else None,
                system_prompt=system_prompt,
                **kwargs
            ):
                # 检查是否为错误
                if text.startswith("Error:"):
                    yield StreamChunk(
                        content=text,
                        finish_reason="error",
                        is_final=True
                    )
                    return

                yield StreamChunk(content=text)

            yield StreamChunk(finish_reason="stop", is_final=True)

        except Exception as e:
            yield StreamChunk(
                content=f"Error: {str(e)}",
                finish_reason="error",
                is_final=True
            )

    async def run_task(
        self,
        task: str,
        auto_approve: bool = False,
        max_turns: int = 20,
        **kwargs
    ) -> dict[str, Any]:
        """
        运行 Kimi Agent 任务

        使用 Kimi 原生的任务执行能力

        Args:
            task: 任务描述
            auto_approve: 是否自动批准工具调用
            max_turns: 最大对话轮数
            **kwargs: 其他参数

        Returns:
            任务执行结果
        """
        return await self._kimi_client.run_task(
            task=task,
            auto_approve=auto_approve,
            max_turns=max_turns,
            **kwargs
        )


# ========== 统一客户端 ==========

class AgentClient:
    """
    Agent客户端

    特性：
    - 多提供商支持
    - 自动故障转移
    - 负载均衡
    - 健康检查
    - 监控集成
    - 请求审计
    - 成本追踪
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        client_config: Optional[ClientConfig] = None,
        enable_fallback: bool = True,
        enable_audit_log: bool = True
    ):
        """
        初始化Agent客户端

        Args:
            provider: 指定使用的提供商 ("openai", "anthropic", "auto")
            client_config: 客户端配置
            enable_fallback: 启用故障转移
            enable_audit_log: 启用审计日志
        """
        self._config = client_config or ClientConfig()
        self._enable_fallback = enable_fallback
        self._enable_audit_log = enable_audit_log

        # 初始化客户端
        self._clients: dict[str, BaseAgentClient] = {}
        self._primary_provider = provider if provider != "auto" else None
        self._init_clients()
        
        # 审计日志
        self._audit_log: list[dict] = []
        self._max_audit_entries = 1000
        
        # 全局统计
        self._total_cost = 0.0
        self._total_tokens = 0
        self._failover_count = 0

        # 注册健康检查
        if monitoring:
            for name, client in self._clients.items():
                monitoring.health.register(
                    f"agent_client_{name}",
                    client.health_check
                )

    def _init_clients(self):
        """初始化所有可用的客户端"""
        # OpenAI
        if config and config.openai.api_key:
            try:
                self._clients["openai"] = OpenAIAgentClient(self._config)
                if not self._primary_provider:
                    self._primary_provider = "openai"
                logger.info("OpenAI client initialized")
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to initialize OpenAI client: %s", e)

        # Anthropic
        if config and config.anthropic.api_key:
            try:
                self._clients["anthropic"] = AnthropicAgentClient(self._config)
                if not self._primary_provider:
                    self._primary_provider = "anthropic"
                logger.info("Anthropic client initialized")
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("Failed to initialize Anthropic client: %s", e)

        # Kimi Agent
        # Kimi 客户端不需要 API key，支持 SDK 和 CLI 两种模式
        try:
            kimi_client = KimiAgentClientAdapter(self._config)
            self._clients["kimi"] = kimi_client
            if not self._primary_provider:
                self._primary_provider = "kimi"
            logger.info("Kimi client initialized (SDK available: %s)", kimi_client.is_sdk_available)
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("Failed to initialize Kimi client: %s", e)

        if not self._clients:
            logger.warning("No agent clients initialized - API keys may be missing")

    @property
    def is_available(self) -> bool:
        """检查客户端是否可用"""
        return len(self._clients) > 0

    @property
    def provider(self) -> Optional[str]:
        """获取当前主要提供商"""
        return self._primary_provider

    @property
    def available_providers(self) -> list[str]:
        """获取所有可用提供商"""
        return list(self._clients.keys())

    def _get_client(
        self,
        provider: Optional[str] = None,
        exclude: Optional[list[str]] = None
    ) -> Optional[BaseAgentClient]:
        """获取客户端"""
        exclude = exclude or []

        if provider and provider in self._clients and provider not in exclude:
            return self._clients[provider]

        # 选择健康的客户端
        for name, client in self._clients.items():
            if name not in exclude and client.is_healthy:
                return client

        # 没有健康的，返回任意可用的
        for name, client in self._clients.items():
            if name not in exclude:
                return client

        return None

    async def chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        provider: Optional[str] = None,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        **kwargs
    ) -> AgentResponse:
        """
        发送聊天请求（支持故障转移）

        Args:
            messages: 消息列表
            tools: 工具定义
            provider: 指定提供商
            user_id: 用户ID（用于审计）
            session_id: 会话ID（用于审计）
            **kwargs: 其他参数

        Returns:
            Agent响应
        """
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        tried_providers: list[str] = []
        last_error: Optional[Exception] = None

        while True:
            client = self._get_client(
                provider or self._primary_provider,
                exclude=tried_providers
            )

            if client is None:
                if last_error is not None:
                    self._log_audit(
                        request_id=request_id,
                        action="chat",
                        status="error",
                        provider=tried_providers[-1] if tried_providers else None,
                        error=str(last_error),
                        user_id=user_id,
                        session_id=session_id,
                        duration_ms=(time.time() - start_time) * 1000
                    )
                    raise RuntimeError("No agent client available. Please configure API keys.")

            tried_providers.append(client.provider)

            try:
                response = await client.chat(messages, tools, **kwargs)
                
                # 更新全局统计
                if response.usage:
                    self._total_tokens += response.usage.get("total_tokens", 0)
                
                # 记录审计日志
                self._log_audit(
                    request_id=request_id,
                    action="chat",
                    status="success",
                    provider=client.provider,
                    model=response.model,
                    user_id=user_id,
                    session_id=session_id,
                    duration_ms=response.latency_ms,
                    tokens=response.usage.get("total_tokens") if response.usage else None,
                    cached=response.cached
                )
                
                return response

            except AgentClientError as e:
                last_error = e
                logger.warning(
                    "Provider %s failed: %s, trying fallback...",
                    client.provider, e
                )

                if not self._enable_fallback or not e.retryable:
                    self._log_audit(
                        request_id=request_id,
                        action="chat",
                        status="error",
                        provider=client.provider,
                        error=str(e),
                        error_type=e.error_type.value,
                        user_id=user_id,
                        session_id=session_id,
                        duration_ms=(time.time() - start_time) * 1000
                    )
                    raise
                
                # 记录故障转移
                self._failover_count += 1

                # 继续尝试下一个提供商
    
    def _log_audit(self, **kwargs):
        """记录审计日志"""
        if not self._enable_audit_log:
            return
        
        entry = {
            "timestamp": time.time(),
            **kwargs
        }
        
        self._audit_log.append(entry)
        
        # 保持日志大小限制
        if len(self._audit_log) > self._max_audit_entries:
            self._audit_log = self._audit_log[-self._max_audit_entries:]
        
        # 发送到监控系统（如果可用）
        # 注意：monitoring.audit.log 需要特定的 AuditAction 枚举
        # 这里仅记录到内部日志，监控系统集成需要根据实际 AuditAction 定义调整
        if monitoring and self._config.enable_monitoring:
            try:
                # 记录为指标
                status = kwargs.get("status", "unknown")
                action = kwargs.get("action", "unknown")
                provider = kwargs.get("provider", "unknown")
                
                asyncio.create_task(
                    monitoring.metrics.counter_inc(
                        f"agent_client_audit_{action}",
                        labels={"status": status, "provider": str(provider)}
                    )
                )
            except Exception as e:
                logger.debug("Failed to send audit metrics to monitoring: %s", e)

    async def stream_chat(
        self,
        messages: list[AgentMessage],
        tools: Optional[list[dict]] = None,
        provider: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[StreamChunk]:
        """流式聊天"""
        client = self._get_client(provider or self._primary_provider)

        if client is None:
            raise RuntimeError("No agent client available.")

        async for chunk in client.stream_chat(messages, tools, **kwargs):
            yield chunk

    async def complete(self, prompt: str, **kwargs) -> str:
        """简单文本补全"""
        messages = [AgentMessage(role="user", content=prompt)]
        response = await self.chat(messages, **kwargs)
        return response.content

    async def run_agent(
        self,
        task: str,
        tools: Optional[list[dict]] = None,
        tool_executor: Optional[Callable] = None,
        system_prompt: Optional[str] = None,
        max_iterations: int = 10,
        **kwargs
    ) -> dict[str, Any]:
        """
        运行Agent完成任务 - 支持多轮工具调用

        Args:
            task: 要完成的任务描述
            tools: 可用的工具列表
            tool_executor: 工具执行函数 async def executor(tool_name, tool_args) -> str
            system_prompt: 系统提示词
            max_iterations: 最大迭代次数
            **kwargs: 其他参数

        Returns:
            包含执行结果的字典
        """
        messages: list[AgentMessage] = []
        tool_results: list[dict] = []

        if system_prompt:
            messages.append(AgentMessage(role="system", content=system_prompt))

        messages.append(AgentMessage(role="user", content=task))

        iterations = 0
        start_time = time.time()

        while iterations < max_iterations:
            iterations += 1

            response = await self.chat(messages, tools, **kwargs)

            # 如果没有工具调用，返回结果
            if not response.tool_calls:
                return {
                    "status": "completed",
                    "result": response.content,
                    "iterations": iterations,
                    "tool_results": tool_results,
                    "execution_time": time.time() - start_time,
                    "usage": response.usage
                }

            # 处理工具调用
            if tool_executor is None:
                return {
                    "status": "tool_call_required",
                    "tool_calls": response.tool_calls,
                    "partial_response": response.content,
                    "iterations": iterations,
                    "messages": [m.model_dump() for m in messages]
                }

            # 执行工具调用
            messages.append(AgentMessage(
                role="assistant",
                content=response.content or "",
                tool_calls=response.tool_calls
            ))

            for tool_call in response.tool_calls:
                tool_name = tool_call["function"]["name"]
                tool_args = json.loads(tool_call["function"]["arguments"])

                try:
                    tool_result = await tool_executor(tool_name, tool_args)
                    tool_results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "result": tool_result,
                        "success": True
                    })

                    messages.append(AgentMessage(
                        role="tool",
                        content=str(tool_result),
                        tool_call_id=tool_call["id"],
                        name=tool_name
                    ))

                except Exception as e:
                    error_msg = f"Tool execution error: {e}"
                    tool_results.append({
                        "tool": tool_name,
                        "args": tool_args,
                        "error": str(e),
                        "success": False
                    })

                    messages.append(AgentMessage(
                        role="tool",
                        content=error_msg,
                        tool_call_id=tool_call["id"],
                        name=tool_name
                    ))

        return {
            "status": "max_iterations_reached",
            "iterations": iterations,
            "tool_results": tool_results,
            "execution_time": time.time() - start_time
        }

    def health_check(self) -> dict[str, Any]:
        """健康检查"""
        checks = {}
        overall_healthy = False

        for name, client in self._clients.items():
            check = client.health_check()
            checks[name] = check.to_dict()
            if check.status == HealthStatus.HEALTHY:
                overall_healthy = True

        return {
            "healthy": overall_healthy,
            "primary_provider": self._primary_provider,
            "available_providers": self.available_providers,
            "clients": checks
        }

    async def clear_cache(self) -> None:
        """清除所有客户端缓存"""
        for client in self._clients.values():
            await client.clear_cache()
    
    async def reset_all_circuit_breakers(self) -> None:
        """重置所有熔断器"""
        for client in self._clients.values():
            await client.reset_circuit_breaker()

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        client_stats = {}
        total_requests = 0
        total_failures = 0
        total_cost = 0.0
        
        for name, client in self._clients.items():
            stats = client.get_stats()
            client_stats[name] = stats
            total_requests += stats.get("total_requests", 0)
            total_failures += stats.get("failed_requests", 0)
            total_cost += stats.get("estimated_cost_usd", 0.0)
        
        return {
            "primary_provider": self._primary_provider,
            "available_providers": self.available_providers,
            "total_requests": total_requests,
            "total_failures": total_failures,
            "total_tokens": self._total_tokens,
            "total_estimated_cost_usd": round(total_cost, 4),
            "failover_count": self._failover_count,
            "audit_log_size": len(self._audit_log),
            "clients": client_stats
        }
    
    def get_audit_log(
        self,
        limit: int = 100,
        user_id: Optional[str] = None,
        session_id: Optional[str] = None,
        status: Optional[str] = None
    ) -> list[dict]:
        """
        获取审计日志
        
        Args:
            limit: 返回条目数限制
            user_id: 按用户ID过滤
            session_id: 按会话ID过滤
            status: 按状态过滤 ("success", "error")
        
        Returns:
            审计日志条目列表
        """
        filtered = self._audit_log
        
        if user_id:
            filtered = [e for e in filtered if e.get("user_id") == user_id]
        
        if session_id:
            filtered = [e for e in filtered if e.get("session_id") == session_id]
        
        if status:
            filtered = [e for e in filtered if e.get("status") == status]
        
        # 返回最近的条目
        return filtered[-limit:]
    
    def clear_audit_log(self) -> None:
        """清除审计日志"""
        self._audit_log.clear()
    
    def reset_stats(self) -> None:
        """重置所有统计"""
        self._total_cost = 0.0
        self._total_tokens = 0
        self._failover_count = 0
        for client in self._clients.values():
            client.reset_stats()


# ========== 全局实例 ==========

_agent_client: Optional[AgentClient] = None


async def get_agent_client(
    provider: Optional[str] = None,
    client_config: Optional[ClientConfig] = None
) -> Optional[AgentClient]:
    """
    获取全局 Agent 客户端实例

    Args:
        provider: 指定使用的提供商 ("openai", "anthropic", "auto")
        client_config: 客户端配置

    Returns:
        AgentClient 实例，如果无法初始化则返回 None
    """
    global _agent_client  # pylint: disable=global-statement

    if provider == "auto":
        provider = None

    if _agent_client is None or (provider and _agent_client.provider != provider):
        _agent_client = AgentClient(
            provider=provider,
            client_config=client_config
        )

    return _agent_client if _agent_client.is_available else None


def get_agent_client_sync(
    provider: Optional[str] = None,
    client_config: Optional[ClientConfig] = None
) -> Optional[AgentClient]:
    """
    同步获取全局 Agent 客户端实例

    Args:
        provider: 指定使用的提供商
        client_config: 客户端配置

    Returns:
        AgentClient 实例
    """
    global _agent_client  # pylint: disable=global-statement

    if provider == "auto":
        provider = None

    if _agent_client is None or (provider and _agent_client.provider != provider):
        _agent_client = AgentClient(
            provider=provider,
            client_config=client_config
        )

    return _agent_client if _agent_client.is_available else None


# ========== 便捷函数 ==========

async def quick_chat(
    prompt: str,
    system_prompt: Optional[str] = None,
    provider: Optional[str] = None,
    **kwargs
) -> str:
    """
    快速聊天接口

    Args:
        prompt: 用户输入
        system_prompt: 系统提示词
        provider: 指定提供商
        **kwargs: 其他参数

    Returns:
        AI响应文本
    """
    client = await get_agent_client(provider)
    if client is None:
        raise RuntimeError("No agent client available")

    messages: list[AgentMessage] = []
    if system_prompt:
        messages.append(AgentMessage(role="system", content=system_prompt))
    messages.append(AgentMessage(role="user", content=prompt))

    response = await client.chat(messages, **kwargs)
    return response.content


async def quick_complete(prompt: str, **kwargs) -> str:
    """快速文本补全"""
    client = await get_agent_client()
    if client is None:
        raise RuntimeError("No agent client available")
    return await client.complete(prompt, **kwargs)
