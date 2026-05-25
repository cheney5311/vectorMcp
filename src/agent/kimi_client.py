"""
Kimi Agent SDK 客户端模块
集成月之暗面的Kimi Agent能力

参考: https://github.com/MoonshotAI/kimi-agent-sdk

生产级增强：
- 监控集成：追踪和指标
- 重试机制：支持指数退避
- 速率限制：令牌桶算法
- 响应缓存：LRU + TTL
- 熔断器：防止级联故障
- 健康检查：监控客户端状态
"""

import asyncio
import hashlib
import json
import logging
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 错误类型 ==========

class KimiErrorType(str, Enum):
    """Kimi 错误类型"""
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    AUTH_ERROR = "auth_error"
    NETWORK_ERROR = "network_error"
    SDK_ERROR = "sdk_error"
    CLI_ERROR = "cli_error"
    TOOL_ERROR = "tool_error"
    UNKNOWN = "unknown"


class KimiClientError(Exception):
    """Kimi 客户端异常"""
    
    def __init__(
        self,
        message: str,
        error_type: KimiErrorType = KimiErrorType.UNKNOWN,
        retryable: bool = False,
        original_error: Optional[Exception] = None
    ):
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable
        self.original_error = original_error


class KimiTimeoutError(KimiClientError):
    """Kimi 超时错误"""
    
    def __init__(self, message: str, timeout: float = 0.0):
        super().__init__(message, KimiErrorType.TIMEOUT, retryable=True)
        self.timeout = timeout


class KimiRateLimitError(KimiClientError):
    """Kimi 速率限制错误"""
    
    def __init__(self, message: str, retry_after: Optional[float] = None):
        super().__init__(message, KimiErrorType.RATE_LIMIT, retryable=True)
        self.retry_after = retry_after


@dataclass
class KimiConfig:
    """Kimi Agent配置"""

    # Kimi CLI路径，如果为空则使用默认的kimi命令
    cli_path: str = field(default_factory=lambda: os.getenv("KIMI_CLI_PATH", "kimi"))
    # 工作目录
    working_dir: Optional[str] = field(
        default_factory=lambda: os.getenv("KIMI_WORKING_DIR")
    )
    # 是否启用调试模式
    debug: bool = field(
        default_factory=lambda: os.getenv("KIMI_DEBUG", "false").lower() == "true"
    )
    # 超时时间（秒）
    timeout: int = field(
        default_factory=lambda: int(os.getenv("KIMI_TIMEOUT", "300"))
    )
    
    # 生产级配置
    # 重试配置
    max_retries: int = 3
    initial_retry_delay: float = 1.0
    max_retry_delay: float = 30.0
    retry_multiplier: float = 2.0
    
    # 速率限制
    requests_per_minute: int = 60
    
    # 缓存配置
    enable_cache: bool = True
    cache_ttl: int = 3600  # 1小时
    cache_max_size: int = 500
    
    # 熔断器配置
    circuit_failure_threshold: int = 5
    circuit_success_threshold: int = 3
    circuit_timeout: float = 60.0
    
    # 监控
    enable_monitoring: bool = True


@dataclass
class KimiRetryConfig:
    """重试配置"""
    max_retries: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    multiplier: float = 2.0
    retryable_errors: List[KimiErrorType] = field(default_factory=lambda: [
        KimiErrorType.TIMEOUT,
        KimiErrorType.RATE_LIMIT,
        KimiErrorType.NETWORK_ERROR
    ])


class KimiMessage(BaseModel):
    """Kimi消息模型"""

    role: str  # "user", "assistant", "system"
    content: str
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class KimiToolCall(BaseModel):
    """Kimi工具调用"""

    id: str
    name: str
    arguments: Dict[str, Any]


class KimiToolDefinition(BaseModel):
    """Kimi工具定义"""
    
    name: str
    description: str = ""
    parameters: Dict[str, Any] = Field(default_factory=dict)
    required: List[str] = Field(default_factory=list)
    handler: Optional[Callable] = None
    
    class Config:
        arbitrary_types_allowed = True


class KimiResponse(BaseModel):
    """Kimi响应模型"""

    content: str
    tool_calls: Optional[List[KimiToolCall]] = None
    finish_reason: str = "stop"
    raw_events: Optional[List[dict]] = None
    
    # 生产级增强
    request_id: Optional[str] = None
    latency_ms: Optional[float] = None
    cached: bool = False
    model: str = "kimi-agent"
    usage: Optional[Dict[str, int]] = None


# ========== 速率限制器 ==========

class KimiRateLimiter:
    """Kimi 速率限制器"""
    
    def __init__(self, requests_per_minute: int = 60):
        self._rpm = requests_per_minute
        self._tokens = float(requests_per_minute)
        self._last_refill = time.time()
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> float:
        """
        获取令牌
        
        Returns:
            等待时间（秒），0表示无需等待
        """
        async with self._lock:
            self._refill()
            
            if self._tokens >= 1:
                self._tokens -= 1
                return 0.0
            
            wait_time = (1 - self._tokens) / (self._rpm / 60)
            return wait_time
    
    def _refill(self):
        """补充令牌"""
        now = time.time()
        elapsed = now - self._last_refill
        self._last_refill = now
        
        self._tokens = min(
            float(self._rpm),
            self._tokens + elapsed * (self._rpm / 60)
        )
    
    async def wait_and_acquire(self):
        """等待并获取令牌"""
        while True:
            wait_time = await self.acquire()
            if wait_time <= 0:
                return
            await asyncio.sleep(wait_time)


# ========== 响应缓存 ==========

class KimiResponseCache:
    """Kimi 响应缓存"""
    
    def __init__(self, max_size: int = 500, ttl_seconds: int = 3600):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._cache: OrderedDict[str, Tuple[KimiResponse, float]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0
    
    def _make_key(self, message: str, history: Optional[List[KimiMessage]], system_prompt: Optional[str]) -> str:
        """生成缓存键"""
        parts = [message]
        if history:
            parts.append(json.dumps([m.model_dump() for m in history], sort_keys=True))
        if system_prompt:
            parts.append(system_prompt)
        key_str = "|".join(parts)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def get(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,
        system_prompt: Optional[str] = None
    ) -> Optional[KimiResponse]:
        """获取缓存"""
        key = self._make_key(message, history, system_prompt)
        
        async with self._lock:
            if key not in self._cache:
                self._misses += 1
                return None
            
            response, timestamp = self._cache[key]
            
            if time.time() - timestamp > self._ttl:
                del self._cache[key]
                self._misses += 1
                return None
            
            self._cache.move_to_end(key)
            self._hits += 1
            
            cached_response = response.model_copy()
            cached_response.cached = True
            return cached_response
    
    async def set(
        self,
        message: str,
        history: Optional[List[KimiMessage]],
        system_prompt: Optional[str],
        response: KimiResponse
    ):
        """设置缓存"""
        key = self._make_key(message, history, system_prompt)
        
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
            
            while len(self._cache) >= self._max_size:
                self._cache.popitem(last=False)
            
            self._cache[key] = (response, time.time())
    
    @property
    def stats(self) -> Dict[str, Any]:
        """缓存统计"""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total > 0 else 0.0,
            "size": len(self._cache),
            "max_size": self._max_size
        }
    
    async def clear(self):
        """清除缓存"""
        async with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0


# ========== 熔断器 ==========

class KimiCircuitState(str, Enum):
    """熔断器状态"""
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class KimiCircuitBreaker:
    """Kimi 熔断器"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        success_threshold: int = 3,
        timeout_seconds: float = 60.0
    ):
        self._failure_threshold = failure_threshold
        self._success_threshold = success_threshold
        self._timeout = timeout_seconds
        
        self._state = KimiCircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time: Optional[float] = None
        self._lock = asyncio.Lock()
    
    @property
    def state(self) -> KimiCircuitState:
        return self._state
    
    @property
    def is_open(self) -> bool:
        return self._state == KimiCircuitState.OPEN
    
    async def can_execute(self) -> bool:
        """检查是否可以执行"""
        async with self._lock:
            if self._state == KimiCircuitState.CLOSED:
                return True
            
            if self._state == KimiCircuitState.OPEN:
                if self._last_failure_time and \
                   time.time() - self._last_failure_time >= self._timeout:
                    self._state = KimiCircuitState.HALF_OPEN
                    self._success_count = 0
                    return True
                return False
            
            return True
    
    async def record_success(self):
        """记录成功"""
        async with self._lock:
            if self._state == KimiCircuitState.HALF_OPEN:
                self._success_count += 1
                if self._success_count >= self._success_threshold:
                    self._state = KimiCircuitState.CLOSED
                    self._failure_count = 0
            elif self._state == KimiCircuitState.CLOSED:
                self._failure_count = 0
    
    async def record_failure(self):
        """记录失败"""
        async with self._lock:
            self._failure_count += 1
            self._last_failure_time = time.time()
            
            if self._state == KimiCircuitState.HALF_OPEN:
                self._state = KimiCircuitState.OPEN
            elif self._state == KimiCircuitState.CLOSED:
                if self._failure_count >= self._failure_threshold:
                    self._state = KimiCircuitState.OPEN
    
    async def reset(self):
        """重置"""
        async with self._lock:
            self._state = KimiCircuitState.CLOSED
            self._failure_count = 0
            self._success_count = 0
            self._last_failure_time = None
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "state": self._state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "last_failure_time": self._last_failure_time
        }


class KimiAgentClient:
    """
    Kimi Agent SDK 客户端

    提供与Kimi CLI交互的能力，支持：
    - 多轮对话
    - 工具调用
    - 审批处理
    - 流式响应

    生产级增强：
    - 监控集成：追踪和指标
    - 重试机制：支持指数退避
    - 速率限制：令牌桶算法
    - 响应缓存：LRU + TTL
    - 熔断器：防止级联故障
    - 健康检查：监控客户端状态

    使用方式:
        client = KimiAgentClient()
        response = await client.chat("帮我分析这段代码")
    """

    def __init__(self, config: Optional[KimiConfig] = None):
        """
        初始化Kimi Agent客户端

        Args:
            config: Kimi配置，如果不提供则使用默认配置
        """
        self.config = config or KimiConfig()
        self._session_id: Optional[str] = None
        self._custom_tools: Dict[str, KimiToolDefinition] = {}
        self._sdk_available = self._check_sdk()
        
        # 生产级组件
        self._rate_limiter = KimiRateLimiter(self.config.requests_per_minute)
        self._cache = KimiResponseCache(
            max_size=self.config.cache_max_size,
            ttl_seconds=self.config.cache_ttl
        ) if self.config.enable_cache else None
        self._circuit_breaker = KimiCircuitBreaker(
            failure_threshold=self.config.circuit_failure_threshold,
            success_threshold=self.config.circuit_success_threshold,
            timeout_seconds=self.config.circuit_timeout
        )
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self.config.enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_latency_ms": 0.0,
            "retries": 0,
            "cache_enabled": self.config.enable_cache,
            "tool_calls": 0,
            "errors_by_type": {}
        }
        
        # 健康状态
        self._healthy = True
        self._last_error: Optional[str] = None
        self._last_error_time: Optional[float] = None

        if self._sdk_available:
            logger.info("Kimi Agent SDK initialized successfully")
        else:
            logger.warning("Kimi Agent SDK not available, falling back to CLI mode")

    def _check_sdk(self) -> bool:
        """检查SDK是否可用"""
        try:
            # pylint: disable=import-outside-toplevel,unused-import,import-error
            from kimi_agent_sdk import Agent  # noqa: F401
            return True
        except ImportError:
            return False

    @property
    def is_available(self) -> bool:
        """检查客户端是否可用"""
        return self._sdk_available
    
    @property
    def is_healthy(self) -> bool:
        """检查客户端是否健康"""
        return self._healthy and not self._circuit_breaker.is_open

    def register_tool(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        parameters: Optional[Dict[str, Any]] = None,
        required: Optional[List[str]] = None
    ):
        """
        注册自定义工具

        Args:
            name: 工具名称
            handler: 工具处理函数
            description: 工具描述
            parameters: 参数定义
            required: 必需参数列表
        """
        tool_def = KimiToolDefinition(
            name=name,
            description=description,
            parameters=parameters or {},
            required=required or [],
            handler=handler
        )
        self._custom_tools[name] = tool_def
        logger.info("Registered custom tool for Kimi: %s", name)
    
    def unregister_tool(self, name: str) -> bool:
        """注销工具"""
        if name in self._custom_tools:
            del self._custom_tools[name]
            logger.info("Unregistered tool: %s", name)
            return True
        return False

    def has_tool(self, name: str) -> bool:
        """检查工具是否已注册"""
        return name in self._custom_tools

    def get_registered_tools(self) -> List[str]:
        """获取所有已注册工具的名称"""
        return list(self._custom_tools.keys())
    
    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """获取工具定义列表"""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "required": t.required
            }
            for t in self._custom_tools.values()
        ]
    
    def validate_tool_call(self, name: str, arguments: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """
        验证工具调用
        
        Args:
            name: 工具名称
            arguments: 参数
        
        Returns:
            (是否有效, 错误信息)
        """
        if name not in self._custom_tools:
            return False, f"Unknown tool: {name}"
        
        tool = self._custom_tools[name]
        
        # 检查必需参数
        for req in tool.required:
            if req not in arguments:
                return False, f"Missing required parameter: {req}"
        
        return True, None

    async def chat(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,
        system_prompt: Optional[str] = None,
        use_cache: bool = True,
        **kwargs
    ) -> KimiResponse:
        """
        与Kimi Agent进行对话

        Args:
            message: 用户消息
            history: 历史消息列表
            system_prompt: 系统提示词
            use_cache: 是否使用缓存
            **kwargs: 其他参数

        Returns:
            KimiResponse对象
        """
        import uuid
        request_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        self._stats["total_requests"] += 1
        
        # 检查熔断器
        if not await self._circuit_breaker.can_execute():
            self._stats["failed_requests"] += 1
            raise KimiClientError(
                "Circuit breaker is open",
                error_type=KimiErrorType.NETWORK_ERROR,
                retryable=True
            )
        
        # 检查缓存
        if use_cache and self._cache and not kwargs.get("tools"):
            cached = await self._cache.get(message, history, system_prompt)
            if cached:
                cached.request_id = request_id
                logger.debug("Cache hit for request %s", request_id)
                return cached
        
        # 速率限制
        await self._rate_limiter.wait_and_acquire()
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("kimi_chat")
            span.add_tag("request_id", request_id)
        
        try:
            # 带重试执行
            response = await self._chat_with_retry(
                message, history, system_prompt, **kwargs
            )
            
            # 设置元数据
            latency_ms = (time.time() - start_time) * 1000
            response.request_id = request_id
            response.latency_ms = latency_ms
            
            # 更新统计
            self._stats["successful_requests"] += 1
            self._stats["total_latency_ms"] += latency_ms
            if response.tool_calls:
                self._stats["tool_calls"] += len(response.tool_calls)
            
            # 记录熔断器成功
            await self._circuit_breaker.record_success()
            self._healthy = True
            self._last_error = None
            
            # 设置缓存
            if use_cache and self._cache and response.finish_reason == "stop":
                await self._cache.set(message, history, system_prompt, response)
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "kimi_requests_total",
                    labels={"status": "success"}
                )
                await self._monitoring.metrics.histogram_observe(
                    "kimi_latency_seconds",
                    latency_ms / 1000
                )
            
            if span:
                await self._monitoring.tracer.finish_span(span, "ok")
            
            return response
            
        except KimiClientError as e:
            self._stats["failed_requests"] += 1
            self._stats["errors_by_type"][e.error_type.value] = \
                self._stats["errors_by_type"].get(e.error_type.value, 0) + 1
            
            await self._circuit_breaker.record_failure()
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            
            if span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            
            raise
            
        except Exception as e:
            self._stats["failed_requests"] += 1
            self._stats["errors_by_type"]["unknown"] = \
                self._stats["errors_by_type"].get("unknown", 0) + 1
            
            await self._circuit_breaker.record_failure()
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            
            if span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            
            raise KimiClientError(
                str(e),
                error_type=KimiErrorType.UNKNOWN,
                original_error=e
            ) from e
    
    async def _chat_with_retry(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> KimiResponse:
        """带重试的聊天"""
        last_error: Optional[Exception] = None
        delay = self.config.initial_retry_delay
        
        for attempt in range(self.config.max_retries + 1):
            try:
                if self._sdk_available:
                    return await asyncio.wait_for(
                        self._chat_with_sdk(message, history, system_prompt, **kwargs),
                        timeout=self.config.timeout
                    )
                return await asyncio.wait_for(
                    self._chat_with_cli(message, history, system_prompt, **kwargs),
                    timeout=self.config.timeout
                )
                
            except asyncio.TimeoutError:
                last_error = KimiTimeoutError(
                    f"Request timed out after {self.config.timeout}s",
                    timeout=float(self.config.timeout)
                )
                
            except KimiClientError as e:
                last_error = e
                if not e.retryable:
                    raise
            
            except Exception as e:
                last_error = KimiClientError(
                    str(e),
                    error_type=KimiErrorType.UNKNOWN,
                    original_error=e
                )
            
            # 检查是否需要重试
            if attempt >= self.config.max_retries:
                break
            
            self._stats["retries"] += 1
            logger.warning(
                "Kimi chat retry %d/%d after %.2fs: %s",
                attempt + 1, self.config.max_retries, delay, last_error
            )
            
            await asyncio.sleep(delay)
            delay = min(delay * self.config.retry_multiplier, self.config.max_retry_delay)
        
        raise last_error or KimiClientError("Unknown error")

    async def _chat_with_sdk(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,
        system_prompt: Optional[str] = None,
        **kwargs  # pylint: disable=unused-argument
    ) -> KimiResponse:
        """使用SDK进行对话"""
        try:
            # pylint: disable=import-outside-toplevel,import-error
            from kimi_agent_sdk import Agent, AgentConfig

            # 创建Agent配置
            agent_config = AgentConfig()

            if system_prompt:
                agent_config.system_prompt = system_prompt

            # 创建Agent实例
            agent = Agent(config=agent_config)

            # 注册自定义工具
            for tool_name, tool_def in self._custom_tools.items():
                if tool_def.handler:
                    agent.register_tool(tool_name, tool_def.handler)

            # 构建消息历史
            messages = []
            if history:
                for msg in history:
                    messages.append({"role": msg.role, "content": msg.content})
            messages.append({"role": "user", "content": message})

            # 发送请求并收集响应
            content_parts = []
            tool_calls = []
            events = []

            async for event in agent.stream(messages):
                events.append(event)

                if hasattr(event, 'type'):
                    if event.type == 'text':
                        content_parts.append(event.text)
                    elif event.type == 'tool_call':
                        tool_calls.append(KimiToolCall(
                            id=event.id,
                            name=event.name,
                            arguments=event.arguments
                        ))

            return KimiResponse(
                content="".join(content_parts),
                tool_calls=tool_calls if tool_calls else None,
                finish_reason="stop",
                raw_events=events
            )

        except ImportError as e:
            raise KimiClientError(
                f"Kimi SDK not available: {e}",
                error_type=KimiErrorType.SDK_ERROR,
                original_error=e
            ) from e
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Kimi SDK chat failed: %s", e)
            # 回退到CLI模式
            return await self._chat_with_cli(message, history, system_prompt)

    async def _chat_with_cli(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,  # pylint: disable=unused-argument
        system_prompt: Optional[str] = None,
        **kwargs  # pylint: disable=unused-argument
    ) -> KimiResponse:
        """使用CLI进行对话（回退模式）"""
        try:
            # 构建命令
            cmd = [self.config.cli_path, "chat"]

            if system_prompt:
                cmd.extend(["--system", system_prompt])

            # 创建子进程
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=self.config.working_dir
            )

            # 发送消息
            stdin_data = message.encode('utf-8')
            stdout, stderr = await asyncio.wait_for(
                process.communicate(stdin_data),
                timeout=self.config.timeout
            )

            if process.returncode != 0:
                error_msg = stderr.decode('utf-8') if stderr else "Unknown error"
                logger.error("Kimi CLI failed: %s", error_msg)
                raise KimiClientError(
                    error_msg,
                    error_type=KimiErrorType.CLI_ERROR,
                    retryable=False
                )

            response_text = stdout.decode('utf-8').strip()

            return KimiResponse(
                content=response_text,
                finish_reason="stop"
            )

        except asyncio.TimeoutError as e:
            raise KimiTimeoutError(
                f"CLI timeout after {self.config.timeout}s",
                timeout=float(self.config.timeout)
            ) from e
        except FileNotFoundError as e:
            install_url = "https://github.com/MoonshotAI/kimi-agent-sdk"
            raise KimiClientError(
                f"Kimi CLI not found. Please install from {install_url}",
                error_type=KimiErrorType.CLI_ERROR,
                retryable=False,
                original_error=e
            ) from e
        except KimiClientError:
            raise
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Kimi CLI error: %s", e)
            raise KimiClientError(
                str(e),
                error_type=KimiErrorType.CLI_ERROR,
                retryable=True,
                original_error=e
            ) from e

    async def stream_chat(
        self,
        message: str,
        history: Optional[List[KimiMessage]] = None,
        system_prompt: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        流式对话

        Args:
            message: 用户消息
            history: 历史消息
            system_prompt: 系统提示词
            on_chunk: 每个块的回调函数
            **kwargs: 其他参数

        Yields:
            响应文本片段
        """
        start_time = time.time()
        
        self._stats["total_requests"] += 1
        
        # 检查熔断器
        if not await self._circuit_breaker.can_execute():
            self._stats["failed_requests"] += 1
            yield "Error: Circuit breaker is open"
            return
        
        # 速率限制
        await self._rate_limiter.wait_and_acquire()
        
        try:
            if not self._sdk_available:
                # CLI模式不支持真正的流式，一次性返回
                response = await self.chat(message, history, system_prompt, use_cache=False, **kwargs)
                if on_chunk:
                    on_chunk(response.content)
                yield response.content
                return

            # pylint: disable=import-outside-toplevel,import-error
            from kimi_agent_sdk import Agent, AgentConfig

            agent_config = AgentConfig()
            if system_prompt:
                agent_config.system_prompt = system_prompt

            agent = Agent(config=agent_config)
            
            # 注册工具
            for tool_name, tool_def in self._custom_tools.items():
                if tool_def.handler:
                    agent.register_tool(tool_name, tool_def.handler)

            messages = []
            if history:
                for msg in history:
                    messages.append({"role": msg.role, "content": msg.content})
            messages.append({"role": "user", "content": message})

            async for event in agent.stream(messages):
                if hasattr(event, 'type') and event.type == 'text':
                    chunk_count += 1
                    total_content += event.text
                    if on_chunk:
                        try:
                            on_chunk(event.text)
                        except Exception as cb_err:
                            logger.warning("Stream chunk callback error: %s", cb_err)
                    yield event.text
            
            # 更新统计
            latency_ms = (time.time() - start_time) * 1000
            self._stats["successful_requests"] += 1
            self._stats["total_latency_ms"] += latency_ms
            
            await self._circuit_breaker.record_success()
            self._healthy = True
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "kimi_stream_requests_total",
                    labels={"status": "success"}
                )

        except Exception as e:  # pylint: disable=broad-exception-caught
            self._stats["failed_requests"] += 1
            await self._circuit_breaker.record_failure()
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            
            logger.error("Kimi stream chat failed: %s", e)
            yield f"Error: {str(e)}"

    async def run_task(
        self,
        task: str,
        auto_approve: bool = False,
        max_turns: int = 20,
        on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """
        运行Agent任务

        Args:
            task: 任务描述
            auto_approve: 是否自动批准工具调用
            max_turns: 最大对话轮数
            on_progress: 进度回调
            **kwargs: 其他参数

        Returns:
            任务执行结果
        """
        import uuid
        task_id = str(uuid.uuid4())[:8]
        start_time = time.time()
        
        # 进度通知辅助函数
        def notify_progress(stage: str, data: Optional[Dict] = None):
            if on_progress:
                try:
                    on_progress({
                        "task_id": task_id,
                        "stage": stage,
                        "timestamp": time.time(),
                        "data": data or {}
                    })
                except Exception as e:
                    logger.warning("Progress callback error: %s", e)
        
        self._stats["total_requests"] += 1
        notify_progress("started")
        
        # 检查熔断器
        if not await self._circuit_breaker.can_execute():
            self._stats["failed_requests"] += 1
            notify_progress("error", {"reason": "circuit_breaker_open"})
            return {
                "task_id": task_id,
                "status": "error",
                "error": "Circuit breaker is open"
            }
        
        # 速率限制
        await self._rate_limiter.wait_and_acquire()
        notify_progress("executing")
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("kimi_run_task")
            span.add_tag("task_id", task_id)
        
        try:
            if not self._sdk_available:
                # 简单模式
                response = await self.chat(task, use_cache=False, **kwargs)
                
                result = {
                    "task_id": task_id,
                    "status": "completed",
                    "result": response.content,
                    "turns": 1,
                    "duration_ms": (time.time() - start_time) * 1000
                }
                
                self._stats["successful_requests"] += 1
                await self._circuit_breaker.record_success()
                notify_progress("completed", {"turns": 1})
                
                if span:
                    await self._monitoring.tracer.finish_span(span, "ok")
                
                return result

            # pylint: disable=import-outside-toplevel,import-error
            from kimi_agent_sdk import Agent, AgentConfig

            agent_config = AgentConfig()
            agent_config.auto_approve = auto_approve
            agent_config.max_turns = max_turns

            agent = Agent(config=agent_config)

            # 注册自定义工具
            for tool_name, tool_def in self._custom_tools.items():
                if tool_def.handler:
                    agent.register_tool(tool_name, tool_def.handler)

            # 运行任务
            result_obj = await agent.run(task)
            
            turns = result_obj.turns if hasattr(result_obj, 'turns') else 1
            tool_calls_count = len(result_obj.tool_calls) if hasattr(result_obj, 'tool_calls') else 0
            
            self._stats["successful_requests"] += 1
            self._stats["tool_calls"] += tool_calls_count
            await self._circuit_breaker.record_success()
            self._healthy = True
            notify_progress("completed", {"turns": turns, "tool_calls": tool_calls_count})
            
            if span:
                span.add_tag("turns", str(turns))
                await self._monitoring.tracer.finish_span(span, "ok")

            return {
                "task_id": task_id,
                "status": "completed",
                "result": result_obj.content if hasattr(result_obj, 'content') else str(result_obj),
                "turns": turns,
                "tool_calls": result_obj.tool_calls if hasattr(result_obj, 'tool_calls') else [],
                "duration_ms": (time.time() - start_time) * 1000
            }

        except Exception as e:  # pylint: disable=broad-exception-caught
            self._stats["failed_requests"] += 1
            await self._circuit_breaker.record_failure()
            self._healthy = False
            self._last_error = str(e)
            self._last_error_time = time.time()
            notify_progress("error", {"error": str(e)})
            
            if span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            
            logger.error("Kimi run task failed: %s", e)
            return {
                "task_id": task_id,
                "status": "error",
                "error": str(e),
                "duration_ms": (time.time() - start_time) * 1000
            }

    # ========== 工具执行 ==========
    
    async def execute_tool(
        self,
        name: str,
        arguments: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        执行已注册的工具
        
        Args:
            name: 工具名称
            arguments: 参数
        
        Returns:
            执行结果
        """
        # 验证
        valid, error = self.validate_tool_call(name, arguments)
        if not valid:
            return {
                "success": False,
                "error": error
            }
        
        tool = self._custom_tools[name]
        
        try:
            if asyncio.iscoroutinefunction(tool.handler):
                result = await tool.handler(**arguments)
            else:
                result = tool.handler(**arguments)
            
            self._stats["tool_calls"] += 1
            
            return {
                "success": True,
                "result": result
            }
            
        except Exception as e:
            logger.error("Tool %s execution failed: %s", name, e)
            return {
                "success": False,
                "error": str(e)
            }

    # ========== 统计和健康检查 ==========
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        total_requests = self._stats["total_requests"]
        successful = self._stats["successful_requests"]
        
        return {
            **self._stats,
            "success_rate": round(successful / max(1, total_requests), 4),
            "avg_latency_ms": round(
                self._stats["total_latency_ms"] / max(1, successful), 2
            ),
            "cache_stats": self._cache.stats if self._cache else None,
            "circuit_breaker": self._circuit_breaker.get_stats(),
            "is_healthy": self._healthy,
            "sdk_available": self._sdk_available,
            "last_error": self._last_error,
            "last_error_time": self._last_error_time
        }
    
    def reset_stats(self):
        """重置统计"""
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_latency_ms": 0.0,
            "retries": 0,
            "cache_enabled": self.config.enable_cache,
            "tool_calls": 0,
            "errors_by_type": {}
        }
    
    def health_check(self) -> Dict[str, Any]:
        """
        健康检查
        
        Returns:
            健康状态信息
        """
        issues = []
        
        # 检查SDK可用性
        if not self._sdk_available:
            issues.append("SDK not available, using CLI fallback")
        
        # 检查熔断器
        if self._circuit_breaker.is_open:
            issues.append("Circuit breaker is open")
        
        # 检查错误率
        total = self._stats["total_requests"]
        if total > 10:
            error_rate = self._stats["failed_requests"] / total
            if error_rate > 0.3:
                issues.append(f"High error rate: {error_rate:.2%}")
        
        # 检查最近错误
        if self._last_error_time:
            if time.time() - self._last_error_time < 60:
                issues.append(f"Recent error: {self._last_error}")
        
        healthy = len(issues) == 0 and self._healthy
        
        return {
            "healthy": healthy,
            "status": "healthy" if healthy else "degraded",
            "issues": issues,
            "details": {
                "sdk_available": self._sdk_available,
                "circuit_breaker_state": self._circuit_breaker.state.value,
                "total_requests": self._stats["total_requests"],
                "success_rate": round(
                    self._stats["successful_requests"] / max(1, self._stats["total_requests"]), 4
                ),
                "last_error": self._last_error,
                "cache_enabled": self.config.enable_cache
            }
        }
    
    async def clear_cache(self):
        """清除缓存"""
        if self._cache:
            await self._cache.clear()
    
    async def reset_circuit_breaker(self):
        """重置熔断器"""
        await self._circuit_breaker.reset()


# 全局客户端实例（使用类封装避免global语句）
class _KimiClientHolder:
    """客户端实例持有类"""
    instance: Optional[KimiAgentClient] = None


def get_kimi_client() -> KimiAgentClient:
    """获取全局Kimi客户端实例"""
    if _KimiClientHolder.instance is None:
        _KimiClientHolder.instance = KimiAgentClient()
    return _KimiClientHolder.instance
