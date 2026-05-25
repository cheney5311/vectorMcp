"""
模型路由 - 智能模型选择与负载均衡

功能：
1. 多模型管理
2. 智能路由选择
3. 负载均衡
4. 故障转移
5. 降级策略
6. 模型评分与动态调整
7. 监控集成
8. 持久化支持
"""

import asyncio
import hashlib
import json
import logging
import os
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict

# 监控集成
try:
    from common.monitoring import MonitoringManager, get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    MonitoringManager = None  # type: ignore

logger = logging.getLogger(__name__)


# ========== 配置类 ==========

@dataclass
class RouterConfig:
    """路由器配置"""
    # 基础配置
    default_strategy: str = "weighted"
    enable_circuit_breaker: bool = True
    enable_health_check: bool = True
    
    # 熔断器配置
    circuit_breaker_threshold: int = 5
    circuit_breaker_recovery_timeout: float = 30.0
    circuit_breaker_half_open_max_calls: int = 3
    
    # 重试配置
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_exponential_base: float = 2.0
    
    # 健康检查配置
    health_check_interval: float = 30.0
    health_check_timeout: float = 5.0
    unhealthy_threshold: int = 3
    healthy_threshold: int = 2
    
    # 负载均衡配置
    load_balance_window: int = 60  # 秒
    max_load_factor: float = 0.9
    
    # 模型评分配置
    enable_scoring: bool = True
    score_latency_weight: float = 0.3
    score_success_weight: float = 0.4
    score_cost_weight: float = 0.2
    score_load_weight: float = 0.1
    
    # 监控配置
    enable_monitoring: bool = True
    metrics_prefix: str = "model_router"
    
    # 持久化配置
    enable_persistence: bool = False
    persistence_path: str = "./data/router_state.json"
    auto_save_interval: float = 60.0  # 秒


# ========== 路由策略 ==========

class RoutingStrategy(str, Enum):
    """路由策略"""
    RANDOM = "random"               # 随机选择
    ROUND_ROBIN = "round_robin"     # 轮询
    WEIGHTED = "weighted"           # 加权（考虑权重+成功率+负载）
    LATENCY = "latency"             # 最低延迟
    COST = "cost"                   # 最低成本
    CAPABILITY = "capability"       # 能力匹配
    ADAPTIVE = "adaptive"           # 自适应（综合评分）
    LEAST_CONNECTIONS = "least_connections"  # 最少连接
    PRIORITY = "priority"           # 优先级
    HASH = "hash"                   # 一致性哈希


class ModelStatus(str, Enum):
    """模型状态"""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"
    STARTING = "starting"
    STOPPING = "stopping"


class ModelProvider(str, Enum):
    """模型提供商"""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    KIMI = "kimi"
    AZURE = "azure"
    GOOGLE = "google"
    LOCAL = "local"
    CUSTOM = "custom"


class HealthCheckResult(str, Enum):
    """健康检查结果"""
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"
    TIMEOUT = "timeout"
    ERROR = "error"


# ========== 模型配置 ==========

@dataclass
class ModelConfig:
    """模型配置"""
    model_id: str
    provider: str  # openai, anthropic, kimi, etc.
    model_name: str
    
    # 性能参数
    weight: float = 1.0
    max_tokens: int = 4096
    timeout: float = 60.0
    
    # 成本参数（每1000 token）
    input_cost: float = 0.0
    output_cost: float = 0.0
    
    # 能力标签
    capabilities: list[str] = field(default_factory=list)
    
    # 限制
    rate_limit: int = 100  # 每分钟请求数
    concurrent_limit: int = 10
    
    # 状态
    status: ModelStatus = ModelStatus.HEALTHY
    priority: int = 1  # 优先级，数字越小优先级越高
    
    # 统计
    total_requests: int = 0
    failed_requests: int = 0
    total_latency: float = 0.0
    
    # 增强统计
    successful_requests: int = 0
    timeout_requests: int = 0
    rate_limited_requests: int = 0
    last_request_time: Optional[float] = None
    last_success_time: Optional[float] = None
    last_failure_time: Optional[float] = None
    consecutive_failures: int = 0
    consecutive_successes: int = 0
    
    # 滑动窗口统计（最近N秒）
    window_requests: list[tuple[float, bool, float]] = field(default_factory=list)  # (timestamp, success, latency)
    window_size: int = 60  # 秒
    
    # 元数据
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # 健康检查
    health_check_url: Optional[str] = None
    health_check_func: Optional[Callable] = None
    last_health_check: Optional[datetime] = None
    health_check_failures: int = 0
    health_check_successes: int = 0
    
    @property
    def avg_latency(self) -> float:
        """平均延迟"""
        if self.total_requests == 0:
            return 0.0
        return self.total_latency / self.total_requests
    
    @property
    def success_rate(self) -> float:
        """成功率"""
        if self.total_requests == 0:
            return 1.0
        return 1 - (self.failed_requests / self.total_requests)
    
    @property
    def window_avg_latency(self) -> float:
        """滑动窗口平均延迟"""
        self._cleanup_window()
        if not self.window_requests:
            return self.avg_latency
        return sum(r[2] for r in self.window_requests) / len(self.window_requests)
    
    @property
    def window_success_rate(self) -> float:
        """滑动窗口成功率"""
        self._cleanup_window()
        if not self.window_requests:
            return self.success_rate
        successes = sum(1 for r in self.window_requests if r[1])
        return successes / len(self.window_requests)
    
    @property
    def requests_per_minute(self) -> float:
        """每分钟请求数"""
        self._cleanup_window()
        if not self.window_requests:
            return 0.0
        duration = time.time() - self.window_requests[0][0]
        if duration <= 0:
            return 0.0
        return len(self.window_requests) / (duration / 60)
    
    @property
    def is_rate_limited(self) -> bool:
        """是否触发速率限制"""
        return self.requests_per_minute >= self.rate_limit
    
    def _cleanup_window(self):
        """清理过期的窗口数据"""
        cutoff = time.time() - self.window_size
        self.window_requests = [
            r for r in self.window_requests if r[0] >= cutoff
        ]
    
    def record_request(self, latency: float, success: bool):
        """记录请求"""
        now = time.time()
        self.total_requests += 1
        self.total_latency += latency
        self.last_request_time = now
        self.updated_at = datetime.now()
        
        # 记录滑动窗口
        self.window_requests.append((now, success, latency))
        self._cleanup_window()
        
        if success:
            self.successful_requests += 1
            self.last_success_time = now
            self.consecutive_successes += 1
            self.consecutive_failures = 0
        else:
            self.failed_requests += 1
            self.last_failure_time = now
            self.consecutive_failures += 1
            self.consecutive_successes = 0
    
    def record_timeout(self):
        """记录超时"""
        self.timeout_requests += 1
        self.record_request(self.timeout, False)
    
    def record_rate_limit(self):
        """记录速率限制"""
        self.rate_limited_requests += 1
    
    def record_health_check(self, healthy: bool):
        """记录健康检查结果"""
        self.last_health_check = datetime.now()
        if healthy:
            self.health_check_successes += 1
            self.health_check_failures = 0
        else:
            self.health_check_failures += 1
            self.health_check_successes = 0
    
    def calculate_score(
        self,
        latency_weight: float = 0.3,
        success_weight: float = 0.4,
        cost_weight: float = 0.2,
        load_weight: float = 0.1,
        current_load: int = 0
    ) -> float:
        """
        计算模型综合评分 (0-1，越高越好)
        """
        # 延迟评分（越低越好）
        max_latency = 10.0  # 假设最大延迟10秒
        latency_score = max(0, 1 - (self.window_avg_latency / max_latency))
        
        # 成功率评分
        success_score = self.window_success_rate
        
        # 成本评分（越低越好）
        max_cost = 0.1  # 假设最大成本每1000 token 0.1美元
        total_cost = self.input_cost + self.output_cost
        cost_score = max(0, 1 - (total_cost / max_cost)) if max_cost > 0 else 1.0
        
        # 负载评分（越低越好）
        load_score = max(0, 1 - (current_load / self.concurrent_limit))
        
        # 综合评分
        score = (
            latency_weight * latency_score +
            success_weight * success_score +
            cost_weight * cost_score +
            load_weight * load_score
        )
        
        # 状态惩罚
        if self.status == ModelStatus.DEGRADED:
            score *= 0.7
        elif self.status == ModelStatus.UNHEALTHY:
            score *= 0.1
        
        return max(0, min(1, score))
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "model_name": self.model_name,
            "weight": self.weight,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout,
            "input_cost": self.input_cost,
            "output_cost": self.output_cost,
            "capabilities": self.capabilities,
            "rate_limit": self.rate_limit,
            "concurrent_limit": self.concurrent_limit,
            "status": self.status.value,
            "priority": self.priority,
            "total_requests": self.total_requests,
            "failed_requests": self.failed_requests,
            "successful_requests": self.successful_requests,
            "timeout_requests": self.timeout_requests,
            "avg_latency": self.avg_latency,
            "success_rate": self.success_rate,
            "tags": self.tags,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ModelConfig":
        """从字典创建"""
        # 处理状态
        status = data.get("status", "healthy")
        if isinstance(status, str):
            status = ModelStatus(status)
        
        return cls(
            model_id=data["model_id"],
            provider=data.get("provider", "custom"),
            model_name=data.get("model_name", data["model_id"]),
            weight=data.get("weight", 1.0),
            max_tokens=data.get("max_tokens", 4096),
            timeout=data.get("timeout", 60.0),
            input_cost=data.get("input_cost", 0.0),
            output_cost=data.get("output_cost", 0.0),
            capabilities=data.get("capabilities", []),
            rate_limit=data.get("rate_limit", 100),
            concurrent_limit=data.get("concurrent_limit", 10),
            status=status,
            priority=data.get("priority", 1),
            total_requests=data.get("total_requests", 0),
            failed_requests=data.get("failed_requests", 0),
            successful_requests=data.get("successful_requests", 0),
            timeout_requests=data.get("timeout_requests", 0),
            tags=data.get("tags", []),
        )


class ModelMetrics(BaseModel):
    """模型指标"""
    model_config = ConfigDict(protected_namespaces=())  # 允许 model_ 前缀字段

    model_id: str
    provider: str
    model_name: str = ""
    status: ModelStatus
    total_requests: int = 0
    failed_requests: int = 0
    successful_requests: int = 0
    timeout_requests: int = 0
    rate_limited_requests: int = 0
    avg_latency: float = 0.0
    window_avg_latency: float = 0.0
    success_rate: float = 1.0
    window_success_rate: float = 1.0
    current_load: int = 0
    requests_per_minute: float = 0.0
    score: float = 1.0
    circuit_state: str = "closed"
    last_request_time: Optional[datetime] = None
    last_health_check: Optional[datetime] = None


@dataclass
class RouteResult:
    """路由结果"""
    model: ModelConfig
    strategy_used: RoutingStrategy
    selection_reason: str
    score: float = 1.0
    alternatives: list[str] = field(default_factory=list)  # 备选模型ID
    trace_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)


# ========== 熔断器 ==========

class CircuitState(str, Enum):
    """熔断器状态"""
    CLOSED = "closed"      # 正常
    OPEN = "open"          # 熔断
    HALF_OPEN = "half_open"  # 半开


@dataclass
class CircuitBreaker:
    """熔断器"""
    model_id: str
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_max_calls: int = 3
    
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[float] = None
    half_open_calls: int = 0
    
    # 增强统计
    total_open_count: int = 0
    total_half_open_count: int = 0
    total_close_count: int = 0
    last_state_change: Optional[float] = None
    state_durations: dict[str, float] = field(default_factory=dict)  # 各状态累计时间
    
    # 回调
    on_open: Optional[Callable[[str], None]] = None
    on_close: Optional[Callable[[str], None]] = None
    on_half_open: Optional[Callable[[str], None]] = None
    
    def record_success(self):
        """记录成功"""
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.half_open_max_calls:
                self._close()
        else:
            self.failure_count = 0
    
    def record_failure(self):
        """记录失败"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.state == CircuitState.HALF_OPEN:
            self._open()
        elif self.failure_count >= self.failure_threshold:
            self._open()
    
    def can_execute(self) -> bool:
        """是否可以执行"""
        if self.state == CircuitState.CLOSED:
            return True
        
        if self.state == CircuitState.OPEN:
            # 检查是否可以进入半开状态
            if self.last_failure_time:
                elapsed = time.time() - self.last_failure_time
                if elapsed >= self.recovery_timeout:
                    self._half_open()
                    return True
            return False
        
        if self.state == CircuitState.HALF_OPEN:
            self.half_open_calls += 1
            return self.half_open_calls <= self.half_open_max_calls
        
        return False
    
    def _record_state_duration(self):
        """记录状态持续时间"""
        if self.last_state_change:
            duration = time.time() - self.last_state_change
            state_key = self.state.value
            self.state_durations[state_key] = self.state_durations.get(state_key, 0) + duration
        self.last_state_change = time.time()
    
    def _open(self):
        """打开熔断器"""
        self._record_state_duration()
        self.state = CircuitState.OPEN
        self.total_open_count += 1
        logger.warning("Circuit breaker opened for model: %s", self.model_id)
        if self.on_open:
            try:
                self.on_open(self.model_id)
            except Exception as e:
                logger.error("Circuit breaker on_open callback error: %s", e)
    
    def _half_open(self):
        """进入半开状态"""
        self._record_state_duration()
        self.state = CircuitState.HALF_OPEN
        self.half_open_calls = 0
        self.success_count = 0
        self.total_half_open_count += 1
        logger.info("Circuit breaker half-open for model: %s", self.model_id)
        if self.on_half_open:
            try:
                self.on_half_open(self.model_id)
            except Exception as e:
                logger.error("Circuit breaker on_half_open callback error: %s", e)
    
    def _close(self):
        """关闭熔断器"""
        self._record_state_duration()
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.total_close_count += 1
        logger.info("Circuit breaker closed for model: %s", self.model_id)
        if self.on_close:
            try:
                self.on_close(self.model_id)
            except Exception as e:
                logger.error("Circuit breaker on_close callback error: %s", e)
    
    def force_open(self):
        """强制打开熔断器"""
        if self.state != CircuitState.OPEN:
            self._open()
    
    def force_close(self):
        """强制关闭熔断器"""
        if self.state != CircuitState.CLOSED:
            self._close()
    
    def reset(self):
        """重置熔断器"""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.half_open_calls = 0
        self.last_failure_time = None
        logger.info("Circuit breaker reset for model: %s", self.model_id)
    
    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "model_id": self.model_id,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "half_open_calls": self.half_open_calls,
            "total_open_count": self.total_open_count,
            "total_half_open_count": self.total_half_open_count,
            "total_close_count": self.total_close_count,
            "state_durations": self.state_durations,
        }


# ========== 一致性哈希 ==========

class ConsistentHash:
    """一致性哈希环"""
    
    def __init__(self, replicas: int = 100):
        self._replicas = replicas
        self._ring: dict[int, str] = {}  # hash -> model_id
        self._sorted_keys: list[int] = []
    
    def add_node(self, model_id: str):
        """添加节点"""
        for i in range(self._replicas):
            key = f"{model_id}:{i}"
            hash_val = self._hash(key)
            self._ring[hash_val] = model_id
            self._sorted_keys.append(hash_val)
        self._sorted_keys.sort()
    
    def remove_node(self, model_id: str):
        """移除节点"""
        for i in range(self._replicas):
            key = f"{model_id}:{i}"
            hash_val = self._hash(key)
            if hash_val in self._ring:
                del self._ring[hash_val]
                self._sorted_keys.remove(hash_val)
    
    def get_node(self, key: str) -> Optional[str]:
        """获取节点"""
        if not self._ring:
            return None
        
        hash_val = self._hash(key)
        
        # 二分查找
        left, right = 0, len(self._sorted_keys)
        while left < right:
            mid = (left + right) // 2
            if self._sorted_keys[mid] < hash_val:
                left = mid + 1
            else:
                right = mid
        
        # 环形查找
        if left == len(self._sorted_keys):
            left = 0
        
        return self._ring[self._sorted_keys[left]]
    
    def _hash(self, key: str) -> int:
        """计算哈希值"""
        return int(hashlib.md5(key.encode()).hexdigest(), 16)


# ========== 健康检查器 ==========

@dataclass
class ModelHealthChecker:
    """模型健康检查器"""
    check_interval: float = 30.0
    check_timeout: float = 5.0
    unhealthy_threshold: int = 3
    healthy_threshold: int = 2
    
    _check_results: dict[str, list[bool]] = field(default_factory=dict)
    _running: bool = False
    _task: Optional[asyncio.Task] = None
    
    async def start(
        self,
        models: dict[str, ModelConfig],
        on_status_change: Optional[Callable[[str, ModelStatus], None]] = None
    ):
        """启动健康检查"""
        if self._running:
            return
        
        self._running = True
        self._task = asyncio.create_task(
            self._check_loop(models, on_status_change)
        )
        logger.info("Model health checker started")
    
    async def stop(self):
        """停止健康检查"""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Model health checker stopped")
    
    async def _check_loop(
        self,
        models: dict[str, ModelConfig],
        on_status_change: Optional[Callable[[str, ModelStatus], None]]
    ):
        """健康检查循环"""
        while self._running:
            for model_id, model in list(models.items()):
                try:
                    result = await self._check_model(model)
                    self._record_result(model_id, result)
                    
                    # 更新状态
                    new_status = self._evaluate_status(model_id)
                    if new_status != model.status:
                        old_status = model.status
                        model.status = new_status
                        logger.info(
                            "Model %s status changed: %s -> %s",
                            model_id, old_status.value, new_status.value
                        )
                        if on_status_change:
                            on_status_change(model_id, new_status)
                    
                    model.record_health_check(result)
                    
                except Exception as e:
                    logger.error("Health check error for model %s: %s", model_id, e)
                    self._record_result(model_id, False)
            
            await asyncio.sleep(self.check_interval)
    
    async def _check_model(self, model: ModelConfig) -> bool:
        """检查单个模型"""
        # 如果有自定义检查函数
        if model.health_check_func:
            try:
                result = model.health_check_func()
                if asyncio.iscoroutine(result):
                    result = await asyncio.wait_for(result, timeout=self.check_timeout)
                return bool(result)
            except asyncio.TimeoutError:
                logger.warning("Health check timeout for model: %s", model.model_id)
                return False
            except Exception as e:
                logger.warning("Health check error for model %s: %s", model.model_id, e)
                return False
        
        # 默认检查：基于统计判断
        # 如果连续失败次数过多，视为不健康
        if model.consecutive_failures >= self.unhealthy_threshold:
            return False
        
        # 如果最近的成功率太低，视为降级
        if model.window_success_rate < 0.5:
            return False
        
        return True
    
    def _record_result(self, model_id: str, result: bool):
        """记录检查结果"""
        if model_id not in self._check_results:
            self._check_results[model_id] = []
        
        self._check_results[model_id].append(result)
        
        # 只保留最近的结果
        max_results = max(self.unhealthy_threshold, self.healthy_threshold) + 1
        self._check_results[model_id] = self._check_results[model_id][-max_results:]
    
    def _evaluate_status(self, model_id: str) -> ModelStatus:
        """评估模型状态"""
        results = self._check_results.get(model_id, [])
        
        if not results:
            return ModelStatus.UNKNOWN
        
        recent_failures = sum(1 for r in results[-self.unhealthy_threshold:] if not r)
        recent_successes = sum(1 for r in results[-self.healthy_threshold:] if r)
        
        if recent_failures >= self.unhealthy_threshold:
            return ModelStatus.UNHEALTHY
        elif recent_successes >= self.healthy_threshold:
            return ModelStatus.HEALTHY
        else:
            return ModelStatus.DEGRADED
    
    def check_now(self, model_id: str) -> bool:
        """立即检查（同步）"""
        results = self._check_results.get(model_id, [])
        if not results:
            return True
        return results[-1] if results else True


# ========== 模型路由器 ==========

class ModelRouter:
    """
    模型路由器
    
    管理多个模型，实现智能路由和负载均衡
    
    特性：
    - 多种路由策略（随机、轮询、加权、自适应等）
    - 熔断器模式
    - 健康检查
    - 一致性哈希
    - 监控集成
    - 持久化支持
    """
    
    def __init__(
        self,
        config: Optional[RouterConfig] = None,
        monitoring: Optional["MonitoringManager"] = None,
        default_strategy: Optional[RoutingStrategy] = None,
        enable_circuit_breaker: Optional[bool] = None
    ):
        """
        初始化
        
        Args:
            config: 路由器配置
            monitoring: 监控管理器
            default_strategy: 默认路由策略（优先使用 config）
            enable_circuit_breaker: 是否启用熔断器（优先使用 config）
        """
        self._config = config or RouterConfig()
        
        # 兼容旧参数
        if default_strategy is not None:
            self._config.default_strategy = default_strategy.value
        if enable_circuit_breaker is not None:
            self._config.enable_circuit_breaker = enable_circuit_breaker
        
        self._default_strategy = RoutingStrategy(self._config.default_strategy)
        self._enable_circuit_breaker = self._config.enable_circuit_breaker
        
        # 模型管理
        self._models: dict[str, ModelConfig] = {}
        self._circuit_breakers: dict[str, CircuitBreaker] = {}
        self._current_loads: dict[str, int] = {}
        self._round_robin_index = 0
        
        # 一致性哈希
        self._consistent_hash = ConsistentHash()
        
        # 健康检查器
        self._health_checker: Optional[ModelHealthChecker] = None
        if self._config.enable_health_check:
            self._health_checker = ModelHealthChecker(
                check_interval=self._config.health_check_interval,
                check_timeout=self._config.health_check_timeout,
                unhealthy_threshold=self._config.unhealthy_threshold,
                healthy_threshold=self._config.healthy_threshold
            )
        
        # 监控
        self._monitoring = monitoring
        if self._monitoring is None and self._config.enable_monitoring and MONITORING_AVAILABLE:
            self._monitoring = get_monitoring()
        
        # 锁
        self._lock = asyncio.Lock()
        
        # 后台任务
        self._running = False
        self._auto_save_task: Optional[asyncio.Task] = None
        
        # 统计
        self._total_routes = 0
        self._successful_routes = 0
        self._failed_routes = 0
        self._route_latencies: list[float] = []
        self._strategy_usage: dict[str, int] = {}
        
        logger.info(
            "Model router initialized with strategy: %s, circuit_breaker: %s",
            self._default_strategy.value, self._enable_circuit_breaker
        )
    
    async def start(self):
        """启动路由器"""
        if self._running:
            return
        
        self._running = True
        
        # 加载持久化状态
        if self._config.enable_persistence:
            await self._load_state()
        
        # 启动健康检查
        if self._health_checker:
            await self._health_checker.start(
                self._models,
                on_status_change=self._on_model_status_change
            )
        
        # 启动自动保存
        if self._config.enable_persistence and self._config.auto_save_interval > 0:
            self._auto_save_task = asyncio.create_task(self._auto_save_loop())
        
        logger.info("Model router started")
    
    async def stop(self):
        """停止路由器"""
        if not self._running:
            return
        
        self._running = False
        
        # 停止健康检查
        if self._health_checker:
            await self._health_checker.stop()
        
        # 停止自动保存
        if self._auto_save_task:
            self._auto_save_task.cancel()
            try:
                await self._auto_save_task
            except asyncio.CancelledError:
                pass
        
        # 保存状态
        if self._config.enable_persistence:
            await self._save_state()
        
        logger.info("Model router stopped")
    
    def _on_model_status_change(self, model_id: str, new_status: ModelStatus):
        """模型状态变更回调"""
        if self._monitoring:
            asyncio.create_task(
                self._monitoring.metrics.gauge_set(
                    f"{self._config.metrics_prefix}_model_status",
                    1 if new_status == ModelStatus.HEALTHY else 0,
                    labels={"model_id": model_id, "status": new_status.value}
                )
            )
    
    def register_model(self, config: ModelConfig):
        """注册模型"""
        self._models[config.model_id] = config
        self._current_loads[config.model_id] = 0
        
        # 熔断器
        if self._enable_circuit_breaker:
            self._circuit_breakers[config.model_id] = CircuitBreaker(
                model_id=config.model_id,
                failure_threshold=self._config.circuit_breaker_threshold,
                recovery_timeout=self._config.circuit_breaker_recovery_timeout,
                half_open_max_calls=self._config.circuit_breaker_half_open_max_calls
            )
        
        # 一致性哈希
        self._consistent_hash.add_node(config.model_id)
        
        # 监控
        if self._monitoring:
            asyncio.create_task(
                self._monitoring.metrics.gauge_set(
                    f"{self._config.metrics_prefix}_models_total",
                    len(self._models)
                )
            )
        
        logger.info(
            "Registered model: %s (%s/%s) priority=%d",
            config.model_id, config.provider, config.model_name, config.priority
        )
    
    def register_models(self, configs: list[ModelConfig]):
        """批量注册模型"""
        for config in configs:
            self.register_model(config)
    
    def unregister_model(self, model_id: str):
        """注销模型"""
        if model_id in self._models:
            del self._models[model_id]
            self._current_loads.pop(model_id, None)
            self._circuit_breakers.pop(model_id, None)
            self._consistent_hash.remove_node(model_id)
            
            # 监控
            if self._monitoring:
                asyncio.create_task(
                    self._monitoring.metrics.gauge_set(
                        f"{self._config.metrics_prefix}_models_total",
                        len(self._models)
                    )
                )
            
            logger.info("Unregistered model: %s", model_id)
    
    def get_model(self, model_id: str) -> Optional[ModelConfig]:
        """获取模型配置"""
        return self._models.get(model_id)
    
    async def select_model(
        self,
        strategy: Optional[RoutingStrategy] = None,
        required_capabilities: Optional[list[str]] = None,
        exclude_models: Optional[list[str]] = None,
        prefer_provider: Optional[str] = None,
        hash_key: Optional[str] = None,  # 用于一致性哈希
        min_score: float = 0.0,  # 最低评分要求
        tags: Optional[list[str]] = None  # 标签过滤
    ) -> Optional[RouteResult]:
        """
        选择模型
        
        Args:
            strategy: 路由策略
            required_capabilities: 必需能力
            exclude_models: 排除的模型
            prefer_provider: 优先提供商
            hash_key: 一致性哈希键
            min_score: 最低评分要求
            tags: 标签过滤
        
        Returns:
            路由结果（包含模型和选择信息）
        """
        start_time = time.time()
        strategy = strategy or self._default_strategy
        trace_id = None
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"router.select_model.{strategy.value}")
            trace_id = span.trace_id
        
        try:
            # 获取可用模型
            available = self._get_available_models(
                required_capabilities,
                exclude_models,
                prefer_provider,
                min_score,
                tags
            )
            
            if not available:
                logger.warning("No available models found")
                self._failed_routes += 1
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        f"{self._config.metrics_prefix}_route_failures_total",
                        labels={"strategy": strategy.value, "reason": "no_available_models"}
                    )
                return None
            
            # 根据策略选择
            selected: Optional[ModelConfig] = None
            selection_reason = ""
            
            if strategy == RoutingStrategy.RANDOM:
                selected = random.choice(available)
                selection_reason = "Random selection"
            
            elif strategy == RoutingStrategy.ROUND_ROBIN:
                async with self._lock:
                    self._round_robin_index = (self._round_robin_index + 1) % len(available)
                    selected = available[self._round_robin_index]
                selection_reason = f"Round robin index: {self._round_robin_index}"
            
            elif strategy == RoutingStrategy.WEIGHTED:
                selected = self._weighted_select(available)
                selection_reason = f"Weighted selection (weight: {selected.weight if selected else 0})"
            
            elif strategy == RoutingStrategy.LATENCY:
                selected = min(available, key=lambda m: m.window_avg_latency)
                selection_reason = f"Lowest latency: {selected.window_avg_latency:.3f}s"
            
            elif strategy == RoutingStrategy.COST:
                selected = min(available, key=lambda m: m.input_cost + m.output_cost)
                selection_reason = f"Lowest cost: ${selected.input_cost + selected.output_cost:.4f}/1K tokens"
            
            elif strategy == RoutingStrategy.CAPABILITY:
                if required_capabilities:
                    selected = max(
                        available,
                        key=lambda m: len(set(m.capabilities) & set(required_capabilities))
                    )
                    matched = len(set(selected.capabilities) & set(required_capabilities))
                    selection_reason = f"Capability match: {matched}/{len(required_capabilities)}"
                else:
                    selected = available[0]
                    selection_reason = "First available (no capabilities required)"
            
            elif strategy == RoutingStrategy.ADAPTIVE:
                selected = self._adaptive_select(available)
                score = selected.calculate_score(
                    latency_weight=self._config.score_latency_weight,
                    success_weight=self._config.score_success_weight,
                    cost_weight=self._config.score_cost_weight,
                    load_weight=self._config.score_load_weight,
                    current_load=self._current_loads.get(selected.model_id, 0)
                ) if selected else 0
                selection_reason = f"Adaptive selection (score: {score:.3f})"
            
            elif strategy == RoutingStrategy.LEAST_CONNECTIONS:
                selected = min(
                    available,
                    key=lambda m: self._current_loads.get(m.model_id, 0)
                )
                selection_reason = f"Least connections: {self._current_loads.get(selected.model_id, 0)}"
            
            elif strategy == RoutingStrategy.PRIORITY:
                selected = min(available, key=lambda m: m.priority)
                selection_reason = f"Highest priority: {selected.priority}"
            
            elif strategy == RoutingStrategy.HASH:
                if hash_key:
                    model_id = self._consistent_hash.get_node(hash_key)
                    if model_id:
                        selected = self._models.get(model_id)
                        if selected and selected not in available:
                            selected = None
                    selection_reason = f"Consistent hash for key: {hash_key[:20]}..."
                if not selected:
                    selected = available[0]
                    selection_reason = "Fallback (hash key not provided or model unavailable)"
            
            else:
                selected = available[0]
                selection_reason = "Default selection"
            
            if not selected:
                self._failed_routes += 1
                return None
            
            # 计算评分
            score = selected.calculate_score(
                latency_weight=self._config.score_latency_weight,
                success_weight=self._config.score_success_weight,
                cost_weight=self._config.score_cost_weight,
                load_weight=self._config.score_load_weight,
                current_load=self._current_loads.get(selected.model_id, 0)
            )
            
            # 备选模型
            alternatives = [
                m.model_id for m in available
                if m.model_id != selected.model_id
            ][:3]
            
            # 统计
            self._total_routes += 1
            self._successful_routes += 1
            self._strategy_usage[strategy.value] = self._strategy_usage.get(strategy.value, 0) + 1
            
            latency = time.time() - start_time
            self._route_latencies.append(latency)
            if len(self._route_latencies) > 1000:
                self._route_latencies = self._route_latencies[-1000:]
            
            # 监控
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"{self._config.metrics_prefix}_routes_total",
                    labels={"strategy": strategy.value, "model_id": selected.model_id}
                )
                await self._monitoring.metrics.histogram_observe(
                    f"{self._config.metrics_prefix}_route_duration_seconds",
                    latency,
                    labels={"strategy": strategy.value}
                )
            
            result = RouteResult(
                model=selected,
                strategy_used=strategy,
                selection_reason=selection_reason,
                score=score,
                alternatives=alternatives,
                trace_id=trace_id
            )
            
            logger.debug(
                "Selected model: %s (strategy=%s, score=%.3f, reason=%s)",
                selected.model_id, strategy.value, score, selection_reason
            )
            
            return result
            
        except Exception as e:
            self._failed_routes += 1
            logger.error("Model selection error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"{self._config.metrics_prefix}_route_errors_total",
                    labels={"strategy": strategy.value, "error": type(e).__name__}
                )
            raise
        
        finally:
            if span and self._monitoring:
                await self._monitoring.tracer.finish_span(span)
    
    def _adaptive_select(self, models: list[ModelConfig]) -> ModelConfig:
        """自适应选择（基于综合评分）"""
        scored_models = []
        for model in models:
            score = model.calculate_score(
                latency_weight=self._config.score_latency_weight,
                success_weight=self._config.score_success_weight,
                cost_weight=self._config.score_cost_weight,
                load_weight=self._config.score_load_weight,
                current_load=self._current_loads.get(model.model_id, 0)
            )
            scored_models.append((model, score))
        
        # 按评分排序
        scored_models.sort(key=lambda x: x[1], reverse=True)
        
        # 使用 Softmax 加权随机选择（避免总是选最高分）
        if len(scored_models) == 1:
            return scored_models[0][0]
        
        # 取前几个高分模型进行加权随机
        top_models = scored_models[:min(3, len(scored_models))]
        total_score = sum(s for _, s in top_models)
        
        if total_score <= 0:
            return scored_models[0][0]
        
        r = random.uniform(0, total_score)
        cumulative = 0
        for model, score in top_models:
            cumulative += score
            if r <= cumulative:
                return model
        
        return scored_models[0][0]
    
    def _get_available_models(
        self,
        required_capabilities: Optional[list[str]],
        exclude_models: Optional[list[str]],
        prefer_provider: Optional[str],
        min_score: float = 0.0,
        tags: Optional[list[str]] = None
    ) -> list[ModelConfig]:
        """获取可用模型"""
        available = []
        
        for model in self._models.values():
            # 检查状态
            if model.status == ModelStatus.UNHEALTHY:
                continue
            
            # 检查熔断器
            if self._enable_circuit_breaker:
                breaker = self._circuit_breakers.get(model.model_id)
                if breaker and not breaker.can_execute():
                    continue
            
            # 检查并发限制
            current_load = self._current_loads.get(model.model_id, 0)
            if current_load >= model.concurrent_limit:
                continue
            
            # 检查速率限制
            if model.is_rate_limited:
                continue
            
            # 检查排除列表
            if exclude_models and model.model_id in exclude_models:
                continue
            
            # 检查必需能力
            if required_capabilities:
                if not all(cap in model.capabilities for cap in required_capabilities):
                    continue
            
            # 检查标签
            if tags:
                if not any(tag in model.tags for tag in tags):
                    continue
            
            # 检查最低评分
            if min_score > 0:
                score = model.calculate_score(
                    latency_weight=self._config.score_latency_weight,
                    success_weight=self._config.score_success_weight,
                    cost_weight=self._config.score_cost_weight,
                    load_weight=self._config.score_load_weight,
                    current_load=current_load
                )
                if score < min_score:
                    continue
            
            available.append(model)
        
        # 优先提供商排序
        if prefer_provider and available:
            available.sort(
                key=lambda m: (0 if m.provider == prefer_provider else 1, m.priority)
            )
        else:
            available.sort(key=lambda m: m.priority)
        
        return available
    
    def _weighted_select(self, models: list[ModelConfig]) -> ModelConfig:
        """加权随机选择"""
        # 计算权重（考虑配置权重、成功率、当前负载）
        weights = []
        for model in models:
            weight = model.weight
            
            # 成功率因子
            weight *= model.window_success_rate
            
            # 负载因子
            current_load = self._current_loads.get(model.model_id, 0)
            load_factor = 1 - (current_load / model.concurrent_limit)
            weight *= max(0.1, load_factor)
            
            # 延迟因子（延迟越低权重越高）
            if model.window_avg_latency > 0:
                latency_factor = 1 / (1 + model.window_avg_latency)
                weight *= latency_factor
            
            # 状态因子
            if model.status == ModelStatus.DEGRADED:
                weight *= 0.5
            
            weights.append(max(0.01, weight))
        
        # 加权随机选择
        total = sum(weights)
        r = random.uniform(0, total)
        cumulative = 0
        
        for model, weight in zip(models, weights):
            cumulative += weight
            if r <= cumulative:
                return model
        
        return models[-1]
    
    async def execute_with_model(
        self,
        func: Callable,
        *args,
        model: Optional[ModelConfig] = None,
        strategy: Optional[RoutingStrategy] = None,
        fallback_models: Optional[list[str]] = None,
        max_retries: Optional[int] = None,
        retry_delay: Optional[float] = None,
        timeout: Optional[float] = None,
        on_retry: Optional[Callable[[int, Exception, str], None]] = None,
        on_fallback: Optional[Callable[[str, str], None]] = None,
        **kwargs
    ) -> Any:
        """
        使用模型执行
        
        支持自动故障转移、重试和超时控制
        
        Args:
            func: 执行函数，签名为 func(model, *args, **kwargs)
            model: 指定模型（可选）
            strategy: 路由策略
            fallback_models: 指定的降级模型列表
            max_retries: 最大重试次数
            retry_delay: 重试延迟
            timeout: 超时时间
            on_retry: 重试回调 (retry_count, error, model_id)
            on_fallback: 降级回调 (from_model_id, to_model_id)
        
        Returns:
            执行结果
        """
        max_retries = max_retries if max_retries is not None else self._config.max_retries
        retry_delay = retry_delay if retry_delay is not None else self._config.retry_delay
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("router.execute_with_model")
        
        try:
            # 选择初始模型
            route_result = None
            if model is None:
                route_result = await self.select_model(strategy=strategy)
                if route_result:
                    model = route_result.model
            
            if model is None:
                raise RuntimeError("No available model")
            
            tried_models: list[str] = []
            last_error: Optional[Exception] = None
            retry_count = 0
            
            while model:
                tried_models.append(model.model_id)
                
                # 更新负载
                async with self._lock:
                    self._current_loads[model.model_id] = \
                        self._current_loads.get(model.model_id, 0) + 1
                
                start_time = time.time()
                current_model_id = model.model_id
                
                try:
                    # 超时控制
                    actual_timeout = timeout or model.timeout
                    
                    if actual_timeout:
                        result = await asyncio.wait_for(
                            func(model, *args, **kwargs),
                            timeout=actual_timeout
                        )
                    else:
                        result = await func(model, *args, **kwargs)
                    
                    latency = time.time() - start_time
                    model.record_request(latency, True)
                    
                    if self._enable_circuit_breaker:
                        self._circuit_breakers[model.model_id].record_success()
                    
                    # 监控
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"{self._config.metrics_prefix}_executions_total",
                            labels={"model_id": model.model_id, "status": "success"}
                        )
                        await self._monitoring.metrics.histogram_observe(
                            f"{self._config.metrics_prefix}_execution_duration_seconds",
                            latency,
                            labels={"model_id": model.model_id}
                        )
                    
                    return result
                    
                except asyncio.TimeoutError as e:
                    latency = time.time() - start_time
                    model.record_timeout()
                    last_error = e
                    
                    if self._enable_circuit_breaker:
                        self._circuit_breakers[model.model_id].record_failure()
                    
                    logger.warning(
                        "Model %s timeout after %.2fs",
                        model.model_id, latency
                    )
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"{self._config.metrics_prefix}_timeouts_total",
                            labels={"model_id": model.model_id}
                        )
                    
                except Exception as e:
                    latency = time.time() - start_time
                    model.record_request(latency, False)
                    last_error = e
                    
                    if self._enable_circuit_breaker:
                        self._circuit_breakers[model.model_id].record_failure()
                    
                    logger.warning("Model %s failed: %s", model.model_id, e)
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"{self._config.metrics_prefix}_executions_total",
                            labels={"model_id": model.model_id, "status": "failure"}
                        )
                
                finally:
                    # 更新负载
                    async with self._lock:
                        self._current_loads[current_model_id] = \
                            max(0, self._current_loads.get(current_model_id, 1) - 1)
                
                # 重试逻辑
                retry_count += 1
                
                if retry_count <= max_retries:
                    # 回调
                    if on_retry:
                        try:
                            on_retry(retry_count, last_error, model.model_id)
                        except Exception as cb_err:
                            logger.error("on_retry callback error: %s", cb_err)
                    
                    # 指数退避
                    delay = retry_delay * (self._config.retry_exponential_base ** (retry_count - 1))
                    await asyncio.sleep(delay)
                    
                    # 监控
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"{self._config.metrics_prefix}_retries_total",
                            labels={"model_id": model.model_id}
                        )
                    
                    continue
                
                # 尝试故障转移
                old_model_id = model.model_id
                
                # 优先使用指定的降级模型
                if fallback_models:
                    for fallback_id in fallback_models:
                        if fallback_id not in tried_models and fallback_id in self._models:
                            fallback_model = self._models[fallback_id]
                            if fallback_model.status != ModelStatus.UNHEALTHY:
                                model = fallback_model
                                break
                    else:
                        model = None
                else:
                    # 自动选择下一个模型
                    route_result = await self.select_model(
                        strategy=strategy,
                        exclude_models=tried_models
                    )
                    model = route_result.model if route_result else None
                
                if model:
                    # 回调
                    if on_fallback:
                        try:
                            on_fallback(old_model_id, model.model_id)
                        except Exception as cb_err:
                            logger.error("on_fallback callback error: %s", cb_err)
                    
                    logger.info(
                        "Fallback from model %s to %s",
                        old_model_id, model.model_id
                    )
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"{self._config.metrics_prefix}_fallbacks_total",
                            labels={"from_model": old_model_id, "to_model": model.model_id}
                        )
                    
                    retry_count = 0  # 重置重试计数
            
            # 所有模型都失败
            error_msg = f"All models failed after trying {tried_models}. Last error: {last_error}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        finally:
            if span and self._monitoring:
                await self._monitoring.tracer.finish_span(span)
    
    @asynccontextmanager
    async def acquire_model(
        self,
        strategy: Optional[RoutingStrategy] = None,
        **select_kwargs
    ):
        """
        上下文管理器：获取并持有模型
        
        使用示例:
            async with router.acquire_model() as model:
                result = await client.chat(model=model.model_name, ...)
        """
        route_result = await self.select_model(strategy=strategy, **select_kwargs)
        
        if not route_result:
            raise RuntimeError("No available model")
        
        model = route_result.model
        
        async with self._lock:
            self._current_loads[model.model_id] = \
                self._current_loads.get(model.model_id, 0) + 1
        
        start_time = time.time()
        success = True
        
        try:
            yield model
        except Exception:
            success = False
            raise
        finally:
            latency = time.time() - start_time
            model.record_request(latency, success)
            
            if self._enable_circuit_breaker:
                if success:
                    self._circuit_breakers[model.model_id].record_success()
                else:
                    self._circuit_breakers[model.model_id].record_failure()
            
            async with self._lock:
                self._current_loads[model.model_id] = \
                    max(0, self._current_loads.get(model.model_id, 1) - 1)
    
    def update_model_status(self, model_id: str, status: ModelStatus):
        """更新模型状态"""
        if model_id in self._models:
            old_status = self._models[model_id].status
            self._models[model_id].status = status
            logger.info("Model %s status updated: %s -> %s", model_id, old_status.value, status.value)
            
            # 监控
            if self._monitoring:
                asyncio.create_task(
                    self._monitoring.metrics.gauge_set(
                        f"{self._config.metrics_prefix}_model_status",
                        1 if status == ModelStatus.HEALTHY else 0,
                        labels={"model_id": model_id, "status": status.value}
                    )
                )
    
    def get_model_metrics(self, model_id: str) -> Optional[ModelMetrics]:
        """获取模型指标"""
        model = self._models.get(model_id)
        if model is None:
            return None
        
        current_load = self._current_loads.get(model_id, 0)
        score = model.calculate_score(
            latency_weight=self._config.score_latency_weight,
            success_weight=self._config.score_success_weight,
            cost_weight=self._config.score_cost_weight,
            load_weight=self._config.score_load_weight,
            current_load=current_load
        )
        
        circuit_state = "closed"
        if model_id in self._circuit_breakers:
            circuit_state = self._circuit_breakers[model_id].state.value
        
        return ModelMetrics(
            model_id=model.model_id,
            provider=model.provider,
            model_name=model.model_name,
            status=model.status,
            total_requests=model.total_requests,
            failed_requests=model.failed_requests,
            successful_requests=model.successful_requests,
            timeout_requests=model.timeout_requests,
            rate_limited_requests=model.rate_limited_requests,
            avg_latency=model.avg_latency,
            window_avg_latency=model.window_avg_latency,
            success_rate=model.success_rate,
            window_success_rate=model.window_success_rate,
            current_load=current_load,
            requests_per_minute=model.requests_per_minute,
            score=score,
            circuit_state=circuit_state,
            last_request_time=datetime.fromtimestamp(model.last_request_time) if model.last_request_time else None,
            last_health_check=model.last_health_check
        )
    
    def get_all_metrics(self) -> list[ModelMetrics]:
        """获取所有模型指标"""
        metrics = []
        for model_id in self._models:
            m = self.get_model_metrics(model_id)
            if m:
                metrics.append(m)
        return metrics
    
    def list_models(self) -> list[ModelConfig]:
        """列出所有模型"""
        return list(self._models.values())
    
    def list_models_by_provider(self, provider: str) -> list[ModelConfig]:
        """按提供商列出模型"""
        return [m for m in self._models.values() if m.provider == provider]
    
    def list_models_by_capability(self, capability: str) -> list[ModelConfig]:
        """按能力列出模型"""
        return [m for m in self._models.values() if capability in m.capabilities]
    
    def get_circuit_breaker(self, model_id: str) -> Optional[CircuitBreaker]:
        """获取熔断器"""
        return self._circuit_breakers.get(model_id)
    
    def reset_circuit_breaker(self, model_id: str):
        """重置熔断器"""
        if model_id in self._circuit_breakers:
            self._circuit_breakers[model_id].reset()
    
    def reset_all_circuit_breakers(self):
        """重置所有熔断器"""
        for breaker in self._circuit_breakers.values():
            breaker.reset()
    
    def reset_model_stats(self, model_id: str):
        """重置模型统计"""
        if model_id in self._models:
            model = self._models[model_id]
            model.total_requests = 0
            model.failed_requests = 0
            model.successful_requests = 0
            model.timeout_requests = 0
            model.rate_limited_requests = 0
            model.total_latency = 0.0
            model.window_requests = []
            model.consecutive_failures = 0
            model.consecutive_successes = 0
            logger.info("Model %s stats reset", model_id)
    
    def reset_all_stats(self):
        """重置所有统计"""
        for model_id in self._models:
            self.reset_model_stats(model_id)
        
        self._total_routes = 0
        self._successful_routes = 0
        self._failed_routes = 0
        self._route_latencies = []
        self._strategy_usage = {}
        logger.info("All router stats reset")
    
    def get_stats(self) -> dict[str, Any]:
        """获取路由器统计"""
        avg_latency = 0.0
        if self._route_latencies:
            avg_latency = sum(self._route_latencies) / len(self._route_latencies)
        
        return {
            "total_routes": self._total_routes,
            "successful_routes": self._successful_routes,
            "failed_routes": self._failed_routes,
            "success_rate": self._successful_routes / self._total_routes if self._total_routes > 0 else 1.0,
            "avg_route_latency": avg_latency,
            "strategy_usage": self._strategy_usage,
            "models_count": len(self._models),
            "healthy_models": sum(1 for m in self._models.values() if m.status == ModelStatus.HEALTHY),
            "degraded_models": sum(1 for m in self._models.values() if m.status == ModelStatus.DEGRADED),
            "unhealthy_models": sum(1 for m in self._models.values() if m.status == ModelStatus.UNHEALTHY),
            "circuit_breakers": {
                model_id: breaker.get_stats()
                for model_id, breaker in self._circuit_breakers.items()
            },
            "config": {
                "default_strategy": self._config.default_strategy,
                "enable_circuit_breaker": self._config.enable_circuit_breaker,
                "enable_health_check": self._config.enable_health_check,
                "enable_scoring": self._config.enable_scoring,
            }
        }
    
    async def health_check(self) -> dict[str, Any]:
        """健康检查"""
        healthy_models = sum(1 for m in self._models.values() if m.status == ModelStatus.HEALTHY)
        total_models = len(self._models)
        
        # 检查熔断器状态
        open_breakers = sum(
            1 for b in self._circuit_breakers.values()
            if b.state == CircuitState.OPEN
        )
        
        # 检查负载
        overloaded_models = sum(
            1 for model_id, model in self._models.items()
            if self._current_loads.get(model_id, 0) >= model.concurrent_limit * self._config.max_load_factor
        )
        
        # 判断整体状态
        if total_models == 0:
            status = "unhealthy"
            issues = ["No models registered"]
        elif healthy_models == 0:
            status = "unhealthy"
            issues = ["All models unhealthy"]
        elif healthy_models < total_models * 0.5:
            status = "degraded"
            issues = [f"Only {healthy_models}/{total_models} models healthy"]
        elif open_breakers > 0:
            status = "degraded"
            issues = [f"{open_breakers} circuit breakers open"]
        elif overloaded_models > 0:
            status = "degraded"
            issues = [f"{overloaded_models} models overloaded"]
        else:
            status = "healthy"
            issues = []
        
        return {
            "status": status,
            "issues": issues,
            "models": {
                "total": total_models,
                "healthy": healthy_models,
                "degraded": sum(1 for m in self._models.values() if m.status == ModelStatus.DEGRADED),
                "unhealthy": sum(1 for m in self._models.values() if m.status == ModelStatus.UNHEALTHY),
            },
            "circuit_breakers": {
                "total": len(self._circuit_breakers),
                "closed": sum(1 for b in self._circuit_breakers.values() if b.state == CircuitState.CLOSED),
                "open": open_breakers,
                "half_open": sum(1 for b in self._circuit_breakers.values() if b.state == CircuitState.HALF_OPEN),
            },
            "load": {
                "overloaded_models": overloaded_models,
                "total_current_load": sum(self._current_loads.values()),
                "total_capacity": sum(m.concurrent_limit for m in self._models.values()),
            },
            "routing": {
                "total_routes": self._total_routes,
                "success_rate": self._successful_routes / self._total_routes if self._total_routes > 0 else 1.0,
            }
        }
    
    # ========== 持久化 ==========
    
    async def _save_state(self):
        """保存状态到文件"""
        if not self._config.enable_persistence:
            return
        
        try:
            state = {
                "models": {
                    model_id: model.to_dict()
                    for model_id, model in self._models.items()
                },
                "stats": {
                    "total_routes": self._total_routes,
                    "successful_routes": self._successful_routes,
                    "failed_routes": self._failed_routes,
                    "strategy_usage": self._strategy_usage,
                },
                "circuit_breakers": {
                    model_id: breaker.get_stats()
                    for model_id, breaker in self._circuit_breakers.items()
                },
                "saved_at": datetime.now().isoformat()
            }
            
            # 确保目录存在
            os.makedirs(os.path.dirname(self._config.persistence_path), exist_ok=True)
            
            with open(self._config.persistence_path, 'w', encoding='utf-8') as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            
            logger.debug("Router state saved to %s", self._config.persistence_path)
            
        except Exception as e:
            logger.error("Failed to save router state: %s", e)
    
    async def _load_state(self):
        """从文件加载状态"""
        if not self._config.enable_persistence:
            return
        
        if not os.path.exists(self._config.persistence_path):
            return
        
        try:
            with open(self._config.persistence_path, 'r', encoding='utf-8') as f:
                state = json.load(f)
            
            # 恢复模型统计（不覆盖配置）
            for model_id, model_data in state.get("models", {}).items():
                if model_id in self._models:
                    model = self._models[model_id]
                    model.total_requests = model_data.get("total_requests", 0)
                    model.failed_requests = model_data.get("failed_requests", 0)
                    model.successful_requests = model_data.get("successful_requests", 0)
                    model.timeout_requests = model_data.get("timeout_requests", 0)
            
            # 恢复路由器统计
            stats = state.get("stats", {})
            self._total_routes = stats.get("total_routes", 0)
            self._successful_routes = stats.get("successful_routes", 0)
            self._failed_routes = stats.get("failed_routes", 0)
            self._strategy_usage = stats.get("strategy_usage", {})
            
            logger.info("Router state loaded from %s", self._config.persistence_path)
            
        except Exception as e:
            logger.error("Failed to load router state: %s", e)
    
    async def _auto_save_loop(self):
        """自动保存循环"""
        while self._running:
            await asyncio.sleep(self._config.auto_save_interval)
            if self._running:
                await self._save_state()


# ========== 全局实例 ==========

_model_router: Optional[ModelRouter] = None


def get_model_router() -> ModelRouter:
    """获取模型路由器"""
    global _model_router  # pylint: disable=global-statement
    if _model_router is None:
        _model_router = ModelRouter()
    return _model_router


def init_model_router(
    config: Optional[RouterConfig] = None,
    monitoring: Optional["MonitoringManager"] = None,
    **kwargs
) -> ModelRouter:
    """初始化模型路由器"""
    global _model_router  # pylint: disable=global-statement
    _model_router = ModelRouter(config=config, monitoring=monitoring, **kwargs)
    return _model_router


async def start_router():
    """启动全局路由器"""
    router = get_model_router()
    await router.start()


async def stop_router():
    """停止全局路由器"""
    router = get_model_router()
    await router.stop()


# ========== 便捷函数 ==========

def register_model(
    model_id: str,
    provider: str,
    model_name: str,
    **kwargs
) -> ModelConfig:
    """注册模型（便捷函数）"""
    config = ModelConfig(
        model_id=model_id,
        provider=provider,
        model_name=model_name,
        **kwargs
    )
    get_model_router().register_model(config)
    return config


def unregister_model(model_id: str):
    """注销模型（便捷函数）"""
    get_model_router().unregister_model(model_id)


async def select_model(
    strategy: Optional[RoutingStrategy] = None,
    **kwargs
) -> Optional[RouteResult]:
    """选择模型（便捷函数）"""
    return await get_model_router().select_model(strategy=strategy, **kwargs)


async def execute_with_model(
    func: Callable,
    *args,
    strategy: Optional[RoutingStrategy] = None,
    **kwargs
) -> Any:
    """使用模型执行（便捷函数）"""
    return await get_model_router().execute_with_model(
        func, *args, strategy=strategy, **kwargs
    )


def get_router_stats() -> dict[str, Any]:
    """获取路由器统计（便捷函数）"""
    return get_model_router().get_stats()


async def router_health_check() -> dict[str, Any]:
    """路由器健康检查（便捷函数）"""
    return await get_model_router().health_check()


# ========== 预定义模型配置 ==========

def create_openai_models() -> list[ModelConfig]:
    """创建 OpenAI 模型配置"""
    return [
        ModelConfig(
            model_id="gpt-4-turbo",
            provider="openai",
            model_name="gpt-4-turbo-preview",
            weight=1.0,
            max_tokens=128000,
            input_cost=0.01,
            output_cost=0.03,
            capabilities=["chat", "function_calling", "vision", "reasoning"],
            priority=1
        ),
        ModelConfig(
            model_id="gpt-4o",
            provider="openai",
            model_name="gpt-4o",
            weight=1.2,
            max_tokens=128000,
            input_cost=0.005,
            output_cost=0.015,
            capabilities=["chat", "function_calling", "vision", "reasoning"],
            priority=1
        ),
        ModelConfig(
            model_id="gpt-4o-mini",
            provider="openai",
            model_name="gpt-4o-mini",
            weight=1.5,
            max_tokens=128000,
            input_cost=0.00015,
            output_cost=0.0006,
            capabilities=["chat", "function_calling"],
            priority=2
        ),
        ModelConfig(
            model_id="gpt-3.5-turbo",
            provider="openai",
            model_name="gpt-3.5-turbo",
            weight=2.0,
            max_tokens=16385,
            input_cost=0.0005,
            output_cost=0.0015,
            capabilities=["chat", "function_calling"],
            priority=3
        ),
    ]


def create_anthropic_models() -> list[ModelConfig]:
    """创建 Anthropic 模型配置"""
    return [
        ModelConfig(
            model_id="claude-3-opus",
            provider="anthropic",
            model_name="claude-3-opus-20240229",
            weight=1.0,
            max_tokens=200000,
            input_cost=0.015,
            output_cost=0.075,
            capabilities=["chat", "function_calling", "vision", "reasoning"],
            priority=1
        ),
        ModelConfig(
            model_id="claude-3-sonnet",
            provider="anthropic",
            model_name="claude-3-sonnet-20240229",
            weight=1.5,
            max_tokens=200000,
            input_cost=0.003,
            output_cost=0.015,
            capabilities=["chat", "function_calling", "vision"],
            priority=2
        ),
        ModelConfig(
            model_id="claude-3-haiku",
            provider="anthropic",
            model_name="claude-3-haiku-20240307",
            weight=2.0,
            max_tokens=200000,
            input_cost=0.00025,
            output_cost=0.00125,
            capabilities=["chat", "function_calling"],
            priority=3
        ),
    ]


def create_kimi_models() -> list[ModelConfig]:
    """创建 Kimi 模型配置"""
    return [
        ModelConfig(
            model_id="kimi-moonshot-v1-128k",
            provider="kimi",
            model_name="moonshot-v1-128k",
            weight=1.0,
            max_tokens=128000,
            input_cost=0.06,
            output_cost=0.06,
            capabilities=["chat", "function_calling", "long_context"],
            priority=1
        ),
        ModelConfig(
            model_id="kimi-moonshot-v1-32k",
            provider="kimi",
            model_name="moonshot-v1-32k",
            weight=1.5,
            max_tokens=32000,
            input_cost=0.024,
            output_cost=0.024,
            capabilities=["chat", "function_calling"],
            priority=2
        ),
        ModelConfig(
            model_id="kimi-moonshot-v1-8k",
            provider="kimi",
            model_name="moonshot-v1-8k",
            weight=2.0,
            max_tokens=8000,
            input_cost=0.012,
            output_cost=0.012,
            capabilities=["chat", "function_calling"],
            priority=3
        ),
    ]


def setup_default_models():
    """设置默认模型"""
    router = get_model_router()
    
    # 注册所有模型
    for model in create_openai_models():
        router.register_model(model)
    
    for model in create_anthropic_models():
        router.register_model(model)
    
    for model in create_kimi_models():
        router.register_model(model)
    
    logger.info("Default models registered: %d models", len(router.list_models()))
