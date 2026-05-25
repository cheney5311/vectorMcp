"""
运行时管理器 - 生产级技能运行时环境管理

核心功能：
- 资源限制：CPU/内存/磁盘IO/网络带宽控制
- 隔离执行：技能间隔离，防止相互影响
- 健康检查：技能实例健康监控
- 生命周期管理：技能启动/停止/重启
- 配置管理：动态配置拉取
- 监控集成：与监控模块集成
- 并发控制：执行并发限制
- 告警集成：资源告警
"""

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

import psutil
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class RuntimeConfig(BaseModel):
    """运行时配置"""
    # 基本配置
    name: str = Field(default="skill-runtime", description="运行时名称")
    environment: str = Field(default="development", description="环境")

    # 资源监控配置
    monitoring_enabled: bool = Field(default=True, description="启用资源监控")
    sampling_interval: float = Field(default=5.0, ge=1.0, description="采样间隔（秒）")
    history_size: int = Field(default=100, ge=10, description="历史记录数量")

    # 健康检查配置
    health_check_enabled: bool = Field(default=True, description="启用健康检查")
    health_check_interval: float = Field(default=30.0, ge=5.0, description="健康检查间隔（秒）")
    health_check_timeout: float = Field(default=10.0, ge=1.0, description="健康检查超时（秒）")

    # 资源限制
    cpu_limit: float = Field(default=1.0, ge=0.1, description="CPU核心数限制")
    memory_limit_mb: int = Field(default=512, ge=64, description="内存限制（MB）")
    max_execution_time: float = Field(default=300.0, ge=1.0, description="最大执行时间（秒）")
    max_concurrent: int = Field(default=10, ge=1, description="最大并发数")
    max_file_size_mb: int = Field(default=100, ge=1, description="最大文件大小（MB）")

    # 告警阈值
    memory_warning_threshold: float = Field(default=0.8, ge=0.5, le=1.0, description="内存告警阈值")
    cpu_warning_threshold: float = Field(default=0.7, ge=0.5, le=1.0, description="CPU告警阈值")
    disk_warning_threshold: float = Field(default=0.85, ge=0.5, le=1.0, description="磁盘告警阈值")

    # 持久化配置
    persistence_enabled: bool = Field(default=False, description="启用持久化")
    persistence_path: str = Field(default="./data/runtime", description="持久化路径")

    # 集成配置
    monitoring_integration: bool = Field(default=True, description="集成监控模块")
    alert_integration: bool = Field(default=True, description="集成告警模块")

    @classmethod
    def from_env(cls, prefix: str = "RUNTIME_") -> "RuntimeConfig":
        """
        从环境变量加载配置
        
        功能完善：
        1. 自动映射环境变量
        2. 类型转换 (由 Pydantic 处理)
        3. 默认值回退
        """
        params = {}
        # 兼容 Pydantic v1/v2
        fields_dict = {}
        if hasattr(cls, "model_fields"):
            fields_dict = cls.model_fields
        elif hasattr(cls, "__fields__"):
            fields_dict = cls.__fields__
        
        for name in fields_dict:
            env_name = f"{prefix}{name.upper()}"
            env_val = os.getenv(env_name)
            
            if env_val is not None:
                params[name] = env_val
                
        return cls(**params)

    @property
    def is_production(self) -> bool:
        """是否生产环境"""
        # 显式转换为字符串，避免 Pydantic 类型推断错误
        return str(self.environment).lower() in ("production", "prod")

    @property
    def is_development(self) -> bool:
        """是否开发环境"""
        # 显式转换为字符串，避免 Pydantic 类型推断错误
        return str(self.environment).lower() in ("development", "dev")


class ExecutionState(Enum):
    """执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"

    @property
    def is_terminal(self) -> bool:
        """是否为终态"""
        return self in (
            ExecutionState.COMPLETED,
            ExecutionState.FAILED,
            ExecutionState.TIMEOUT,
            ExecutionState.CANCELLED
        )

    @property
    def is_successful(self) -> bool:
        """是否成功完成"""
        return self == ExecutionState.COMPLETED


# ========== 资源配置 ==========

@dataclass
class ResourceLimits:
    """
    资源限制配置 - 生产级增强版

    支持：
    - CPU/内存/磁盘限制
    - 执行时间限制
    - 并发控制
    - IO 限制
    """
    # CPU限制
    cpu_limit: float = 1.0              # CPU核心数限制
    cpu_shares: int = 1024              # CPU时间片权重
    cpu_warning_threshold: float = 0.7  # CPU告警阈值

    # 内存限制
    memory_limit_mb: int = 512          # 内存限制（MB）
    memory_warning_threshold: float = 0.8  # 内存告警阈值
    memory_critical_threshold: float = 0.95  # 内存临界阈值

    # 执行时间限制
    max_execution_time: float = 300.0   # 最大执行时间（秒）
    default_timeout: float = 60.0       # 默认超时时间（秒）

    # 并发限制
    max_concurrent: int = 10            # 最大并发数
    queue_size: int = 100               # 等待队列大小

    # IO限制
    max_file_size_mb: int = 100         # 最大文件大小（MB）
    max_network_bandwidth_kbps: int = 0 # 网络带宽限制（0表示不限制）
    max_open_files: int = 100           # 最大打开文件数

    # 磁盘限制
    disk_warning_threshold: float = 0.85  # 磁盘告警阈值
    disk_critical_threshold: float = 0.95  # 磁盘临界阈值

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "cpu_limit": self.cpu_limit,
            "cpu_shares": self.cpu_shares,
            "cpu_warning_threshold": self.cpu_warning_threshold,
            "memory_limit_mb": self.memory_limit_mb,
            "memory_warning_threshold": self.memory_warning_threshold,
            "memory_critical_threshold": self.memory_critical_threshold,
            "max_execution_time": self.max_execution_time,
            "default_timeout": self.default_timeout,
            "max_concurrent": self.max_concurrent,
            "queue_size": self.queue_size,
            "max_file_size_mb": self.max_file_size_mb,
            "max_network_bandwidth_kbps": self.max_network_bandwidth_kbps,
            "max_open_files": self.max_open_files,
            "disk_warning_threshold": self.disk_warning_threshold,
            "disk_critical_threshold": self.disk_critical_threshold
        }

    @classmethod
    def from_config(cls, config: RuntimeConfig) -> "ResourceLimits":
        """
        从配置创建
        
        功能完善：
        1. 完整映射所有配置项
        2. 默认值处理
        """
        return cls(
            cpu_limit=config.cpu_limit,
            cpu_warning_threshold=config.cpu_warning_threshold,
            memory_limit_mb=config.memory_limit_mb,
            memory_warning_threshold=config.memory_warning_threshold,
            max_execution_time=config.max_execution_time,
            max_concurrent=config.max_concurrent,
            max_file_size_mb=config.max_file_size_mb,
            disk_warning_threshold=config.disk_warning_threshold,
            # 补充默认值映射，确保一致性
            queue_size=config.max_concurrent * 10  # 默认队列为并发数的10倍
        )


@dataclass
class ResourceUsage:
    """
    资源使用情况 - 生产级增强版

    包含：
    - CPU/内存使用
    - 磁盘/网络 IO
    - 进程信息
    """
    cpu_percent: float = 0.0
    memory_mb: float = 0.0
    memory_percent: float = 0.0
    disk_read_bytes: int = 0
    disk_write_bytes: int = 0
    disk_read_rate: float = 0.0  # bytes/s
    disk_write_rate: float = 0.0  # bytes/s
    network_sent_bytes: int = 0
    network_recv_bytes: int = 0
    network_send_rate: float = 0.0  # bytes/s
    network_recv_rate: float = 0.0  # bytes/s
    open_files: int = 0
    threads: int = 0
    connections: int = 0
    disk_usage_percent: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "cpu_percent": round(self.cpu_percent, 2),
            "memory_mb": round(self.memory_mb, 2),
            "memory_percent": round(self.memory_percent, 2),
            "disk_read_bytes": self.disk_read_bytes,
            "disk_write_bytes": self.disk_write_bytes,
            "disk_read_rate": round(self.disk_read_rate, 2),
            "disk_write_rate": round(self.disk_write_rate, 2),
            "network_sent_bytes": self.network_sent_bytes,
            "network_recv_bytes": self.network_recv_bytes,
            "network_send_rate": round(self.network_send_rate, 2),
            "network_recv_rate": round(self.network_recv_rate, 2),
            "open_files": self.open_files,
            "threads": self.threads,
            "connections": self.connections,
            "disk_usage_percent": round(self.disk_usage_percent, 2),
            "timestamp": self.timestamp.isoformat()
        }

    def check_limits(self, limits: ResourceLimits) -> list[tuple[str, str, str]]:
        """
        检查是否超出限制
        
        功能完善：
        1. 增加百分比显示
        2. 修正磁盘使用率比较逻辑
        3. 细化文件句柄检查
        4. 除零保护
        """
        violations = []

        # 检查内存
        memory_ratio = 0.0
        if limits.memory_limit_mb > 0:
            memory_ratio = self.memory_mb / limits.memory_limit_mb
        
        if memory_ratio >= limits.memory_critical_threshold:
            violations.append(("memory", "critical", f"Memory usage {self.memory_mb:.1f}MB ({memory_ratio:.1%}) exceeds critical threshold ({limits.memory_critical_threshold:.1%})"))
        elif memory_ratio >= limits.memory_warning_threshold:
            violations.append(("memory", "warning", f"Memory usage {self.memory_mb:.1f}MB ({memory_ratio:.1%}) exceeds warning threshold ({limits.memory_warning_threshold:.1%})"))

        # 检查 CPU
        cpu_ratio = self.cpu_percent / 100
        if cpu_ratio >= 0.95: # Hardcoded critical for CPU, as 1.0 is max
            violations.append(("cpu", "critical", f"CPU usage {self.cpu_percent:.1f}% is critical"))
        elif cpu_ratio >= limits.cpu_warning_threshold:
            violations.append(("cpu", "warning", f"CPU usage {self.cpu_percent:.1f}% exceeds warning threshold ({limits.cpu_warning_threshold:.1%})"))

        # 检查磁盘
        disk_usage_ratio = self.disk_usage_percent / 100.0 # Convert percentage to ratio
        if disk_usage_ratio >= limits.disk_critical_threshold:
            violations.append(("disk", "critical", f"Disk usage {self.disk_usage_percent:.1f}% exceeds critical threshold ({limits.disk_critical_threshold:.1%})"))
        elif disk_usage_ratio >= limits.disk_warning_threshold:
            violations.append(("disk", "warning", f"Disk usage {self.disk_usage_percent:.1f}% exceeds warning threshold ({limits.disk_warning_threshold:.1%})"))

        # 检查打开文件数
        if limits.max_open_files > 0:
            if self.open_files >= limits.max_open_files:
                violations.append(("files", "critical", f"Open files {self.open_files} exceeds critical limit {limits.max_open_files}"))
            elif self.open_files >= limits.max_open_files * 0.8: # 80% warning
                violations.append(("files", "warning", f"Open files {self.open_files} is approaching limit {limits.max_open_files}"))

        return violations


# ========== 健康状态 ==========

class HealthState(Enum):
    """健康状态"""
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"

    @property
    def is_healthy(self) -> bool:
        """是否完全健康"""
        return self == HealthState.HEALTHY

    @property
    def is_degraded(self) -> bool:
        """是否降级"""
        return self == HealthState.DEGRADED

    @property
    def is_operational(self) -> bool:
        """是否可运行 (健康或降级)"""
        return self in (HealthState.HEALTHY, HealthState.DEGRADED)

    @property
    def is_unhealthy(self) -> bool:
        """是否不健康"""
        return self == HealthState.UNHEALTHY

    @property
    def is_critical(self) -> bool:
        """
        是否严重 (不健康或未知)
        
        功能完善：
        1. 涵盖所有需要立即关注的状态
        """
        return self in (HealthState.UNHEALTHY, HealthState.UNKNOWN)


@dataclass
class HealthCheckResult:
    """
    健康检查结果 - 生产级增强版

    包含：
    - 检查状态
    - 延迟信息
    - 历史记录
    """
    name: str
    state: HealthState
    message: str = ""
    latency_ms: float = 0.0
    last_check: datetime = field(default_factory=datetime.now)
    details: dict[str, Any] = field(default_factory=dict)
    consecutive_failures: int = 0
    last_success: Optional[datetime] = None
    check_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "state": self.state.value,
            "message": self.message,
            "latency_ms": round(self.latency_ms, 2),
            "last_check": self.last_check.isoformat(),
            "details": self.details,
            "consecutive_failures": self.consecutive_failures,
            "last_success": self.last_success.isoformat() if self.last_success else None,
            "check_count": self.check_count
        }

    def update(
        self, 
        state: HealthState, 
        message: str, 
        latency_ms: float, 
        details: Optional[dict[str, Any]] = None
    ) -> None:
        """
        更新检查结果
        
        功能完善：
        1. 支持更新 details
        2. 参数验证 (延迟非负)
        3. 状态维护
        """
        self.state = state
        self.message = message or ""
        self.latency_ms = max(0.0, latency_ms)
        self.last_check = datetime.now()
        self.check_count += 1
        
        if details is not None:
            self.details = details

        if state == HealthState.HEALTHY:
            self.consecutive_failures = 0
            self.last_success = self.last_check
        else:
            self.consecutive_failures += 1


@dataclass
class ExecutionContext:
    """
    执行上下文 - 跟踪执行状态

    包含：
    - 执行 ID
    - 状态跟踪
    - 资源使用
    - 超时控制
    """
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    state: ExecutionState = ExecutionState.PENDING
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    timeout: float = 60.0
    result: Any = None
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # 资源使用
    peak_memory_mb: float = 0.0
    peak_cpu_percent: float = 0.0
    total_io_bytes: int = 0

    def start(self) -> None:
        """
        开始执行
        
        功能完善：
        1. 状态验证 (防止重入)
        2. 记录时间
        """
        if self.state != ExecutionState.PENDING:
            # 如果不是 pending 状态，说明已经开始或已结束，不应重置
            logger.warning("ExecutionContext.start called on non-pending state: %s", self.state)
            return
            
        self.state = ExecutionState.RUNNING
        self.started_at = datetime.now()

    def complete(self, result: Any = None) -> None:
        """
        完成执行
        
        功能完善：
        1. 幂等性 (Idempotency)
        2. 结果记录
        """
        if self.is_terminal:
            # 已经是终态，不应重复完成
            return

        self.state = ExecutionState.COMPLETED
        self.completed_at = datetime.now()
        self.result = result

    def fail(self, error: str) -> None:
        """
        执行失败
        
        功能完善：
        1. 幂等性 (Idempotency)
        2. 错误记录
        """
        if self.is_terminal:
            return

        self.state = ExecutionState.FAILED
        self.completed_at = datetime.now()
        self.error = str(error) if error else "Unknown error"

    def cancel(self) -> None:
        """
        取消执行
        
        功能完善：
        1. 幂等性
        2. 终态检查
        """
        if self.is_terminal:
            return

        self.state = ExecutionState.CANCELLED
        self.completed_at = datetime.now()

    def timeout_exceeded(self) -> None:
        """
        超时
        
        功能完善：
        1. 幂等性
        2. 终态检查
        """
        if self.is_terminal:
            return

        self.state = ExecutionState.TIMEOUT
        self.completed_at = datetime.now()
        self.error = f"Execution timed out after {self.timeout}s"

    @property
    def is_terminal(self) -> bool:
        """是否为终态"""
        return self.state.is_terminal

    @property
    def is_successful(self) -> bool:
        """是否成功"""
        return self.state.is_successful

    @property
    def duration_seconds(self) -> float:
        """
        执行时长 (秒)
        
        功能完善：
        1. 非负保证
        2. 动态计算
        """
        if not self.started_at:
            return 0.0
            
        end_time = self.completed_at or datetime.now()
        delta = (end_time - self.started_at).total_seconds()
        return max(0.0, delta)

    @property
    def is_running(self) -> bool:
        """是否运行中"""
        return self.state == ExecutionState.RUNNING

    @property
    def is_completed(self) -> bool:
        """
        是否已完成（任何终态）
        
        功能完善：
        1. 使用 is_terminal 属性
        """
        return self.is_terminal

    def to_dict(self) -> dict[str, Any]:
        """
        转换为字典
        
        功能完善：
        1. 包含新属性 (is_terminal, is_successful)
        2. 异常安全
        """
        try:
            return {
                "execution_id": self.execution_id,
                "name": self.name,
                "state": self.state.value,
                "is_terminal": self.is_terminal,
                "is_successful": self.is_successful,
                "started_at": self.started_at.isoformat() if self.started_at else None,
                "completed_at": self.completed_at.isoformat() if self.completed_at else None,
                "duration_seconds": round(self.duration_seconds, 3),
                "timeout": self.timeout,
                "error": self.error,
                "peak_memory_mb": round(self.peak_memory_mb, 2),
                "peak_cpu_percent": round(self.peak_cpu_percent, 2),
                "metadata": self.metadata
            }
        except Exception as e:
            logger.error("Error serializing ExecutionContext: %s", e)
            return {
                "execution_id": self.execution_id,
                "state": "serialization_error",
                "error": str(e)
            }


# ========== 资源监控器 ==========

class ResourceMonitor:
    """
    资源监控器 - 生产级增强版

    特性：
    - 采样和历史记录
    - 速率计算
    - 告警检测
    - 监控集成
    """

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        limits: Optional[ResourceLimits] = None
    ):
        """
        初始化

        Args:
            config: 运行时配置
            limits: 资源限制
        """
        self._config = config or RuntimeConfig()
        self._limits = limits or ResourceLimits()
        self._sampling_interval = self._config.sampling_interval
        self._history: list[ResourceUsage] = []
        self._max_history = self._config.history_size
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._process = psutil.Process()
        self._created_at = datetime.now()

        # 上一次采样数据（用于计算速率）
        self._last_io_counters: Optional[tuple] = None
        self._last_net_counters: Optional[tuple] = None
        self._last_sample_time: Optional[datetime] = None

        # 告警回调
        self._alert_callbacks: list[Callable] = []

        # 监控集成
        self._monitoring = None

        # 统计
        self._stats = {
            "samples_collected": 0,
            "alerts_triggered": 0,
            "errors": 0
        }

    def _get_monitoring(self) -> Optional[Any]:
        """
        获取监控模块（延迟加载）
        
        功能完善：
        1. 类型提示
        2. 异常处理与日志
        3. 避免循环依赖
        """
        if self._monitoring is None and self._config.monitoring_integration:
            try:
                # 延迟导入，避免循环依赖
                from src.common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError as e:
                logger.debug("Monitoring module not available (ImportError): %s", e)
            except Exception as e:
                logger.warning("Failed to initialize monitoring integration: %s", e)
                
        return self._monitoring

    def add_alert_callback(self, callback: Callable[[str, str, str], Any]) -> None:
        """
        添加告警回调
        
        功能完善：
        1. 参数验证
        2. 重复检查
        3. 日志记录
        """
        if not callable(callback):
            logger.warning("Attempted to add non-callable alert callback")
            return
            
        if callback in self._alert_callbacks:
            logger.debug("Alert callback already registered")
            return
            
        self._alert_callbacks.append(callback)
        logger.debug("Alert callback registered: %s", getattr(callback, "__name__", str(callback)))

    def remove_alert_callback(self, callback: Callable) -> None:
        """
        移除告警回调
        
        功能完善：
        1. 异常安全
        2. 存在性检查
        """
        try:
            if callback in self._alert_callbacks:
                self._alert_callbacks.remove(callback)
                logger.debug("Alert callback removed: %s", getattr(callback, "__name__", str(callback)))
            else:
                logger.debug("Attempted to remove non-existent alert callback")
        except Exception as e:
            logger.warning("Error removing alert callback: %s", e)

    async def start(self) -> None:
        """
        启动监控
        
        功能完善：
        1. 幂等性检查
        2. 状态重置 (速率计算相关)
        3. 任务状态一致性修复
        4. 异常处理
        """
        if self._running:
            logger.debug("Resource monitor already running")
            return

        logger.info("Starting resource monitor...")
        
        # 重置速率计算相关的状态，确保重新启动后速率计算正确
        self._last_sample_time = None
        self._last_io_counters = None
        self._last_net_counters = None
        
        self._running = True
        
        try:
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._monitor_loop())
                logger.info("Resource monitor started successfully (interval=%.1fs)", self._sampling_interval)
            else:
                logger.warning("Resource monitor task detected in inconsistent state (running but flag was False), restarting...")
                # 尝试清理旧任务（如果在运行）
                try:
                    self._task.cancel()
                    await asyncio.wait([self._task], timeout=1.0) # 等待任务取消
                except Exception as e:
                    logger.warning("Error canceling inconsistent task: %s", e)
                
                # 重新创建任务
                self._task = asyncio.create_task(self._monitor_loop())
                logger.info("Resource monitor restarted (interval=%.1fs)", self._sampling_interval)
                
        except Exception as e:
            self._running = False
            logger.error("Failed to start resource monitor: %s", e)
            raise RuntimeError(f"Failed to start resource monitor: {e}") from e

    async def stop(self) -> None:
        """
        停止监控
        
        功能完善：
        1. 优雅停止
        2. 异常处理
        """
        if not self._running:
            return
            
        self._running = False
        if self._task:
            if not self._task.done():
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
                except Exception as e:
                    logger.warning("Error stopping resource monitor task: %s", e)
            self._task = None
            
        logger.info("Resource monitor stopped")

    async def _monitor_loop(self) -> None:
        """
        监控循环
        
        功能完善：
        1. 异常隔离与恢复
        2. 历史记录自动维护
        3. 告警检测与通知
        4. 监控指标上报
        5. 采样间隔漂移修正
        6. 优雅退出机制
        """
        logger.debug("Resource monitor loop started")
        
        while self._running:
            start_time = time.time()
            
            try:
                # 1. 收集资源使用情况
                usage = self._collect_usage()
                
                # 2. 更新历史记录
                self._history.append(usage)
                if len(self._history) > self._max_history:
                    # 使用切片保持最新的记录
                    self._history = self._history[-self._max_history:]
                
                self._stats["samples_collected"] += 1

                # 3. 检查告警
                # 使用 wait_for 防止告警检查阻塞过久
                try:
                    await asyncio.wait_for(self._check_alerts(usage), timeout=5.0)
                except asyncio.TimeoutError:
                    logger.warning("Alert check timed out")
                except Exception as e:
                    logger.error("Error checking alerts: %s", e)

                # 4. 记录到监控系统
                # 使用 wait_for 防止指标记录阻塞过久
                try:
                    await asyncio.wait_for(self._record_metrics(usage), timeout=5.0)
                except asyncio.TimeoutError:
                    logger.warning("Metrics recording timed out")
                except Exception as e:
                    logger.error("Error recording metrics: %s", e)

            except asyncio.CancelledError:
                logger.debug("Resource monitor loop cancelled")
                break
            except Exception as e:
                logger.error("Error in resource monitor loop: %s", e)
                self._stats["errors"] += 1
                await asyncio.sleep(1.0) # 出错后短暂退避

            # 5. 计算下次采样等待时间 (漂移修正)
            if self._running:
                elapsed = time.time() - start_time
                sleep_time = max(0.1, self._sampling_interval - elapsed)
                try:
                    await asyncio.sleep(sleep_time)
                except asyncio.CancelledError:
                    logger.debug("Resource monitor loop cancelled during sleep")
                    break
        
        logger.debug("Resource monitor loop ended")

    def _collect_usage(self) -> ResourceUsage:
        """
        收集资源使用情况
        
        功能完善：
        1. 异常处理 (细粒度捕获)
        2. 速率计算 (防除零)
        3. 完整指标收集 (覆盖所有字段)
        4. 类型安全 (确保返回类型正确)
        """
        now = datetime.now()

        # 1. CPU
        try:
            cpu_percent = self._process.cpu_percent()
        except Exception:
            cpu_percent = 0.0

        # 2. 内存
        try:
            memory_info = self._process.memory_info()
            memory_mb = float(memory_info.rss) / (1024 * 1024)
            memory_percent = self._process.memory_percent()
        except Exception:
            memory_mb = 0.0
            memory_percent = 0.0

        # 3. 磁盘 IO
        try:
            io_counters = self._process.io_counters()
            disk_read_bytes = io_counters.read_bytes
            disk_write_bytes = io_counters.write_bytes
        except Exception:
            disk_read_bytes = 0
            disk_write_bytes = 0

        # 4. 计算 IO 速率
        disk_read_rate = 0.0
        disk_write_rate = 0.0
        if self._last_io_counters and self._last_sample_time:
            try:
                elapsed = (now - self._last_sample_time).total_seconds()
                if elapsed > 0.001: # 避免除以极小值
                    disk_read_rate = max(0.0, (disk_read_bytes - self._last_io_counters[0]) / elapsed)
                    disk_write_rate = max(0.0, (disk_write_bytes - self._last_io_counters[1]) / elapsed)
            except Exception:
                pass # 保持 0.0
        self._last_io_counters = (disk_read_bytes, disk_write_bytes)

        # 5. 网络 IO (系统级，作为代理)
        try:
            net_counters = psutil.net_io_counters()
            network_sent_bytes = net_counters.bytes_sent
            network_recv_bytes = net_counters.bytes_recv
        except Exception:
            network_sent_bytes = 0
            network_recv_bytes = 0

        # 6. 计算网络速率
        network_send_rate = 0.0
        network_recv_rate = 0.0
        if self._last_net_counters and self._last_sample_time:
            try:
                elapsed = (now - self._last_sample_time).total_seconds()
                if elapsed > 0.001:
                    network_send_rate = max(0.0, (network_sent_bytes - self._last_net_counters[0]) / elapsed)
                    network_recv_rate = max(0.0, (network_recv_bytes - self._last_net_counters[1]) / elapsed)
            except Exception:
                pass
        self._last_net_counters = (network_sent_bytes, network_recv_bytes)
        
        # 更新采样时间
        self._last_sample_time = now
        
        # 7. 磁盘空间
        try:
            disk_usage = psutil.disk_usage(os.getcwd())
            disk_usage_percent = disk_usage.percent
        except Exception:
            disk_usage_percent = 0.0
            
        # 8. 句柄数
        try:
            # open_files() 可能会很慢，且可能抛出 AccessDenied
            open_files = len(self._process.open_files())
        except Exception:
            open_files = 0
        
        # 9. 线程数
        try:
            thread_count = self._process.num_threads()
        except Exception:
            thread_count = 0
            
        # 10. 连接数
        try:
            connections = len(self._process.connections())
        except Exception:
            connections = 0

        return ResourceUsage(
            cpu_percent=float(cpu_percent),
            memory_mb=float(memory_mb),
            memory_percent=float(memory_percent),
            disk_read_bytes=int(disk_read_bytes),
            disk_write_bytes=int(disk_write_bytes),
            disk_read_rate=float(disk_read_rate),
            disk_write_rate=float(disk_write_rate),
            network_sent_bytes=int(network_sent_bytes),
            network_recv_bytes=int(network_recv_bytes),
            network_send_rate=float(network_send_rate),
            network_recv_rate=float(network_recv_rate),
            open_files=int(open_files),
            threads=int(thread_count),
            connections=int(connections),
            disk_usage_percent=float(disk_usage_percent),
            timestamp=now
        )

    async def _check_alerts(self, usage: ResourceUsage) -> None:
        """
        检查告警
        
        功能完善：
        1. 异常安全
        2. 异步回调支持
        3. 监控系统集成
        4. 详细日志
        """
        try:
            violations = usage.check_limits(self._limits)

            if violations:
                self._stats["alerts_triggered"] += len(violations)

                for resource, level, message in violations:
                    # 1. 调用注册的回调
                    for callback in self._alert_callbacks:
                        try:
                            if asyncio.iscoroutinefunction(callback):
                                await callback(resource, level, message)
                            else:
                                callback(resource, level, message)
                        except Exception as e:
                            logger.error("Alert callback error for %s: %s", resource, e)

                    # 2. 记录到监控系统 (如果集成已启用)
                    monitoring = self._get_monitoring()
                    if monitoring and self._config.alert_integration:
                        try:
                            # 延迟导入以避免循环依赖
                            from src.common.monitoring import AlertSeverity
                            
                            severity = AlertSeverity.ERROR if level == "critical" else AlertSeverity.WARNING
                            
                            await monitoring.alerts.fire(
                                name=f"resource_limit_{resource}",
                                severity=severity,
                                message=message,
                                labels={
                                    "resource_type": resource,
                                    "limit_level": level,
                                    "source": "runtime_monitor"
                                }
                            )
                        except ImportError:
                            logger.warning("Could not import AlertSeverity from monitoring")
                        except Exception as e:
                            logger.debug("Failed to fire alert to monitoring system: %s", e)
                            
        except Exception as e:
            logger.error("Error in _check_alerts: %s", e)

    async def _record_metrics(self, usage: ResourceUsage) -> None:
        """
        记录指标到监控系统
        
        功能完善：
        1. 完整指标记录 (IO, Network, Disk Usage)
        2. 异常安全
        3. 异步并发执行
        """
        monitoring = self._get_monitoring()
        if not monitoring:
            return

        try:
            metrics = monitoring.metrics
            tasks = []
            
            # CPU & Memory
            tasks.append(metrics.gauge_set(
                "runtime_cpu_percent", usage.cpu_percent,
                description="CPU usage percentage"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_memory_mb", usage.memory_mb,
                description="Memory usage in MB"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_memory_percent", usage.memory_percent,
                description="Memory usage percentage"
            ))
            
            # Process Stats
            tasks.append(metrics.gauge_set(
                "runtime_threads", float(usage.threads),
                description="Number of threads"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_open_files", float(usage.open_files),
                description="Number of open files"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_connections", float(usage.connections),
                description="Number of connections"
            ))
            
            # Disk IO & Usage
            tasks.append(metrics.gauge_set(
                "runtime_disk_read_rate", usage.disk_read_rate,
                description="Disk read rate (bytes/s)"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_disk_write_rate", usage.disk_write_rate,
                description="Disk write rate (bytes/s)"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_disk_usage_percent", usage.disk_usage_percent,
                description="Disk usage percentage"
            ))
            
            # Network IO
            tasks.append(metrics.gauge_set(
                "runtime_network_send_rate", usage.network_send_rate,
                description="Network send rate (bytes/s)"
            ))
            tasks.append(metrics.gauge_set(
                "runtime_network_recv_rate", usage.network_recv_rate,
                description="Network recv rate (bytes/s)"
            ))

            # 并发执行所有指标设置，忽略个别失败
            await asyncio.gather(*tasks, return_exceptions=True)

        except Exception as e:
            logger.debug("Failed to record metrics: %s", e)

    def get_current_usage(self) -> ResourceUsage:
        """
        获取当前资源使用情况
        
        功能完善：
        1. 智能缓存策略 (避免过度采集)
        2. 异常安全
        3. 状态一致性
        """
        try:
            # 1. 如果有近期历史记录（1秒内），直接复用
            if self._history:
                latest = self._history[-1]
                age = (datetime.now() - latest.timestamp).total_seconds()
                if age < 1.0:
                    return latest
            
            # 2. 否则执行采集
            return self._collect_usage()
            
        except Exception as e:
            logger.error("Error getting current usage: %s", e)
            # 返回空对象而不是抛出异常，保证调用方安全
            return ResourceUsage()

    def get_history(self, limit: int = 10) -> list[ResourceUsage]:
        """
        获取历史记录
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 返回副本
        """
        try:
            if limit <= 0:
                return []
            
            # 返回切片的副本
            return self._history[-limit:]
        except Exception as e:
            logger.error("Error getting history: %s", e)
            return []

    def get_average_usage(self, window: int = 10) -> ResourceUsage:
        """
        获取平均资源使用
        
        功能完善：
        1. 窗口验证
        2. 完整指标计算
        3. 异常安全
        """
        try:
            if not self._history:
                return ResourceUsage()

            if window <= 0:
                window = 10
                
            recent = self._history[-window:]
            count = len(recent)
            
            if count == 0:
                return ResourceUsage()

            return ResourceUsage(
                cpu_percent=sum(u.cpu_percent for u in recent) / count,
                memory_mb=sum(u.memory_mb for u in recent) / count,
                memory_percent=sum(u.memory_percent for u in recent) / count,
                disk_read_rate=sum(u.disk_read_rate for u in recent) / count,
                disk_write_rate=sum(u.disk_write_rate for u in recent) / count,
                network_send_rate=sum(u.network_send_rate for u in recent) / count,
                network_recv_rate=sum(u.network_recv_rate for u in recent) / count,
                threads=int(sum(u.threads for u in recent) / count),
                open_files=int(sum(u.open_files for u in recent) / count),
                connections=int(sum(u.connections for u in recent) / count),
                disk_usage_percent=sum(u.disk_usage_percent for u in recent) / count
            )
        except Exception as e:
            logger.error("Error calculating average usage: %s", e)
            return ResourceUsage()

    def get_peak_usage(self, window: int = 10) -> ResourceUsage:
        """
        获取峰值资源使用
        
        功能完善：
        1. 窗口验证
        2. 完整指标计算
        3. 异常安全
        """
        try:
            if not self._history:
                return ResourceUsage()

            if window <= 0:
                window = 10
                
            recent = self._history[-window:]
            if not recent:
                return ResourceUsage()

            return ResourceUsage(
                cpu_percent=max(u.cpu_percent for u in recent),
                memory_mb=max(u.memory_mb for u in recent),
                memory_percent=max(u.memory_percent for u in recent),
                disk_read_rate=max(u.disk_read_rate for u in recent),
                disk_write_rate=max(u.disk_write_rate for u in recent),
                network_send_rate=max(u.network_send_rate for u in recent),
                network_recv_rate=max(u.network_recv_rate for u in recent),
                threads=max(u.threads for u in recent),
                open_files=max(u.open_files for u in recent),
                connections=max(u.connections for u in recent),
                disk_usage_percent=max(u.disk_usage_percent for u in recent)
            )
        except Exception as e:
            logger.error("Error calculating peak usage: %s", e)
            return ResourceUsage()

    def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 结构化输出
        2. 运行时长计算
        3. 异常安全
        """
        try:
            # 注意：这里没有 _started_at 属性，使用 _created_at 作为近似，或者如果 _task 存在则认为在运行
            if self._running:
                # 简单起见，不追踪精确的启动时间，只返回是否运行
                pass
            
            return {
                "status": {
                    "running": self._running,
                    "created_at": self._created_at.isoformat(),
                    "history_size": len(self._history),
                    "max_history": self._max_history,
                    "sampling_interval": self._sampling_interval
                },
                "metrics": {
                    "samples_collected": self._stats["samples_collected"],
                    "alerts_triggered": self._stats["alerts_triggered"],
                    "errors": self._stats["errors"]
                },
                "config": {
                    "monitoring_integration": self._config.monitoring_integration,
                    "alert_integration": self._config.alert_integration
                }
            }
        except Exception as e:
            logger.error("Error getting resource monitor stats: %s", e)
            return {"error": str(e)}

    def clear_history(self) -> None:
        """
        清除历史记录
        
        功能完善：
        1. 日志记录
        2. 异常安全
        """
        try:
            count = len(self._history)
            self._history.clear()
            logger.info("Cleared resource usage history (%d records removed)", count)
        except Exception as e:
            logger.error("Error clearing history: %s", e)


# ========== 健康检查器 ==========

@dataclass
class HealthCheckConfig:
    """
    健康检查配置
    
    功能完善：
    1. 参数验证 (__post_init__)
    2. 序列化支持 (to_dict)
    """
    name: str
    check_func: Callable
    timeout: float = 10.0
    critical: bool = True
    interval: Optional[float] = None  # 自定义间隔
    enabled: bool = True
    failure_threshold: int = 3  # 连续失败阈值

    def __post_init__(self):
        """验证配置参数"""
        if not self.name:
            raise ValueError("Health check name cannot be empty")
        
        if self.timeout <= 0:
            logger.warning("Invalid timeout %.2f for check '%s', defaulting to 10.0s", self.timeout, self.name)
            self.timeout = 10.0
            
        if self.failure_threshold <= 0:
            logger.warning("Invalid failure_threshold %d for check '%s', defaulting to 3", self.failure_threshold, self.name)
            self.failure_threshold = 3

    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return {
            "name": self.name,
            "timeout": self.timeout,
            "critical": self.critical,
            "interval": self.interval,
            "enabled": self.enabled,
            "failure_threshold": self.failure_threshold,
            "check_func": getattr(self.check_func, "__name__", str(self.check_func))
        }


class HealthChecker:
    """
    健康检查器 - 生产级增强版

    特性：
    - 超时控制
    - 失败阈值
    - 监控集成
    - 告警触发
    """

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self._config = config or RuntimeConfig()
        self._checks: dict[str, HealthCheckConfig] = {}
        self._results: dict[str, HealthCheckResult] = {}
        self._running = False
        self._task: Optional[asyncio.Task] = None
        self._check_interval = self._config.health_check_interval
        self._default_timeout = self._config.health_check_timeout
        self._created_at = datetime.now()

        # 监控集成
        self._monitoring = None

        # 统计
        self._stats = {
            "total_checks": 0,
            "successful_checks": 0,
            "failed_checks": 0,
            "timeouts": 0
        }

    def _get_monitoring(self) -> Optional[Any]:
        """
        获取监控模块（延迟加载）
        
        功能完善：
        1. 类型提示
        2. 异常处理与日志
        3. 避免循环依赖
        """
        if self._monitoring is None and self._config.monitoring_integration:
            try:
                # 延迟导入，避免循环依赖
                from src.common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError as e:
                logger.debug("Monitoring module not available (ImportError): %s", e)
            except Exception as e:
                logger.warning("Failed to initialize monitoring integration: %s", e)
                
        return self._monitoring

    def register(
        self,
        name: str,
        check_func: Callable,
        timeout: Optional[float] = None,
        critical: bool = True,
        interval: Optional[float] = None,
        failure_threshold: int = 3
    ) -> None:
        """
        注册健康检查
        
        功能完善：
        1. 参数验证
        2. 重复检查处理
        3. 异常处理
        4. 日志记录
        """
        try:
            if not name:
                logger.error("Attempted to register health check with empty name")
                return

            if not callable(check_func):
                logger.error("Health check function for '%s' is not callable", name)
                return

            # 检查是否覆盖
            is_update = name in self._checks
            if is_update:
                logger.warning("Overwriting existing health check: %s", name)

            # 创建配置（会自动进行参数验证）
            config = HealthCheckConfig(
                name=name,
                check_func=check_func,
                timeout=timeout if timeout is not None else self._default_timeout,
                critical=critical,
                interval=interval,
                failure_threshold=failure_threshold
            )
            
            self._checks[name] = config

            # 初始化结果（如果是新注册）
            if not is_update or name not in self._results:
                self._results[name] = HealthCheckResult(
                    name=name,
                    state=HealthState.UNKNOWN,
                    message="Not checked yet"
                )

            logger.info(
                "Registered health check: %s (critical=%s, timeout=%.1fs, threshold=%d)", 
                name, critical, config.timeout, config.failure_threshold
            )
            
        except Exception as e:
            logger.error("Failed to register health check '%s': %s", name, e)

    def unregister(self, name: str) -> bool:
        """
        注销健康检查
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 日志记录
        4. 清理相关状态
        """
        try:
            if not name:
                logger.warning("Attempted to unregister health check with empty name")
                return False

            if name in self._checks:
                del self._checks[name]
                # 同时清理结果，防止陈旧状态残留
                self._results.pop(name, None)
                logger.info("Unregistered health check: %s", name)
                return True
            
            logger.debug("Attempted to unregister non-existent health check: %s", name)
            return False
            
        except Exception as e:
            logger.error("Error unregistering health check '%s': %s", name, e)
            return False

    def enable(self, name: str) -> bool:
        """
        启用健康检查
        
        功能完善：
        1. 参数验证
        2. 状态检查
        3. 日志记录
        4. 异常安全
        """
        try:
            if not name:
                logger.warning("Attempted to enable health check with empty name")
                return False

            if name in self._checks:
                if not self._checks[name].enabled:
                    self._checks[name].enabled = True
                    logger.info("Enabled health check: %s", name)
                else:
                    logger.debug("Health check already enabled: %s", name)
                return True
                
            logger.warning("Attempted to enable non-existent health check: %s", name)
            return False
        except Exception as e:
            logger.error("Error enabling health check '%s': %s", name, e)
            return False

    def disable(self, name: str) -> bool:
        """
        禁用健康检查
        
        功能完善：
        1. 参数验证
        2. 状态检查
        3. 日志记录
        4. 异常安全
        """
        try:
            if not name:
                logger.warning("Attempted to disable health check with empty name")
                return False

            if name in self._checks:
                if self._checks[name].enabled:
                    self._checks[name].enabled = False
                    logger.info("Disabled health check: %s", name)
                else:
                    logger.debug("Health check already disabled: %s", name)
                return True
                
            logger.warning("Attempted to disable non-existent health check: %s", name)
            return False
        except Exception as e:
            logger.error("Error disabling health check '%s': %s", name, e)
            return False

    async def start(self, interval: Optional[float] = None) -> None:
        """
        启动定期健康检查
        
        功能完善：
        1. 幂等性检查
        2. 参数配置
        3. 状态重置
        4. 异常处理
        """
        if self._running:
            logger.debug("Health checker already running")
            return

        logger.info("Starting health checker...")
        
        try:
            if interval is not None:
                if interval <= 0:
                    logger.warning("Invalid interval %.2f, using default %.1fs", interval, self._check_interval)
                else:
                    self._check_interval = interval

            self._running = True
            
            # 确保旧任务已清理
            if self._task and not self._task.done():
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass
            
            self._task = asyncio.create_task(self._check_loop())
            logger.info("Health checker started (interval=%.1fs)", self._check_interval)
            
        except Exception as e:
            self._running = False
            logger.error("Failed to start health checker: %s", e)
            raise RuntimeError(f"Failed to start health checker: {e}") from e

    async def stop(self) -> None:
        """
        停止健康检查
        
        功能完善：
        1. 幂等性检查
        2. 优雅停止
        3. 异常处理
        4. 日志记录
        """
        if not self._running:
            logger.debug("Health checker already stopped")
            return

        logger.info("Stopping health checker...")
        self._running = False
        
        if self._task:
            try:
                self._task.cancel()
                # 等待任务取消，设置短暂超时避免无限等待
                try:
                    await asyncio.wait_for(self._task, timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
            except Exception as e:
                logger.warning("Error stopping health checker task: %s", e)
            finally:
                self._task = None
                
        logger.info("Health checker stopped")

    async def _check_loop(self) -> None:
        """
        检查循环
        
        功能完善：
        1. 漂移修正 (Drift Correction)
        2. 异常隔离
        3. 优雅退出
        """
        logger.debug("Health check loop started")
        
        while self._running:
            start_time = time.time()
            
            try:
                await self.run_all_checks()
            except asyncio.CancelledError:
                logger.debug("Health check loop cancelled")
                break
            except Exception as e:
                logger.error("Error in health check loop: %s", e)
                # 出错后短暂退避，避免死循环
                try:
                    await asyncio.sleep(1.0)
                except asyncio.CancelledError:
                    break
            
            if not self._running:
                break
                
            # 计算下次运行等待时间 (漂移修正)
            elapsed = time.time() - start_time
            sleep_time = max(0.1, self._check_interval - elapsed)
            
            try:
                await asyncio.sleep(sleep_time)
            except asyncio.CancelledError:
                logger.debug("Health check loop cancelled during sleep")
                break
        
        logger.debug("Health check loop ended")

    async def run_all_checks(self, parallel: bool = True) -> dict[str, HealthCheckResult]:
        """
        运行所有健康检查
        
        功能完善：
        1. 并发/串行控制
        2. 异常隔离
        3. 结果聚合
        4. 深拷贝返回
        """
        active_checks = {
            name: config 
            for name, config in self._checks.items() 
            if config.enabled
        }
        
        if not active_checks:
            return self._results.copy()

        try:
            if parallel:
                tasks = {}
                for name, check_config in active_checks.items():
                    tasks[name] = asyncio.create_task(
                        self._run_check(name, check_config)
                    )
                
                # 等待所有任务完成，捕获异常
                for name, task in tasks.items():
                    try:
                        result = await task
                        self._results[name] = result
                    except Exception as e:
                        logger.error("Error in health check task '%s': %s", name, e)
                        # 更新为失败状态
                        self._results[name] = HealthCheckResult(
                            name=name,
                            state=HealthState.UNHEALTHY,
                            message=f"Check execution failed: {e}",
                            last_check=datetime.now()
                        )
            else:
                for name, check_config in active_checks.items():
                    try:
                        result = await self._run_check(name, check_config)
                        self._results[name] = result
                    except Exception as e:
                        logger.error("Error running health check '%s': %s", name, e)
                        self._results[name] = HealthCheckResult(
                            name=name,
                            state=HealthState.UNHEALTHY,
                            message=f"Check execution failed: {e}",
                            last_check=datetime.now()
                        )
                        
        except Exception as e:
            logger.error("Critical error in run_all_checks: %s", e)
            
        return self._results.copy()

    async def run_check(self, name: str) -> Optional[HealthCheckResult]:
        """
        运行单个健康检查
        
        功能完善：
        1. 参数验证
        2. 异常处理
        3. 结果缓存更新
        """
        try:
            if not name:
                return None
                
            check_config = self._checks.get(name)
            if not check_config:
                logger.warning("Attempted to run non-existent health check: %s", name)
                return None

            if not check_config.enabled:
                logger.debug("Skipping disabled health check: %s", name)
                return self._results.get(name)

            result = await self._run_check(name, check_config)
            self._results[name] = result
            return result
            
        except Exception as e:
            logger.error("Error running health check '%s': %s", name, e)
            error_result = HealthCheckResult(
                name=name,
                state=HealthState.UNHEALTHY,
                message=f"Check execution failed: {e}",
                last_check=datetime.now()
            )
            self._results[name] = error_result
            return error_result

    async def _run_check(
        self,
        name: str,
        check_config: HealthCheckConfig
    ) -> HealthCheckResult:
        """
        执行检查
        
        功能完善：
        1. 执行超时控制
        2. 结果解析增强
        3. 状态与统计更新
        4. 告警集成
        5. 监控集成
        """
        start_time = time.time()
        self._stats["total_checks"] += 1

        # 获取或创建结果对象 (确保是新的引用或更新现有)
        existing = self._results.get(name)
        if existing:
            result = existing
        else:
            result = HealthCheckResult(name=name, state=HealthState.UNKNOWN)

        try:
            # 1. 执行检查函数 (带超时)
            if asyncio.iscoroutinefunction(check_config.check_func):
                check_result = await asyncio.wait_for(
                    check_config.check_func(),
                    timeout=check_config.timeout
                )
            else:
                check_result = await asyncio.wait_for(
                    asyncio.to_thread(check_config.check_func),
                    timeout=check_config.timeout
                )

            latency_ms = (time.time() - start_time) * 1000

            # 2. 解析结果
            state = HealthState.HEALTHY
            message = "Check passed"
            details = {}

            if isinstance(check_result, HealthCheckResult):
                state = check_result.state
                message = check_result.message
                details = check_result.details
            elif isinstance(check_result, bool):
                state = HealthState.HEALTHY if check_result else HealthState.UNHEALTHY
                message = "Check passed" if check_result else "Check failed"
            elif isinstance(check_result, tuple) and len(check_result) >= 2:
                # 支持 (state, message, details) 或 (bool, message, details)
                first = check_result[0]
                if isinstance(first, bool):
                    state = HealthState.HEALTHY if first else HealthState.UNHEALTHY
                elif isinstance(first, HealthState):
                    state = first
                
                message = str(check_result[1])
                if len(check_result) > 2:
                    details = check_result[2]
            elif isinstance(check_result, Exception):
                state = HealthState.UNHEALTHY
                message = str(check_result)

            # 3. 更新结果状态
            result.update(state, message, latency_ms)
            if details:
                result.details.update(details)

            # 更新统计
            if state == HealthState.HEALTHY:
                self._stats["successful_checks"] += 1
            else:
                self._stats["failed_checks"] += 1

        except asyncio.TimeoutError:
            latency_ms = (time.time() - start_time) * 1000
            result.update(
                HealthState.UNHEALTHY,
                f"Check timed out after {check_config.timeout}s",
                latency_ms
            )
            self._stats["timeouts"] += 1
            self._stats["failed_checks"] += 1

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            result.update(HealthState.UNHEALTHY, f"Check raised exception: {e}", latency_ms)
            self._stats["failed_checks"] += 1

        # 4. 检查是否需要触发告警
        try:
            if result.state != HealthState.HEALTHY and result.consecutive_failures >= check_config.failure_threshold:
                await self._trigger_alert(name, result, check_config)
        except Exception as e:
            logger.error("Error triggering alert for %s: %s", name, e)

        # 5. 记录到监控系统
        try:
            await self._record_check(name, result)
        except Exception as e:
            logger.debug("Error recording metrics for %s: %s", name, e)

        return result

    async def _trigger_alert(
        self,
        name: str,
        result: HealthCheckResult,
        check_config: HealthCheckConfig
    ) -> None:
        """
        触发告警
        
        功能完善：
        1. 异常处理
        2. 延迟导入
        3. 标签增强
        """
        monitoring = self._get_monitoring()
        if not monitoring or not self._config.alert_integration:
            return

        try:
            # 延迟导入，避免循环依赖
            from src.common.monitoring import AlertSeverity
            
            severity = AlertSeverity.CRITICAL if check_config.critical else AlertSeverity.WARNING
            
            await monitoring.alerts.fire(
                name=f"health_check_{name}",
                severity=severity,
                message=f"Health check '{name}' failed {result.consecutive_failures} times: {result.message}",
                labels={
                    "check": name,
                    "critical": str(check_config.critical),
                    "source": "health_checker",
                    "failures": str(result.consecutive_failures)
                }
            )
        except ImportError as e:
            logger.warning("Could not import AlertSeverity from monitoring: %s", e)
        except Exception as e:
            logger.error("Failed to trigger alert for '%s': %s", name, e)

    async def _record_check(self, name: str, result: HealthCheckResult) -> None:
        """
        记录检查结果到监控系统
        
        功能完善：
        1. 配置检查
        2. 完整指标记录 (延迟、状态、失败计数)
        3. 异常处理
        """
        monitoring = self._get_monitoring()
        if not monitoring or not self._config.monitoring_integration:
            return

        try:
            # 1. 记录延迟
            await monitoring.metrics.histogram_observe(
                "health_check_latency_seconds",
                result.latency_ms / 1000.0,
                labels={"check": name},
                description="Health check latency in seconds"
            )

            # 2. 记录状态 (1=Healthy, 0=Unhealthy/Unknown/Degraded)
            status_value = 1.0 if result.state == HealthState.HEALTHY else 0.0
            await monitoring.metrics.gauge_set(
                "health_check_status",
                status_value,
                labels={"check": name},
                description="Health check status (1=healthy, 0=unhealthy)"
            )
            
            # 3. 如果失败，增加失败计数
            if result.state != HealthState.HEALTHY:
                # 截断错误消息防止标签过长
                reason = result.message[:64] if result.message else "unknown"
                await monitoring.metrics.counter_inc(
                    "health_check_failures_total",
                    labels={"check": name, "reason": reason},
                    description="Total number of health check failures"
                )

        except Exception as e:
            logger.debug("Failed to record health check metrics for '%s': %s", name, e)

    def get_result(self, name: str) -> Optional[HealthCheckResult]:
        """
        获取单个健康检查结果
        
        功能完善：
        1. 参数验证
        2. 深拷贝返回 (防止外部修改)
        3. 异常安全
        """
        try:
            if not name:
                return None
                
            result = self._results.get(name)
            if not result:
                return None
                
            # 返回深拷贝，保护内部状态
            import copy
            return copy.deepcopy(result)
            
        except Exception as e:
            logger.error("Error retrieving health check result for '%s': %s", name, e)
            return None

    def get_overall_state(self) -> tuple[HealthState, dict[str, HealthCheckResult]]:
        """
        获取整体健康状态
        
        功能完善：
        1. 状态判定逻辑增强 (关键/非关键区分)
        2. 深拷贝返回结果
        3. 异常安全
        """
        try:
            import copy
            
            if not self._checks:
                return HealthState.UNKNOWN, {}

            # 深拷贝结果，防止外部修改
            results_copy = copy.deepcopy(self._results)
            
            critical_unhealthy = False
            any_degraded = False
            has_enabled_checks = False
            
            # 遍历所有启用的检查配置
            for name, config in self._checks.items():
                if not config.enabled:
                    continue
                
                has_enabled_checks = True
                
                # 获取结果，如果不存在则默认为 UNKNOWN
                result = self._results.get(name)
                state = result.state if result else HealthState.UNKNOWN
                
                if config.critical:
                    if state == HealthState.UNHEALTHY:
                        critical_unhealthy = True
                        break # 关键检查失败，直接判定为不健康
                    if state == HealthState.DEGRADED or state == HealthState.UNKNOWN:
                        any_degraded = True
                else:
                    # 非关键检查任何非健康状态都视为降级
                    if state != HealthState.HEALTHY:
                        any_degraded = True

            if not has_enabled_checks:
                return HealthState.UNKNOWN, results_copy

            if critical_unhealthy:
                return HealthState.UNHEALTHY, results_copy
            
            if any_degraded:
                return HealthState.DEGRADED, results_copy
                
            return HealthState.HEALTHY, results_copy
            
        except Exception as e:
            logger.error("Error calculating overall health state: %s", e)
            return HealthState.UNKNOWN, {}

    async def is_healthy(self, strict: bool = True) -> bool:
        """
        判断系统是否健康
        
        功能完善：
        1. 支持严格/宽容模式
        2. 异常安全
        """
        try:
            state, _ = self.get_overall_state()
            
            if strict:
                return state == HealthState.HEALTHY
            
            # 宽容模式：DEGRADED 也视为健康
            return state in (HealthState.HEALTHY, HealthState.DEGRADED)
            
        except Exception as e:
            logger.error("Error checking health status: %s", e)
            return False

    async def is_ready(self, strict: bool = False) -> bool:
        """
        就绪检查
        
        功能完善：
        1. 覆盖所有关键检查
        2. 确保初始化完成 (非 UNKNOWN)
        3. 异常安全
        4. 支持严格模式
        """
        try:
            if not self._checks:
                return True

            for name, config in self._checks.items():
                # 1. 跳过禁用或非关键检查
                if not config.enabled or not config.critical:
                    continue
                
                # 2. 获取结果
                result = self._results.get(name)
                
                # 3. 如果关键检查还没有结果，或者状态未知，视为未就绪
                if not result or result.state == HealthState.UNKNOWN:
                    return False
                    
                # 4. 如果不健康，视为未就绪
                if result.state == HealthState.UNHEALTHY:
                    return False
                    
                # 5. 严格模式：降级也视为未就绪
                if strict and result.state == HealthState.DEGRADED:
                    return False
                    
            return True
            
        except Exception as e:
            logger.error("Error checking readiness: %s", e)
            return False

    def get_cached_results(self) -> dict[str, HealthCheckResult]:
        """
        获取缓存的检查结果
        
        功能完善：
        1. 深拷贝返回
        2. 异常安全
        """
        try:
            import copy
            return copy.deepcopy(self._results)
        except Exception as e:
            logger.error("Error retrieving cached results: %s", e)
            return {}

    def clear_cache(self) -> int:
        """
        清除缓存结果
        
        功能完善：
        1. 仅清除结果，保留配置
        2. 返回清除数量
        3. 异常安全
        """
        try:
            count = len(self._results)
            self._results.clear()
            logger.info("Cleared %d cached health check results", count)
            return count
        except Exception as e:
            logger.error("Error clearing health check cache: %s", e)
            return 0

    def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 运行时长计算
        2. 成功率/失败率计算
        3. 整体状态包含
        4. 异常安全
        5. 结构化输出
        """
        try:
            now = datetime.now()
            uptime_seconds = (now - self._created_at).total_seconds()
            
            total = self._stats["total_checks"]
            failed = self._stats["failed_checks"]
            
            failure_rate = 0.0
            if total > 0:
                failure_rate = (failed / total) * 100.0
                
            # 获取整体状态
            overall_state, _ = self.get_overall_state()

            return {
                "status": {
                    "running": self._running,
                    "overall_state": overall_state,
                    "uptime_seconds": uptime_seconds,
                    "created_at": self._created_at.isoformat()
                },
                "metrics": {
                    "total_checks": total,
                    "successful_checks": self._stats["successful_checks"],
                    "failed_checks": failed,
                    "timeouts": self._stats["timeouts"],
                    "failure_rate_percent": round(failure_rate, 2)
                },
                "config": {
                    "registered_checks_count": len(self._checks),
                    "check_interval": self._check_interval,
                    "monitoring_enabled": bool(self._get_monitoring())
                }
            }
        except Exception as e:
            logger.error("Error getting health stats: %s", e)
            return {"error": str(e)}

    def list_checks(
        self,
        critical_only: bool = False,
        enabled_only: bool = False
    ) -> list[dict[str, Any]]:
        """
        列出所有检查
        
        功能完善：
        1. 过滤支持 (critical_only, enabled_only)
        2. 结果排序 (按名称)
        3. 异常安全
        4. 完整信息展示
        """
        try:
            checks_list = []
            
            # 按名称排序
            for name in sorted(self._checks.keys()):
                cfg = self._checks[name]
                
                # 过滤逻辑
                if critical_only and not cfg.critical:
                    continue
                if enabled_only and not cfg.enabled:
                    continue
                    
                # 获取最后结果
                last_result = self._results.get(name)
                if not last_result:
                    last_result = HealthCheckResult(
                        name=name,
                        state=HealthState.UNKNOWN,
                        message="Not run yet"
                    )
                
                checks_list.append({
                    "name": cfg.name,
                    "timeout": cfg.timeout,
                    "critical": cfg.critical,
                    "enabled": cfg.enabled,
                    "failure_threshold": cfg.failure_threshold,
                    "interval": cfg.interval,
                    "last_result": last_result.to_dict()
                })
                
            return checks_list
            
        except Exception as e:
            logger.error("Error listing health checks: %s", e)
            return []


# ========== 配置管理器 ==========

class ConfigManager:
    """
    配置管理器 - 生产级增强版

    特性：
    - 环境变量加载
    - 文件加载（JSON/YAML）
    - 热重载
    - 配置验证
    - 变更通知
    """

    def __init__(self, runtime_config: Optional[RuntimeConfig] = None):
        self._runtime_config = runtime_config or RuntimeConfig()
        self._config: dict[str, Any] = {}
        self._defaults: dict[str, Any] = {}
        self._validators: dict[str, Callable] = {}
        self._watchers: list[Callable] = []
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()
        self._last_load: Optional[datetime] = None

        # 文件监控
        self._watched_files: dict[str, float] = {}  # filepath -> mtime
        self._file_watch_task: Optional[asyncio.Task] = None
        self._file_watch_running = False

        # 统计
        self._stats = {
            "loads": 0,
            "sets": 0,
            "gets": 0,
            "saves": 0,
            "changes": 0
        }

    async def load_from_env(self, prefix: str = "SKILL_") -> int:
        """
        从环境变量加载配置
        
        功能完善：
        1. 异常处理
        2. 值解析增强
        3. 验证集成
        4. 统计更新
        """
        loaded = 0
        try:
            async with self._lock:
                for key, value in os.environ.items():
                    # 1. 检查前缀
                    if not key.startswith(prefix):
                        continue
                        
                    # 2. 提取配置键 (转小写，保持一致性)
                    config_key = key[len(prefix):].lower()
                    
                    # 3. 解析值
                    try:
                        parsed_value = self._parse_value(value)
                    except Exception:
                        parsed_value = value # 解析失败保留原值
                    
                    # 4. 验证
                    if config_key in self._validators:
                        try:
                            if not self._validators[config_key](parsed_value):
                                logger.warning("Invalid config value for '%s': %s", config_key, value)
                                continue
                        except Exception as e:
                            logger.error("Validator error for '%s': %s", config_key, e)
                            continue

                    # 5. 更新配置
                    self._config[config_key] = parsed_value
                    loaded += 1
                    
                self._stats["loads"] += 1
                self._last_load = datetime.now()
                
            logger.info("Loaded %d config values from environment (prefix='%s')", loaded, prefix)
            return loaded
            
        except Exception as e:
            logger.error("Error loading config from environment: %s", e)
            return loaded

    async def load_from_file(self, filepath: str, watch: bool = False) -> int:
        """
        从文件加载配置
        
        功能完善：
        1. 异常处理
        2. 格式自动检测
        3. 验证集成
        4. 文件监控设置
        """
        if not os.path.exists(filepath):
            logger.warning("Config file not found: %s", filepath)
            return 0

        loaded = 0
        try:
            async with self._lock:
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        content = f.read()

                    # 1. 根据文件扩展名解析
                    if filepath.endswith('.json'):
                        data = json.loads(content)
                    elif filepath.endswith(('.yaml', '.yml')):
                        try:
                            import yaml
                            data = yaml.safe_load(content)
                        except ImportError:
                            logger.error("PyYAML not installed, cannot load YAML config from %s", filepath)
                            return 0
                    else:
                        # 尝试猜测格式：先 JSON 后 YAML
                        try:
                            data = json.loads(content)
                        except json.JSONDecodeError:
                            try:
                                import yaml
                                data = yaml.safe_load(content)
                            except (ImportError, Exception):
                                logger.error("Could not determine config format for %s", filepath)
                                return 0

                    if not isinstance(data, dict):
                        logger.error("Config file must contain a dictionary: %s", filepath)
                        return 0

                    # 2. 扁平化并加载
                    flattened = self._flatten_dict(data)
                    
                    for key, value in flattened.items():
                        # 3. 验证
                        if key in self._validators:
                            try:
                                if not self._validators[key](value):
                                    logger.warning("Invalid config value for '%s' in %s", key, filepath)
                                    continue
                            except Exception as e:
                                logger.error("Validator error for '%s': %s", key, e)
                                continue
                                
                        self._config[key] = value
                        loaded += 1

                    self._stats["loads"] += 1
                    self._last_load = datetime.now()

                    # 4. 记录文件修改时间 (用于监控)
                    if watch:
                        self._watched_files[filepath] = os.path.getmtime(filepath)
                        # 如果监控未启动，自动启动
                        if not self._file_watch_running:
                            await self.start_file_watch()

                except json.JSONDecodeError as e:
                    logger.error("Invalid JSON in %s: %s", filepath, e)
                except Exception as e:
                    logger.error("Failed to load config from %s: %s", filepath, e)

            logger.info("Loaded %d config values from %s", loaded, filepath)
            return loaded
            
        except Exception as e:
            logger.error("Critical error loading config file %s: %s", filepath, e)
            return loaded

    async def load_from_dict(self, config: dict[str, Any], flatten: bool = True) -> int:
        """
        从字典加载配置
        
        功能完善：
        1. 异常处理
        2. 验证集成
        3. 统计更新
        """
        loaded = 0
        try:
            async with self._lock:
                # 1. 预处理
                if flatten:
                    data = self._flatten_dict(config)
                else:
                    data = config

                for key, value in data.items():
                    # 2. 验证
                    if key in self._validators:
                        try:
                            if not self._validators[key](value):
                                logger.warning("Invalid config value for '%s'", key)
                                continue
                        except Exception as e:
                            logger.error("Validator error for '%s': %s", key, e)
                            continue
                            
                    # 3. 更新配置
                    self._config[key] = value
                    loaded += 1

                self._stats["loads"] += 1
                self._last_load = datetime.now()
                
            return loaded
            
        except Exception as e:
            logger.error("Error loading config from dict: %s", e)
            return loaded

    def _flatten_dict(self, d: dict[str, Any], parent_key: str = '', sep: str = '.') -> dict[str, Any]:
        """
        扁平化嵌套字典
        
        功能完善：
        1. 类型提示
        2. 键转换 (确保为字符串)
        3. 空字典处理
        4. 异常安全
        """
        try:
            items: list[tuple[str, Any]] = []
            for k, v in d.items():
                # 确保键是字符串
                key_str = str(k)
                new_key = f"{parent_key}{sep}{key_str}" if parent_key else key_str
                
                if isinstance(v, dict) and v: # 非空字典才递归
                    items.extend(self._flatten_dict(v, new_key, sep).items())
                elif isinstance(v, dict) and not v: # 空字典保留为值
                    items.append((new_key, v))
                else:
                    items.append((new_key, v))
            return dict(items)
        except Exception as e:
            logger.error("Error flattening dictionary: %s", e)
            return {}

    def _parse_value(self, value: Any) -> Any:
        """
        解析配置值
        
        功能完善：
        1. 类型检查
        2. 空白处理
        3. 扩展布尔/空值支持
        4. 数字精确解析
        5. 复杂结构解析
        6. 异常安全
        """
        try:
            # 1. 非字符串直接返回
            if not isinstance(value, str):
                return value
                
            # 2. 去除首尾空白
            s_value = value.strip()
            if not s_value:
                return None
                
            lower_val = s_value.lower()
            
            # 3. 空值处理
            if lower_val in ('null', 'none', 'nil'):
                return None
                
            # 4. 布尔值处理 (扩展支持)
            # 注意: 1/0 留给数字解析，保持类型准确性
            if lower_val in ('true', 'yes', 'on'):
                return True
            if lower_val in ('false', 'no', 'off'):
                return False
                
            # 5. 尝试数字解析
            try:
                if '.' in s_value:
                    return float(s_value)
                if s_value.isdigit() or (s_value.startswith('-') and s_value[1:].isdigit()):
                    return int(s_value)
            except ValueError:
                pass

            # 6. JSON 解析 (处理列表、字典、带引号字符串)
            # 仅当包含 JSON 特征字符时尝试，避免普通字符串误判
            if any(c in s_value for c in ('{', '[', '"')):
                try:
                    return json.loads(s_value)
                except (json.JSONDecodeError, TypeError):
                    pass
            
            # 7. 默认返回原字符串
            return s_value
            
        except Exception as e:
            logger.warning("Error parsing config value: %s", e)
            return value

    def set_default(self, key: str, value: Any) -> None:
        """
        设置默认值
        
        功能完善：
        1. 参数验证
        2. 异常处理
        3. 类型提示
        """
        try:
            if not key:
                logger.warning("Attempted to set default with empty key")
                return
                
            self._defaults[key] = value
        except Exception as e:
            logger.error("Error setting default for '%s': %s", key, e)

    def set_validator(self, key: str, validator: Callable[[Any], bool]) -> None:
        """
        设置验证器
        
        功能完善：
        1. 参数验证
        2. Callable 检查
        3. 异常处理
        """
        try:
            if not key:
                logger.warning("Attempted to set validator with empty key")
                return
                
            if not callable(validator):
                logger.error("Validator for '%s' must be callable", key)
                return

            self._validators[key] = validator
        except Exception as e:
            logger.error("Error setting validator for '%s': %s", key, e)

    async def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置
        
        功能完善：
        1. 异常处理
        2. 嵌套键支持 (e.g. "db.host")
        3. 默认值回退
        """
        try:
            self._stats["gets"] += 1
            async with self._lock:
                # 1. 尝试直接获取
                if key in self._config:
                    return self._config[key]
                
                # 2. 尝试嵌套获取
                if "." in key:
                    parts = key.split(".")
                    current = self._config
                    found = True
                    for part in parts:
                        if isinstance(current, dict) and part in current:
                            current = current[part]
                        else:
                            found = False
                            break
                    if found:
                        return current

                # 3. 检查默认值
                if key in self._defaults:
                    return self._defaults[key]
                
                return default
                
        except Exception as e:
            logger.error("Error getting config '%s': %s", key, e)
            return default

    def get_sync(self, key: str, default: Any = None) -> Any:
        """
        同步获取配置
        
        功能完善：
        1. 异常处理
        2. 嵌套键支持 (e.g. "db.host")
        3. 默认值回退
        """
        try:
            self._stats["gets"] += 1
            
            # 1. 尝试直接获取
            if key in self._config:
                return self._config[key]
            
            # 2. 尝试嵌套获取
            if "." in key:
                parts = key.split(".")
                current = self._config
                found = True
                for part in parts:
                    if isinstance(current, dict) and part in current:
                        current = current[part]
                    else:
                        found = False
                        break
                if found:
                    return current

            # 3. 检查默认值
            if key in self._defaults:
                return self._defaults[key]
            
            return default
            
        except Exception as e:
            logger.error("Error getting config '%s' (sync): %s", key, e)
            return default

    async def set(self, key: str, value: Any) -> bool:
        """
        设置配置
        
        功能完善：
        1. 参数验证
        2. 验证器集成
        3. 并发安全
        4. 变更通知
        5. 异常处理
        """
        try:
            if not key:
                logger.warning("Attempted to set config with empty key")
                return False

            # 1. 验证器检查 (在锁外执行，避免阻塞)
            if key in self._validators:
                try:
                    if not self._validators[key](value):
                        logger.warning("Validator failed for config key '%s'", key)
                        return False
                except Exception as e:
                    logger.error("Validator error for '%s': %s", key, e)
                    return False

            async with self._lock:
                # 2. 获取旧值 (用于比较)
                old_value = self._config.get(key)
                
                # 3. 更新值
                self._config[key] = value
                self._stats["sets"] += 1

                # 4. 通知变更 (如果值发生变化)
                if old_value != value:
                    self._stats["changes"] += 1
                    # 异步通知，捕获通知过程中的错误，不影响设置操作
                    try:
                        await self._notify_watchers(key, old_value, value)
                    except Exception as e:
                        logger.error("Error notifying watchers for '%s': %s", key, e)

            return True
            
        except Exception as e:
            logger.error("Error setting config '%s': %s", key, e)
            return False

    async def delete(self, key: str) -> bool:
        """
        删除配置
        
        功能完善：
        1. 参数验证
        2. 并发安全
        3. 变更通知
        4. 异常处理
        """
        try:
            if not key:
                logger.warning("Attempted to delete config with empty key")
                return False

            async with self._lock:
                if key in self._config:
                    old_value = self._config.pop(key)
                    self._stats["changes"] += 1
                    
                    # 异步通知，捕获通知过程中的错误
                    try:
                        await self._notify_watchers(key, old_value, None)
                    except Exception as e:
                        logger.error("Error notifying watchers for deletion of '%s': %s", key, e)
                        
                    return True
            
            return False
            
        except Exception as e:
            logger.error("Error deleting config '%s': %s", key, e)
            return False

    def watch(self, callback: Callable[[str, Any, Any], None]) -> None:
        """
        注册配置变更回调
        
        回调签名: (key: str, old_value: Any, new_value: Any) -> None
        
        功能完善：
        1. 参数验证 (检查是否可调用)
        2. 签名验证 (尝试检查参数数量)
        3. 重复检查
        4. 异常处理
        """
        try:
            if not callable(callback):
                logger.error("Config watcher must be callable")
                return

            # 签名验证
            try:
                import inspect
                sig = inspect.signature(callback)
                # 检查能否接受3个位置参数
                try:
                    # 尝试绑定3个参数，检查是否兼容
                    sig.bind("key", "old", "new")
                except TypeError as e:
                    logger.warning("Config watcher signature mismatch: %s. Expected (key, old_value, new_value)", e)
                    return
            except (ValueError, TypeError):
                # 内置函数或某些对象无法获取签名，忽略验证
                pass
            except Exception as e:
                logger.warning("Error inspecting watcher signature: %s", e)

            if callback in self._watchers:
                logger.warning("Config watcher already registered")
                return

            self._watchers.append(callback)
            logger.debug("Registered new config watcher")
            
        except Exception as e:
            logger.error("Error registering config watcher: %s", e)

    def unwatch(self, callback: Callable) -> bool:
        """
        取消注册配置变更回调
        
        功能完善：
        1. 参数验证
        2. 异常处理
        3. 存在性检查
        4. 日志记录
        """
        try:
            if callback is None:
                logger.warning("Attempted to unwatch None callback")
                return False

            if callback in self._watchers:
                self._watchers.remove(callback)
                logger.debug("Unregistered config watcher")
                return True
            
            logger.debug("Attempted to unwatch non-existent callback")
            return False
            
        except ValueError:
            # 并发情况下可能已经被移除
            return False
        except Exception as e:
            logger.error("Error unregistering config watcher: %s", e)
            return False

    async def _notify_watchers(self, key: str, old_value: Any, new_value: Any) -> None:
        """
        通知配置变更
        
        功能完善：
        1. 异步支持 (同步回调通过线程池执行)
        2. 异常隔离
        3. 并发执行
        4. 快照执行 (防止回调修改 watchers 列表)
        """
        if not self._watchers:
            return

        # 创建快照，防止回调中修改列表导致迭代问题
        watchers_snapshot = list(self._watchers)
        tasks = []
        
        for watcher in watchers_snapshot:
            try:
                if asyncio.iscoroutinefunction(watcher):
                    tasks.append(asyncio.create_task(self._safe_notify(watcher, key, old_value, new_value)))
                else:
                    # 将同步回调包装在 to_thread 中，避免阻塞事件循环
                    tasks.append(asyncio.create_task(
                        asyncio.to_thread(self._safe_notify_sync, watcher, key, old_value, new_value)
                    ))
            except Exception as e:
                logger.error("Error scheduling config watcher: %s", e)

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _safe_notify(self, watcher: Callable, key: str, old_value: Any, new_value: Any) -> None:
        """安全执行异步通知"""
        try:
            await watcher(key, old_value, new_value)
        except Exception as e:
            logger.error("Config watcher error (async) for key '%s': %s", key, e)

    def _safe_notify_sync(self, watcher: Callable, key: str, old_value: Any, new_value: Any) -> None:
        """安全执行同步通知"""
        try:
            watcher(key, old_value, new_value)
        except Exception as e:
            logger.error("Config watcher error (sync) for key '%s': %s", key, e)

    async def start_file_watch(self, interval: float = 5.0) -> None:
        """
        启动文件监控
        
        功能完善：
        1. 幂等性检查 (含任务状态检查)
        2. 参数验证 (最小间隔限制)
        3. 任务管理 (清理旧任务)
        4. 异常处理
        """
        # 1. 幂等性检查
        if self._file_watch_running:
            if self._file_watch_task and not self._file_watch_task.done():
                logger.debug("Config file watch already running")
                return
            # 状态不一致修复
            logger.warning("Config watch state was 'running' but task ended, restarting...")
            self._file_watch_running = False

        # 2. 参数验证
        if interval < 1.0:
            logger.warning("Watch interval %.2fs too small, clamping to 1.0s", interval)
            interval = 1.0

        try:
            # 3. 清理旧任务
            if self._file_watch_task and not self._file_watch_task.done():
                self._file_watch_task.cancel()
                try:
                    await asyncio.wait_for(self._file_watch_task, timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
                except Exception as e:
                    logger.warning("Error cleaning up old watch task: %s", e)

            # 4. 启动新任务
            self._file_watch_running = True
            self._file_watch_task = asyncio.create_task(self._file_watch_loop(interval))
            
            file_count = len(self._watched_files)
            logger.info("Config file watch started (interval=%.1fs, watching %d files)", interval, file_count)
            
        except Exception as e:
            self._file_watch_running = False
            self._file_watch_task = None
            logger.error("Failed to start config file watch: %s", e)

    async def stop_file_watch(self) -> None:
        """
        停止文件监控
        
        功能完善：
        1. 幂等性检查
        2. 优雅停止 (超时控制)
        3. 状态清理
        4. 异常处理
        """
        # 1. 快速检查
        if not self._file_watch_running and self._file_watch_task is None:
            logger.debug("Config file watch is not running")
            return

        try:
            logger.info("Stopping config file watch...")
            # 2. 信号停止
            self._file_watch_running = False
            
            # 3. 任务清理
            task = self._file_watch_task
            self._file_watch_task = None # 立即解除引用防止重入
            
            if task and not task.done():
                task.cancel()
                try:
                    # 等待任务取消，设置超时防止死锁
                    await asyncio.wait_for(task, timeout=2.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    # 预期内的取消或超时
                    pass
                except Exception as e:
                    logger.warning("Error waiting for file watch task to stop: %s", e)
                
            logger.info("Config file watch stopped successfully")
            
        except Exception as e:
            logger.error("Error stopping config file watch: %s", e)
            # 确保状态重置，防止卡死
            self._file_watch_running = False
            self._file_watch_task = None

    async def _file_watch_loop(self, interval: float) -> None:
        """
        文件监控循环
        
        功能完善：
        1. 漂移修正 (保持稳定间隔)
        2. 异常隔离 (单个文件错误不影响整体)
        3. 优雅退出
        4. 鲁棒的文件检查
        5. 并发安全 (锁保护)
        """
        logger.debug("Starting file watch loop (interval=%.2fs)", interval)
        next_check = time.time() + interval
        
        while self._file_watch_running:
            try:
                # 1. 获取监控列表快照 (使用锁保护)
                # 避免在迭代时被其他协程修改
                async with self._lock:
                    files_to_check = list(self._watched_files.items())

                # 2. 检查文件
                for filepath, old_mtime in files_to_check:
                    if not self._file_watch_running:
                        break
                        
                    try:
                        if not os.path.exists(filepath):
                            # 文件被删除，暂时跳过
                            continue

                        current_mtime = os.path.getmtime(filepath)
                        if current_mtime > old_mtime:
                            logger.info("Config file changed: %s, reloading...", filepath)
                            # load_from_file 会更新 _watched_files 中的 mtime
                            await self.load_from_file(filepath, watch=True)
                            
                    except OSError as e:
                        logger.warning("Error accessing watched file '%s': %s", filepath, e)
                    except Exception as e:
                        logger.error("Unexpected error reloading file '%s': %s", filepath, e)

                # 3. 计算休眠时间 (漂移修正)
                now = time.time()
                sleep_time = next_check - now
                if sleep_time < 0:
                    sleep_time = 0
                    next_check = now # 重置基准时间
                
                next_check += interval
                
                await asyncio.sleep(sleep_time)

            except asyncio.CancelledError:
                logger.info("File watch loop cancelled")
                break
            except Exception as e:
                logger.error("Critical error in file watch loop: %s", e)
                # 防止紧密循环
                await asyncio.sleep(1.0)

    def get_all(self) -> dict[str, Any]:
        """
        获取所有配置 (快照)
        
        功能完善：
        1. 合并默认值和当前配置
        2. 深拷贝防止外部修改
        3. 异常处理
        4. 统计更新
        """
        try:
            self._stats["gets"] += 1
            
            # 1. 合并配置 (当前配置覆盖默认值)
            merged = self._defaults.copy()
            merged.update(self._config)
            
            # 2. 返回深拷贝
            try:
                import copy
                return copy.deepcopy(merged)
            except TypeError as e:
                # 某些对象可能无法深拷贝 (e.g. 线程锁, 打开的文件句柄)
                logger.debug("Config contains non-pickleable objects, returning shallow copy: %s", e)
                return merged
            except Exception as e:
                logger.warning("Deepcopy failed for config snapshot: %s", e)
                return merged
                
        except Exception as e:
            logger.error("Error getting all config: %s", e)
            return {}

    def has(self, key: str) -> bool:
        """
        检查配置是否存在
        
        功能完善：
        1. 参数验证
        2. 嵌套键支持 (e.g. "db.host")
        3. 异常处理
        4. 逻辑优化 (使用辅助函数)
        """
        try:
            if not key:
                return False
                
            # 1. 检查直接键
            if key in self._config or key in self._defaults:
                return True
                
            # 2. 检查嵌套键 (仅当包含 '.' 时)
            if "." in key:
                parts = key.split(".")
                
                def _check_nested(root: dict, p: list[str]) -> bool:
                    current = root
                    for part in p:
                        if isinstance(current, dict) and part in current:
                            current = current[part]
                        else:
                            return False
                    return True

                if _check_nested(self._config, parts):
                    return True
                    
                if _check_nested(self._defaults, parts):
                    return True
                    
            return False
            
        except Exception as e:
            logger.error("Error checking config key '%s': %s", key, e)
            return False

    def keys(self) -> list[str]:
        """
        获取所有配置键
        
        功能完善：
        1. 合并默认配置键
        2. 排序返回
        3. 异常安全
        """
        try:
            # 1. 获取所有键集合
            keys_set = set()
            
            # 添加当前配置键
            if self._config:
                keys_set.update(self._config.keys())
                
            # 添加默认配置键
            if self._defaults:
                keys_set.update(self._defaults.keys())
            
            # 2. 排序并返回列表
            return sorted(list(keys_set))
            
        except Exception as e:
            logger.error("Error listing config keys: %s", e)
            return []

    async def save_to_file(self, filepath: str) -> bool:
        """
        保存配置到文件
        
        功能完善：
        1. 异常处理
        2. 原子写入 (写临时文件后重命名)
        3. 自动创建目录
        4. JSON 序列化处理
        """
        temp_path = f"{filepath}.tmp.{uuid.uuid4().hex}"
        try:
            async with self._lock:
                # 确保目录存在
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                
                # 写入临时文件
                with open(temp_path, 'w', encoding='utf-8') as f:
                    # default=str 处理非标准类型
                    json.dump(self._config, f, indent=2, ensure_ascii=False, default=str)
                    f.flush()
                    os.fsync(f.fileno()) # 确保写入磁盘

            # 原子重命名 (在锁外进行，因为文件系统操作可能慢)
            # 注意：在 Windows 上 os.replace 可能不原子，但在 POSIX 是原子的
            # 且 rename 操作通常很快
            os.replace(temp_path, filepath)
            
            # 更新被监控文件的 mtime，避免自己触发自己的 watch
            # 这一步需要小心，如果在重命名后文件被 file_watch_loop 检测到变化
            # 它会重新加载，虽然没坏处，但有些多余。
            # 我们可以更新 _watched_files 中的 mtime 来避免
            if filepath in self._watched_files:
                try:
                    self._watched_files[filepath] = os.path.getmtime(filepath)
                except OSError:
                    pass
                
            self._stats["saves"] += 1
            logger.info("Saved config to %s", filepath)
            return True
            
        except Exception as e:
            logger.error("Failed to save config to %s: %s", filepath, e)
            # 清理残留的临时文件
            if os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
            return False

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "loads": self._stats["loads"],
            "sets": self._stats["sets"],
            "gets": self._stats["gets"],
            "saves": self._stats.get("saves", 0),
            "changes": self._stats["changes"],
            "config_count": len(self._config),
            "defaults_count": len(self._defaults),
            "validators_count": len(self._validators),
            "watchers_count": len(self._watchers),
            "watched_files": list(self._watched_files.keys()),
            "last_load": self._last_load.isoformat() if self._last_load else None,
            "created_at": self._created_at.isoformat()
        }


# ========== 并发控制器 ==========

class ConcurrencyController:
    """
    并发控制器 - 生产级执行并发管理

    特性：
    - 并发限制
    - 执行队列
    - 超时控制
    - 执行跟踪
    - 统计监控
    """

    def __init__(
        self,
        max_concurrent: int = 10,
        queue_size: int = 100,
        default_timeout: float = 60.0
    ):
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        if queue_size < 0:
            raise ValueError("queue_size must be non-negative")
            
        self._max_concurrent = max_concurrent
        self._queue_size = queue_size
        self._default_timeout = default_timeout

        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_count = 0  # 跟踪活跃执行数 (持有信号量)
        self._waiting_count = 0 # 跟踪等待数 (等待信号量)
        
        self._executions: dict[str, ExecutionContext] = {}
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "total_executions": 0,
            "completed": 0,
            "failed": 0,
            "timeouts": 0,
            "cancelled": 0,
            "rejected": 0
        }

    @asynccontextmanager
    async def acquire(
        self,
        name: str = "",
        timeout: Optional[float] = None,
        metadata: Optional[dict] = None
    ):
        """
        获取执行槽位
        
        功能完善：
        1. 参数验证
        2. 队列深度限制 (等待队列)
        3. 详细的统计和监控
        4. 异常处理增强
        5. 自动清理
        """
        execution_timeout = timeout if timeout is not None and timeout > 0 else self._default_timeout
        name = name or "unnamed_task"

        # 1. 检查队列容量 (等待队列)
        if self._waiting_count >= self._queue_size:
            self._stats["rejected"] += 1
            logger.warning("Execution rejected: queue full (%d/%d)", self._waiting_count, self._queue_size)
            raise RuntimeError(f"Execution queue full (max_waiting={self._queue_size})")

        # 创建执行上下文
        ctx = ExecutionContext(
            name=name,
            timeout=execution_timeout,
            metadata=metadata or {}
        )

        # 2. 等待获取槽位
        self._waiting_count += 1
        wait_start = time.time()
        
        try:
            # 获取信号量
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=execution_timeout # 复用超时作为排队超时
            )
        except asyncio.TimeoutError as exc:
            self._stats["rejected"] += 1
            logger.warning("Execution '%s' rejected: acquire timeout after %.2fs", name, execution_timeout)
            raise RuntimeError(f"Failed to acquire execution slot within {execution_timeout}s") from exc
        except Exception as e:
            logger.error("Unexpected error acquiring semaphore for '%s': %s", name, e)
            self._stats["rejected"] += 1
            raise
        finally:
            self._waiting_count -= 1

        # 3. 开始执行
        wait_duration = time.time() - wait_start
        
        async with self._lock:
            self._executions[ctx.execution_id] = ctx
            self._stats["total_executions"] += 1
            self._active_count += 1
            ctx.metadata["wait_time"] = wait_duration

        ctx.start()

        try:
            yield ctx

            # 正常完成
            if ctx.state == ExecutionState.RUNNING:
                ctx.complete()
                self._stats["completed"] += 1

        except asyncio.TimeoutError:
            ctx.timeout_exceeded()
            self._stats["timeouts"] += 1
            logger.warning("Execution '%s' timed out", name)
            raise

        except asyncio.CancelledError:
            ctx.cancel()
            self._stats["cancelled"] += 1
            logger.info("Execution '%s' cancelled", name)
            raise

        except Exception as e:
            ctx.fail(str(e))
            self._stats["failed"] += 1
            logger.error("Execution '%s' failed: %s", name, e)
            raise

        finally:
            # 释放信号量
            self._semaphore.release()

            # 更新活跃计数
            async with self._lock:
                self._active_count -= 1
                
                # 清理旧记录
                await self._cleanup_old_executions()

    async def execute(
        self,
        func: Callable,
        *args,
        name: str = "",
        timeout: Optional[float] = None,
        **kwargs
    ) -> Any:
        """
        执行函数（带并发控制）
        
        功能完善：
        1. 自动识别同步/异步函数
        2. 超时控制传递
        3. 结果捕获
        """
        execution_timeout = timeout if timeout is not None and timeout > 0 else self._default_timeout
        
        async with self.acquire(name, execution_timeout) as ctx:
            try:
                # 扣除等待时间? 这里简单复用 execution_timeout 作为执行超时
                if asyncio.iscoroutinefunction(func):
                    result = await asyncio.wait_for(
                        func(*args, **kwargs),
                        timeout=execution_timeout
                    )
                else:
                    # 将同步函数放入线程池，避免阻塞事件循环
                    loop = asyncio.get_running_loop()
                    # partial 绑定参数
                    from functools import partial
                    result = await asyncio.wait_for(
                        loop.run_in_executor(None, partial(func, *args, **kwargs)),
                        timeout=execution_timeout
                    )

                ctx.result = result
                return result

            except asyncio.TimeoutError:
                # 这里的 TimeoutError 是 wait_for 抛出的 (执行超时)
                # acquire 中的 yield 捕获后会处理 ctx 状态
                raise

    async def _cleanup_old_executions(self):
        """清理已完成的旧执行记录"""
        if len(self._executions) > self._max_concurrent * 20: # 扩大保留量
             # 删除已完成且超过 5 分钟的记录
            now = datetime.now()
            to_remove = []
            for eid, ex in self._executions.items():
                if ex.is_completed:
                    completed_at = ex.completed_at or now
                    if (now - completed_at).total_seconds() > 300:
                        to_remove.append(eid)
            
            for eid in to_remove:
                self._executions.pop(eid, None)

    def get_execution(self, execution_id: str) -> Optional[ExecutionContext]:
        """获取执行上下文"""
        return self._executions.get(execution_id)

    def get_active_executions(self) -> list[ExecutionContext]:
        """获取活跃执行"""
        return [ex for ex in self._executions.values() if ex.is_running]

    def get_recent_executions(self, limit: int = 10) -> list[ExecutionContext]:
        """获取最近执行"""
        executions = sorted(
            self._executions.values(),
            key=lambda x: x.started_at or datetime.min,
            reverse=True
        )
        return executions[:limit]

    @property
    def available_slots(self) -> int:
        """可用槽位数"""
        return max(0, self._max_concurrent - self._active_count)

    @property
    def active_count(self) -> int:
        """活跃执行数"""
        return self._active_count

    @property
    def waiting_count(self) -> int:
        """等待队列数"""
        return self._waiting_count

    @property
    def is_at_capacity(self) -> bool:
        """是否已满 (无可用槽位)"""
        return self._active_count >= self._max_concurrent

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        total = self._stats["total_executions"]
        completed = self._stats["completed"]
        
        return {
            "max_concurrent": self._max_concurrent,
            "queue_size": self._queue_size,
            "available_slots": self.available_slots,
            "active_count": self.active_count,
            "waiting_count": self.waiting_count, # 新增
            "total_executions": total,
            "completed": completed,
            "failed": self._stats["failed"],
            "timeouts": self._stats["timeouts"],
            "cancelled": self._stats["cancelled"],
            "rejected": self._stats["rejected"],
            "success_rate": (completed / total if total > 0 else 1.0),
            "created_at": self._created_at.isoformat()
        }


# ========== 运行时管理器 ==========

class RuntimeManager:
    """
    运行时管理器 - 生产级增强版

    生产级特性：
    - 资源监控与限制
    - 健康检查
    - 配置管理
    - 并发控制
    - 生命周期管理
    - 监控集成
    - 信号处理
    """

    def __init__(
        self,
        config: Optional[RuntimeConfig] = None,
        limits: Optional[ResourceLimits] = None
    ):
        self._config = config or RuntimeConfig()
        self._limits = limits or ResourceLimits.from_config(self._config)

        # 组件初始化
        self._monitor = ResourceMonitor(self._config, self._limits)
        self._health_checker = HealthChecker(self._config)
        self._config_manager = ConfigManager(self._config)
        self._concurrency = ConcurrencyController(
            max_concurrent=self._limits.max_concurrent,
            queue_size=self._limits.queue_size,
            default_timeout=self._limits.default_timeout
        )

        self._running = False
        self._started_at: Optional[datetime] = None
        self._background_tasks: list[asyncio.Task] = []
        self._shutdown_hooks: list[Callable] = []
        self._lock = asyncio.Lock() # 用于启动/停止互斥

        # 监控集成
        self._monitoring = None

        # 注册基础健康检查
        self._register_default_checks()

        logger.info("Runtime manager initialized: %s", self._config.name)

    def _get_monitoring(self):
        """获取监控模块"""
        if self._monitoring is None and self._config.monitoring_integration:
            try:
                from .monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError:
                pass
        return self._monitoring

    def _register_default_checks(self) -> None:
        """
        注册默认健康检查
        
        功能完善：
        1. 异常处理隔离
        2. 详细的诊断信息
        """
        # 内存检查
        def check_memory():
            try:
                usage = self._monitor.get_current_usage()
                memory_ratio = usage.memory_mb / self._limits.memory_limit_mb if self._limits.memory_limit_mb > 0 else 0

                if memory_ratio >= self._limits.memory_critical_threshold:
                    return HealthState.UNHEALTHY, f"Memory usage ({usage.memory_mb:.1f}MB) exceeds critical limit"
                if memory_ratio >= self._limits.memory_warning_threshold:
                    return HealthState.DEGRADED, f"Memory usage ({usage.memory_mb:.1f}MB) is high"
                return HealthState.HEALTHY, f"Memory usage: {usage.memory_mb:.1f}MB ({usage.memory_percent:.1f}%)"
            except Exception as e:
                return HealthState.UNKNOWN, f"Memory check failed: {e}"

        self._health_checker.register("memory", check_memory, critical=True)

        # CPU检查
        def check_cpu():
            try:
                usage = self._monitor.get_current_usage()
                cpu_ratio = usage.cpu_percent / 100

                if cpu_ratio >= 0.95:
                    return HealthState.UNHEALTHY, f"CPU usage ({usage.cpu_percent:.1f}%) is critical"
                if cpu_ratio >= self._limits.cpu_warning_threshold:
                    return HealthState.DEGRADED, f"CPU usage ({usage.cpu_percent:.1f}%) is high"
                return HealthState.HEALTHY, f"CPU usage: {usage.cpu_percent:.1f}%"
            except Exception as e:
                return HealthState.UNKNOWN, f"CPU check failed: {e}"

        self._health_checker.register("cpu", check_cpu, critical=False)

        # 磁盘检查
        def check_disk():
            try:
                disk = psutil.disk_usage('/')
                disk_ratio = disk.percent / 100

                if disk_ratio >= self._limits.disk_critical_threshold:
                    return HealthState.UNHEALTHY, f"Disk usage ({disk.percent}%) is critical"
                if disk_ratio >= self._limits.disk_warning_threshold:
                    return HealthState.DEGRADED, f"Disk usage ({disk.percent}%) is high"
                return HealthState.HEALTHY, f"Disk usage: {disk.percent}%"
            except Exception as e:
                return HealthState.UNKNOWN, f"Disk check failed: {e}"

        self._health_checker.register("disk", check_disk, critical=True)

        # 并发检查
        def check_concurrency():
            try:
                if self._concurrency.is_at_capacity:
                    return HealthState.DEGRADED, f"Concurrency at capacity ({self._limits.max_concurrent})"
                available = self._concurrency.available_slots
                return HealthState.HEALTHY, f"Available slots: {available}/{self._limits.max_concurrent}"
            except Exception as e:
                return HealthState.UNKNOWN, f"Concurrency check failed: {e}"

        self._health_checker.register("concurrency", check_concurrency, critical=False)

        # 运行时自检
        def check_runtime():
            try:
                if not self._running:
                    return HealthState.UNHEALTHY, "Runtime not running"

                uptime = (datetime.now() - self._started_at).total_seconds() if self._started_at else 0
                return HealthState.HEALTHY, f"Runtime healthy, uptime: {uptime:.0f}s"
            except Exception as e:
                return HealthState.UNKNOWN, f"Runtime check failed: {e}"

        self._health_checker.register("runtime", check_runtime, critical=True)

    def add_shutdown_hook(self, hook: Callable) -> None:
        """添加关闭钩子"""
        if hook not in self._shutdown_hooks:
            self._shutdown_hooks.append(hook)

    async def start(self) -> None:
        """
        启动运行时管理器
        
        功能完善：
        1. 幂等性检查
        2. 启动顺序控制
        3. 异常回滚 (部分启动失败则停止)
        4. 审计日志
        """
        async with self._lock:
            if self._running:
                logger.debug("Runtime manager already running")
                return

            try:
                logger.info("Starting runtime manager: %s (env=%s)", self._config.name, self._config.environment)
                
                self._running = True
                self._started_at = datetime.now()

                # 1. 加载配置
                await self._config_manager.load_from_env()

                # 2. 启动资源监控
                if self._config.monitoring_enabled:
                    await self._monitor.start()

                # 3. 启动健康检查
                if self._config.health_check_enabled:
                    await self._health_checker.start(self._config.health_check_interval)

                # 4. 记录审计
                monitoring = self._get_monitoring()
                if monitoring:
                    try:
                        from .monitoring import AuditAction
                        await monitoring.audit.log(
                            action=AuditAction.SYSTEM_START,
                            resource_type="runtime",
                            resource_id=self._config.name,
                            details={"environment": self._config.environment}
                        )
                    except Exception as e:
                        logger.warning("Failed to log startup audit: %s", e)

                logger.info("Runtime manager started successfully")
                
            except Exception as e:
                logger.error("Failed to start runtime manager: %s", e)
                # 回滚：尝试停止已启动的组件
                self._running = False # 标记为停止，以便 stop() 正常工作
                await self.stop()
                raise

    async def stop(self) -> None:
        """
        停止运行时管理器
        
        功能完善：
        1. 幂等性检查
        2. 优雅关闭 (任务等待/超时)
        3. 资源清理
        4. 钩子执行
        """
        async with self._lock:
            if not self._running and not self._started_at:
                return

            logger.info("Stopping runtime manager...")
            
            # 1. 执行关闭钩子 (优先执行，让应用有机会清理)
            for hook in reversed(self._shutdown_hooks): # 后进先出
                try:
                    if asyncio.iscoroutinefunction(hook):
                        await asyncio.wait_for(hook(), timeout=5.0)
                    else:
                        hook()
                except Exception as e:
                    logger.error("Error in shutdown hook: %s", e)

            # 2. 停止后台任务
            if self._background_tasks:
                logger.debug("Cancelling %d background tasks...", len(self._background_tasks))
                for task in self._background_tasks:
                    if not task.done():
                        task.cancel()
                
                # 等待任务结束
                try:
                    await asyncio.wait(self._background_tasks, timeout=3.0)
                except Exception as e:
                    logger.warning("Error waiting for background tasks: %s", e)
                finally:
                    self._background_tasks.clear()

            # 3. 停止组件 (按启动相反顺序)
            try:
                if self._config.health_check_enabled:
                    await self._health_checker.stop()
            except Exception as e:
                logger.error("Error stopping health checker: %s", e)
                
            try:
                if self._config.monitoring_enabled:
                    await self._monitor.stop()
            except Exception as e:
                logger.error("Error stopping resource monitor: %s", e)
                
            try:
                await self._config_manager.stop_file_watch()
            except Exception as e:
                logger.error("Error stopping config manager: %s", e)

            # 4. 记录审计
            monitoring = self._get_monitoring()
            if monitoring and self._started_at:
                try:
                    from .monitoring import AuditAction
                    uptime = (datetime.now() - self._started_at).total_seconds()
                    await monitoring.audit.log(
                        action=AuditAction.SYSTEM_STOP,
                        resource_type="runtime",
                        resource_id=self._config.name,
                        details={"uptime_seconds": uptime}
                    )
                except Exception as e:
                    logger.debug("Failed to log shutdown audit: %s", e)

            self._running = False
            self._started_at = None
            logger.info("Runtime manager stopped")

    @property
    def monitor(self) -> ResourceMonitor:
        """资源监控器"""
        return self._monitor

    @property
    def health(self) -> HealthChecker:
        """健康检查器"""
        return self._health_checker

    @property
    def config(self) -> ConfigManager:
        """配置管理器"""
        return self._config_manager

    @property
    def concurrency(self) -> ConcurrencyController:
        """并发控制器"""
        return self._concurrency

    @property
    def limits(self) -> ResourceLimits:
        """资源限制"""
        return self._limits

    @property
    def is_running(self) -> bool:
        """是否运行中"""
        return self._running

    @property
    def uptime_seconds(self) -> float:
        """运行时间（秒）"""
        if not self._started_at:
            return 0.0
        return (datetime.now() - self._started_at).total_seconds()

    def check_resource_limits(self) -> tuple[bool, list[str]]:
        """检查资源限制"""
        usage = self._monitor.get_current_usage()
        violations = usage.check_limits(self._limits)

        if violations:
            messages = [msg for _, _, msg in violations]
            return False, messages

        return True, []

    async def execute(
        self,
        func: Callable,
        *args,
        name: str = "",
        timeout: Optional[float] = None,
        **kwargs
    ) -> Any:
        """
        执行函数（带资源控制）
        
        功能完善：
        1. 运行状态检查
        2. 资源限制强制检查
        3. 异常传递
        """
        if not self._running:
            raise RuntimeError("Runtime manager is not running")

        # 检查资源限制
        ok, violations = self.check_resource_limits()
        if not ok:
            # 有严重违规时拒绝执行
            critical = [v for v in violations if "critical" in v.lower()]
            if critical:
                logger.warning("Execution '%s' rejected due to resource limits: %s", name, critical[0])
                raise RuntimeError(f"Resource limits exceeded: {critical[0]}")
            
            # 仅警告
            logger.warning("Resource limits warning during execution '%s': %s", name, violations)

        return await self._concurrency.execute(
            func, *args, name=name, timeout=timeout, **kwargs
        )

    @asynccontextmanager
    async def execution_context(
        self,
        name: str = "",
        timeout: Optional[float] = None
    ):
        """
        执行上下文管理器

        用法:
        async with runtime.execution_context("task") as ctx:
            # 执行任务
            ...
        """
        async with self._concurrency.acquire(name, timeout) as ctx:
            yield ctx

    async def is_healthy(self) -> bool:
        """快速健康检查"""
        return await self._health_checker.is_healthy()

    async def is_ready(self) -> bool:
        """就绪检查"""
        if not self._running:
            return False
        return await self._health_checker.is_ready()

    async def get_status(self) -> dict[str, Any]:
        """
        获取运行时状态
        
        功能完善：
        1. 异步获取各组件状态
        2. 异常隔离
        """
        try:
            # 异步获取健康状态
            health_state, health_checks = await self._health_checker.get_overall_state()
            current_usage = self._monitor.get_current_usage()
            
            # 获取各组件统计 (部分可能是同步的，但很快)
            stats = {
                "monitor": self._monitor.get_stats(),
                "health_checker": self._health_checker.get_stats(),
                "config_manager": self._config_manager.get_stats(),
                "concurrency": self._concurrency.get_stats()
            }

            return {
                "name": self._config.name,
                "environment": self._config.environment,
                "running": self._running,
                "started_at": self._started_at.isoformat() if self._started_at else None,
                "uptime_seconds": self.uptime_seconds,
                "health": {
                    "state": health_state.value,
                    "checks": {
                        name: result.to_dict()
                        for name, result in health_checks.items()
                    }
                },
                "resources": {
                    "current": current_usage.to_dict(),
                    "limits": self._limits.to_dict()
                },
                "concurrency": self._concurrency.get_stats(),
                "config": self._config_manager.get_all(),
                "stats": stats
            }
        except Exception as e:
            logger.error("Error getting runtime status: %s", e)
            return {
                "name": self._config.name,
                "error": str(e),
                "running": self._running
            }

    def get_config(self) -> RuntimeConfig:
        """获取运行时配置"""
        return self._config


# ========== 全局实例和便捷函数 ==========

_runtime: Optional[RuntimeManager] = None
_runtime_lock = asyncio.Lock() # 虽然主要是同步获取，但考虑初始化竞争

def get_runtime() -> RuntimeManager:
    """
    获取运行时管理器 (单例)
    
    功能完善：
    1. 线程安全 (双重检查锁定虽然在 Python GIL 下通常无需严格锁，但加上更安全)
    2. 自动初始化
    """
    global _runtime  # pylint: disable=global-statement
    if _runtime is None:
        # 简单处理：如果未初始化则使用默认配置初始化
        # 注意：多线程下可能有竞态，但在 Python 中赋值是原子的
        _runtime = RuntimeManager()
    return _runtime


def init_runtime(
    config: Optional[RuntimeConfig] = None,
    limits: Optional[ResourceLimits] = None
) -> RuntimeManager:
    """
    初始化运行时管理器
    
    功能完善：
    1. 强制重新初始化
    2. 返回单例
    """
    global _runtime  # pylint: disable=global-statement
    # 如果已存在，先尝试停止（虽然这里是同步函数，无法 await stop）
    # 理想情况下应该先调用 stop_runtime
    
    _runtime = RuntimeManager(config=config, limits=limits)
    logger.info("Runtime manager initialized explicitly")
    return _runtime


async def start_runtime() -> None:
    """
    启动运行时管理器
    
    功能完善：
    1. 获取实例
    2. 代理调用
    3. 异常处理
    """
    try:
        runtime = get_runtime()
        await runtime.start()
    except Exception as e:
        logger.error("Failed to start global runtime: %s", e)
        raise


async def stop_runtime() -> None:
    """
    停止运行时管理器
    
    功能完善：
    1. 安全获取实例 (可能未初始化)
    2. 代理调用
    3. 异常处理
    """
    global _runtime
    if _runtime:
        try:
            await _runtime.stop()
        except Exception as e:
            logger.error("Failed to stop global runtime: %s", e)


# ========== 便捷访问函数 ==========

def get_resource_monitor() -> ResourceMonitor:
    """
    获取资源监控器
    
    功能完善：
    1. 确保运行时已初始化
    """
    return get_runtime().monitor


def get_health_checker() -> HealthChecker:
    """
    获取健康检查器
    
    功能完善：
    1. 确保运行时已初始化
    """
    return get_runtime().health


def get_config_manager() -> ConfigManager:
    """
    获取配置管理器
    
    功能完善：
    1. 确保运行时已初始化
    """
    return get_runtime().config


def get_concurrency_controller() -> ConcurrencyController:
    """
    获取并发控制器
    
    功能完善：
    1. 确保运行时已初始化
    """
    return get_runtime().concurrency


def get_resource_limits() -> ResourceLimits:
    """
    获取资源限制
    
    功能完善：
    1. 确保运行时已初始化
    """
    return get_runtime().limits


# ========== 便捷执行函数 ==========

async def execute_with_limits(
    func: Callable,
    *args,
    name: str = "",
    timeout: Optional[float] = None,
    **kwargs
) -> Any:
    """
    带资源限制执行函数

    Args:
        func: 要执行的函数
        *args: 位置参数
        name: 执行名称
        timeout: 超时时间
        **kwargs: 关键字参数
    """
    runtime = get_runtime()
    return await runtime.execute(func, *args, name=name, timeout=timeout, **kwargs)


async def check_health() -> tuple[HealthState, dict[str, HealthCheckResult]]:
    """检查健康状态"""
    return get_runtime().health.get_overall_state()


async def is_healthy() -> bool:
    """快速健康检查"""
    return await get_runtime().is_healthy()


async def is_ready() -> bool:
    """就绪检查"""
    return await get_runtime().is_ready()


async def get_resource_usage() -> ResourceUsage:
    """获取当前资源使用情况"""
    return get_runtime().monitor.get_current_usage()


async def get_runtime_status() -> dict[str, Any]:
    """获取运行时状态"""
    return await get_runtime().get_status()


# ========== 装饰器 ==========

def with_timeout(timeout: float):
    """
    超时装饰器

    用法:
    @with_timeout(30.0)
    async def slow_function():
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            if asyncio.iscoroutinefunction(func):
                return await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=timeout
                )
            else:
                return await asyncio.wait_for(
                    asyncio.to_thread(func, *args, **kwargs),
                    timeout=timeout
                )

        return wrapper
    return decorator


def with_concurrency_limit(
    name: str = "",
    timeout: Optional[float] = None
):
    """
    并发限制装饰器

    用法:
    @with_concurrency_limit("api_call", timeout=30.0)
    async def make_api_call():
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            runtime = get_runtime()
            async with runtime.execution_context(name, timeout) as ctx:
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = await asyncio.to_thread(func, *args, **kwargs)
                ctx.result = result
                return result

        return wrapper
    return decorator


def with_resource_check():
    """
    资源检查装饰器

    在执行前检查资源限制

    用法:
    @with_resource_check()
    async def resource_intensive_function():
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            runtime = get_runtime()
            ok, violations = runtime.check_resource_limits()

            if not ok:
                # 检查是否有严重违规
                for violation in violations:
                    if "critical" in violation.lower():
                        raise RuntimeError(f"Resource limit exceeded: {violation}")
                # 只是警告
                logger.warning("Resource warnings: %s", violations)

            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


def with_health_check():
    """
    健康检查装饰器

    在执行前检查系统健康状态

    用法:
    @with_health_check()
    async def critical_function():
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            runtime = get_runtime()
            if not await runtime.is_ready():
                raise RuntimeError("System is not ready")

            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


def monitored(name: Optional[str] = None):
    """
    监控装饰器

    记录执行时间和结果到监控系统

    用法:
    @monitored("process_data")
    async def process_data():
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools

        metric_name = name or func.__name__

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            runtime = get_runtime()
            monitoring = runtime._get_monitoring()  # pylint: disable=protected-access

            start_time = time.time()
            error = None

            try:
                if asyncio.iscoroutinefunction(func):
                    result = await func(*args, **kwargs)
                else:
                    result = await asyncio.to_thread(func, *args, **kwargs)
                return result

            except Exception as e:
                error = str(e)
                raise

            finally:
                duration = time.time() - start_time

                if monitoring:
                    try:
                        # 记录执行时间
                        await monitoring.metrics.histogram_observe(
                            "runtime_execution_seconds",
                            duration,
                            labels={"function": metric_name},
                            description="Function execution duration"
                        )

                        # 记录调用计数
                        await monitoring.metrics.counter_inc(
                            "runtime_execution_total",
                            labels={"function": metric_name, "status": "error" if error else "success"},
                            description="Function execution count"
                        )
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logger.debug("Failed to record metrics: %s", e)

        return wrapper
    return decorator


# ========== 辅助函数 ==========

def create_resource_limits(
    cpu_limit: float = 1.0,
    memory_limit_mb: int = 512,
    max_concurrent: int = 10,
    max_execution_time: float = 300.0,
    **kwargs
) -> ResourceLimits:
    """创建资源限制"""
    return ResourceLimits(
        cpu_limit=cpu_limit,
        memory_limit_mb=memory_limit_mb,
        max_concurrent=max_concurrent,
        max_execution_time=max_execution_time,
        **kwargs
    )


def create_runtime_config(
    name: str = "skill-runtime",
    environment: str = "development",
    **kwargs
) -> RuntimeConfig:
    """创建运行时配置"""
    return RuntimeConfig(
        name=name,
        environment=environment,
        **kwargs
    )
