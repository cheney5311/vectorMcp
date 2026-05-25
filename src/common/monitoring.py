"""
监控与审计模块 - 指标采集、链路追踪、审计日志

生产级特性：
- 指标采集（Prometheus格式）
- 链路追踪（分布式追踪）
- 审计日志
- 告警管理
- 健康检查
- 持久化支持
- 异步处理优化
- 告警规则引擎
- 资源生命周期管理
"""

import asyncio
import json
import logging
import os
import re
import time
import threading
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Union, AsyncIterator

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class MonitoringConfig(BaseModel):
    """监控配置"""
    # 服务信息
    service_name: str = Field(default="mcp-agent-server", description="服务名称")
    environment: str = Field(default="development", description="环境（development/staging/production）")

    # 指标配置
    metrics_enabled: bool = Field(default=True, description="启用指标采集")
    metrics_prefix: str = Field(default="mcp", description="指标名称前缀")
    metrics_retention_hours: int = Field(default=24, description="指标保留时间（小时）")
    default_histogram_buckets: list[float] = Field(
        default=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
        description="默认直方图桶"
    )

    # 链路追踪配置
    tracing_enabled: bool = Field(default=True, description="启用链路追踪")
    trace_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0, description="追踪采样率")
    trace_retention_minutes: int = Field(default=60, description="追踪保留时间（分钟）")
    max_traces: int = Field(default=10000, description="最大追踪数量")

    # 审计日志配置
    audit_enabled: bool = Field(default=True, description="启用审计日志")
    audit_max_logs: int = Field(default=100000, description="最大审计日志数量")
    audit_retention_days: int = Field(default=90, description="审计日志保留天数")

    # 告警配置
    alerts_enabled: bool = Field(default=True, description="启用告警")
    alert_cooldown_seconds: int = Field(default=300, description="相同告警冷却时间（秒）")
    max_active_alerts: int = Field(default=1000, description="最大活跃告警数量")

    # 健康检查配置
    health_check_timeout: float = Field(default=5.0, description="健康检查超时（秒）")
    health_check_interval: float = Field(default=30.0, description="健康检查间隔（秒）")

    # 持久化配置
    persistence_enabled: bool = Field(default=False, description="启用持久化")
    persistence_path: str = Field(default="./data/monitoring", description="持久化路径")
    persistence_interval: float = Field(default=60.0, description="持久化间隔（秒）")

    # 导出配置
    export_enabled: bool = Field(default=False, description="启用导出")
    export_endpoint: Optional[str] = Field(default=None, description="导出端点URL")
    export_interval: float = Field(default=15.0, description="导出间隔（秒）")

    @classmethod
    def from_env(cls) -> "MonitoringConfig":
        """
        从环境变量加载配置
        
        功能完善：
        1. 解析环境变量覆盖默认值
        2. 支持布尔值和列表类型的解析
        3. 强类型转换
        """
        # 辅助函数：解析布尔值
        def get_bool(key: str, default: bool) -> bool:
            val = os.getenv(key)
            if val is None:
                return default
            return val.lower() in ("true", "1", "yes", "on")
            
        # 辅助函数：解析浮点列表
        def get_list_float(key: str, default: list[float]) -> list[float]:
            val = os.getenv(key)
            if val is None:
                return default
            try:
                return [float(x.strip()) for x in val.split(",") if x.strip()]
            except ValueError:
                logger.warning("Failed to parse list float for %s, using default", key)
                return default

        return cls(
            # 服务信息
            service_name=os.getenv("MONITORING_SERVICE_NAME", "mcp-agent-server"),
            environment=os.getenv("MONITORING_ENVIRONMENT", "development"),
            
            # 指标配置
            metrics_enabled=get_bool("MONITORING_METRICS_ENABLED", True),
            metrics_prefix=os.getenv("MONITORING_METRICS_PREFIX", "mcp"),
            metrics_retention_hours=int(os.getenv("MONITORING_METRICS_RETENTION_HOURS", "24")),
            default_histogram_buckets=get_list_float(
                "MONITORING_HISTOGRAM_BUCKETS", 
                [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10]
            ),
            
            # 链路追踪
            tracing_enabled=get_bool("MONITORING_TRACING_ENABLED", True),
            trace_sample_rate=float(os.getenv("MONITORING_TRACE_SAMPLE_RATE", "1.0")),
            trace_retention_minutes=int(os.getenv("MONITORING_TRACE_RETENTION_MINUTES", "60")),
            max_traces=int(os.getenv("MONITORING_MAX_TRACES", "10000")),
            
            # 审计日志
            audit_enabled=get_bool("MONITORING_AUDIT_ENABLED", True),
            audit_max_logs=int(os.getenv("MONITORING_AUDIT_MAX_LOGS", "100000")),
            audit_retention_days=int(os.getenv("MONITORING_AUDIT_RETENTION_DAYS", "90")),
            
            # 告警配置
            alerts_enabled=get_bool("MONITORING_ALERTS_ENABLED", True),
            alert_cooldown_seconds=int(os.getenv("MONITORING_ALERT_COOLDOWN_SECONDS", "300")),
            max_active_alerts=int(os.getenv("MONITORING_MAX_ACTIVE_ALERTS", "1000")),
            
            # 健康检查
            health_check_timeout=float(os.getenv("MONITORING_HEALTH_CHECK_TIMEOUT", "5.0")),
            health_check_interval=float(os.getenv("MONITORING_HEALTH_CHECK_INTERVAL", "30.0")),
            
            # 持久化
            persistence_enabled=get_bool("MONITORING_PERSISTENCE_ENABLED", False),
            persistence_path=os.getenv("MONITORING_PERSISTENCE_PATH", "./data/monitoring"),
            persistence_interval=float(os.getenv("MONITORING_PERSISTENCE_INTERVAL", "60.0")),
            
            # 导出配置
            export_enabled=get_bool("MONITORING_EXPORT_ENABLED", False),
            export_endpoint=os.getenv("MONITORING_EXPORT_ENDPOINT"),
            export_interval=float(os.getenv("MONITORING_EXPORT_INTERVAL", "15.0"))
        )


# ========== 指标模块 ==========

class MetricType(Enum):
    """指标类型"""
    COUNTER = "counter"          # 计数器（只增不减）
    GAUGE = "gauge"              # 仪表盘（可增可减）
    HISTOGRAM = "histogram"      # 直方图（分布统计）
    SUMMARY = "summary"          # 摘要（百分位数）

    @classmethod
    def from_str(cls, value: str) -> "MetricType":
        """
        安全地从字符串创建实例
        
        功能完善：
        1. 大小写不敏感
        2. 异常处理
        3. 默认值回退
        """
        if not isinstance(value, str):
            logger.warning("Invalid metric type input: expected str, got %s", type(value))
            return cls.GAUGE
            
        try:
            return cls(value.lower())
        except ValueError:
            logger.warning("Unknown metric type: %s, falling back to GAUGE", value)
            return cls.GAUGE

    @property
    def description(self) -> str:
        """获取类型描述"""
        descriptions = {
            MetricType.COUNTER: "单调递增计数器",
            MetricType.GAUGE: "可变数值仪表盘",
            MetricType.HISTOGRAM: "数值分布直方图",
            MetricType.SUMMARY: "统计摘要"
        }
        return descriptions.get(self, "未知类型")

    @property
    def is_monotonic(self) -> bool:
        """是否是单调递增指标"""
        return self == MetricType.COUNTER

    @property
    def supports_buckets(self) -> bool:
        """是否支持分桶"""
        return self == MetricType.HISTOGRAM


@dataclass
class MetricLabel:
    """
    指标标签
    
    功能完善：
    1. 标签名验证（符合Prometheus规范）
    2. 值类型强制转换
    3. 字符串格式化
    """
    name: str
    value: str

    def __post_init__(self):
        # 强制转换为字符串
        if not isinstance(self.name, str):
            self.name = str(self.name)
        if not isinstance(self.value, str):
            self.value = str(self.value)
            
        # 验证标签名
        if not self._is_valid_name(self.name):
            # 自动清洗，保证生产环境不崩溃
            self.name = self._sanitize_name(self.name)

    @staticmethod
    def _is_valid_name(name: str) -> bool:
        """验证标签名是否符合 Prometheus 规范 [a-zA-Z_][a-zA-Z0-9_]*"""
        # 简单正则
        return bool(re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", name))

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """清洗标签名，替换非法字符为下划线"""
        # 将非法字符替换为 _
        sanitized = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        # 确保不以数字开头
        if sanitized and sanitized[0].isdigit():
            sanitized = "_" + sanitized
        return sanitized or "unknown_label"

    def __str__(self) -> str:
        """Prometheus 格式字符串"""
        # 转义值中的双引号和反斜杠
        escaped_value = self.value.replace("\\", "\\\\").replace('"', '\\"')
        return f'{self.name}="{escaped_value}"'


@dataclass
class Metric:
    """
    指标对象
    
    功能完善：
    1. 标签生成方法
    2. 类型验证
    3. 线程安全的更新操作（配合 Registry）
    4. Prometheus 格式化输出
    """
    name: str
    metric_type: MetricType
    description: str = ""
    labels: list[MetricLabel] = field(default_factory=list)
    value: float = 0.0
    # 直方图专用
    buckets: list[float] = field(default_factory=list)
    bucket_counts: dict[float, int] = field(default_factory=dict)
    sum_value: float = 0.0
    count: int = 0
    # 元数据
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        # 验证指标名
        if not re.match(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$", self.name):
            # 自动清洗
            self.name = re.sub(r"[^a-zA-Z0-9_:]", "_", self.name)
            if self.name[0].isdigit():
                self.name = "_" + self.name
                
        # 初始化直方图桶
        if self.metric_type == MetricType.HISTOGRAM and not self.bucket_counts:
            # 确保 buckets 是有序的
            self.buckets.sort()
            self.bucket_counts = {b: 0 for b in self.buckets}

    def get_label_key(self) -> str:
        """获取标签键（用于存储和查找）"""
        if not self.labels:
            return ""
        return ",".join(f"{l.name}={l.value}" for l in sorted(self.labels, key=lambda x: x.name))

    def get_prometheus_label_str(self) -> str:
        """获取 Prometheus 格式的标签字符串"""
        if not self.labels:
            return ""
        return "{" + ",".join(str(l) for l in sorted(self.labels, key=lambda x: x.name)) + "}"
    
    def update(self, value: float):
        """更新指标值（基础更新，不涉及锁）"""
        self.timestamp = datetime.now()
        
        if self.metric_type == MetricType.COUNTER:
            if value < 0:
                logger.warning("Counter %s cannot be decreased", self.name)
                return
            self.value += value
            
        elif self.metric_type == MetricType.GAUGE:
            self.value = value
            
        elif self.metric_type == MetricType.HISTOGRAM:
            self.sum_value += value
            self.count += 1
            # 更新桶 (非累积，找到第一个符合的桶即停止)
            # 注意：Prometheus 导出时会计算累积值
            for bucket in self.buckets:
                if value <= bucket:
                    self.bucket_counts[bucket] = self.bucket_counts.get(bucket, 0) + 1
                    break
            
            # 如果没有找到桶（比所有桶都大），则只记录到 sum/count，不进入具体 bucket
            # (Prometheus 规范中，+Inf 桶会自动包含所有 count)
                    
        else:
            self.value = value

    def inc(self, value: float = 1.0):
        """增加计数"""
        if self.metric_type == MetricType.GAUGE:
            self.value += value
            self.timestamp = datetime.now()
        else:
            self.update(value)

    def dec(self, value: float = 1.0):
        """减少计数（仅 Gauge）"""
        if self.metric_type == MetricType.GAUGE:
            self.value -= value
            self.timestamp = datetime.now()
        else:
            logger.warning("Metric type %s does not support decrease", self.metric_type)


class MetricsRegistry:
    """
    指标注册表 - 生产级增强版

    特性：
    - 线程安全的指标存储
    - 支持持久化和恢复
    - 指标清理和保留策略
    - 统计信息和导出
    """

    def __init__(self, config: Optional[MonitoringConfig] = None):
        self._config = config or MonitoringConfig()
        self._metrics: dict[str, dict[str, Metric]] = {}  # name -> label_key -> metric
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()
        self._last_cleanup = datetime.now()

        # 统计
        self._stats = {
            "total_writes": 0,
            "total_reads": 0,
            "cleanup_count": 0
        }

    def _get_or_create_metric(
        self,
        name: str,
        metric_type: MetricType,
        description: str = "",
        labels: Optional[list[MetricLabel]] = None,
        buckets: Optional[list[float]] = None
    ) -> Metric:
        """
        获取或创建指标
        
        功能完善：
        1. 类型一致性检查
        2. 自动生成 label key
        3. 指标缓存管理
        """
        labels = labels or []
        # 生成标准化 label key
        label_key = ",".join(f"{lbl.name}={lbl.value}" for lbl in sorted(labels, key=lambda x: x.name))

        # 添加指标前缀
        if self._config.metrics_prefix and not name.startswith(self._config.metrics_prefix):
            full_name = f"{self._config.metrics_prefix}_{name}"
        else:
            full_name = name

        # 初始化字典结构
        if full_name not in self._metrics:
            self._metrics[full_name] = {}

        if label_key not in self._metrics[full_name]:
            # 创建新指标
            metric = Metric(
                name=full_name,
                metric_type=metric_type,
                description=description,
                labels=labels,
                buckets=buckets or self._config.default_histogram_buckets
            )
            self._metrics[full_name][label_key] = metric
        else:
            # 检查现有指标类型是否一致
            existing = self._metrics[full_name][label_key]
            if existing.metric_type != metric_type:
                logger.error(
                    "Metric type mismatch for %s: expected %s, got %s. Re-creating metric.",
                    full_name, existing.metric_type, metric_type
                )
                # 覆盖旧指标
                metric = Metric(
                    name=full_name,
                    metric_type=metric_type,
                    description=description,
                    labels=labels,
                    buckets=buckets or self._config.default_histogram_buckets
                )
                self._metrics[full_name][label_key] = metric

        return self._metrics[full_name][label_key]

    def _make_labels(self, labels: Optional[dict[str, str]]) -> list[MetricLabel]:
        """
        创建标签列表
        
        功能完善：
        1. 自动过滤空键值
        2. 自动转换为字符串
        3. 异常捕获
        """
        if not labels:
            return []
            
        result = []
        for k, v in labels.items():
            if not k:  # 跳过空键
                continue
                
            try:
                # MetricLabel 内部会进行进一步的清洗和验证
                result.append(MetricLabel(str(k), str(v)))
            except Exception as e:
                logger.warning("Failed to create label %s=%s: %s", k, v, e)
                
        return result

    async def counter_inc(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[dict[str, str]] = None,
        description: str = ""
    ) -> None:
        """
        计数器增加
        
        功能完善：
        1. 值验证（必须非负）
        2. 使用 Metric 对象的方法更新
        3. 异常捕获
        """
        if not self._config.metrics_enabled:
            return
            
        if value < 0:
            logger.warning("Counter increment value must be non-negative: %s", value)
            return

        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                metric = self._get_or_create_metric(
                    name, MetricType.COUNTER, description, label_list
                )
                
                # 使用 Metric 对象的方法更新，确保一致性
                metric.update(value)
                
                self._stats["total_writes"] += 1
        except Exception as e:
            logger.error("Failed to increment counter %s: %s", name, e)

    async def gauge_set(
        self,
        name: str,
        value: float,
        labels: Optional[dict[str, str]] = None,
        description: str = ""
    ) -> None:
        """
        仪表盘设置
        
        功能完善：
        1. 使用 Metric 对象方法更新
        2. 异常捕获
        3. 线程安全
        """
        if not self._config.metrics_enabled:
            return

        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                metric = self._get_or_create_metric(
                    name, MetricType.GAUGE, description, label_list
                )
                
                # 使用 update 方法，自动更新时间戳
                metric.update(value)
                
                self._stats["total_writes"] += 1
        except Exception as e:
            logger.error("Failed to set gauge %s: %s", name, e)

    async def gauge_inc(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[dict[str, str]] = None,
        description: str = ""
    ) -> None:
        """
        仪表盘增加
        
        功能完善：
        1. 使用 Metric.inc
        2. 异常捕获
        """
        if not self._config.metrics_enabled:
            return
            
        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                metric = self._get_or_create_metric(
                    name, MetricType.GAUGE, description, label_list
                )
                
                metric.inc(value)
                
                self._stats["total_writes"] += 1
        except Exception as e:
            logger.error("Failed to inc gauge %s: %s", name, e)

    async def gauge_dec(
        self,
        name: str,
        value: float = 1.0,
        labels: Optional[dict[str, str]] = None,
        description: str = ""
    ) -> None:
        """
        仪表盘减少
        
        功能完善：
        1. 使用 Metric.dec
        2. 异常捕获
        3. 非负值警告
        """
        if not self._config.metrics_enabled:
            return
            
        if value < 0:
            logger.warning("Gauge decrement value usually should be non-negative: %s", value)
            
        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                metric = self._get_or_create_metric(
                    name, MetricType.GAUGE, description, label_list
                )
                
                metric.dec(value)
                
                self._stats["total_writes"] += 1
        except Exception as e:
            logger.error("Failed to dec gauge %s: %s", name, e)

    async def histogram_observe(
        self,
        name: str,
        value: float,
        labels: Optional[dict[str, str]] = None,
        description: str = "",
        buckets: Optional[list[float]] = None
    ) -> None:
        """
        直方图观察
        
        功能完善：
        1. 自动初始化
        2. 桶更新逻辑
        3. 异常捕获
        """
        if not self._config.metrics_enabled:
            return
            
        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                metric = self._get_or_create_metric(
                    name, MetricType.HISTOGRAM, description, label_list, buckets
                )
                
                # 使用 Metric 对象方法更新
                metric.update(value)
                
                self._stats["total_writes"] += 1
        except Exception as e:
            logger.error("Failed to observe histogram %s: %s", name, e)

    async def get_metric(
        self,
        name: str,
        labels: Optional[dict[str, str]] = None
    ) -> Optional[Metric]:
        """
        获取单个指标
        
        功能完善：
        1. 标签自动排序和 Key 生成
        2. 前缀自动处理
        3. 异常安全
        """
        try:
            async with self._lock:
                self._stats["total_reads"] += 1
                
                # 构建标准化的 Label Key
                label_list = self._make_labels(labels)
                label_key = ",".join(f"{lbl.name}={lbl.value}" for lbl in sorted(label_list, key=lambda x: x.name))

                # 检查带前缀和不带前缀的指标名
                possible_names = [name]
                if self._config.metrics_prefix and not name.startswith(self._config.metrics_prefix):
                    possible_names.append(f"{self._config.metrics_prefix}_{name}")
                
                for check_name in possible_names:
                    if check_name in self._metrics and label_key in self._metrics[check_name]:
                        return self._metrics[check_name][label_key]
                        
                return None
        except Exception as e:
            logger.error("Failed to get metric %s: %s", name, e)
            return None

    async def get_all_metrics(self) -> list[Metric]:
        """
        获取所有指标
        
        功能完善：
        1. 批量读取优化
        2. 异常安全
        """
        try:
            async with self._lock:
                self._stats["total_reads"] += 1
                result = []
                # 遍历所有名称空间
                for name_metrics in self._metrics.values():
                    # 遍历该名称下的所有 label 组合
                    result.extend(name_metrics.values())
                return result
        except Exception as e:
            logger.error("Failed to get all metrics: %s", e)
            return []

    async def get_metrics_by_name(self, name: str) -> list[Metric]:
        """
        按名称获取指标（所有标签组合）
        
        功能完善：
        1. 名称自动清洗和验证
        2. 支持带前缀和不带前缀的查询
        3. 异常安全
        """
        try:
            async with self._lock:
                self._stats["total_reads"] += 1
                
                # 自动清洗名称（与创建时逻辑一致）
                sanitized_name = name
                # 简单清洗：确保不含非法字符，与创建时一致
                if not re.match(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$", name):
                    sanitized_name = re.sub(r"[^a-zA-Z0-9_:]", "_", name)
                    if sanitized_name and sanitized_name[0].isdigit():
                        sanitized_name = "_" + sanitized_name

                # 检查带前缀和不带前缀
                # 使用集合去重
                possible_names = {name, sanitized_name}
                if self._config.metrics_prefix:
                    prefix = self._config.metrics_prefix
                    if not name.startswith(prefix):
                        possible_names.add(f"{prefix}_{name}")
                    if not sanitized_name.startswith(prefix):
                        possible_names.add(f"{prefix}_{sanitized_name}")
                
                for check_name in possible_names:
                    if check_name in self._metrics:
                        return list(self._metrics[check_name].values())
                        
                return []
        except Exception as e:
            logger.error("Failed to get metrics by name %s: %s", name, e)
            return []

    async def cleanup_old_metrics(self, retention_hours: Optional[int] = None) -> int:
        """
        清理过期指标
        
        功能完善：
        1. 清理逻辑增强（清理空指标集合）
        2. 异常安全
        3. 详细日志
        """
        retention = retention_hours or self._config.metrics_retention_hours
        cutoff = datetime.now() - timedelta(hours=retention)
        removed = 0

        try:
            async with self._lock:
                # 遍历所有指标名称
                for name in list(self._metrics.keys()):
                    # 遍历该名称下的所有 label key
                    for label_key in list(self._metrics[name].keys()):
                        metric = self._metrics[name][label_key]
                        if metric.timestamp < cutoff:
                            del self._metrics[name][label_key]
                            removed += 1
                    
                    # 如果该名称下没有指标了，清理名称入口
                    if not self._metrics[name]:
                        del self._metrics[name]

                self._stats["cleanup_count"] += 1
                self._last_cleanup = datetime.now()

            if removed > 0:
                logger.info("Cleaned up %d old metrics (older than %s hours)", removed, retention)
            else:
                logger.debug("No metrics cleaned up")
                
            return removed
        except Exception as e:
            logger.error("Failed to cleanup old metrics: %s", e)
            return 0

    async def reset_metric(
        self,
        name: str,
        labels: Optional[dict[str, str]] = None
    ) -> bool:
        """
        重置指标
        
        功能完善：
        1. 自动前缀处理
        2. 异常安全
        """
        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                label_key = ",".join(f"{lbl.name}={lbl.value}" for lbl in sorted(label_list, key=lambda x: x.name))

                # 检查带前缀和不带前缀的指标名
                possible_names = [name]
                if self._config.metrics_prefix and not name.startswith(self._config.metrics_prefix):
                    possible_names.append(f"{self._config.metrics_prefix}_{name}")
                
                for check_name in possible_names:
                    if check_name in self._metrics and label_key in self._metrics[check_name]:
                        metric = self._metrics[check_name][label_key]
                        metric.value = 0.0
                        metric.sum_value = 0.0
                        metric.count = 0
                        metric.bucket_counts = {b: 0 for b in metric.buckets}
                        metric.timestamp = datetime.now()
                        return True
                return False
        except Exception as e:
            logger.error("Failed to reset metric %s: %s", name, e)
            return False

    async def delete_metric(
        self,
        name: str,
        labels: Optional[dict[str, str]] = None
    ) -> bool:
        """
        删除指标
        
        功能完善：
        1. 自动前缀处理
        2. 清理空名称空间
        3. 异常安全
        """
        try:
            async with self._lock:
                label_list = self._make_labels(labels)
                label_key = ",".join(f"{lbl.name}={lbl.value}" for lbl in sorted(label_list, key=lambda x: x.name))

                # 检查带前缀和不带前缀的指标名
                possible_names = [name]
                if self._config.metrics_prefix and not name.startswith(self._config.metrics_prefix):
                    possible_names.append(f"{self._config.metrics_prefix}_{name}")
                
                for check_name in possible_names:
                    if check_name in self._metrics and label_key in self._metrics[check_name]:
                        del self._metrics[check_name][label_key]
                        
                        # 如果该名称下没有指标了，清理名称入口
                        if not self._metrics[check_name]:
                            del self._metrics[check_name]
                        
                        self._stats["cleanup_count"] += 1
                        return True
                return False
        except Exception as e:
            logger.error("Failed to delete metric %s: %s", name, e)
            return False

    async def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 异步并发安全
        2. 详细的指标类型统计
        """
        async with self._lock:
            metric_count = 0
            type_counts = defaultdict(int)
            
            for name_metrics in self._metrics.values():
                metric_count += len(name_metrics)
                for m in name_metrics.values():
                    type_counts[m.metric_type.value] += 1
            
            return {
                "metric_count": metric_count,
                "metric_names": len(self._metrics),
                "type_counts": dict(type_counts),
                "total_writes": self._stats["total_writes"],
                "total_reads": self._stats["total_reads"],
                "cleanup_count": self._stats["cleanup_count"],
                "last_cleanup": self._last_cleanup.isoformat(),
                "created_at": self._created_at.isoformat()
            }

    async def export_prometheus(self) -> str:
        """
        导出Prometheus格式
        
        功能完善：
        1. 使用 get_prometheus_label_str 确保转义一致性
        2. 支持时间戳
        3. 优化格式化逻辑
        4. 异常安全
        """
        lines = []
        try:
            metrics = await self.get_all_metrics()

            # 按名称分组
            by_name: dict[str, list[Metric]] = {}
            for metric in metrics:
                if metric.name not in by_name:
                    by_name[metric.name] = []
                by_name[metric.name].append(metric)

            for name, name_metrics in sorted(by_name.items()):
                first_metric = name_metrics[0]
                # 转义帮助信息中的特殊字符
                safe_desc = first_metric.description.replace("\\", "\\\\").replace("\n", " ")
                lines.append(f"# HELP {name} {safe_desc}")
                lines.append(f"# TYPE {name} {first_metric.metric_type.value}")

                for metric in name_metrics:
                    label_str = metric.get_prometheus_label_str()
                    
                    # 转换时间戳为毫秒
                    timestamp_ms = int(metric.timestamp.timestamp() * 1000)

                    if metric.metric_type == MetricType.COUNTER:
                        lines.append(f"{metric.name}{label_str} {metric.value} {timestamp_ms}")

                    elif metric.metric_type == MetricType.GAUGE:
                        lines.append(f"{metric.name}{label_str} {metric.value} {timestamp_ms}")

                    elif metric.metric_type == MetricType.HISTOGRAM:
                        cumulative = 0
                        for bucket in sorted(metric.buckets):
                            cumulative += metric.bucket_counts.get(bucket, 0)
                            
                            # 构建 bucket label
                            if label_str:
                                # 移除末尾的 '}'，添加 le，再加回 '}'
                                bucket_label = f'{label_str[:-1]},le="{bucket}"}}'
                            else:
                                bucket_label = f'{{le="{bucket}"}}'
                            
                            lines.append(f"{metric.name}_bucket{bucket_label} {cumulative} {timestamp_ms}")
                        
                        # 添加 +Inf bucket
                        if label_str:
                            inf_label = f'{label_str[:-1]},le="+Inf"}}'
                        else:
                            inf_label = '{le="+Inf"}'
                        
                        lines.append(f"{metric.name}_bucket{inf_label} {metric.count} {timestamp_ms}")
                        lines.append(f"{metric.name}_sum{label_str} {metric.sum_value} {timestamp_ms}")
                        lines.append(f"{metric.name}_count{label_str} {metric.count} {timestamp_ms}")

            return "\n".join(lines)
        except Exception as e:
            logger.error("Failed to export metrics to Prometheus format: %s", e)
            return ""

    async def export_json(self) -> list[dict[str, Any]]:
        """
        导出JSON格式
        
        功能完善：
        1. 异常安全
        2. 数据类型兼容性（Bucket key 转字符串）
        """
        try:
            metrics = await self.get_all_metrics()
            result = []
            for m in metrics:
                item = {
                    "name": m.name,
                    "type": m.metric_type.value,
                    "description": m.description,
                    "labels": {lbl.name: lbl.value for lbl in m.labels},
                    "value": m.value,
                    "sum": m.sum_value,
                    "count": m.count,
                    "timestamp": m.timestamp.isoformat()
                }
                
                # 特殊处理直方图 buckets
                if m.metric_type == MetricType.HISTOGRAM and m.bucket_counts:
                    # JSON key 必须是字符串
                    item["buckets"] = {str(k): v for k, v in m.bucket_counts.items()}
                else:
                    item["buckets"] = None
                    
                result.append(item)
            return result
        except Exception as e:
            logger.error("Failed to export metrics to JSON: %s", e)
            return []

    async def save_to_file(self, filepath: str) -> None:
        """
        保存到文件
        
        功能完善：
        1. 原子写入（先写临时文件再重命名）
        2. 自动创建目录
        3. 异常安全
        """
        try:
            data = await self.export_json()
            
            # 确保目录存在
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # 原子写入：写临时文件 -> 重命名
            temp_path = path.with_suffix(f".tmp.{uuid.uuid4().hex}")
            
            def _write():
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())

            # 在线程池中执行文件IO
            await asyncio.to_thread(_write)
            
            # 原子重命名
            temp_path.replace(path)
            
            logger.debug("Saved %d metrics to %s (atomic)", len(data), filepath)
        except Exception as e:
            logger.error("Failed to save metrics to file %s: %s", filepath, e)
            # 尝试清理临时文件
            if 'temp_path' in locals() and temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass

    async def load_from_file(self, filepath: str) -> int:
        """
        从文件加载
        
        功能完善：
        1. 异步非阻塞读取
        2. 数据校验和容错
        3. 异常处理
        """
        if not os.path.exists(filepath):
            return 0

        try:
            # 异步读取文件，避免阻塞事件循环
            def _read():
                with open(filepath, "r", encoding="utf-8") as f:
                    return json.load(f)
            
            data = await asyncio.to_thread(_read)
            
            if not isinstance(data, list):
                logger.error("Invalid metrics file format: expected list, got %s", type(data))
                return 0

            loaded = 0
            async with self._lock:
                for item in data:
                    try:
                        if not isinstance(item, dict):
                            continue
                            
                        name = item.get("name")
                        type_str = item.get("type")
                        if not name or not type_str:
                            continue

                        # 使用 from_str 安全转换
                        metric_type = MetricType.from_str(type_str)
                        
                        labels_data = item.get("labels", {})
                        labels = []
                        if isinstance(labels_data, dict):
                            labels = [MetricLabel(str(k), str(v)) for k, v in labels_data.items()]
                        
                        label_key = ",".join(f"{lbl.name}={lbl.value}" for lbl in sorted(labels, key=lambda x: x.name))

                        # 添加前缀处理逻辑，与 _get_or_create_metric 保持一致
                        # 但这里我们信任文件中的完整名称
                        if name not in self._metrics:
                            self._metrics[name] = {}

                        # 解析时间戳
                        timestamp = datetime.now()
                        if item.get("timestamp"):
                            try:
                                timestamp = datetime.fromisoformat(item["timestamp"])
                            except ValueError:
                                pass

                        metric = Metric(
                            name=name,
                            metric_type=metric_type,
                            description=item.get("description", ""),
                            labels=labels,
                            value=float(item.get("value", 0.0)),
                            sum_value=float(item.get("sum", 0.0)),
                            count=int(item.get("count", 0)),
                            timestamp=timestamp
                        )
                        
                        if metric_type == MetricType.HISTOGRAM and isinstance(item.get("buckets"), dict):
                            metric.bucket_counts = {}
                            for k, v in item["buckets"].items():
                                try:
                                    metric.bucket_counts[float(k)] = int(v)
                                except (ValueError, TypeError):
                                    continue
                            metric.buckets = sorted(list(metric.bucket_counts.keys()))

                        self._metrics[name][label_key] = metric
                        loaded += 1
                        
                    except Exception as e:
                        logger.warning("Failed to load metric item: %s", e)
                        continue

            logger.info("Loaded %d metrics from %s", loaded, filepath)
            return loaded

        except Exception as e:
            logger.error("Failed to load metrics from file %s: %s", filepath, e)
            return 0


# ========== 链路追踪模块 ==========

@dataclass
class Span:
    """追踪跨度"""
    trace_id: str
    span_id: str
    parent_span_id: Optional[str] = None
    operation_name: str = ""
    service_name: str = ""
    # 时间
    start_time: datetime = field(default_factory=datetime.now)
    end_time: Optional[datetime] = None
    duration_ms: float = 0.0
    # 状态
    status: str = "ok"  # ok, error
    error_message: Optional[str] = None
    # 标签和日志
    tags: dict[str, str] = field(default_factory=dict)
    logs: list[dict] = field(default_factory=list)

    def finish(self, status: str = "ok", error: Optional[str] = None):
        """
        完成跨度
        
        功能完善：
        1. 幂等性检查（防止重复结束）
        2. 状态验证
        3. 错误信息处理逻辑
        """
        if self.end_time:
            logger.debug("Span %s already finished", self.span_id)
            return

        self.end_time = datetime.now()
        # 确保 duration 非负
        duration = (self.end_time - self.start_time).total_seconds() * 1000
        self.duration_ms = max(0.0, duration)
        
        # 状态处理逻辑
        if error:
            self.status = "error"
            self.error_message = error
        else:
            # 仅当当前状态不是 error 时才更新（允许之前已设置为 error）
            if self.status != "error":
                self.status = status
            
        # 如果状态是 error 但没有错误信息，尝试补充默认信息
        if self.status == "error" and not self.error_message:
            self.error_message = "Unknown error"

    def add_tag(self, key: str, value: str):
        """
        添加标签
        
        功能完善：
        1. 状态检查（已完成的 Span 不能添加标签）
        2. 类型转换与验证
        3. 长度限制
        4. 数量限制
        """
        if self.end_time:
            logger.debug("Cannot add tag to finished span %s", self.span_id)
            return

        # 1. 类型转换
        try:
            key_str = str(key)
            value_str = str(value)
        except Exception:
            logger.warning("Failed to convert tag key/value to string for span %s", self.span_id)
            return

        # 2. 验证
        if not key_str:
            return

        # 3. 长度限制
        MAX_KEY_LEN = 64
        MAX_VALUE_LEN = 1024
        if len(key_str) > MAX_KEY_LEN:
            key_str = key_str[:MAX_KEY_LEN]
        if len(value_str) > MAX_VALUE_LEN:
            value_str = value_str[:MAX_VALUE_LEN] + "..."

        # 4. 数量限制
        MAX_TAGS = 64
        if len(self.tags) >= MAX_TAGS and key_str not in self.tags:
            logger.debug("Span %s reached max tags limit (%d)", self.span_id, MAX_TAGS)
            return

        self.tags[key_str] = value_str

    def log(self, message: str, **kwargs):
        """
        添加日志
        
        功能完善：
        1. 状态检查（已完成的 Span 不能添加日志）
        2. 类型转换与验证
        3. 长度限制
        4. 数量限制
        """
        if self.end_time:
            logger.debug("Cannot add log to finished span %s", self.span_id)
            return

        # 1. 消息验证
        try:
            message_str = str(message)
        except Exception:
            logger.warning("Failed to convert log message to string for span %s", self.span_id)
            return

        if not message_str:
            return

        # 2. 长度限制
        MAX_MSG_LEN = 2048
        if len(message_str) > MAX_MSG_LEN:
            message_str = message_str[:MAX_MSG_LEN] + "..."

        # 3. 数量限制
        MAX_LOGS = 100
        if len(self.logs) >= MAX_LOGS:
            logger.debug("Span %s reached max logs limit (%d)", self.span_id, MAX_LOGS)
            return

        # 4. 构建日志项
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "message": message_str,
        }
        
        # 5. 处理额外参数
        if kwargs:
            try:
                # 简单序列化检查，防止复杂对象导致问题
                for k, v in kwargs.items():
                    try:
                        # 尝试转换为字符串，避免非序列化对象
                        log_entry[str(k)] = str(v)
                    except Exception:
                        pass
            except Exception:
                pass

        self.logs.append(log_entry)

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 深拷贝（防止外部修改影响内部状态）
        2. JSON序列化友好
        3. 完整性保证
        """
        return {
            "trace_id": str(self.trace_id),
            "span_id": str(self.span_id),
            "parent_span_id": str(self.parent_span_id) if self.parent_span_id else None,
            "operation_name": str(self.operation_name),
            "service_name": str(self.service_name),
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_ms": float(self.duration_ms),
            "status": str(self.status),
            "error_message": str(self.error_message) if self.error_message else None,
            "tags": dict(self.tags),  # 浅拷贝即可，因为 value 都是 str
            "logs": [dict(log) for log in self.logs]  # 深拷贝日志列表
        }


class Tracer:
    """
    链路追踪器 - 生产级增强版

    特性：
    - 采样控制
    - 自动清理过期追踪
    - 导出支持
    - 上下文传播
    """

    def __init__(
        self,
        service_name: str = "mcp-agent-server",
        config: Optional[MonitoringConfig] = None
    ):
        self._service_name = service_name
        self._config = config or MonitoringConfig()
        self._traces: dict[str, list[Span]] = {}
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "total_traces": 0,
            "total_spans": 0,
            "sampled_out": 0,
            "errors": 0
        }

        # 当前活跃 span（用于上下文传播）
        self._active_spans: dict[str, Span] = {}

    def _should_sample(self, trace_id: Optional[str] = None) -> bool:
        """
        检查是否应该采样
        
        功能完善：
        1. 确定性采样（基于 trace_id）
        2. 强制采样（sample_rate >= 1.0）
        3. 关闭采样（tracing_enabled=False 或 sample_rate <= 0）
        """
        if not self._config.tracing_enabled:
            return False
            
        rate = self._config.trace_sample_rate
        if rate >= 1.0:
            return True
        if rate <= 0.0:
            return False
            
        # 如果提供了 trace_id，使用它进行确定性采样
        # 这样同一个 trace_id 在分布式系统中总是被一致地采样或不采样
        if trace_id:
            try:
                # 简单的哈希取模
                # 取 trace_id 的最后几位（如果是 UUID）或者哈希值
                # 这里假设 trace_id 是 UUID 字符串或类似随机字符串
                hash_val = hash(trace_id)
                # 归一化到 [0, 1)
                normalized_hash = (hash_val % 10000) / 10000.0
                should_sample = normalized_hash < rate
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Deterministic sampling for trace_id %s: %s (hash=%.4f, rate=%.2f)", 
                                trace_id, should_sample, normalized_hash, rate)
                return should_sample
            except Exception:
                pass

        # 随机采样
        import random
        return random.random() < rate

    async def start_trace(
        self,
        operation_name: str,
        trace_id: Optional[str] = None,
        tags: Optional[dict[str, str]] = None
    ) -> Optional[Span]:
        """
        开始新追踪
        
        功能完善：
        1. 传入 trace_id 给 _should_sample
        2. 标签添加安全性
        3. 日志记录
        """
        trace_id = trace_id or str(uuid.uuid4())
        
        # 使用 trace_id 进行采样判断
        if not self._should_sample(trace_id):
            self._stats["sampled_out"] += 1
            return None

        span_id = str(uuid.uuid4())[:16]

        span = Span(
            trace_id=trace_id,
            span_id=span_id,
            operation_name=operation_name,
            service_name=self._service_name
        )

        if tags:
            for key, value in tags.items():
                # 使用 Span 的 add_tag 方法，确保类型安全和限制
                span.add_tag(key, value)

        async with self._lock:
            self._stats["total_traces"] += 1
            self._stats["total_spans"] += 1
        
        self._active_spans[span_id] = span

        return span

    async def start_span(
        self,
        parent_span: Optional[Span],
        operation_name: str,
        tags: Optional[dict[str, str]] = None
    ) -> Optional[Span]:
        """
        开始子跨度
        
        功能完善：
        1. 自动关联父 Trace
        2. 父跨度状态传递
        3. 标签添加安全性
        """
        if parent_span is None:
            return self.start_trace(operation_name, tags=tags)

        span = Span(
            trace_id=parent_span.trace_id,
            span_id=str(uuid.uuid4())[:16],
            parent_span_id=parent_span.span_id,
            operation_name=operation_name,
            service_name=self._service_name
        )

        if tags:
            for key, value in tags.items():
                span.add_tag(key, value)

        async with self._lock:
            self._stats["total_spans"] += 1
        
        self._active_spans[span.span_id] = span

        return span

    async def finish_span(
        self,
        span: Optional[Span],
        status: str = "ok",
        error: Optional[str] = None
    ) -> None:
        """
        完成跨度并记录
        
        功能完善：
        1. 异常安全（确保 active_spans 清理）
        2. 内存保护（限制 traces 数量）
        3. 错误统计
        """
        if span is None:
            return

        try:
            span.finish(status, error)

            if status == "error":
                self._stats["errors"] += 1

            async with self._lock:
                if span.trace_id not in self._traces:
                    self._traces[span.trace_id] = []
                self._traces[span.trace_id].append(span)

                # 限制追踪数量
                if len(self._traces) > self._config.max_traces:
                    await self._cleanup_oldest_traces_locked(self._config.max_traces // 2)

            logger.debug(
                "Span finished: %s %s (duration=%.2fms, status=%s)",
                span.operation_name, span.span_id, span.duration_ms, span.status
            )
        except Exception as e:
            logger.error("Error finishing span %s: %s", span.span_id, e)
        finally:
            # 无论如何都要从活跃 span 中移除，防止内存泄漏
            self._active_spans.pop(span.span_id, None)

    async def _cleanup_oldest_traces_locked(self, keep_count: int) -> int:
        """
        清理最旧的追踪（需要在锁内调用）
        
        功能完善：
        1. 参数验证
        2. 性能优化（优先清理空追踪）
        3. 异常处理
        4. 日志记录
        """
        try:
            if keep_count < 0:
                logger.warning("Invalid keep_count %d, must be non-negative", keep_count)
                return 0

            current_count = len(self._traces)
            if current_count <= keep_count:
                return 0

            to_remove_count = current_count - keep_count
            removed = 0
            
            # 1. 优先清理空的 traces
            empty_traces = [tid for tid, spans in self._traces.items() if not spans]
            for tid in empty_traces:
                if removed >= to_remove_count:
                    break
                del self._traces[tid]
                removed += 1
                
            if removed >= to_remove_count:
                logger.debug("Cleaned up %d empty traces to meet limit", removed)
                return removed

            # 2. 如果还需要清理，则按时间排序清理最旧的
            remaining_to_remove = to_remove_count - removed
            if remaining_to_remove > 0:
                sorted_traces = sorted(
                    self._traces.items(),
                    key=lambda x: min((s.start_time for s in x[1]), default=datetime.min)
                )
                
                for trace_id, _ in sorted_traces[:remaining_to_remove]:
                    del self._traces[trace_id]
                    removed += 1

            if removed > 0:
                logger.info(
                    "Cleaned up %d traces to enforce limit of %d (current=%d)",
                    removed, keep_count, len(self._traces)
                )
            return removed

        except Exception as e:
            logger.error("Failed to cleanup oldest traces: %s", e)
            return 0

    async def get_trace(self, trace_id: str) -> Optional[list[Span]]:
        """
        获取追踪
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 返回副本（列表）
        """
        if not trace_id:
            logger.debug("get_trace called with empty trace_id")
            return None
            
        try:
            async with self._lock:
                spans = self._traces.get(trace_id)
                # 返回列表的浅拷贝，防止外部修改影响内部列表结构
                return list(spans) if spans else None
        except Exception as e:
            logger.error("Failed to get trace %s: %s", trace_id, e)
            return None

    async def get_recent_traces(self, limit: int = 100) -> list[list[Span]]:
        """
        获取最近的追踪
        
        功能完善：
        1. 参数验证
        2. 健壮的排序逻辑（按 Trace 中最早 Span 的开始时间）
        3. 异常安全
        4. 返回副本
        """
        if limit <= 0:
            return []
            
        try:
            async with self._lock:
                # 获取所有 trace 的引用
                all_traces = list(self._traces.values())
                
                # 辅助函数：获取 Trace 的开始时间
                def get_trace_start_time(trace_spans: list[Span]) -> datetime:
                    if not trace_spans:
                        return datetime.min
                    # 找到 trace 中最早开始的 span 时间
                    return min((s.start_time for s in trace_spans), default=datetime.min)

                # 按开始时间倒序排序
                all_traces.sort(key=get_trace_start_time, reverse=True)
                
                # 切片并返回每个 trace 列表的浅拷贝，防止外部修改内部结构
                return [list(trace) for trace in all_traces[:limit]]
                
        except Exception as e:
            logger.error("Failed to get recent traces: %s", e)
            return []

    async def cleanup_old_traces(self, retention_minutes: Optional[int] = None) -> int:
        """
        清理过期追踪
        
        功能完善：
        1. 参数验证
        2. 性能优化（空追踪处理）
        3. 异常安全
        4. 详细日志
        """
        try:
            retention = retention_minutes or self._config.trace_retention_minutes
            if retention < 0:
                logger.warning("Invalid retention_minutes %s, using default", retention)
                retention = self._config.trace_retention_minutes

            cutoff = datetime.now() - timedelta(minutes=retention)
            removed = 0

            async with self._lock:
                for trace_id in list(self._traces.keys()):
                    spans = self._traces.get(trace_id)
                    
                    # 1. 清理空追踪
                    if not spans:
                        del self._traces[trace_id]
                        removed += 1
                        continue

                    # 2. 检查追踪中最新的 span 是否过期
                    try:
                        # 找出该 trace 中最晚的结束时间（如果没有结束时间则用开始时间）
                        latest_activity = max(
                            (s.end_time or s.start_time for s in spans),
                            default=datetime.min
                        )
                        
                        if latest_activity < cutoff:
                            del self._traces[trace_id]
                            removed += 1
                    except Exception as e:
                        logger.warning("Error checking trace %s expiry: %s. Cleaning up just in case.", trace_id, e)
                        del self._traces[trace_id]
                        removed += 1

            if removed > 0:
                logger.info("Cleaned up %d old traces (retention=%d min)", removed, retention)
            else:
                logger.debug("No old traces to cleanup (retention=%d min)", retention)
                
            return removed
            
        except Exception as e:
            logger.error("Failed to cleanup old traces: %s", e)
            return 0

    async def get_trace_stats(self, trace_id: str) -> Optional[dict[str, Any]]:
        """
        获取追踪统计详情
        
        功能完善：
        1. 准确的耗时计算（Wall-clock vs Cumulative）
        2. 服务和操作概览
        3. 异常处理
        4. 根 Span 识别
        """
        if not trace_id:
            return None

        try:
            spans = await self.get_trace(trace_id)
            if not spans:
                return None

            # 基础数据提取
            start_times = [s.start_time for s in spans]
            end_times = [(s.end_time or s.start_time) for s in spans]
            
            if not start_times:
                return None

            trace_start = min(start_times)
            trace_end = max(end_times)
            
            # Wall-clock duration (实际经过时间)
            wall_clock_duration = (trace_end - trace_start).total_seconds() * 1000
            
            # Cumulative duration (所有 span 耗时总和，反映资源消耗)
            cumulative_duration = sum(s.duration_ms for s in spans)
            
            # 错误统计
            error_spans = [s for s in spans if s.status == "error"]
            
            # 唯一服务和操作
            services = set(s.service_name for s in spans if s.service_name)
            operations = set(s.operation_name for s in spans if s.operation_name)
            
            # 尝试查找 Root Span (没有父 Span 的 Span)
            root_span = next((s for s in spans if not s.parent_span_id), None)
            root_operation = root_span.operation_name if root_span else "unknown"

            return {
                "trace_id": trace_id,
                "root_operation": root_operation,
                "span_count": len(spans),
                "service_count": len(services),
                "services": list(services),
                "operations": list(operations),
                "start_time": trace_start.isoformat(),
                "end_time": trace_end.isoformat(),
                "duration_ms": max(0.0, wall_clock_duration), # Wall-clock
                "cumulative_duration_ms": cumulative_duration,
                "error_count": len(error_spans),
                "has_errors": len(error_spans) > 0,
                "error_details": [s.error_message for s in error_spans if s.error_message]
            }

        except Exception as e:
            logger.error("Failed to calculate stats for trace %s: %s", trace_id, e)
            return None

    def get_active_span(self, span_id: str) -> Optional[Span]:
        """
        获取活跃的 span
        
        功能完善：
        1. 参数验证
        2. 异常安全
        """
        if not span_id:
            return None
            
        try:
            return self._active_spans.get(span_id)
        except Exception as e:
            logger.warning("Failed to get active span %s: %s", span_id, e)
            return None

    async def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 异步并发安全
        2. 错误率计算
        3. 异常处理
        """
        try:
            async with self._lock:
                total_traces = self._stats["total_traces"]
                errors = self._stats["errors"]
                error_rate = 0.0
                if total_traces > 0:
                    error_rate = errors / total_traces

                return {
                    "total_traces": total_traces,
                    "total_spans": self._stats["total_spans"],
                    "sampled_out": self._stats["sampled_out"],
                    "errors": errors,
                    "error_rate": error_rate,
                    "active_traces": len(self._traces),
                    "active_spans": len(self._active_spans),
                    "sample_rate": self._config.trace_sample_rate,
                    "created_at": self._created_at.isoformat()
                }
        except Exception as e:
            logger.error("Failed to get tracer stats: %s", e)
            return {}

    async def export_traces(self, trace_ids: Optional[list[str]] = None) -> list[dict[str, Any]]:
        """
        导出追踪数据
        
        功能完善：
        1. 线程安全的数据快照
        2. 参数验证
        3. 异常处理
        4. 结构化输出
        """
        try:
            # 1. 在锁内获取数据快照
            async with self._lock:
                traces_to_export = []
                if trace_ids is not None:
                    # 如果指定了 trace_ids，只导出存在的
                    for tid in trace_ids:
                        spans = self._traces.get(tid)
                        if spans:
                            # 浅拷贝 spans 列表
                            traces_to_export.append(list(spans))
                else:
                    # 否则导出所有
                    for spans in self._traces.values():
                        if spans:
                            traces_to_export.append(list(spans))
                            
            # 2. 在锁外进行数据转换（耗时操作）
            result = []
            for spans in traces_to_export:
                if not spans:
                    continue
                    
                try:
                    # 使用第一条 span 的 trace_id
                    trace_id = spans[0].trace_id
                    
                    # 确保所有 span 都转换成功
                    span_dicts = [s.to_dict() for s in spans]
                    
                    result.append({
                        "trace_id": trace_id,
                        "span_count": len(spans),
                        "spans": span_dicts
                    })
                except Exception as e:
                    logger.warning("Failed to serialize trace content: %s", e)
                    continue
                    
            return result
            
        except Exception as e:
            logger.error("Failed to export traces: %s", e)
            return []

    async def load_from_file(self, filepath: str) -> int:
        """
        从文件加载追踪数据
        
        功能完善：
        1. 异步加载
        2. 数据校验
        """
        if not os.path.exists(filepath):
            return 0
            
        try:
            def _read():
                with open(filepath, "r", encoding="utf-8") as f:
                    return json.load(f)
            
            data = await asyncio.to_thread(_read)
            loaded_count = 0
            
            async with self._lock:
                for item in data:
                    trace_id = item.get("trace_id")
                    spans_data = item.get("spans", [])
                    if trace_id and spans_data:
                        spans = []
                        for s_data in spans_data:
                            # 重建 Span 对象
                            try:
                                span = Span(
                                    trace_id=s_data["trace_id"],
                                    span_id=s_data["span_id"],
                                    operation_name=s_data["operation_name"],
                                    parent_span_id=s_data.get("parent_id"),
                                    start_time=s_data["start_time"],
                                    end_time=s_data.get("end_time"),
                                    tags=s_data.get("tags", {}),
                                    logs=s_data.get("logs", [])
                                )
                                spans.append(span)
                            except Exception:
                                continue
                        
                        if spans:
                            self._traces[trace_id] = spans
                            loaded_count += 1
                            self._stats["total_traces"] += 1
                            self._stats["total_spans"] += len(spans)
            
            logger.info("Loaded %d traces from %s", loaded_count, filepath)
            return loaded_count
        except Exception as e:
            logger.error("Failed to load traces from file %s: %s", filepath, e)
            return 0

    async def save_to_file(self, filepath: str) -> None:
        """
        保存追踪数据到文件
        
        功能完善：
        1. 原子写入
        2. 目录自动创建
        """
        try:
            data = await self.export_traces()
            path = Path(filepath)
            path.parent.mkdir(parents=True, exist_ok=True)
            
            # 原子写入
            temp_path = path.with_suffix(f".tmp.{uuid.uuid4().hex}")
            def _write():
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                    f.flush()
                    os.fsync(f.fileno())
            
            await asyncio.to_thread(_write)
            temp_path.replace(path)
            
            logger.debug("Saved %d traces to %s", len(data), filepath)
        except Exception as e:
            logger.error("Failed to save traces to file %s: %s", filepath, e)
            if 'temp_path' in locals() and temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass

    @asynccontextmanager
    async def trace(
        self,
        operation_name: str,
        trace_id: Optional[str] = None,
        tags: Optional[dict[str, str]] = None
    ):
        """
        追踪上下文管理器
        
        功能完善：
        1. 支持外部传入 trace_id（用于分布式追踪上下文传递）
        2. 自动管理 Span 生命周期
        3. 异常自动捕获与状态记录
        """
        span = self.start_trace(operation_name, trace_id=trace_id, tags=tags)
        try:
            yield span
            if span:
                # 正常结束
                await self.finish_span(span, "ok")
        except Exception as e:
            if span:
                # 异常结束
                await self.finish_span(span, "error", str(e))
            raise

    @asynccontextmanager
    async def span(
        self,
        parent: Optional[Span],
        operation_name: str,
        tags: Optional[dict[str, str]] = None
    ):
        """
        子 Span 上下文管理器
        
        功能完善：
        1. 自动管理子 Span 生命周期
        2. 异常自动捕获与状态记录
        3. 优雅处理父 Span 为空或已结束的情况
        """
        child_span = self.start_span(parent, operation_name, tags=tags)
        try:
            yield child_span
            if child_span:
                # 正常结束
                await self.finish_span(child_span, "ok")
        except Exception as e:
            if child_span:
                # 异常结束
                await self.finish_span(child_span, "error", str(e))
            raise


# ========== 审计日志模块 ==========

class AuditAction(Enum):
    """审计操作类型"""
    # 技能相关
    SKILL_REGISTER = "skill.register"
    SKILL_UNREGISTER = "skill.unregister"
    SKILL_EXECUTE = "skill.execute"
    SKILL_UPDATE = "skill.update"
    SKILL_ENABLE = "skill.enable"
    SKILL_DISABLE = "skill.disable"

    # Agent相关
    AGENT_CREATE = "agent.create"
    AGENT_DELETE = "agent.delete"
    AGENT_EXECUTE = "agent.execute"
    AGENT_UPDATE = "agent.update"

    # 工作流相关
    WORKFLOW_CREATE = "workflow.create"
    WORKFLOW_DELETE = "workflow.delete"
    WORKFLOW_EXECUTE = "workflow.execute"
    WORKFLOW_UPDATE = "workflow.update"

    # 用户相关
    USER_LOGIN = "user.login"
    USER_LOGOUT = "user.logout"
    USER_CREATE = "user.create"
    USER_UPDATE = "user.update"
    USER_DELETE = "user.delete"
    USER_PASSWORD_CHANGE = "user.password_change"
    ROLE_ASSIGN = "user.role_assign"  # 新增
    ROLE_REVOKE = "user.role_revoke"  # 新增

    # 配置相关
    CONFIG_UPDATE = "config.update"
    CONFIG_READ = "config.read"
    CONFIG_DELETE = "config.delete"

    # 安全相关
    SECURITY_VIOLATION = "security.violation"
    SECURITY_BLOCKED = "security.blocked"
    SECURITY_GUARDRAIL = "security.guardrail"

    # 数据相关
    DATA_ACCESS = "data.access"
    DATA_EXPORT = "data.export"
    DATA_IMPORT = "data.import"
    DATA_DELETE = "data.delete"

    # 系统相关
    SYSTEM_START = "system.start"
    SYSTEM_STOP = "system.stop"
    SYSTEM_HEALTH_CHECK = "system.health_check"
    SYSTEM_CLEANUP = "system.cleanup"
    SYSTEM_ERROR = "system.error"

    # API相关
    API_CALL = "api.call"
    API_ERROR = "api.error"
    API_RATE_LIMIT = "api.rate_limit"

    @property
    def category(self) -> str:
        """获取操作分类"""
        action_value = self.value
        if action_value.startswith("skill."):
            return "skill"
        elif action_value.startswith("agent."):
            return "agent"
        elif action_value.startswith("workflow."):
            return "workflow"
        elif action_value.startswith("user."):
            return "user"
        elif action_value.startswith("config."):
            return "config"
        elif action_value.startswith("security."):
            return "security"
        elif action_value.startswith("data."):
            return "data"
        elif action_value.startswith("system."):
            return "system"
        elif action_value.startswith("api."):
            return "api"
        return "unknown"

    @property
    def is_security_related(self) -> bool:
        """是否安全相关"""
        return self.category in {"security", "user"}


@dataclass
class AuditLog:
    """
    审计日志
    
    功能完善：
    1. 完善的字段定义
    2. JSON 序列化支持（to_dict）
    3. 敏感数据自动脱敏
    """
    log_id: str
    action: AuditAction
    timestamp: datetime = field(default_factory=datetime.now)
    # 操作者信息
    tenant_id: str = "default"
    user_id: Optional[str] = None
    client_ip: str = ""
    # 操作详情
    resource_type: str = ""
    resource_id: str = ""
    details: dict = field(default_factory=dict)
    # 结果
    success: bool = True
    error_message: Optional[str] = None
    # 追踪上下文
    trace_id: Optional[str] = None
    request_id: Optional[str] = None
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "log_id": self.log_id,
            "action": self.action.value,
            "category": self.action.category,
            "timestamp": self.timestamp.isoformat(),
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "client_ip": self.client_ip,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            # 自动脱敏 details
            "details": self._mask_sensitive_data(self.details),
            "success": self.success,
            "error_message": self.error_message,
            "trace_id": self.trace_id,
            "request_id": self.request_id
        }

    def _mask_sensitive_data(self, data: Any) -> Any:
        """
        递归脱敏敏感数据
        敏感字段：password, token, secret, key, auth
        """
        if isinstance(data, dict):
            new_data = {}
            for k, v in data.items():
                k_lower = str(k).lower()
                if any(sensitive in k_lower for sensitive in ["password", "token", "secret", "key", "auth", "credential"]):
                    new_data[k] = "******"
                else:
                    new_data[k] = self._mask_sensitive_data(v)
            return new_data
        elif isinstance(data, list):
            return [self._mask_sensitive_data(item) for item in data]
        else:
            return data


class AuditLogger:
    """
    审计日志记录器 - 生产级增强版

    特性：
    - 多处理器支持
    - 持久化和恢复
    - 高级查询
    - 统计分析
    """

    def __init__(
        self,
        config: Optional[MonitoringConfig] = None
    ):
        self._config = config or MonitoringConfig()
        self._logs: list[AuditLog] = []
        self._max_logs = self._config.audit_max_logs
        self._lock = asyncio.Lock()
        self._handlers: list[Callable[[AuditLog], None]] = []
        self._async_handlers: list[Callable[[AuditLog], Any]] = []
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "total_logs": 0,
            "success_count": 0,
            "failure_count": 0,
            "by_action": defaultdict(int),
            "by_tenant": defaultdict(int)
        }

    def add_handler(self, handler: Callable[[AuditLog], None]) -> None:
        """
        添加同步处理器
        
        功能完善：
        1. 类型检查
        2. 防止重复添加
        """
        if not callable(handler):
            logger.warning("Attempted to add non-callable audit handler")
            return
            
        if handler not in self._handlers:
            self._handlers.append(handler)
            logger.debug("Added audit handler: %s", handler)

    def add_async_handler(self, handler: Callable[[AuditLog], Any]) -> None:
        """
        添加异步处理器
        
        功能完善：
        1. 类型检查
        2. 防止重复添加
        """
        if not callable(handler):
            logger.warning("Attempted to add non-callable async audit handler")
            return
            
        if handler not in self._async_handlers:
            self._async_handlers.append(handler)
            logger.debug("Added async audit handler: %s", handler)

    def remove_handler(self, handler: Callable) -> bool:
        """
        移除处理器
        
        功能完善：
        1. 同时检查同步和异步列表
        2. 移除所有匹配项
        """
        removed = False
        if handler in self._handlers:
            self._handlers.remove(handler)
            removed = True
            
        if handler in self._async_handlers:
            self._async_handlers.remove(handler)
            removed = True
            
        if removed:
            logger.debug("Removed audit handler: %s", handler)
        return removed

    async def log(
        self,
        action: AuditAction,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        client_ip: str = "",
        resource_type: str = "",
        resource_id: str = "",
        details: Optional[dict] = None,
        success: bool = True,
        error_message: Optional[str] = None,
        trace_id: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> AuditLog:
        """
        记录审计日志
        
        功能完善：
        1. 异步并发安全
        2. 自动统计更新
        3. 健壮的处理器调用
        4. 自动日志轮转
        """
        if not self._config.audit_enabled:
            # 返回一个占位对象，不实际存储
            return AuditLog(
                log_id="",
                action=action,
                tenant_id=tenant_id
            )

        audit_log = AuditLog(
            log_id=str(uuid.uuid4()),
            action=action,
            tenant_id=tenant_id,
            user_id=user_id,
            client_ip=client_ip,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details or {},
            success=success,
            error_message=error_message,
            trace_id=trace_id,
            request_id=request_id
        )

        try:
            async with self._lock:
                self._logs.append(audit_log)
                
                # 自动轮转：如果在锁内进行切片操作比较快
                if len(self._logs) > self._max_logs:
                    # 保留最新的 N 条，移除旧的
                    # 考虑到性能，可以批量移除
                    remove_count = len(self._logs) - self._max_logs
                    if remove_count > 0:
                        self._logs = self._logs[remove_count:]

                # 更新统计
                self._stats["total_logs"] += 1
                if success:
                    self._stats["success_count"] += 1
                else:
                    self._stats["failure_count"] += 1
                self._stats["by_action"][action.value] += 1
                self._stats["by_tenant"][tenant_id] += 1

            # 调用同步处理器 (在锁外执行，避免阻塞)
            for handler in self._handlers:
                try:
                    handler(audit_log)
                except Exception as e:
                    logger.error("Audit handler error: %s", e)

            # 调用异步处理器
            if self._async_handlers:
                # 使用 gather 并发执行所有异步处理器
                tasks = []
                for handler in self._async_handlers:
                    try:
                        result = handler(audit_log)
                        if asyncio.iscoroutine(result):
                            tasks.append(result)
                    except Exception as e:
                        logger.error("Async audit handler creation error: %s", e)
                
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            # 安全相关的日志使用 warning 级别
            try:
                # 安全属性是基于 category 判断的，这里假设 action.category 已经存在
                is_security = action.category in {"security", "user"}
                log_level = logging.WARNING if is_security else logging.INFO
                
                # 构建简短描述
                desc = action.description if hasattr(action, "description") else action.value
                
                logger.log(
                    log_level,
                    "Audit: [%s] %s (tenant=%s, user=%s, res=%s/%s, success=%s)",
                    action.value, desc, tenant_id, user_id, resource_type, resource_id, success
                )
            except Exception:
                # 防止日志记录本身出错
                pass

            return audit_log
            
        except Exception as e:
            logger.error("Failed to record audit log: %s", e)
            return audit_log

    async def query(
        self,
        action: Optional[AuditAction] = None,
        actions: Optional[list[AuditAction]] = None,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        success: Optional[bool] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        search_text: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> list[AuditLog]:
        """
        查询审计日志
        
        功能完善：
        1. 异步并发安全
        2. 灵活的组合过滤
        3. 分页支持 (offset/limit)
        4. 文本搜索支持
        """
        try:
            async with self._lock:
                # 获取数据快照
                logs_snapshot = list(self._logs)

            filtered_logs = []
            
            # 预处理过滤条件
            target_actions = set()
            if action:
                target_actions.add(action)
            if actions:
                target_actions.update(actions)
                
            for log in reversed(logs_snapshot): # 倒序遍历，优先获取最新的
                # 1. 基础过滤
                if target_actions and log.action not in target_actions:
                    continue
                if tenant_id and log.tenant_id != tenant_id:
                    continue
                if user_id and log.user_id != user_id:
                    continue
                if resource_type and log.resource_type != resource_type:
                    continue
                if resource_id and log.resource_id != resource_id:
                    continue
                if success is not None and log.success != success:
                    continue
                    
                # 2. 时间范围过滤
                if start_time and log.timestamp < start_time:
                    continue
                if end_time and log.timestamp > end_time:
                    continue
                    
                # 3. 文本搜索 (简单的包含匹配)
                if search_text:
                    text_lower = search_text.lower()
                    # 在 log_id, error_message, details 中搜索
                    found = False
                    if text_lower in log.log_id.lower():
                        found = True
                    elif log.error_message and text_lower in log.error_message.lower():
                        found = True
                    elif str(log.details).lower().find(text_lower) != -1:
                        found = True
                        
                    if not found:
                        continue

                filtered_logs.append(log)
                
                # 优化：如果已经找到足够的数据（考虑 offset），可以提前停止？
                # 注意：由于是倒序遍历，offset 的处理稍微复杂，这里暂时收集所有符合条件的再切片
                
            # 应用分页
            start_idx = offset
            end_idx = offset + limit
            return filtered_logs[start_idx:end_idx]
            
        except Exception as e:
            logger.error("Failed to query audit logs: %s", e)
            return []

    async def count(
        self,
        action: Optional[AuditAction] = None,
        tenant_id: Optional[str] = None,
        success: Optional[bool] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None
    ) -> int:
        """
        计数查询
        
        功能完善：
        1. 优化性能 (无需创建完整列表)
        2. 异步并发安全
        """
        try:
            count = 0
            async with self._lock:
                for log in reversed(self._logs):
                    if action and log.action != action:
                        continue
                    if tenant_id and log.tenant_id != tenant_id:
                        continue
                    if success is not None and log.success != success:
                        continue
                    if start_time and log.timestamp < start_time:
                        continue
                    if end_time and log.timestamp > end_time:
                        continue
                    count += 1
            return count
        except Exception as e:
            logger.error("Error counting audit logs: %s", e)
            return 0

    async def get_recent_failures(
        self,
        limit: int = 50,
        tenant_id: Optional[str] = None
    ) -> list[AuditLog]:
        """获取最近失败的日志"""
        return await self.query(
            success=False,
            tenant_id=tenant_id,
            limit=limit
        )

    async def get_security_logs(
        self,
        limit: int = 100,
        tenant_id: Optional[str] = None
    ) -> list[AuditLog]:
        """获取安全相关日志"""
        try:
            security_actions = [a for a in AuditAction if a.is_security_related]
            return await self.query(
                actions=security_actions,
                tenant_id=tenant_id,
                limit=limit
            )
        except Exception as e:
            logger.error("Error getting security logs: %s", e)
            return []

    async def cleanup_old_logs(self, retention_days: Optional[int] = None) -> int:
        """
        清理过期日志
        
        功能完善：
        1. 异常安全
        2. 详细日志
        """
        try:
            retention = retention_days or self._config.audit_retention_days
            cutoff = datetime.now() - timedelta(days=retention)
            removed = 0

            async with self._lock:
                original_count = len(self._logs)
                self._logs = [lg for lg in self._logs if lg.timestamp >= cutoff]
                removed = original_count - len(self._logs)

            if removed > 0:
                logger.info("Cleaned up %d old audit logs (retention: %d days)", removed, retention)
            return removed
            
        except Exception as e:
            logger.error("Error cleaning up old audit logs: %s", e)
            return 0

    async def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 异步安全
        2. 返回数据深拷贝
        """
        try:
            async with self._lock:
                stats = {
                    "total_logs": self._stats["total_logs"],
                    "current_logs": len(self._logs),
                    "success_count": self._stats["success_count"],
                    "failure_count": self._stats["failure_count"],
                    "success_rate": 0.0,
                    "by_action": dict(self._stats["by_action"]),
                    "by_tenant": dict(self._stats["by_tenant"]),
                    "handlers_count": len(self._handlers) + len(self._async_handlers),
                    "created_at": self._created_at.isoformat()
                }
                
                if stats["total_logs"] > 0:
                    stats["success_rate"] = stats["success_count"] / stats["total_logs"]
                    
                return stats
        except Exception as e:
            logger.error("Error getting audit stats: %s", e)
            return {}

    async def export_logs(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        format_type: str = "json"
    ) -> Union[list[dict], str]:
        """
        导出日志
        
        功能完善：
        1. 支持 CSV/JSON
        2. 异常安全
        """
        try:
            logs = await self.query(
                start_time=start_time,
                end_time=end_time,
                limit=self._max_logs
            )

            if format_type.lower() == "json":
                return [lg.to_dict() for lg in logs]
                
            elif format_type.lower() == "csv":
                lines = ["log_id,action,timestamp,tenant_id,user_id,success,resource_type,resource_id,trace_id"]
                for lg in logs:
                    lines.append(
                        f"{lg.log_id},{lg.action.value},{lg.timestamp.isoformat()},"
                        f"{lg.tenant_id},{lg.user_id or ''},{lg.success},"
                        f"{lg.resource_type},{lg.resource_id},{lg.trace_id or ''}"
                    )
                return "\n".join(lines)
            else:
                return [lg.to_dict() for lg in logs]
                
        except Exception as e:
            logger.error("Error exporting audit logs: %s", e)
            return [] if format_type == "json" else ""

    async def save_to_file(self, filepath: str) -> bool:
        """
        保存到文件
        
        功能完善：
        1. 原子写入 (写临时文件 -> 重命名)
        2. 异步执行 I/O
        3. 异常安全
        """
        try:
            data = await self.export_logs(format_type="json")
            if not isinstance(data, list):
                return False
                
            loop = asyncio.get_running_loop()
            
            def _write():
                Path(filepath).parent.mkdir(parents=True, exist_ok=True)
                temp_path = f"{filepath}.tmp"
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                os.replace(temp_path, filepath)
                
            await loop.run_in_executor(None, _write)
            logger.info("Saved %d audit logs to %s", len(data), filepath)
            return True
            
        except Exception as e:
            logger.error("Error saving audit logs to %s: %s", filepath, e)
            return False

    async def load_from_file(self, filepath: str) -> int:
        """
        从文件加载
        
        功能完善：
        1. 异步 I/O
        2. 健壮的解析
        3. 异常安全
        """
        try:
            if not os.path.exists(filepath):
                return 0

            loop = asyncio.get_running_loop()
            
            def _read():
                with open(filepath, "r", encoding="utf-8") as f:
                    return json.load(f)

            try:
                data = await loop.run_in_executor(None, _read)
            except Exception as e:
                logger.error("Failed to read audit log file %s: %s", filepath, e)
                return 0

            if not isinstance(data, list):
                logger.error("Invalid audit log file format (expected list)")
                return 0

            loaded = 0
            async with self._lock:
                for item in data:
                    try:
                        # 兼容性处理
                        action_val = item.get("action")
                        if not action_val:
                            continue
                            
                        try:
                            action = AuditAction(action_val)
                        except ValueError:
                            logger.warning("Unknown audit action: %s", action_val)
                            continue

                        audit_log = AuditLog(
                            log_id=item.get("log_id", str(uuid.uuid4())),
                            action=action,
                            timestamp=datetime.fromisoformat(item["timestamp"]) if "timestamp" in item else datetime.now(),
                            tenant_id=item.get("tenant_id", "default"),
                            user_id=item.get("user_id"),
                            client_ip=item.get("client_ip", ""),
                            resource_type=item.get("resource_type", ""),
                            resource_id=item.get("resource_id", ""),
                            details=item.get("details", {}),
                            success=item.get("success", True),
                            error_message=item.get("error_message"),
                            trace_id=item.get("trace_id"),
                            request_id=item.get("request_id")
                        )
                        self._logs.append(audit_log)
                        loaded += 1
                    except Exception as item_e:
                        logger.debug("Skipped invalid audit log item: %s", item_e)

            logger.info("Loaded %d audit logs from %s", loaded, filepath)
            return loaded
            
        except Exception as e:
            logger.error("Error loading audit logs from %s: %s", filepath, e)
            return 0


# ========== 告警模块 ==========

class AlertSeverity(Enum):
    """告警级别"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"

    @property
    def level(self) -> int:
        """获取数值级别（越大越严重）"""
        levels = {
            AlertSeverity.INFO: 10,
            AlertSeverity.WARNING: 20,
            AlertSeverity.ERROR: 30,
            AlertSeverity.CRITICAL: 40
        }
        return levels.get(self, 0)

    def __lt__(self, other):
        if not isinstance(other, AlertSeverity):
            return NotImplemented
        return self.level < other.level

    def __ge__(self, other):
        if not isinstance(other, AlertSeverity):
            return NotImplemented
        return self.level >= other.level

    @classmethod
    def from_str(cls, value: str) -> "AlertSeverity":
        """
        安全地从字符串创建实例
        
        功能完善：
        1. 大小写不敏感
        2. 默认值处理
        """
        if not isinstance(value, str):
            logger.warning("Invalid alert severity type: %s, using INFO", type(value))
            return cls.INFO
            
        try:
            return cls(value.lower())
        except ValueError:
            logger.warning("Unknown alert severity: %s, falling back to INFO", value)
            return cls.INFO


@dataclass
class Alert:
    """
    告警对象
    
    功能完善：
    1. 完善的字段定义
    2. 状态管理方法
    3. JSON 序列化支持
    """
    alert_id: str
    name: str
    severity: AlertSeverity
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    # 状态
    acknowledged: bool = False
    resolved: bool = False
    resolved_at: Optional[datetime] = None
    acknowledged_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    resolved_by: Optional[str] = None
    # 元数据
    labels: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    # 关联
    source: str = "system"
    related_trace_id: Optional[str] = None

    def acknowledge(self, user_id: Optional[str] = None) -> None:
        """确认告警"""
        if not self.acknowledged:
            self.acknowledged = True
            self.acknowledged_at = datetime.now()
            self.acknowledged_by = user_id

    def resolve(self, user_id: Optional[str] = None) -> None:
        """解决告警"""
        if not self.resolved:
            self.resolved = True
            self.resolved_at = datetime.now()
            self.resolved_by = user_id
            # 解决时自动确认
            if not self.acknowledged:
                self.acknowledge(user_id)

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "alert_id": self.alert_id,
            "name": self.name,
            "severity": self.severity.value,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "acknowledged": self.acknowledged,
            "acknowledged_at": self.acknowledged_at.isoformat() if self.acknowledged_at else None,
            "acknowledged_by": self.acknowledged_by,
            "resolved": self.resolved,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "resolved_by": self.resolved_by,
            "labels": self.labels,
            "annotations": self.annotations,
            "source": self.source,
            "related_trace_id": self.related_trace_id
        }


@dataclass
class AlertRule:
    """
    告警规则
    
    功能完善：
    1. 完善的字段定义
    2. 增强的触发检查（支持上下文）
    3. 规则评估逻辑
    """
    rule_id: str
    name: str
    severity: AlertSeverity
    condition: str  # 条件表达式描述 (e.g., "error_rate > 0.05")
    message_template: str
    enabled: bool = True
    cooldown_seconds: int = 300  # 冷却时间
    labels: dict[str, str] = field(default_factory=dict)
    annotations: dict[str, str] = field(default_factory=dict)
    last_fired: Optional[datetime] = None
    
    # 评估函数 (可选，用于复杂的自定义逻辑)
    eval_func: Optional[Callable[[dict], bool]] = None

    def can_fire(self) -> bool:
        """检查是否满足冷却条件"""
        if not self.enabled:
            return False
        if self.last_fired is None:
            return True
        elapsed = (datetime.now() - self.last_fired).total_seconds()
        return elapsed >= self.cooldown_seconds

    def evaluate(self, context: dict) -> bool:
        """
        评估规则是否触发
        
        功能完善：
        1. 优先执行自定义评估函数
        2. 解析条件表达式 (key operator value)
        3. 支持嵌套键访问 (e.g. metrics.cpu)
        4. 类型自动转换与安全比较
        5. 增强的列表包含检查
        """
        # 1. 基础检查
        if not self.can_fire():
            return False

        try:
            # 2. 优先使用自定义评估函数
            if self.eval_func:
                return self.eval_func(context)
            
            # 3. 表达式评估
            if not self.condition:
                return False

            # 解析表达式: key operator value
            # e.g., "metrics.cpu_usage > 80"
            # e.g., "system.status == 'error'"
            # e.g., "status in error,failed"
            pattern = r"^\s*([\w\.]+)\s*(>=|<=|==|!=|>|<|in|not\s+in)\s*(.+)\s*$"
            match = re.match(pattern, self.condition)
            
            if not match:
                logger.warning("Invalid alert condition format: %s (Rule: %s)", self.condition, self.name)
                return False

            key_path, operator, expected_val_str = match.groups()
            
            # 3.1 获取实际值 (支持嵌套)
            actual_value = context
            for key in key_path.split("."):
                if isinstance(actual_value, dict):
                    actual_value = actual_value.get(key)
                else:
                    actual_value = None
                    break
            
            # 如果值为 None，通常视为无法评估
            if actual_value is None:
                return False

            # 3.2 解析期望值
            expected_val_str = expected_val_str.strip()
            expected_value: Any = expected_val_str
            
            # 处理字符串引号
            if (expected_val_str.startswith('"') and expected_val_str.endswith('"')) or \
               (expected_val_str.startswith("'") and expected_val_str.endswith("'")):
                expected_value = expected_val_str[1:-1]
            # 处理布尔值
            elif expected_val_str.lower() == "true":
                expected_value = True
            elif expected_val_str.lower() == "false":
                expected_value = False
            # 处理数值
            else:
                try:
                    if '.' in expected_val_str:
                        expected_value = float(expected_val_str)
                    else:
                        expected_value = int(expected_val_str)
                except ValueError:
                    pass # 保持原字符串

            # 3.3 执行比较
            try:
                if operator == ">":
                    return float(actual_value) > float(expected_value)
                elif operator == ">=":
                    return float(actual_value) >= float(expected_value)
                elif operator == "<":
                    return float(actual_value) < float(expected_value)
                elif operator == "<=":
                    return float(actual_value) <= float(expected_value)
                elif operator == "==":
                    return str(actual_value) == str(expected_value)
                elif operator == "!=":
                    return str(actual_value) != str(expected_value)
                elif operator == "in":
                    # 增强包含判断: 支持逗号分隔的列表
                    # e.g. "error" in "error, failed" -> True
                    target_list = [x.strip() for x in str(expected_value).split(",")]
                    return str(actual_value) in target_list
                elif operator == "not in":
                    target_list = [x.strip() for x in str(expected_value).split(",")]
                    return str(actual_value) not in target_list
            except (ValueError, TypeError):
                # 类型不匹配导致的比较错误，视为不触发
                return False

            return False
            
        except Exception as e:
            logger.warning("Error evaluating alert rule %s: %s", self.name, e)
            return False

    def mark_fired(self):
        """标记规则已触发"""
        self.last_fired = datetime.now()


class AlertManager:
    """
    告警管理器 - 生产级增强版

    特性：
    - 告警规则引擎
    - 冷却时间控制
    - 多通知渠道
    - 告警聚合
    """

    def __init__(self, config: Optional[MonitoringConfig] = None):
        self._config = config or MonitoringConfig()
        self._alerts: dict[str, Alert] = {}
        self._rules: dict[str, AlertRule] = {}
        self._handlers: list[Callable[[Alert], None]] = []
        self._async_handlers: list[Callable[[Alert], Any]] = []
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 冷却记录: alert_name -> last_fired_time
        self._cooldowns: dict[str, datetime] = {}

        # 统计
        self._stats = {
            "total_fired": 0,
            "total_acknowledged": 0,
            "total_resolved": 0,
            "suppressed": 0,
            "by_severity": defaultdict(int),
            "by_name": defaultdict(int)
        }

    def add_handler(self, handler: Callable[[Alert], None]) -> None:
        """
        添加同步告警处理器
        
        功能完善：
        1. 类型验证
        2. 去重
        """
        if not callable(handler):
            logger.warning("Attempted to add non-callable alert handler: %s", handler)
            return

        if handler in self._handlers:
            logger.debug("Alert handler already registered: %s", handler)
            return

        self._handlers.append(handler)
        logger.debug("Added alert handler: %s", handler)

    def add_async_handler(self, handler: Callable[[Alert], Any]) -> None:
        """
        添加异步告警处理器
        
        功能完善：
        1. 类型验证
        2. 去重
        """
        if not callable(handler):
            logger.warning("Attempted to add non-callable async alert handler: %s", handler)
            return

        if handler in self._async_handlers:
            logger.debug("Async alert handler already registered: %s", handler)
            return

        self._async_handlers.append(handler)
        logger.debug("Added async alert handler: %s", handler)

    def remove_handler(self, handler: Callable) -> bool:
        """
        移除处理器
        
        功能完善：
        1. 全面移除（同时检查同步和异步列表）
        2. 日志记录
        """
        removed = False
        
        if handler in self._handlers:
            self._handlers.remove(handler)
            removed = True
            logger.debug("Removed sync alert handler: %s", handler)
            
        if handler in self._async_handlers:
            self._async_handlers.remove(handler)
            removed = True
            logger.debug("Removed async alert handler: %s", handler)
            
        if not removed:
            logger.debug("Attempted to remove unknown alert handler: %s", handler)
            
        return removed

    def add_rule(self, rule: AlertRule) -> None:
        """
        添加告警规则
        
        功能完善：
        1. 类型检查
        2. 完整性验证
        3. 日志记录
        """
        if not isinstance(rule, AlertRule):
            logger.warning("Attempted to add invalid alert rule: %s", type(rule))
            return
            
        if not rule.rule_id:
            logger.warning("Alert rule missing rule_id: %s", rule)
            return

        self._rules[rule.rule_id] = rule
        logger.info("Added alert rule: %s (%s)", rule.name, rule.rule_id)

    def remove_rule(self, rule_id: str) -> bool:
        """
        移除告警规则
        
        功能完善：
        1. 存在性检查
        2. 日志记录
        """
        if rule_id in self._rules:
            rule = self._rules.pop(rule_id)
            logger.info("Removed alert rule: %s (%s)", rule.name, rule_id)
            return True
            
        logger.debug("Attempted to remove non-existent alert rule: %s", rule_id)
        return False

    def get_rule(self, rule_id: str) -> Optional[AlertRule]:
        """
        获取告警规则
        
        功能完善：
        1. 参数验证
        2. 日志记录
        """
        if not rule_id:
            return None
            
        rule = self._rules.get(rule_id)
        if rule is None:
            logger.debug("Requested alert rule not found: %s", rule_id)
            
        return rule

    def _check_cooldown(self, alert_name: str, cooldown_seconds: Optional[int] = None) -> bool:
        """
        检查冷却时间
        
        功能完善：
        1. 支持自定义冷却时间
        2. 参数验证
        3. 健壮的时间计算
        """
        if not alert_name:
            return True
            
        last_fired = self._cooldowns.get(alert_name)
        if last_fired is None:
            return True
            
        # 使用传入的冷却时间，或者回退到配置默认值
        threshold = cooldown_seconds if cooldown_seconds is not None else self._config.alert_cooldown_seconds
        
        # 确保 threshold 非负
        threshold = max(0, threshold)
        
        try:
            elapsed = (datetime.now() - last_fired).total_seconds()
            return elapsed >= threshold
        except Exception as e:
            logger.warning("Error checking cooldown for %s: %s", alert_name, e)
            return True

    async def fire(
        self,
        name: str,
        severity: AlertSeverity,
        message: str,
        labels: Optional[dict[str, str]] = None,
        annotations: Optional[dict[str, str]] = None,
        source: str = "system",
        trace_id: Optional[str] = None,
        skip_cooldown: bool = False
    ) -> Optional[Alert]:
        """
        触发告警
        
        功能完善：
        1. 异步并发安全
        2. 冷却机制（支持跳过）
        3. 活跃告警去重与更新
        4. 处理器异常隔离
        5. 自动关联
        """
        if not self._config.alerts_enabled:
            return None

        # 1. 冷却检查
        if not skip_cooldown and not self._check_cooldown(name):
            self._stats["suppressed"] += 1
            # logger.debug("Alert suppressed due to cooldown: %s", name)
            return None

        alert_id = str(uuid.uuid4())
        labels = labels or {}
        annotations = annotations or {}
        
        # 自动注入 trace_id 到标签
        if trace_id:
            labels["trace_id"] = trace_id

        alert = Alert(
            alert_id=alert_id,
            name=name,
            severity=severity,
            message=message,
            labels=labels,
            annotations=annotations,
            source=source,
            related_trace_id=trace_id
        )

        try:
            async with self._lock:
                # 2. 活跃告警去重/更新逻辑
                # 检查是否已存在同名且未解决的告警，如果是，则更新其最后触发时间或计数，而不是创建新的
                # 这里为了简单起见，且符合大多数告警系统的设计，我们通常允许同名告警再次触发（代表持续发生）
                # 但为了防止无限增长，我们在下面有限制逻辑。
                # 另一种策略是：如果存在同名 active alert，只更新 timestamp，不创建新对象。
                # 让我们尝试查找现有的 active alert
                existing_alert = None
                for a in self._alerts.values():
                    if a.name == name and not a.resolved:
                        existing_alert = a
                        break
                
                if existing_alert:
                    # 更新现有告警
                    existing_alert.timestamp = datetime.now()
                    existing_alert.message = message # 更新最新消息
                    # 合并 labels 和 annotations
                    existing_alert.labels.update(labels)
                    existing_alert.annotations.update(annotations)
                    # 仍然视为触发了一次
                    self._stats["total_fired"] += 1
                    self._cooldowns[name] = datetime.now()
                    alert = existing_alert # 使用现有对象通知 handler
                    is_new = False
                else:
                    # 创建新告警
                    # 限制活跃告警数量
                    active_count = sum(1 for a in self._alerts.values() if not a.resolved)
                    if active_count >= self._config.max_active_alerts:
                        # 简单的清理策略：移除最旧的（包括未解决的，如果必须）
                        # 优先移除已解决的
                        resolved_alerts = [a for a in self._alerts.values() if a.resolved]
                        if resolved_alerts:
                            resolved_alerts.sort(key=lambda a: a.resolved_at or a.timestamp)
                            del self._alerts[resolved_alerts[0].alert_id]
                        else:
                            # 如果都是活跃的，移除最旧的活跃告警
                            sorted_alerts = sorted(self._alerts.values(), key=lambda a: a.timestamp)
                            del self._alerts[sorted_alerts[0].alert_id]

                    self._alerts[alert.alert_id] = alert
                    self._cooldowns[name] = datetime.now()
                    self._stats["total_fired"] += 1
                    self._stats["by_severity"][severity.value] += 1
                    self._stats["by_name"][name] += 1
                    is_new = True

            # 3. 通知处理器 (只对新告警或特定配置通知更新？通常都通知)
            # 同步处理器
            for handler in self._handlers:
                try:
                    handler(alert)
                except Exception as e:
                    logger.error("Alert handler error: %s", e)

            # 异步处理器
            if self._async_handlers:
                tasks = []
                for handler in self._async_handlers:
                    try:
                        result = handler(alert)
                        if asyncio.iscoroutine(result):
                            tasks.append(result)
                    except Exception as e:
                        logger.error("Async alert handler creation error: %s", e)
                
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            # 4. 日志记录
            log_level = {
                AlertSeverity.INFO: logging.INFO,
                AlertSeverity.WARNING: logging.WARNING,
                AlertSeverity.ERROR: logging.ERROR,
                AlertSeverity.CRITICAL: logging.CRITICAL
            }.get(severity, logging.WARNING)

            status_str = "NEW" if is_new else "UPDATED"
            logger.log(
                log_level,
                "Alert %s: [%s] %s - %s",
                status_str, severity.value, name, message
            )
            return alert
            
        except Exception as e:
            logger.error("Failed to fire alert: %s", e)
            return None

    async def fire_from_rule(
        self,
        rule_id: str,
        context: Optional[dict[str, Any]] = None,
        override_message: Optional[str] = None
    ) -> Optional[Alert]:
        """
        基于规则触发告警
        
        功能完善：
        1. 规则存在性与启用状态检查
        2. 智能条件评估 (evaluate)
        3. 消息动态格式化
        4. 状态自动更新
        """
        rule = self._rules.get(rule_id)
        if not rule:
            # logger.warning("Attempted to fire unknown rule: %s", rule_id)
            return None
            
        if not rule.enabled:
            return None

        # 1. 检查规则条件 (支持 context 评估)
        # 如果 context 存在，先尝试 evaluate，如果返回 False 则不触发
        # 如果 context 不存在，或者规则没有 condition/eval_func，则假设是外部逻辑决定触发
        if context and not rule.evaluate(context):
            return None
            
        # 2. 冷却检查 (can_fire 内部检查 last_fired)
        if not rule.can_fire():
            self._stats["suppressed"] += 1
            return None

        # 3. 格式化消息
        message = rule.message_template
        if override_message:
            message = override_message
        elif context:
            try:
                # 尝试格式化，允许 context 中缺少某些 key (使用 safe_format 或者捕获异常)
                message = rule.message_template.format(**context)
            except KeyError as e:
                logger.warning("Missing key for alert message format in rule %s: %s", rule.name, e)
            except Exception as e:
                logger.warning("Failed to format alert message for rule %s: %s", rule.name, e)

        # 4. 触发告警 (利用 fire 的去重和通知逻辑)
        # 注意：这里传递 rule 的 labels 和 annotations
        # 可以在 context 中传递额外的 labels/annotations 进行合并
        labels = rule.labels.copy()
        if context and "labels" in context and isinstance(context["labels"], dict):
            labels.update(context["labels"])
            
        annotations = rule.annotations.copy()
        if context and "annotations" in context and isinstance(context["annotations"], dict):
            annotations.update(context["annotations"])

        alert = await self.fire(
            name=rule.name,
            severity=rule.severity,
            message=message,
            labels=labels,
            annotations=annotations,
            source="rule",
            skip_cooldown=True # 规则层面已经检查过 cooldown (can_fire)，fire 层面跳过
        )
        
        if alert:
            rule.mark_fired()
            
        return alert

    async def acknowledge(
        self,
        alert_id: str,
        acknowledged_by: Optional[str] = None
    ) -> bool:
        """
        确认告警
        
        功能完善：
        1. 状态检查与幂等性
        2. 记录操作人与时间
        3. 统计更新
        """
        async with self._lock:
            alert = self._alerts.get(alert_id)
            if not alert:
                logger.debug("Attempted to acknowledge unknown alert: %s", alert_id)
                return False
            
            if alert.acknowledged:
                # 已经确认过，视为成功但无需更新
                return True

            # 执行确认
            alert.acknowledge(acknowledged_by)
            
            # 更新统计
            self._stats["total_acknowledged"] += 1
            
            # 可以在这里触发 webhook 或通知
            logger.info("Alert acknowledged: %s by %s", alert_id, acknowledged_by or "system")
            return True

    async def resolve(
        self,
        alert_id: str,
        resolved_by: Optional[str] = None,
        resolution_note: Optional[str] = None
    ) -> bool:
        """解决告警"""
        async with self._lock:
            if alert_id in self._alerts:
                alert = self._alerts[alert_id]
                alert.resolved = True
                alert.resolved_at = datetime.now()
                if resolved_by:
                    alert.annotations["resolved_by"] = resolved_by
                if resolution_note:
                    alert.annotations["resolution_note"] = resolution_note
                self._stats["total_resolved"] += 1

                logger.info("Alert resolved: %s (%s)", alert.name, alert_id)
                return True
            return False

    async def get_alert(self, alert_id: str) -> Optional[Alert]:
        """
        获取告警
        
        功能完善：
        1. 参数验证
        2. 异步锁保护
        """
        if not alert_id:
            return None
            
        async with self._lock:
            return self._alerts.get(alert_id)

    async def get_active_alerts(
        self,
        severity: Optional[AlertSeverity] = None,
        name_pattern: Optional[str] = None
    ) -> list[Alert]:
        """
        获取活跃告警（未解决）
        
        功能完善：
        1. 高效过滤
        2. 排序优化
        3. 锁保护
        """
        async with self._lock:
            # 获取所有未解决的告警快照
            alerts = [a for a in self._alerts.values() if not a.resolved]

        # 过滤 (在锁外进行，减少锁持有时间)
        if severity:
            alerts = [a for a in alerts if a.severity >= severity] # 支持 >= 比较
            
        if name_pattern:
            pattern = name_pattern.lower()
            alerts = [a for a in alerts if pattern in a.name.lower()]

        # 按时间倒序
        alerts.sort(key=lambda a: a.timestamp, reverse=True)
        return alerts

    async def get_all_alerts(
        self,
        limit: int = 100,
        offset: int = 0,
        include_resolved: bool = True,
        severity: Optional[AlertSeverity] = None,
        name_pattern: Optional[str] = None
    ) -> list[Alert]:
        """
        获取所有告警（支持分页和过滤）
        
        功能完善：
        1. 分页支持
        2. 多维度过滤
        3. 快照读取
        """
        async with self._lock:
            alerts = list(self._alerts.values())

        filtered_alerts = []
        name_pattern_lower = name_pattern.lower() if name_pattern else None
        
        for alert in alerts:
            if not include_resolved and alert.resolved:
                continue
            
            if severity and alert.severity < severity:
                continue
                
            if name_pattern_lower and name_pattern_lower not in alert.name.lower():
                continue
                
            filtered_alerts.append(alert)

        filtered_alerts.sort(key=lambda a: a.timestamp, reverse=True)
        return filtered_alerts[offset : offset + limit]

    async def cleanup_old_alerts(self, older_than_hours: int = 24) -> int:
        """
        清理旧告警
        
        功能完善：
        1. 参数验证
        2. 异步锁保护
        3. 批量删除
        4. 指标记录
        """
        if older_than_hours < 0:
            raise ValueError("older_than_hours must be non-negative")

        cutoff = datetime.now() - timedelta(hours=older_than_hours)
        removed_count = 0

        async with self._lock:
            to_remove = [
                aid for aid, alert in self._alerts.items()
                if alert.resolved and alert.resolved_at and alert.resolved_at < cutoff
            ]
            
            for aid in to_remove:
                self._alerts.pop(aid, None)
                removed_count += 1
        
        if removed_count > 0:
            # 更新内部统计
            self._stats.setdefault("total_cleaned", 0)
            self._stats["total_cleaned"] += removed_count
            
            logger.info("Cleaned up %d resolved alerts older than %d hours", removed_count, older_than_hours)
            
            # 尝试记录指标
            try:
                metrics = get_metrics()
                if metrics:
                    await metrics.counter_inc(
                        "alerts_cleaned_total",
                        value=float(removed_count),
                        description="Total number of cleaned old alerts"
                    )
            except Exception as e:
                logger.warning("Failed to record alert cleanup metrics: %s", e)
                
        return removed_count

    async def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 异步锁保护
        2. 实时计算活跃告警分布
        3. 包含更多维度信息
        """
        async with self._lock:
            active_alerts = [a for a in self._alerts.values() if not a.resolved]
            active_count = len(active_alerts)
            
            # 计算活跃告警的严重程度分布
            active_by_severity = defaultdict(int)
            for alert in active_alerts:
                active_by_severity[alert.severity.value] += 1
            
            # 获取最近一次告警时间
            last_alert_timestamp = None
            if self._alerts:
                # 找出最近的告警时间
                last_alert = max(self._alerts.values(), key=lambda a: a.timestamp)
                last_alert_timestamp = last_alert.timestamp

            stats = {
                "total_fired": self._stats["total_fired"],
                "total_acknowledged": self._stats["total_acknowledged"],
                "total_resolved": self._stats["total_resolved"],
                "total_cleaned": self._stats.get("total_cleaned", 0),
                "suppressed": self._stats["suppressed"],
                "active_count": active_count,
                "active_by_severity": dict(active_by_severity),
                "total_alerts": len(self._alerts),
                "rules_count": len(self._rules),
                "by_severity": dict(self._stats["by_severity"]),  # 历史累计分布
                "by_name": dict(self._stats["by_name"]),
                "handlers_count": len(self._handlers) + len(self._async_handlers),
                "created_at": self._created_at.isoformat(),
                "last_alert_at": last_alert_timestamp.isoformat() if last_alert_timestamp else None
            }
            return stats

    async def list_rules(
        self,
        enabled: Optional[bool] = None,
        severity: Optional[AlertSeverity] = None,
        limit: int = 100,
        offset: int = 0
    ) -> list[dict[str, Any]]:
        """
        列出所有规则
        
        功能完善：
        1. 异步锁保护
        2. 过滤支持
        3. 分页支持
        4. 完整字段返回
        5. 参数验证
        """
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if offset < 0:
            raise ValueError("offset must be non-negative")

        async with self._lock:
            rules = list(self._rules.values())

        # 过滤
        filtered_rules = []
        for rule in rules:
            if enabled is not None and rule.enabled != enabled:
                continue
            if severity is not None and rule.severity != severity:
                continue
            filtered_rules.append(rule)
            
        # 排序 (默认按名称)
        filtered_rules.sort(key=lambda r: r.name)
        
        # 分页
        paged_rules = filtered_rules[offset : offset + limit]
        
        logger.debug(
            "Listed rules (enabled=%s, severity=%s, limit=%d, offset=%d): found %d, returned %d",
            enabled, severity, limit, offset, len(filtered_rules), len(paged_rules)
        )

        return [
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "severity": rule.severity.value,
                "condition": rule.condition,
                "message_template": rule.message_template,
                "enabled": rule.enabled,
                "cooldown_seconds": rule.cooldown_seconds,
                "labels": rule.labels,
                "annotations": rule.annotations,
                "last_fired": rule.last_fired.isoformat() if rule.last_fired else None
            }
            for rule in paged_rules
        ]


# ========== 健康检查模块 ==========

class HealthStatus(str, Enum):
    """
    健康状态
    
    功能完善：
    1. 字符串枚举
    2. 比较支持 (HEALTHY < DEGRADED < UNHEALTHY)
    3. 安全类型转换
    """
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"

    @property
    def level(self) -> int:
        """获取严重等级数值"""
        levels = {
            HealthStatus.HEALTHY: 0,
            HealthStatus.DEGRADED: 50,
            HealthStatus.UNHEALTHY: 100
        }
        return levels.get(self, 100)

    def __lt__(self, other):
        if not isinstance(other, HealthStatus):
            return NotImplemented
        return self.level < other.level

    def __le__(self, other):
        if not isinstance(other, HealthStatus):
            return NotImplemented
        return self.level <= other.level

    def __gt__(self, other):
        if not isinstance(other, HealthStatus):
            return NotImplemented
        return self.level > other.level

    def __ge__(self, other):
        if not isinstance(other, HealthStatus):
            return NotImplemented
        return self.level >= other.level

    @classmethod
    def from_str(cls, value: str) -> "HealthStatus":
        """
        安全地从字符串创建实例
        
        功能完善：
        1. 大小写不敏感
        2. 默认值处理
        """
        if not isinstance(value, str):
            logger.warning("Invalid health status type: %s, using UNHEALTHY", type(value))
            return cls.UNHEALTHY
            
        try:
            return cls(value.lower())
        except ValueError:
            logger.warning("Unknown health status: %s, falling back to UNHEALTHY", value)
            return cls.UNHEALTHY


@dataclass
class HealthCheck:
    """
    健康检查结果
    
    功能完善：
    1. 状态验证
    2. 便捷属性
    3. 安全序列化
    """
    name: str
    status: HealthStatus
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        """验证状态"""
        if not isinstance(self.status, HealthStatus):
            if isinstance(self.status, str):
                self.status = HealthStatus.from_str(self.status)
            else:
                self.status = HealthStatus.UNHEALTHY

    @property
    def is_healthy(self) -> bool:
        """是否健康"""
        return self.status == HealthStatus.HEALTHY
        
    @property
    def latency_ms(self) -> Optional[float]:
        """获取延迟（如果存在）"""
        return self.details.get("duration_ms")

    def to_dict(self) -> dict[str, Any]:
        """
        转换为字典
        
        功能完善：
        1. 确保 JSON 兼容
        2. 包含扩展字段
        """
        # 简单处理 details 中的非 JSON 对象
        safe_details = {}
        for k, v in self.details.items():
            try:
                # 尝试简单序列化检测
                json.dumps({k: v})
                safe_details[k] = v
            except (TypeError, ValueError):
                safe_details[k] = str(v)

        return {
            "name": self.name,
            "status": self.status.value,
            "message": self.message,
            "details": safe_details,
            "timestamp": self.timestamp.isoformat(),
            "healthy": self.is_healthy,
            "latency_ms": self.latency_ms
        }


@dataclass
class HealthCheckConfig:
    """
    健康检查配置
    
    功能完善：
    1. 参数验证
    2. 元数据支持
    3. 类型检查
    """
    name: str
    check_func: Callable[..., Any]
    timeout: float = 5.0
    critical: bool = True  # 是否关键检查
    dependencies: list[str] = field(default_factory=list)
    interval: float = 30.0  # 检查间隔
    enabled: bool = True
    description: str = ""
    tags: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        """验证配置"""
        if not self.name:
            raise ValueError("Health check name cannot be empty")
        
        if not callable(self.check_func):
            raise ValueError(f"check_func for {self.name} must be callable")
            
        if self.timeout <= 0:
            logger.warning("Invalid timeout for health check %s: %s, using default 5.0s", self.name, self.timeout)
            self.timeout = 5.0
            
        if self.interval <= 0:
            logger.warning("Invalid interval for health check %s: %s, using default 30.0s", self.name, self.interval)
            self.interval = 30.0


class HealthChecker:
    """
    健康检查器 - 生产级增强版

    特性：
    - 超时控制
    - 依赖检查
    - 缓存结果
    - 统计和历史
    """

    def __init__(self, config: Optional[MonitoringConfig] = None):
        self._config = config or MonitoringConfig()
        self._checks: dict[str, HealthCheckConfig] = {}
        self._results_cache: dict[str, HealthCheck] = {}
        self._cache_times: dict[str, datetime] = {}
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "total_checks": 0,
            "healthy_count": 0,
            "degraded_count": 0,
            "unhealthy_count": 0,
            "timeout_count": 0,
            "by_name": defaultdict(lambda: {"success": 0, "failure": 0})
        }

    def register(
        self,
        name: str,
        check_func: Callable[..., Any],
        timeout: Optional[float] = None,
        critical: bool = True,
        dependencies: Optional[list[str]] = None,
        interval: Optional[float] = None,
        description: str = "",
        tags: Optional[dict[str, str]] = None
    ) -> None:
        """
        注册健康检查
        
        功能完善：
        1. 完整配置支持
        2. 防止重复注册提示
        3. 类型检查
        4. 依赖循环检查（简单自引用）
        """
        try:
            # 预先验证配置，防止在锁内抛出异常
            # HealthCheckConfig 的 __post_init__ 会执行基础验证
            config = HealthCheckConfig(
                name=name,
                check_func=check_func,
                timeout=timeout or self._config.health_check_timeout,
                critical=critical,
                dependencies=dependencies or [],
                interval=interval or self._config.health_check_interval,
                description=description,
                tags=tags or {}
            )
            
            # 简单检查依赖是否自引用
            if name in config.dependencies:
                logger.warning("Health check '%s' depends on itself", name)

            # 检查依赖是否存在（可选，仅记录警告，允许后注册）
            missing_deps = [dep for dep in config.dependencies if dep not in self._checks and dep != name]
            if missing_deps:
                logger.debug("Health check '%s' has missing dependencies: %s", name, missing_deps)

            if name in self._checks:
                logger.info("Overwriting existing health check: %s", name)
            
            self._checks[name] = config
            
            logger.debug("Registered health check: %s (critical=%s, timeout=%.1fs)", name, critical, config.timeout)
        except Exception as e:
            logger.error("Failed to register health check %s: %s", name, e)
            # 根据需要决定是否重新抛出异常，这里仅记录错误，保持接口宽容度

    def unregister(self, name: str) -> bool:
        """
        取消注册健康检查
        
        功能完善：
        1. 清理缓存
        2. 清理统计数据
        3. 依赖清理警告
        """
        if name not in self._checks:
            return False

        # 检查是否有其他检查依赖于此
        dependents = [
            n for n, cfg in self._checks.items() 
            if name in cfg.dependencies
        ]
        if dependents:
            logger.warning(
                "Unregistering health check '%s' which is depended upon by: %s", 
                name, dependents
            )

        try:
            self._checks.pop(name, None)
            
            # 使用同步方式清理（因为是在锁外，且只是字典操作）
            self._results_cache.pop(name, None)
            self._cache_times.pop(name, None)
            
            # 清理统计数据中该检查的条目
            if name in self._stats["by_name"]:
                del self._stats["by_name"][name]
                
            logger.info("Unregistered health check: %s", name)
            return True
        except Exception as e:
            logger.error("Failed to unregister health check %s: %s", name, e)
            return False

    def get_registered_checks(self, tag: Optional[str] = None) -> list[str]:
        """
        获取已注册的检查名称
        
        功能完善：
        1. 标签过滤支持
        2. 返回排序后的副本，确保顺序稳定且不暴露内部引用
        """
        if tag:
            # 过滤包含特定标签的检查
            filtered_names = [
                name for name, cfg in self._checks.items()
                if tag in cfg.tags
            ]
            return sorted(filtered_names)
            
        return sorted(list(self._checks.keys()))

    async def get_overall_status(self) -> tuple[HealthStatus, dict[str, Any]]:
        """
        获取整体健康状态
        
        功能完善：
        1. 详细的状态聚合逻辑
        2. 包含元数据
        3. 并行获取所有检查结果
        """
        # 并行获取所有检查结果
        checks = await self.check_all(use_cache=True, parallel=True)

        if not checks:
            # 如果没有任何检查项，默认为健康，或者可以根据需求定义
            return HealthStatus.HEALTHY, {
                "checks": {},
                "summary": {
                    "total": 0,
                    "healthy": 0,
                    "degraded": 0,
                    "unhealthy": 0,
                    "critical_failures": []
                }
            }

        # 分析结果
        critical_failures = []
        unhealthy_count = 0
        degraded_count = 0
        
        for check in checks.values():
            if check.status == HealthStatus.UNHEALTHY:
                unhealthy_count += 1
                # 检查是否关键
                config = self._checks.get(check.name)
                # 默认为 True 如果没有找到配置（防御性编程）
                is_critical = config.critical if config else True
                if is_critical:
                    critical_failures.append(check.name)
            elif check.status == HealthStatus.DEGRADED:
                degraded_count += 1

        # 判定整体状态
        if critical_failures:
            overall = HealthStatus.UNHEALTHY
        elif unhealthy_count > 0:
            # 有非关键检查失败 -> DEGRADED
            overall = HealthStatus.DEGRADED
        elif degraded_count > 0:
            # 有检查降级 -> DEGRADED
            overall = HealthStatus.DEGRADED
        else:
            overall = HealthStatus.HEALTHY

        return overall, {
            "checks": {name: c.to_dict() for name, c in checks.items()},
            "summary": {
                "total": len(checks),
                "healthy": len(checks) - unhealthy_count - degraded_count,
                "degraded": degraded_count,
                "unhealthy": unhealthy_count,
                "critical_failures": critical_failures
            }
        }

    async def check(
        self,
        name: str,
        use_cache: bool = True,
        cache_ttl: Optional[float] = None
    ) -> Optional[HealthCheck]:
        """
        执行单个健康检查
        
        功能完善：
        1. 完善的错误处理
        2. 依赖检查优化
        3. 结果验证
        4. 指标记录
        """
        check_config = self._checks.get(name)
        if not check_config:
            return None

        if not check_config.enabled:
            return HealthCheck(
                name=name,
                status=HealthStatus.HEALTHY,
                message="Check disabled"
            )

        # 检查缓存
        if use_cache:
            async with self._lock:
                if name in self._results_cache:
                    cache_time = self._cache_times.get(name)
                    # 使用配置的间隔作为默认 TTL
                    ttl = cache_ttl if cache_ttl is not None else check_config.interval
                    if cache_time and (datetime.now() - cache_time).total_seconds() < ttl:
                        return self._results_cache[name]

        # 检查依赖
        for dep_name in check_config.dependencies:
            # 递归检查依赖，也使用缓存以防死循环
            dep_result = await self.check(dep_name, use_cache=True)
            # 如果依赖不存在或不健康
            if not dep_result or dep_result.status == HealthStatus.UNHEALTHY:
                result = HealthCheck(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Dependency '{dep_name}' is unhealthy",
                    details={"dependency_failure": dep_name}
                )
                self._update_stats(result)
                return result

        # 执行检查（带超时）
        start_time = time.time()
        try:
            if asyncio.iscoroutinefunction(check_config.check_func):
                result_val = await asyncio.wait_for(
                    check_config.check_func(),
                    timeout=check_config.timeout
                )
            else:
                # 同步函数在线程中执行
                result_val = await asyncio.wait_for(
                    asyncio.to_thread(check_config.check_func),
                    timeout=check_config.timeout
                )

            # 结果处理
            if isinstance(result_val, HealthCheck):
                result = result_val
                # 确保名称一致
                if result.name != name:
                    result.name = name
            elif isinstance(result_val, bool):
                result = HealthCheck(
                    name=name,
                    status=HealthStatus.HEALTHY if result_val else HealthStatus.UNHEALTHY,
                    message="Check passed" if result_val else "Check failed"
                )
            elif isinstance(result_val, Exception):
                result = HealthCheck(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Check raised exception: {str(result_val)}"
                )
            else:
                # 尝试判断真值
                status = HealthStatus.HEALTHY if result_val else HealthStatus.UNHEALTHY
                result = HealthCheck(
                    name=name,
                    status=status,
                    message=str(result_val),
                    details={"raw_result": str(result_val)}
                )

        except asyncio.TimeoutError:
            result = HealthCheck(
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=f"Check timed out after {check_config.timeout}s"
            )
            self._stats["timeout_count"] += 1

        except Exception as e:
            logger.exception("Health check '%s' failed with exception", name)
            result = HealthCheck(
                name=name,
                status=HealthStatus.UNHEALTHY,
                message=f"Check execution failed: {str(e)}",
                details={"error_type": type(e).__name__}
            )

        # 添加执行信息
        duration_ms = (time.time() - start_time) * 1000
        result.details["duration_ms"] = round(duration_ms, 2)
        result.details["critical"] = check_config.critical
        
        # 验证结果状态有效性
        if not isinstance(result.status, HealthStatus):
            result.status = HealthStatus.UNHEALTHY
            result.message += " (Invalid status returned)"

        # 缓存结果
        async with self._lock:
            self._results_cache[name] = result
            self._cache_times[name] = datetime.now()

        self._update_stats(result)
        
        # 尝试记录指标
        try:
            metrics = get_metrics()
            if metrics:
                # 记录状态 (0=healthy, 1=degraded, 2=unhealthy)
                status_val = 0
                if result.status == HealthStatus.DEGRADED:
                    status_val = 1
                elif result.status == HealthStatus.UNHEALTHY:
                    status_val = 2
                
                # 准备标签
                metric_labels = {
                    "name": name, 
                    "critical": str(check_config.critical).lower()
                }
                # 合并自定义标签 (添加 tag_ 前缀防止冲突)
                if check_config.tags:
                    for k, v in check_config.tags.items():
                        # 简单的键清洗，确保符合 prometheus 标签规范
                        safe_k = re.sub(r'[^a-zA-Z0-9_]', '_', k)
                        metric_labels[f"tag_{safe_k}"] = str(v)

                await metrics.gauge_set(
                    "health_check_status",
                    value=float(status_val),
                    labels=metric_labels,
                    description="Health check status (0=healthy, 1=degraded, 2=unhealthy)"
                )
                
                # 记录耗时
                await metrics.histogram_observe(
                    "health_check_duration_seconds",
                    value=duration_ms / 1000.0,
                    labels=metric_labels,
                    description="Health check duration in seconds"
                )
        except Exception as e:
            logger.warning("Failed to record health check metrics: %s", e)
            
        return result

    def _update_stats(self, result: HealthCheck) -> None:
        """
        更新统计
        
        功能完善：
        1. 线程安全（虽然是内部方法，但在并发环境中应考虑）
        2. 详细的成功/失败统计
        """
        # 注意：由于 _stats 是普通的 dict，并且在 async 上下文中访问，
        # 如果没有锁保护，可能会有竞态条件。但鉴于这只是统计信息，
        # 且 Python 的 GIL 和 asyncio 的单线程特性（在同一循环中），
        # 如果都在同一事件循环中运行，这里通常是安全的。
        # 为了保险起见，或者如果将来变为多线程调用，可以加锁，
        # 但这里的 self._lock 是 async 的，无法在非 async 函数中使用。
        # 暂时保持原样，因为 check 方法是 async 的，且 _update_stats 是在 check 中调用的。
        
        self._stats["total_checks"] += 1
        
        # 记录最近一次结果的时间戳
        self._stats["last_check_time"] = datetime.now().isoformat()

        if result.status == HealthStatus.HEALTHY:
            self._stats["healthy_count"] += 1
            self._stats["by_name"][result.name]["success"] += 1
            self._stats["by_name"][result.name]["last_success"] = datetime.now().isoformat()
        elif result.status == HealthStatus.DEGRADED:
            self._stats["degraded_count"] += 1
            # 将 degraded 视为 success 的一种，或者单独统计
            self._stats["by_name"][result.name]["success"] += 1
        else:
            self._stats["unhealthy_count"] += 1
            self._stats["by_name"][result.name]["failure"] += 1
            self._stats["by_name"][result.name]["last_failure"] = datetime.now().isoformat()
            self._stats["by_name"][result.name]["last_error"] = result.message

    async def check_all(
        self,
        use_cache: bool = False,
        parallel: bool = True,
        timeout: Optional[float] = None
    ) -> dict[str, HealthCheck]:
        """
        执行所有健康检查
        
        功能完善：
        1. 并行执行优化
        2. 异常隔离
        3. 结果一致性
        4. 全局超时控制
        """
        results: dict[str, HealthCheck] = {}
        names = list(self._checks.keys())
        
        if not names:
            return results

        async def _safe_check(name: str) -> Union[HealthCheck, Exception]:
            try:
                # 如果有全局超时，可以在这里传递给 check，或者在这里控制
                # 目前 check 内部有单项超时，这里主要控制总并发
                return await self.check(name, use_cache=use_cache)
            except Exception as e:
                return e

        if parallel:
            # 并行执行
            tasks = [_safe_check(name) for name in names]
            
            try:
                # 如果指定了全局超时
                if timeout:
                    task_results = await asyncio.wait_for(
                        asyncio.gather(*tasks, return_exceptions=True),
                        timeout=timeout
                    )
                else:
                    task_results = await asyncio.gather(*tasks, return_exceptions=True)
            except asyncio.TimeoutError:
                logger.warning("check_all timed out after %.1fs", timeout)
                # 超时后，尽可能收集已完成的结果（wait_for 会取消未完成的任务）
                # 这里简单处理：所有未完成的视为超时失败，或者直接返回空/部分结果
                # 由于 gather 被取消，我们难以获取部分结果，除非使用 as_completed
                # 为了简化，这里返回一个特殊的错误状态给所有项（或者仅记录日志）
                # 实际上，wait_for 取消后，我们无法获得 gather 的返回值。
                # 更好的做法是使用 asyncio.as_completed 或者屏蔽 wait_for 的取消对 gather 的影响（shield）
                # 但为了健壮性，我们假设超时就是整体失败，或者重新设计为不使用 wait_for 包裹 gather
                
                # 重新策略：不使用全局 wait_for 包裹 gather，而是让 gather 正常运行，
                # 但 check 内部已有超时。如果需要全局超时，通常意味着“只要超过这个时间就不等了”。
                return {
                    name: HealthCheck(
                        name=name,
                        status=HealthStatus.UNHEALTHY,
                        message=f"Global check timeout ({timeout}s)"
                    )
                    for name in names
                }

            for name, result in zip(names, task_results):
                if isinstance(result, HealthCheck):
                    results[name] = result
                elif isinstance(result, Exception):
                    logger.error("Health check '%s' failed unexpectedly: %s", name, result)
                    results[name] = HealthCheck(
                        name=name,
                        status=HealthStatus.UNHEALTHY,
                        message=f"System error: {str(result)}"
                    )
                else:
                    results[name] = HealthCheck(
                        name=name,
                        status=HealthStatus.UNHEALTHY,
                        message="Check returned None"
                    )
        else:
            # 顺序执行
            for name in names:
                result = await _safe_check(name)
                if isinstance(result, HealthCheck):
                    results[name] = result
                elif isinstance(result, Exception):
                    logger.error("Health check '%s' failed in sequential execution: %s", name, result)
                    results[name] = HealthCheck(
                        name=name,
                        status=HealthStatus.UNHEALTHY,
                        message=str(result)
                    )
                else:
                    results[name] = HealthCheck(
                        name=name,
                        status=HealthStatus.UNHEALTHY,
                        message="Check returned None"
                    )

        return results

    async def check_critical(self, timeout: Optional[float] = None) -> dict[str, HealthCheck]:
        """
        执行关键健康检查
        
        功能完善：
        1. 仅检查 critical=True 的项
        2. 快速反馈
        3. 全局超时控制
        """
        # 复用 check_all 的逻辑，但仅针对 critical 项
        # 我们可以临时修改 _checks (不推荐) 或直接调用 check_all 并传递过滤后的 names
        # 但 check_all 内部直接遍历 self._checks，所以需要重构 check_all 或在这里手动并行
        
        critical_names = [
            name for name, cfg in self._checks.items() 
            if cfg.critical
        ]
        
        if not critical_names:
            return {}
            
        results = {}
        
        # 安全检查包装
        async def _safe_check(name: str) -> Union[HealthCheck, Exception]:
            try:
                # 关键检查不使用缓存，确保实时性
                return await self.check(name, use_cache=False)
            except Exception as e:
                return e

        # 并行执行关键检查
        tasks = [_safe_check(name) for name in critical_names]
        
        try:
            if timeout:
                task_results = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True),
                    timeout=timeout
                )
            else:
                task_results = await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.TimeoutError:
            logger.warning("check_critical timed out after %.1fs", timeout)
            return {
                name: HealthCheck(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"Critical check timeout ({timeout}s)"
                )
                for name in critical_names
            }
        
        for name, result in zip(critical_names, task_results):
            if isinstance(result, HealthCheck):
                results[name] = result
            elif isinstance(result, Exception):
                logger.error("Critical health check '%s' failed unexpectedly: %s", name, result)
                results[name] = HealthCheck(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message=f"System error: {str(result)}"
                )
            else:
                results[name] = HealthCheck(
                    name=name,
                    status=HealthStatus.UNHEALTHY,
                    message="Check returned None"
                )
        return results

    async def is_healthy(self, allow_degraded: bool = False, use_cache: bool = True) -> bool:
        """
        判断系统是否健康
        
        功能完善：
        1. 支持配置是否允许降级状态
        2. 支持控制是否使用缓存
        3. 基于 check_all 的并行检查
        
        Args:
            allow_degraded: 是否允许降级状态（即 DEGRADED 状态视为健康，只要没有关键故障）
            use_cache: 是否优先使用缓存结果
            
        Returns:
            bool: 系统是否健康
        """
        checks = await self.check_all(use_cache=use_cache, parallel=True)
        
        if not checks:
            return True
            
        for name, check in checks.items():
            # 获取配置以判断是否关键
            config = self._checks.get(name)
            is_critical = config.critical if config else True
            
            if check.status == HealthStatus.UNHEALTHY:
                # 关键检查失败，任何情况下都是不健康
                if is_critical:
                    return False
                # 非关键检查失败导致整体降级，如果不允许降级则返回 False
                if not allow_degraded:
                    return False
                    
            elif check.status == HealthStatus.DEGRADED:
                # 降级状态，如果不允许降级则返回 False
                if not allow_degraded:
                    return False
                    
        return True

    async def is_ready(self, timeout: Optional[float] = None) -> bool:
        """
        就绪检查（关键检查通过即可）
        
        功能完善：
        1. 支持超时控制
        2. 明确的就绪语义
        
        Args:
            timeout: 检查超时时间
            
        Returns:
            bool: 系统是否就绪（所有关键检查均未失败）
        """
        # 关键检查通过即视为就绪
        checks = await self.check_critical(timeout=timeout)
        
        if not checks:
            # 如果没有配置关键检查，默认视为就绪
            return True
            
        # 所有关键检查必须非 UNHEALTHY (允许 DEGRADED)
        for check in checks.values():
            if check.status == HealthStatus.UNHEALTHY:
                return False
                
        return True

    def get_cached_results(self, deep_copy: bool = True) -> dict[str, HealthCheck]:
        """
        获取缓存的结果
        
        功能完善：
        1. 支持深拷贝选项，防止外部修改
        2. 线程安全的快照获取
        
        Args:
            deep_copy: 是否进行深拷贝（默认为 True）
            
        Returns:
            dict[str, HealthCheck]: 缓存的健康检查结果
        """
        import copy
        
        # 获取当前缓存项的快照（避免迭代期间字典大小变化）
        items = list(self._results_cache.items())
        
        if not deep_copy:
            # 浅拷贝：返回新字典，但值引用相同
            return dict(items)
            
        # 深拷贝：完全隔离
        return {
            name: copy.deepcopy(result)
            for name, result in items
        }

    def clear_cache(self) -> int:
        """
        清除缓存
        
        功能完善：
        1. 返回清除的条目数量
        2. 添加日志记录
        
        Returns:
            int: 清除的条目数量
        """
        count = len(self._results_cache)
        if count > 0:
            self._results_cache.clear()
            self._cache_times.clear()
            logger.info("Health check cache cleared (%d items)", count)
        return count

    def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 详细统计（包含正常运行时间）
        2. 计算失败率
        3. 线程/并发安全（返回副本）
        
        Returns:
            dict[str, Any]: 统计信息字典
        """
        total = self._stats["total_checks"]
        uptime = datetime.now() - self._created_at
        
        # 计算整体失败率
        failure_rate = 0.0
        if total > 0:
            failure_rate = (self._stats["unhealthy_count"] + self._stats["timeout_count"]) / total

        # 深拷贝 by_name 统计，并计算每个检查的失败率
        by_name_stats = {}
        for name, s in self._stats["by_name"].items():
            # 兼容旧代码结构，处理 success/failure 键名差异
            check_total = s.get("total", s.get("success", 0) + s.get("failure", 0))
            check_failures = s.get("failures", s.get("failure", 0))
            
            check_rate = 0.0
            if check_total > 0:
                check_rate = check_failures / check_total
            
            # 格式化时间戳
            def fmt_time(t):
                if isinstance(t, datetime):
                    return t.isoformat()
                return t

            by_name_stats[name] = {
                "total": check_total,
                "failures": check_failures,
                "failure_rate": round(check_rate, 4),
                "consecutive_failures": s.get("consecutive_failures", 0),
                "last_check": fmt_time(s.get("last_check")),
                "last_success": fmt_time(s.get("last_success")),
                "last_failure": fmt_time(s.get("last_failure")),
                "last_error": s.get("last_error")
            }

        stats = {
            "summary": {
                "total_checks": total,
                "healthy_count": self._stats["healthy_count"],
                "degraded_count": self._stats["degraded_count"],
                "unhealthy_count": self._stats["unhealthy_count"],
                "timeout_count": self._stats["timeout_count"],
                "failure_rate": round(failure_rate, 4),
                "uptime_seconds": uptime.total_seconds(),
                "uptime_human": str(uptime).split('.')[0] # 去掉微秒
            },
            "registered_checks": len(self._checks),
            "cached_results": len(self._results_cache),
            "details": by_name_stats,
            "created_at": self._created_at.isoformat()
        }
        return stats

    def list_checks(
        self,
        tag: Optional[str] = None,
        critical: Optional[bool] = None,
        enabled: Optional[bool] = None,
        name_pattern: Optional[str] = None
    ) -> list[dict[str, Any]]:
        """
        列出所有检查配置
        
        功能完善：
        1. 支持标签过滤
        2. 支持状态过滤
        3. 支持名称模糊匹配
        4. 修复语法错误（如有）
        
        Args:
            tag: 过滤包含指定标签的检查
            critical: 过滤关键/非关键检查
            enabled: 过滤启用/禁用检查
            name_pattern: 正则表达式匹配检查名称
            
        Returns:
            list[dict[str, Any]]: 检查配置列表
        """
        results = []
        
        for cfg in self._checks.values():
            # 过滤逻辑
            if tag and (not cfg.tags or tag not in cfg.tags):
                continue
                
            if critical is not None and cfg.critical != critical:
                continue
                
            if enabled is not None and cfg.enabled != enabled:
                continue
                
            if name_pattern:
                try:
                    if not re.search(name_pattern, cfg.name):
                        continue
                except re.error:
                    logger.warning("Invalid regex pattern: %s", name_pattern)
                    continue
            
            results.append({
                "name": cfg.name,
                "timeout": cfg.timeout,
                "critical": cfg.critical,
                "dependencies": cfg.dependencies,
                "interval": cfg.interval,
                "enabled": cfg.enabled,
                "description": cfg.description,
                "tags": cfg.tags
            })
            
        # 按名称排序
        results.sort(key=lambda x: x["name"])
        return results


# ========== 监控管理器 ==========

class MonitoringManager:
    """
    监控管理器 - 统一管理所有监控组件

    生产级特性：
    - 指标采集
    - 链路追踪
    - 审计日志
    - 告警管理
    - 健康检查
    - 生命周期管理
    - 持久化支持
    - 后台任务
    """

    def __init__(
        self,
        config: Optional[MonitoringConfig] = None,
        service_name: Optional[str] = None
    ):
        self._config = config or MonitoringConfig()
        self._service_name = service_name or self._config.service_name

        # 初始化组件
        self.metrics = MetricsRegistry(self._config)
        self.tracer = Tracer(self._service_name, self._config)
        self.audit = AuditLogger(self._config)
        self.alerts = AlertManager(self._config)
        self.health = HealthChecker(self._config)

        # 状态
        self._running = False
        self._started_at: Optional[datetime] = None
        self._background_tasks: list[asyncio.Task] = []

        logger.info("Monitoring manager initialized for service: %s", self._service_name)

        # 注册默认健康检查
        self._register_default_health_checks()

    def _register_default_health_checks(self) -> None:
        """
        注册默认健康检查
        
        功能完善：
        1. 全面的组件检查（自身、指标、追踪、告警、审计）
        2. 系统资源检查（可选 psutil）
        3. 详细的状态报告
        """
        # 1. 自身健康检查
        def check_self() -> HealthCheck:
            uptime = None
            if self._started_at:
                uptime = (datetime.now() - self._started_at).total_seconds()
            
            # 检查后台任务是否还在运行
            tasks_status = {}
            for t in self._background_tasks:
                # 获取任务名称，如果没有则使用默认格式
                name = t.get_name()
                tasks_status[name] = not t.done()
            
            return HealthCheck(
                name="self",
                status=HealthStatus.HEALTHY if self._running else HealthStatus.DEGRADED,
                message="Service is running" if self._running else "Service stopped",
                details={
                    "running": self._running,
                    "uptime_seconds": uptime,
                    "service": self._service_name,
                    "tasks": tasks_status
                }
            )

        # 2. 指标组件检查
        async def check_metrics() -> HealthCheck:
            stats = await self.metrics.get_stats()
            # 简单的健康逻辑：只要能获取到 stats 就认为健康
            return HealthCheck(
                name="metrics",
                status=HealthStatus.HEALTHY,
                message=f"{stats.get('metric_count', 0)} metrics collected",
                details=stats
            )

        # 3. 链路追踪检查
        async def check_tracer() -> HealthCheck:
            stats = await self.tracer.get_stats()
            error_rate = stats.get("error_rate", 0)
            status = HealthStatus.HEALTHY
            # 如果错误率超过 10%，标记为降级
            if error_rate > 0.1:
                status = HealthStatus.DEGRADED
            
            return HealthCheck(
                name="tracer",
                status=status,
                message=f"Tracer active (error rate: {error_rate:.2%})",
                details=stats
            )

        # 4. 告警组件检查
        async def check_alerts() -> HealthCheck:
            stats = await self.alerts.get_stats()
            active_count = stats.get("active_count", 0)
            status = HealthStatus.HEALTHY
            # 如果活跃告警超过阈值（例如 100），标记为降级
            if active_count > 100:
                status = HealthStatus.DEGRADED
                
            return HealthCheck(
                name="alerts",
                status=status,
                message=f"{active_count} active alerts",
                details=stats
            )
            
        # 5. 审计组件检查
        async def check_audit() -> HealthCheck:
            stats = await self.audit.get_stats()
            return HealthCheck(
                name="audit",
                status=HealthStatus.HEALTHY,
                message="Audit logger active",
                details=stats
            )

        # 6. 系统资源检查 (尝试使用 psutil)
        def check_system() -> HealthCheck:
            details = {}
            status = HealthStatus.HEALTHY
            message = "System resources normal"
            
            try:
                import psutil
                process = psutil.Process(os.getpid())
                # rss: Resident Set Size (非交换物理内存)
                mem_info = process.memory_info()
                
                details["memory_rss_mb"] = round(mem_info.rss / 1024 / 1024, 2)
                details["cpu_percent"] = process.cpu_percent(interval=None)
                details["threads"] = process.num_threads()
                
                # 简单的阈值检查：内存 > 1GB 标记为降级
                if details["memory_rss_mb"] > 1024:
                    status = HealthStatus.DEGRADED
                    message = f"High memory usage ({details['memory_rss_mb']} MB)"
                    
            except ImportError:
                details["error"] = "psutil not installed"
            except Exception as e:
                details["error"] = str(e)
                logger.warning("System check failed: %s", e)
                
            return HealthCheck(
                name="system",
                status=status,
                message=message,
                details=details
            )

        # 注册所有检查
        self.health.register("self", check_self, critical=True, description="Monitor Manager Self Check")
        self.health.register("metrics", check_metrics, critical=True, description="Metrics Registry Status")
        self.health.register("tracer", check_tracer, critical=False, description="Tracer Status")
        self.health.register("alerts", check_alerts, critical=True, description="Alert Manager Status")
        self.health.register("audit", check_audit, critical=False, description="Audit Logger Status")
        self.health.register("system", check_system, critical=False, description="System Resource Usage")

    async def start(self) -> None:
        """
        启动监控管理器
        
        功能完善：
        1. 幂等性检查
        2. 异常处理与回滚
        3. 完整的后台任务启动
        4. 初始化基础指标
        5. 详细的审计日志
        """
        if self._running:
            logger.warning("Monitoring manager is already running")
            return

        try:
            logger.info("Starting monitoring manager for service: %s", self._service_name)
            self._running = True
            self._started_at = datetime.now()

            # 1. 加载持久化数据
            if self._config.persistence_enabled:
                try:
                    await self._load_from_disk()
                except Exception as e:
                    logger.error("Failed to load persistence data: %s", e)
                    # 即使加载失败也继续启动，避免因历史数据问题导致服务不可用

            # 2. 启动后台任务
            # 持久化循环
            if self._config.persistence_enabled:
                task = asyncio.create_task(self._persistence_loop())
                # 设置任务名称便于调试和监控（Python 3.8+）
                if hasattr(task, "set_name"):
                    task.set_name(f"monitoring-persistence-{self._service_name}")
                self._background_tasks.append(task)

            # 清理循环
            task = asyncio.create_task(self._cleanup_loop())
            if hasattr(task, "set_name"):
                task.set_name(f"monitoring-cleanup-{self._service_name}")
            self._background_tasks.append(task)

            # 3. 初始化基础指标
            self.metrics.counter_inc(
                "system_start_total", 
                labels=[MetricLabel("service", self._service_name)]
            )
            
            # 4. 记录审计日志
            await self.audit.log(
                action=AuditAction.SYSTEM_START,
                resource_type="monitoring",
                resource_id=self._service_name,
                details={
                    "config": self._config.model_dump(),
                    "environment": self._config.environment,
                    "pid": os.getpid()
                }
            )

            logger.info("Monitoring manager started successfully")

        except Exception as e:
            logger.critical("Failed to start monitoring manager: %s", e)
            self._running = False
            self._started_at = None
            # 清理已启动的任务
            for task in self._background_tasks:
                task.cancel()
            self._background_tasks.clear()
            raise

    async def stop(self) -> None:
        """停止监控管理器"""
        if not self._running:
            return

        self._running = False

        # 停止后台任务
        for task in self._background_tasks:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._background_tasks.clear()

        # 保存持久化数据
        if self._config.persistence_enabled:
            await self._save_to_disk()

        # 记录审计日志
        await self.audit.log(
            action=AuditAction.SYSTEM_STOP,
            resource_type="monitoring",
            resource_id=self._service_name
        )

        logger.info("Monitoring manager stopped")

    async def _persistence_loop(self) -> None:
        """
        持久化循环
        
        功能完善：
        1. 错误重试与退避策略
        2. 详细的运行状态记录
        3. 优雅退出处理
        """
        logger.info("Persistence loop started (interval: %.1fs)", self._config.persistence_interval)
        
        failure_count = 0
        
        while self._running:
            try:
                # 等待间隔
                sleep_time = self._config.persistence_interval
                # 简单的退避策略：如果失败，增加等待时间
                if failure_count > 0:
                    backoff = min(failure_count * 5.0, 60.0) # 最多额外等待 60秒
                    sleep_time += backoff
                    
                await asyncio.sleep(sleep_time)
                
                if not self._running:
                    break

                start_time = time.time()
                await self._save_to_disk()
                duration = time.time() - start_time
                
                # 成功后重置计数
                if failure_count > 0:
                    logger.info("Persistence recovered after %d failures", failure_count)
                    failure_count = 0
                    
                logger.debug("Persistence completed in %.3fs", duration)
                
            except asyncio.CancelledError:
                logger.info("Persistence loop cancelled")
                break
            except Exception as e:
                failure_count += 1
                logger.error(
                    "Persistence loop error (attempt %d): %s", 
                    failure_count, 
                    e,
                    exc_info=True
                )
                
                # 连续失败过多记录 Critical 日志
                if failure_count >= 3:
                    logger.critical("Persistence failed %d times consecutively", failure_count)

    async def _cleanup_loop(self) -> None:
        """
        清理循环
        
        功能完善：
        1. 错误隔离：单个组件清理失败不影响其他组件
        2. 性能监控：记录清理耗时
        3. 详细日志：记录清理结果
        4. 优雅退出
        """
        cleanup_interval = 3600  # 默认每小时清理一次
        logger.info("Cleanup loop started (interval: %ds)", cleanup_interval)
        
        while self._running:
            try:
                await asyncio.sleep(cleanup_interval)
                
                if not self._running:
                    break

                logger.debug("Starting scheduled cleanup")
                start_time = time.time()
                
                # 1. 清理指标
                try:
                    await self.metrics.cleanup_old_metrics()
                except Exception as e:
                    logger.error("Failed to cleanup metrics: %s", e)

                # 2. 清理追踪
                try:
                    await self.tracer.cleanup_old_traces()
                except Exception as e:
                    logger.error("Failed to cleanup traces: %s", e)

                # 3. 清理审计日志
                try:
                    await self.audit.cleanup_old_logs()
                except Exception as e:
                    logger.error("Failed to cleanup audit logs: %s", e)

                # 4. 清理告警
                try:
                    await self.alerts.cleanup_old_alerts()
                except Exception as e:
                    logger.error("Failed to cleanup alerts: %s", e)

                duration = time.time() - start_time
                logger.debug("Cleanup completed in %.3fs", duration)
                
                # 记录清理指标
                self.metrics.histogram_observe(
                    "monitoring_cleanup_duration_seconds",
                    duration,
                    labels=[MetricLabel("service", self._service_name)]
                )

            except asyncio.CancelledError:
                logger.info("Cleanup loop cancelled")
                break
            except Exception as e:
                logger.error("Cleanup loop unexpected error: %s", e, exc_info=True)
                # 发生意外错误，等待一小段时间后重试，避免死循环消耗 CPU
                await asyncio.sleep(60)

    async def _save_to_disk(self) -> None:
        """保存到磁盘"""
        try:
            base_path = Path(self._config.persistence_path)
            base_path.mkdir(parents=True, exist_ok=True)

            await self.metrics.save_to_file(str(base_path / "metrics.json"))
            await self.audit.save_to_file(str(base_path / "audit.json"))

            logger.debug("Saved monitoring data to disk")
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Failed to save to disk: %s", e)

    async def _load_from_disk(self) -> None:
        """
        从磁盘加载
        
        功能完善：
        1. 加载所有组件数据（指标、审计、追踪）
        2. 并行加载以加快启动速度
        3. 独立的错误处理，互不影响
        """
        base_path = Path(self._config.persistence_path)
        if not base_path.exists():
            logger.info("Persistence path %s does not exist, skipping load", base_path)
            return

        logger.info("Loading monitoring data from %s", base_path)
        start_time = time.time()

        # 定义加载任务
        async def _load_metrics():
            try:
                path = base_path / "metrics.json"
                if path.exists():
                    count = await self.metrics.load_from_file(str(path))
                    logger.debug("Loaded metrics: %d", count)
            except Exception as e:
                logger.error("Failed to load metrics: %s", e)

        async def _load_audit():
            try:
                path = base_path / "audit.json"
                if path.exists():
                    count = await self.audit.load_from_file(str(path))
                    logger.debug("Loaded audit logs: %d", count)
            except Exception as e:
                logger.error("Failed to load audit logs: %s", e)

        async def _load_tracer():
            try:
                path = base_path / "traces.json"
                if path.exists():
                    count = await self.tracer.load_from_file(str(path))
                    logger.debug("Loaded traces: %d", count)
            except Exception as e:
                logger.error("Failed to load traces: %s", e)

        # 并行执行加载任务
        await asyncio.gather(
            _load_metrics(),
            _load_audit(),
            _load_tracer(),
            return_exceptions=True
        )

        duration = time.time() - start_time
        logger.info("Monitoring data load completed in %.3fs", duration)

    # ========== 便捷方法 ==========

    async def record_request(
        self,
        method: str,
        path: str,
        status_code: int,
        duration_seconds: float,
        tenant_id: str = "default",
        user_id: Optional[str] = None
    ) -> None:
        """
        记录请求指标
        
        功能完善：
        1. 记录请求计数
        2. 记录请求耗时直方图
        3. 记录请求错误率
        4. 关联用户上下文
        """
        # 标准化标签
        labels = [
            MetricLabel("method", method),
            MetricLabel("path", path),
            MetricLabel("status", str(status_code)),
            MetricLabel("tenant_id", tenant_id)
        ]
        
        if user_id:
            labels.append(MetricLabel("user_id", user_id))

        try:
            # 1. 记录请求总数
            await self.metrics.counter_inc(
                "http_requests_total",
                labels=labels,
                description="Total HTTP requests"
            )
            
            # 2. 记录请求耗时
            await self.metrics.histogram_observe(
                "http_request_duration_seconds",
                duration_seconds,
                labels=labels,
                description="HTTP request duration in seconds"
            )
            
            # 3. 记录错误请求
            if status_code >= 400:
                await self.metrics.counter_inc(
                    "http_request_errors_total",
                    labels=labels,
                    description="Total HTTP request errors"
                )
                
        except Exception as e:
            logger.warning("Failed to record request metrics: %s", e)
        await self.metrics.histogram_observe(
            "http_request_duration_seconds",
            duration_seconds,
            labels={"method": method, "path": path},
            description="HTTP request duration"
        )

        # 记录错误请求
        if status_code >= 400:
            await self.metrics.counter_inc(
                "http_errors_total",
                labels={"method": method, "status": str(status_code)},
                description="Total HTTP errors"
            )

    async def record_skill_execution(
        self,
        skill_id: str,
        success: bool,
        duration_seconds: float,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        error: Optional[str] = None
    ) -> None:
        """
        记录技能执行指标
        
        功能完善：
        1. 详细的指标标签
        2. 审计日志集成
        3. 错误追踪
        """
        status = "success" if success else "failure"
        labels = [
            MetricLabel("skill_id", skill_id),
            MetricLabel("status", status),
            MetricLabel("tenant_id", tenant_id)
        ]
        
        if user_id:
            labels.append(MetricLabel("user_id", user_id))

        try:
            # 1. 记录执行总数
            await self.metrics.counter_inc(
                "skill_executions_total",
                labels=labels,
                description="Total skill executions"
            )
            
            # 2. 记录执行耗时
            await self.metrics.histogram_observe(
                "skill_execution_duration_seconds",
                duration_seconds,
                labels=[MetricLabel("skill_id", skill_id)],
                description="Skill execution duration"
            )

            # 3. 记录失败
            if not success:
                error_labels = [
                    MetricLabel("skill_id", skill_id),
                    MetricLabel("tenant_id", tenant_id)
                ]
                await self.metrics.counter_inc(
                    "skill_failures_total",
                    labels=error_labels,
                    description="Total skill failures"
                )

            # 4. 记录审计日志
            await self.audit.log(
                action=AuditAction.SKILL_EXECUTE,
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="skill",
                resource_id=skill_id,
                success=success,
                error_message=error,
                details={
                    "duration_ms": duration_seconds * 1000,
                    "status": status
                }
            )
            
        except Exception as e:
            logger.warning("Failed to record skill execution metrics: %s", e)

    async def record_agent_execution(
        self,
        agent_id: str,
        success: bool,
        duration_seconds: float,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        error: Optional[str] = None
    ) -> None:
        """
        记录 Agent 执行指标
        
        功能完善：
        1. 详细的指标标签
        2. 审计日志集成
        3. 错误追踪
        4. 执行统计
        """
        status = "success" if success else "failure"
        labels = [
            MetricLabel("agent_id", agent_id),
            MetricLabel("status", status),
            MetricLabel("tenant_id", tenant_id)
        ]
        
        if user_id:
            labels.append(MetricLabel("user_id", user_id))

        try:
            # 1. 记录执行总数
            await self.metrics.counter_inc(
                "agent_executions_total",
                labels=labels,
                description="Total agent executions"
            )
            
            # 2. 记录执行耗时
            await self.metrics.histogram_observe(
                "agent_execution_duration_seconds",
                duration_seconds,
                labels=[MetricLabel("agent_id", agent_id)],
                description="Agent execution duration"
            )

            # 3. 记录失败
            if not success:
                error_labels = [
                    MetricLabel("agent_id", agent_id),
                    MetricLabel("tenant_id", tenant_id)
                ]
                await self.metrics.counter_inc(
                    "agent_failures_total",
                    labels=error_labels,
                    description="Total agent failures"
                )

            # 4. 记录审计日志
            await self.audit.log(
                action=AuditAction.AGENT_EXECUTE,
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="agent",
                resource_id=agent_id,
                success=success,
                error_message=error,
                details={
                    "duration_ms": duration_seconds * 1000,
                    "status": status
                }
            )
            
        except Exception as e:
            logger.warning("Failed to record agent execution metrics: %s", e)

    async def record_llm_call(
        self,
        model: str,
        success: bool,
        duration_seconds: float,
        tokens: int = 0,
        cost: float = 0.0,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        error: Optional[str] = None
    ) -> None:
        """
        记录 LLM 调用指标
        
        功能完善：
        1. 详细的指标标签
        2. 审计日志集成
        3. 错误追踪
        4. Token 和成本统计
        """
        status = "success" if success else "failure"
        labels = [
            MetricLabel("model", model),
            MetricLabel("status", status),
            MetricLabel("tenant_id", tenant_id)
        ]
        
        if user_id:
            labels.append(MetricLabel("user_id", user_id))

        try:
            # 1. 记录调用总数
            await self.metrics.counter_inc(
                "llm_calls_total",
                labels=labels,
                description="Total LLM API calls"
            )
            
            # 2. 记录调用耗时
            await self.metrics.histogram_observe(
                "llm_call_duration_seconds",
                duration_seconds,
                labels=[MetricLabel("model", model)],
                description="LLM call duration"
            )
            
            # 3. 记录 Token 使用
            if tokens > 0:
                await self.metrics.counter_inc(
                    "llm_tokens_total",
                    value=float(tokens),
                    labels=[MetricLabel("model", model), MetricLabel("tenant_id", tenant_id)],
                    description="Total LLM tokens used"
                )
                
            # 4. 记录成本
            if cost > 0:
                await self.metrics.counter_inc(
                    "llm_cost_total",
                    value=cost,
                    labels=[MetricLabel("model", model), MetricLabel("tenant_id", tenant_id)],
                    description="Total LLM cost"
                )

            # 5. 记录失败
            if not success:
                error_labels = [
                    MetricLabel("model", model),
                    MetricLabel("tenant_id", tenant_id)
                ]
                await self.metrics.counter_inc(
                    "llm_failures_total",
                    labels=error_labels,
                    description="Total LLM failures"
                )

            # 6. 记录审计日志
            await self.audit.log(
                action=AuditAction.API_CALL,
                tenant_id=tenant_id,
                user_id=user_id,
                resource_type="llm",
                resource_id=model,
                success=success,
                error_message=error,
                details={
                    "duration_ms": duration_seconds * 1000,
                    "tokens": tokens,
                    "cost": cost,
                    "status": status
                }
            )
            
        except Exception as e:
            logger.warning("Failed to record LLM call metrics: %s", e)

    async def get_status(self) -> dict[str, Any]:
        """
        获取监控状态
        
        功能完善：
        1. 并发获取组件状态
        2. 详细的系统信息
        3. 异常处理
        4. 组件统计聚合
        """
        try:
            # 1. 并发获取关键状态
            # 注意：AuditLogger.get_stats 和 HealthChecker.get_stats 目前是同步的
            results = await asyncio.gather(
                self.health.get_overall_status(),
                self.alerts.get_active_alerts(),
                self.metrics.get_stats(),
                self.tracer.get_stats(),
                self.alerts.get_stats(),
                return_exceptions=True
            )
            
            health_res, alerts_res, metrics_stats, tracer_stats, alert_stats = results
            
            # 处理健康状态
            health_status_val = "UNKNOWN"
            health_checks = {}
            if isinstance(health_res, Exception):
                logger.error("Failed to get health status: %s", health_res)
            else:
                health_status_obj, health_checks = health_res
                health_status_val = health_status_obj.value

            # 处理告警
            active_alerts = []
            if isinstance(alerts_res, Exception):
                logger.error("Failed to get active alerts: %s", alerts_res)
            else:
                active_alerts = alerts_res

            # 处理统计信息
            def get_stat_safe(res, name):
                if isinstance(res, Exception):
                    logger.error("Failed to get %s stats: %s", name, res)
                    return {}
                return res

            return {
                "service": self._service_name,
                "environment": self._config.environment,
                "running": self._running,
                "started_at": self._started_at.isoformat() if self._started_at else None,
                "uptime_seconds": (
                    (datetime.now() - self._started_at).total_seconds()
                    if self._started_at else 0
                ),
                "health": {
                    "status": health_status_val,
                    "checks": health_checks
                },
                "alerts": {
                    "active_count": len(active_alerts),
                    "alerts": [a.to_dict() for a in active_alerts[:10]]  # Limit details
                },
                "stats": {
                    "metrics": get_stat_safe(metrics_stats, "metrics"),
                    "tracer": get_stat_safe(tracer_stats, "tracer"),
                    "audit": self.audit.get_stats(),  # Sync call
                    "alerts": get_stat_safe(alert_stats, "alerts"),
                    "health": self.health.get_stats()  # Sync call
                }
            }
        except Exception as e:
            logger.error("Failed to get monitoring status: %s", e)
            return {"error": str(e)}

    def get_config(self) -> MonitoringConfig:
        """
        获取配置副本
        
        功能完善：
        1. 返回配置副本，防止外部修改影响内部状态
        2. 兼容 Pydantic v1/v2 的拷贝机制
        3. 异常处理兜底
        """
        try:
            # 优先尝试 Pydantic v2 的 model_copy
            if hasattr(self._config, "model_copy"):
                return self._config.model_copy(deep=True)
            
            # 降级尝试 Pydantic v1 的 copy
            if hasattr(self._config, "copy"):
                return self._config.copy(deep=True)
                
            return self._config
        except Exception as e:
            logger.warning("Failed to copy config, returning original: %s", e)
            return self._config

    @property
    def is_running(self) -> bool:
        """
        获取当前运行状态
        
        功能完善：
        1. 明确的类型转换
        2. 完善的文档注释
        """
        return bool(self._running)

    @asynccontextmanager
    async def trace_operation(
        self,
        operation_name: str,
        tags: Optional[dict[str, str]] = None,
        trace_id: Optional[str] = None
    ) -> AsyncIterator[Optional[Span]]:
        """
        追踪操作上下文管理器
        
        功能完善：
        1. 支持传递 trace_id
        2. 异常容错（追踪失败不影响业务）
        3. 类型提示
        """
        started = False
        try:
            async with self.tracer.trace(operation_name, trace_id=trace_id, tags=tags) as span:
                started = True
                yield span
        except Exception as e:
            if not started:
                # 追踪启动失败 (__aenter__ 阶段)
                logger.warning("Failed to start trace operation '%s': %s", operation_name, e)
                yield None
            else:
                # 业务代码抛出异常，Tracer 已在 __aexit__ 中处理
                raise


# ========== 全局实例和便捷函数 ==========

# 全局监控管理器实例
_monitoring: Optional[MonitoringManager] = None
_monitoring_lock = threading.Lock()


def get_monitoring() -> MonitoringManager:
    """
    获取监控管理器单例
    
    功能完善：
    1. 线程安全的单例模式 (Double-Checked Locking)
    2. 优先尝试从环境变量加载配置
    """
    global _monitoring
    
    if _monitoring is None:
        with _monitoring_lock:
            if _monitoring is None:
                # 尝试从环境变量加载配置
                try:
                    config = MonitoringConfig.from_env()
                    _monitoring = MonitoringManager(config=config)
                except Exception as e:
                    logger.warning("Failed to load monitoring config from env, using default: %s", e)
                    _monitoring = MonitoringManager()
                    
    return _monitoring


def init_monitoring(
    config: Optional[MonitoringConfig] = None,
    service_name: Optional[str] = None
) -> MonitoringManager:
    """
    初始化监控管理器
    
    功能完善：
    1. 线程安全初始化
    2. 防止重复初始化
    3. 支持配置合并与环境加载
    """
    global _monitoring
    
    with _monitoring_lock:
        if _monitoring is not None:
            logger.warning("MonitoringManager already initialized, returning existing instance")
            return _monitoring
            
        # 如果未提供配置，尝试从环境变量加载
        if config is None:
            try:
                config = MonitoringConfig.from_env()
            except Exception as e:
                logger.warning("Failed to load monitoring config from env: %s", e)
                
        _monitoring = MonitoringManager(config=config, service_name=service_name)
        
    return _monitoring


async def start_monitoring() -> None:
    """
    启动监控
    
    功能完善：
    1. 确保获取单例
    2. 异步启动
    3. 异常处理
    """
    try:
        mgr = get_monitoring()
        await mgr.start()
        logger.info("Monitoring system started successfully")
    except Exception as e:
        logger.error("Failed to start monitoring system: %s", e)
        # 不抛出异常，避免阻塞主程序启动



async def stop_monitoring() -> None:
    """
    停止监控
    
    功能完善：
    1. 确保获取单例
    2. 异步停止
    3. 异常处理
    """
    try:
        mgr = get_monitoring()
        await mgr.stop()
        logger.info("Monitoring system stopped successfully")
    except Exception as e:
        logger.error("Failed to stop monitoring system: %s", e)


# 便捷访问函数
def get_metrics() -> MetricsRegistry:
    """
    获取指标注册表
    
    功能完善：
    1. 确保获取单例
    2. 类型安全
    """
    return get_monitoring().metrics


def get_tracer() -> Tracer:
    """
    获取追踪器
    
    功能完善：
    1. 确保获取单例
    2. 类型安全
    """
    return get_monitoring().tracer


def get_audit_logger() -> AuditLogger:
    """
    获取审计日志记录器
    
    功能完善：
    1. 确保获取单例
    2. 类型安全
    """
    return get_monitoring().audit


def get_alert_manager() -> AlertManager:
    """
    获取告警管理器
    
    功能完善：
    1. 确保获取单例
    2. 类型安全
    """
    return get_monitoring().alerts


def get_health_checker() -> HealthChecker:
    """
    获取健康检查器
    
    功能完善：
    1. 确保获取单例
    2. 类型安全
    """
    return get_monitoring().health


# ========== 装饰器 ==========

def traced(operation_name: Optional[str] = None, tags: Optional[dict[str, str]] = None):
    """
    追踪装饰器
    
    功能完善：
    1. 使用上下文管理器自动管理 Span 生命周期
    2. 支持异步函数
    3. 自动生成操作名称
    """
    def decorator(func):
        import functools

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                op_name = operation_name or f"{func.__module__}.{func.__qualname__}"
                # 尝试从 kwargs 中获取 trace_id
                trace_id = kwargs.get("trace_id")
                
                # 使用 MonitoringManager 的 trace_operation，它更健壮
                manager = get_monitoring()
                async with manager.trace_operation(op_name, tags=tags, trace_id=trace_id):
                    return await func(*args, **kwargs)
            return async_wrapper
        else:
            # 对于同步函数，目前 MonitoringManager 的 tracer 主要设计为 async
            # 如果需要支持同步，需要 Tracer 提供同步上下文管理器
            # 这里暂时保持原样，但添加注释
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                # 同步追踪支持需重构 Tracer
                return func(*args, **kwargs)
            return sync_wrapper
            
    return decorator


def audited(
    action: AuditAction,
    resource_type: str = "",
    get_resource_id: Optional[Callable] = None,
    get_details: Optional[Callable] = None
):
    """
    审计装饰器
    
    功能完善：
    1. 支持提取详细信息 (get_details)
    2. 自动提取 trace_id, user_id, tenant_id (如果存在于 kwargs)
    3. 异常安全 (审计失败不影响业务)
    """
    def decorator(func):
        import functools

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                audit = get_audit_logger()
                
                # 1. 提取上下文信息
                trace_id = kwargs.get("trace_id")
                user_id = kwargs.get("user_id")
                tenant_id = kwargs.get("tenant_id", "default")
                
                # 2. 提取资源 ID
                resource_id = ""
                if get_resource_id:
                    try:
                        resource_id = get_resource_id(*args, **kwargs)
                    except Exception as e:
                        logger.warning("Failed to extract resource_id: %s", e)

                # 3. 提取详细信息
                details = {}
                if get_details:
                    try:
                        details = get_details(*args, **kwargs)
                    except Exception as e:
                        logger.warning("Failed to extract details: %s", e)

                try:
                    # 执行业务逻辑
                    result = await func(*args, **kwargs)
                    
                    # 记录成功日志
                    try:
                        await audit.log(
                            action=action,
                            resource_type=resource_type,
                            resource_id=str(resource_id),
                            details=details,
                            success=True,
                            trace_id=trace_id,
                            user_id=user_id,
                            tenant_id=tenant_id
                        )
                    except Exception as e:
                        logger.warning("Failed to log audit success: %s", e)
                        
                    return result
                    
                except Exception as e:
                    # 记录失败日志
                    try:
                        await audit.log(
                            action=action,
                            resource_type=resource_type,
                            resource_id=str(resource_id),
                            details=details,
                            success=False,
                            error_message=str(e),
                            trace_id=trace_id,
                            user_id=user_id,
                            tenant_id=tenant_id
                        )
                    except Exception as log_e:
                        logger.warning("Failed to log audit failure: %s", log_e)
                    raise

            return async_wrapper
        else:
            # 同步函数暂不支持自动审计，或者需要 fire-and-forget
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                # TODO: 实现同步函数的审计支持 (可能需要后台队列)
                return func(*args, **kwargs)
            return sync_wrapper

    return decorator


def timed(
    metric_name: str,
    labels: Optional[dict[str, str]] = None,
    buckets: Optional[list[float]] = None,
    get_labels: Optional[Callable] = None
):
    """
    计时装饰器
    
    功能完善：
    1. 使用 perf_counter 提供高精度计时
    2. 支持动态标签提取 (get_labels)
    3. 支持自定义直方图桶 (buckets)
    4. 异常安全
    
    Args:
        metric_name: 指标名称
        labels: 静态标签
        buckets: 直方图桶定义 (仅在首次创建指标时有效)
        get_labels: 动态标签提取函数，签名: (result, error, *args, **kwargs) -> dict
    """
    def decorator(func):
        import functools

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                metrics = get_metrics()
                start_time = time.perf_counter()
                error = None
                result = None
                
                try:
                    result = await func(*args, **kwargs)
                    return result
                except Exception as e:
                    error = e
                    raise
                finally:
                    duration = time.perf_counter() - start_time
                    
                    try:
                        # 合并标签
                        final_labels = (labels or {}).copy()
                        if get_labels:
                            try:
                                # 注意：如果 func 抛出异常，result 为 None
                                dynamic_labels = get_labels(result, error, *args, **kwargs)
                                if dynamic_labels:
                                    final_labels.update(dynamic_labels)
                            except Exception as e:
                                logger.warning("Failed to extract dynamic labels in timed: %s", e)

                        await metrics.histogram_observe(metric_name, duration, labels=final_labels, buckets=buckets)
                    except Exception as e:
                        logger.warning("Failed to record timing metric %s: %s", metric_name, e)

            return async_wrapper
        else:
            @functools.wraps(func)
            def sync_wrapper(*args, **kwargs):
                start_time = time.perf_counter()
                try:
                    return func(*args, **kwargs)
                finally:
                    duration = time.perf_counter() - start_time
                    logger.debug("Timed %s: %.6fs", func.__name__, duration)
            return sync_wrapper

    return decorator


# 向后兼容
monitoring = get_monitoring()
