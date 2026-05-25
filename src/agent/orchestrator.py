"""
编排引擎模块 - 技能选择、流程调度、异常处理

支持：
- DAG 流程编排
- 串行/并行执行
- 条件分支
- 异常重试与指数退避
- 熔断降级

生产级增强：
- 技能自动选择和绑定
- 记忆系统集成
- 监控追踪
- 执行历史持久化
- 优先级队列
- 健康检查
- 并发控制
"""

import asyncio
import heapq
import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# 记忆模块（可选）
try:
    from agent.memory import get_memory_system, MEMORY_AVAILABLE  # noqa: F401
except ImportError:
    MEMORY_AVAILABLE = False

# 技能模块（可选）
try:
    from skills.registry_production import get_skill_registry  # noqa: F401
    SKILLS_AVAILABLE = True
except ImportError:
    try:
        from skills.registry import get_skill_registry  # noqa: F401
        SKILLS_AVAILABLE = True
    except ImportError:
        SKILLS_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 配置 ==========

@dataclass
class OrchestratorConfig:
    """编排引擎配置"""
    # 执行配置
    default_timeout: float = 60.0
    max_concurrent_executions: int = 10
    max_concurrent_nodes: int = 5
    execution_queue_size: int = 100
    
    # 重试配置
    default_max_retries: int = 3
    default_initial_delay: float = 1.0
    default_max_delay: float = 60.0
    default_exponential_base: float = 2.0
    
    # 熔断器配置
    default_failure_threshold: int = 5
    default_success_threshold: int = 3
    default_circuit_timeout: float = 30.0
    
    # 记忆配置
    enable_memory: bool = True
    save_execution_history: bool = True
    max_execution_history: int = 1000
    
    # 监控配置
    enable_monitoring: bool = True
    
    # 持久化配置
    enable_persistence: bool = True
    persistence_path: str = "./data/orchestrator"
    
    # 技能选择配置
    enable_skill_selection: bool = True
    skill_match_threshold: float = 0.6


class TaskStatus(Enum):
    """任务状态"""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    RETRYING = "retrying"
    TIMEOUT = "timeout"
    BLOCKED = "blocked"  # 被熔断器阻塞


class CircuitState(Enum):
    """熔断器状态"""
    CLOSED = "closed"        # 正常状态
    OPEN = "open"            # 熔断状态
    HALF_OPEN = "half_open"  # 半开状态（探测恢复）


class ExecutionPriority(int, Enum):
    """执行优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


class NodeType(str, Enum):
    """节点类型"""
    TASK = "task"            # 普通任务
    SKILL = "skill"          # 技能调用
    CONDITION = "condition"  # 条件分支
    PARALLEL = "parallel"    # 并行组
    SUBDAG = "subdag"        # 子DAG


@dataclass
class RetryPolicy:
    """重试策略"""
    max_retries: int = 3
    initial_delay: float = 1.0      # 初始延迟（秒）
    max_delay: float = 60.0         # 最大延迟（秒）
    exponential_base: float = 2.0   # 指数基数
    jitter: bool = True             # 是否添加抖动
    retry_on_timeout: bool = True   # 超时是否重试
    retryable_exceptions: List[str] = field(default_factory=list)  # 可重试的异常类型

    def get_delay(self, attempt: int) -> float:
        """计算延迟时间（指数退避）"""
        delay = self.initial_delay * (self.exponential_base ** attempt)
        delay = min(delay, self.max_delay)
        if self.jitter:
            delay = delay * (0.5 + random.random())
        return delay
    
    def should_retry(self, error: Exception) -> bool:
        """判断是否应该重试"""
        if isinstance(error, asyncio.TimeoutError):
            return self.retry_on_timeout
        if self.retryable_exceptions:
            return type(error).__name__ in self.retryable_exceptions
        return True  # 默认重试所有异常
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "max_retries": self.max_retries,
            "initial_delay": self.initial_delay,
            "max_delay": self.max_delay,
            "exponential_base": self.exponential_base,
            "jitter": self.jitter
        }


@dataclass
class CircuitBreaker:
    """
    熔断器
    
    生产级增强：
    - 监控集成
    - 统计指标
    - 回调钩子
    """
    name: str
    failure_threshold: int = 5       # 失败阈值
    success_threshold: int = 3       # 成功阈值（半开状态恢复）
    timeout: float = 30.0            # 熔断超时时间（秒）

    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[datetime] = None
    
    # 生产级增强
    total_calls: int = 0
    total_successes: int = 0
    total_failures: int = 0
    total_blocked: int = 0
    state_changes: int = 0
    last_state_change: Optional[datetime] = None
    
    # 回调
    on_open: Optional[Callable[["CircuitBreaker"], None]] = None
    on_close: Optional[Callable[["CircuitBreaker"], None]] = None
    on_half_open: Optional[Callable[["CircuitBreaker"], None]] = None

    def record_success(self):
        """记录成功"""
        self.total_calls += 1
        self.total_successes += 1
        
        if self.state == CircuitState.HALF_OPEN:
            self.success_count += 1
            if self.success_count >= self.success_threshold:
                self._reset()
                logger.info("Circuit breaker %s: recovered to CLOSED", self.name)
        elif self.state == CircuitState.CLOSED:
            self.failure_count = 0

    def record_failure(self):
        """记录失败"""
        self.total_calls += 1
        self.total_failures += 1
        self.failure_count += 1
        self.last_failure_time = datetime.now()

        if self.state == CircuitState.HALF_OPEN:
            self._open()
        elif self.state == CircuitState.CLOSED:
            if self.failure_count >= self.failure_threshold:
                self._open()
                logger.warning("Circuit breaker %s: opened due to failures", self.name)

    def can_execute(self) -> bool:
        """检查是否可以执行"""
        if self.state == CircuitState.CLOSED:
            return True

        if self.state == CircuitState.OPEN:
            # 检查是否可以进入半开状态
            if self.last_failure_time:
                elapsed = (datetime.now() - self.last_failure_time).total_seconds()
                if elapsed >= self.timeout:
                    self._half_open()
                    logger.info("Circuit breaker %s: entering HALF_OPEN state", self.name)
                    return True
            self.total_blocked += 1
            return False

        # HALF_OPEN 状态允许执行
        return True

    def _open(self):
        """打开熔断器"""
        self.state = CircuitState.OPEN
        self.success_count = 0
        self.state_changes += 1
        self.last_state_change = datetime.now()
        if self.on_open:
            try:
                self.on_open(self)
            except Exception as e:
                logger.error("Circuit breaker on_open callback error: %s", e)

    def _half_open(self):
        """进入半开状态"""
        self.state = CircuitState.HALF_OPEN
        self.success_count = 0
        self.failure_count = 0
        self.state_changes += 1
        self.last_state_change = datetime.now()
        if self.on_half_open:
            try:
                self.on_half_open(self)
            except Exception as e:
                logger.error("Circuit breaker on_half_open callback error: %s", e)

    def _reset(self):
        """重置熔断器"""
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.state_changes += 1
        self.last_state_change = datetime.now()
        if self.on_close:
            try:
                self.on_close(self)
            except Exception as e:
                logger.error("Circuit breaker on_close callback error: %s", e)
    
    def force_open(self):
        """强制打开"""
        self._open()
        logger.warning("Circuit breaker %s: force opened", self.name)
    
    def force_close(self):
        """强制关闭"""
        self._reset()
        logger.info("Circuit breaker %s: force closed", self.name)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "total_calls": self.total_calls,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "total_blocked": self.total_blocked,
            "state_changes": self.state_changes,
            "failure_rate": self.total_failures / self.total_calls if self.total_calls > 0 else 0,
            "last_failure_time": self.last_failure_time.isoformat() if self.last_failure_time else None,
            "last_state_change": self.last_state_change.isoformat() if self.last_state_change else None
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return self.get_stats()


@dataclass
class TaskNode:
    """
    任务节点 - DAG中的一个节点
    
    生产级增强：
    - 技能绑定
    - 追踪信息
    - 执行统计
    """
    node_id: str
    name: str
    handler: Optional[Callable] = None
    # 节点类型
    node_type: NodeType = NodeType.TASK
    # 依赖的节点ID列表
    dependencies: List[str] = field(default_factory=list)
    # 条件表达式（返回True才执行）
    condition: Optional[Callable[[dict], bool]] = None
    # 重试策略
    retry_policy: Optional[RetryPolicy] = None
    # 熔断器
    circuit_breaker: Optional[CircuitBreaker] = None
    # 超时时间（秒）
    timeout: Optional[float] = None
    # 降级处理器
    fallback: Optional[Callable] = None
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 生产级增强
    skill_id: Optional[str] = None  # 绑定的技能ID
    skill_params: Dict[str, Any] = field(default_factory=dict)  # 技能参数
    priority: int = 0  # 优先级
    tags: List[str] = field(default_factory=list)  # 标签
    description: str = ""  # 描述
    
    # 追踪
    trace_id: Optional[str] = None
    span_id: Optional[str] = None

    # 执行状态
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    retry_count: int = 0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    
    # 执行统计
    total_executions: int = 0
    total_successes: int = 0
    total_failures: int = 0
    total_retries: int = 0
    avg_execution_time: float = 0.0

    def __lt__(self, other: "TaskNode") -> bool:
        """优先级比较"""
        return self.priority > other.priority

    @property
    def execution_time(self) -> float:
        """执行时间（秒）"""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        return 0.0
    
    def reset(self):
        """重置执行状态"""
        self.status = TaskStatus.PENDING
        self.result = None
        self.error = None
        self.error_type = None
        self.retry_count = 0
        self.start_time = None
        self.end_time = None
    
    def mark_started(self):
        """标记开始"""
        self.status = TaskStatus.RUNNING
        self.start_time = datetime.now()
        self.total_executions += 1
    
    def mark_success(self, result: Any):
        """标记成功"""
        self.status = TaskStatus.SUCCESS
        self.result = result
        self.end_time = datetime.now()
        self.total_successes += 1
        self._update_avg_time()
    
    def mark_failure(self, error: str, error_type: Optional[str] = None):
        """标记失败"""
        self.status = TaskStatus.FAILED
        self.error = error
        self.error_type = error_type
        self.end_time = datetime.now()
        self.total_failures += 1
        self._update_avg_time()
    
    def _update_avg_time(self):
        """更新平均执行时间"""
        if self.execution_time > 0:
            n = self.total_successes + self.total_failures
            if n > 0:
                self.avg_execution_time = (
                    (self.avg_execution_time * (n - 1) + self.execution_time) / n
                )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "node_id": self.node_id,
            "name": self.name,
            "type": self.node_type.value,
            "status": self.status.value,
            "total_executions": self.total_executions,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "total_retries": self.total_retries,
            "avg_execution_time": self.avg_execution_time,
            "success_rate": self.total_successes / self.total_executions if self.total_executions > 0 else 0
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "node_id": self.node_id,
            "name": self.name,
            "type": self.node_type.value,
            "dependencies": self.dependencies,
            "skill_id": self.skill_id,
            "priority": self.priority,
            "tags": self.tags,
            "description": self.description,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "retry_count": self.retry_count,
            "execution_time": self.execution_time
        }


@dataclass
class DAGDefinition:
    """
    DAG流程定义
    
    生产级增强：
    - 版本控制
    - 标签和分类
    - 持久化支持
    """
    dag_id: str
    name: str
    description: str = ""
    nodes: Dict[str, TaskNode] = field(default_factory=dict)
    # 全局配置
    default_retry_policy: Optional[RetryPolicy] = None
    default_timeout: float = 60.0
    # 元数据
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    
    # 生产级增强
    version: str = "1.0.0"
    author: str = ""
    tags: List[str] = field(default_factory=list)
    category: str = "default"
    priority: ExecutionPriority = ExecutionPriority.NORMAL
    max_concurrent_nodes: int = 5
    enabled: bool = True
    updated_at: Optional[datetime] = None
    
    # 执行统计
    total_executions: int = 0
    total_successes: int = 0
    total_failures: int = 0
    avg_execution_time: float = 0.0

    def add_node(self, node: TaskNode):
        """添加节点"""
        self.nodes[node.node_id] = node
        self.updated_at = datetime.now()
    
    def remove_node(self, node_id: str) -> bool:
        """移除节点"""
        if node_id in self.nodes:
            # 同时移除其他节点对此节点的依赖
            for node in self.nodes.values():
                if node_id in node.dependencies:
                    node.dependencies.remove(node_id)
            del self.nodes[node_id]
            self.updated_at = datetime.now()
            return True
        return False
    
    def get_node(self, node_id: str) -> Optional[TaskNode]:
        """获取节点"""
        return self.nodes.get(node_id)

    def get_entry_nodes(self) -> List[TaskNode]:
        """获取入口节点（无依赖的节点）"""
        return [n for n in self.nodes.values() if not n.dependencies]

    def get_dependent_nodes(self, node_id: str) -> List[TaskNode]:
        """获取依赖指定节点的节点"""
        return [n for n in self.nodes.values() if node_id in n.dependencies]
    
    def get_exit_nodes(self) -> List[TaskNode]:
        """获取出口节点（没有后续依赖的节点）"""
        all_deps = set()
        for node in self.nodes.values():
            all_deps.update(node.dependencies)
        return [n for n in self.nodes.values() if n.node_id not in all_deps]
    
    def topological_sort(self) -> List[TaskNode]:
        """拓扑排序"""
        in_degree = {node_id: 0 for node_id in self.nodes}
        for node in self.nodes.values():
            for dep in node.dependencies:
                if dep in in_degree:
                    in_degree[node.node_id] += 1
        
        queue = [node_id for node_id, degree in in_degree.items() if degree == 0]
        result = []
        
        while queue:
            node_id = queue.pop(0)
            result.append(self.nodes[node_id])
            
            for dependent in self.get_dependent_nodes(node_id):
                in_degree[dependent.node_id] -= 1
                if in_degree[dependent.node_id] == 0:
                    queue.append(dependent.node_id)
        
        return result

    def validate(self) -> Tuple[bool, List[str]]:
        """验证DAG有效性（检查循环依赖等）"""
        errors = []

        # 检查是否有节点
        if not self.nodes:
            errors.append("DAG has no nodes")
            return False, errors

        # 检查依赖的节点是否存在
        for node in self.nodes.values():
            for dep_id in node.dependencies:
                if dep_id not in self.nodes:
                    errors.append(f"Node {node.node_id} depends on unknown node {dep_id}")
            
            # 检查节点是否有handler或skill_id
            if not node.handler and not node.skill_id:
                errors.append(f"Node {node.node_id} has no handler or skill_id")

        # 检查循环依赖
        if not errors:
            visited: Set[str] = set()
            rec_stack: Set[str] = set()

            def has_cycle(node_id: str) -> bool:
                visited.add(node_id)
                rec_stack.add(node_id)

                for dep in self.nodes[node_id].dependencies:
                    if dep not in visited:
                        if has_cycle(dep):
                            return True
                    elif dep in rec_stack:
                        return True

                rec_stack.discard(node_id)
                return False

            for node_id in self.nodes:
                if node_id not in visited:
                    if has_cycle(node_id):
                        errors.append(f"Circular dependency detected involving node {node_id}")
                        break

        return len(errors) == 0, errors
    
    def record_execution(self, success: bool, execution_time: float):
        """记录执行结果"""
        self.total_executions += 1
        if success:
            self.total_successes += 1
        else:
            self.total_failures += 1
        
        # 更新平均执行时间
        n = self.total_executions
        self.avg_execution_time = (self.avg_execution_time * (n - 1) + execution_time) / n
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "dag_id": self.dag_id,
            "name": self.name,
            "version": self.version,
            "node_count": len(self.nodes),
            "total_executions": self.total_executions,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "avg_execution_time": self.avg_execution_time,
            "success_rate": self.total_successes / self.total_executions if self.total_executions > 0 else 0
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "dag_id": self.dag_id,
            "name": self.name,
            "description": self.description,
            "version": self.version,
            "author": self.author,
            "tags": self.tags,
            "category": self.category,
            "priority": self.priority.value,
            "enabled": self.enabled,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "default_timeout": self.default_timeout,
            "max_concurrent_nodes": self.max_concurrent_nodes,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "stats": self.get_stats()
        }


@dataclass
class DAGExecution:
    """
    DAG执行实例
    
    生产级增强：
    - 追踪信息
    - 优先级
    - 回调钩子
    - 持久化支持
    """
    execution_id: str
    dag: DAGDefinition
    # 输入参数
    input_params: Dict[str, Any] = field(default_factory=dict)
    # 执行上下文（存储中间结果）
    context: Dict[str, Any] = field(default_factory=dict)
    # 状态
    status: TaskStatus = TaskStatus.PENDING
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error: Optional[str] = None
    
    # 生产级增强
    priority: ExecutionPriority = ExecutionPriority.NORMAL
    trace_id: Optional[str] = None
    parent_execution_id: Optional[str] = None
    triggered_by: str = "manual"  # manual, scheduler, api, event
    
    # 回调
    on_start: Optional[Callable[["DAGExecution"], None]] = None
    on_complete: Optional[Callable[["DAGExecution"], None]] = None
    on_node_start: Optional[Callable[["DAGExecution", TaskNode], None]] = None
    on_node_complete: Optional[Callable[["DAGExecution", TaskNode], None]] = None
    
    # 执行记录
    node_results: Dict[str, Any] = field(default_factory=dict)
    node_errors: Dict[str, str] = field(default_factory=dict)
    node_times: Dict[str, float] = field(default_factory=dict)
    
    # 内存上下文
    memory_context: Dict[str, Any] = field(default_factory=dict)

    def __lt__(self, other: "DAGExecution") -> bool:
        """优先级比较"""
        return self.priority.value > other.priority.value

    @property
    def execution_time(self) -> float:
        """执行时间（秒）"""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        elif self.start_time:
            return (datetime.now() - self.start_time).total_seconds()
        return 0.0
    
    def mark_started(self):
        """标记开始"""
        self.status = TaskStatus.RUNNING
        self.start_time = datetime.now()
        self.context["_execution_start"] = self.start_time.isoformat()
        
        if self.on_start:
            try:
                self.on_start(self)
            except Exception as e:
                logger.error("Execution on_start callback error: %s", e)
    
    def mark_completed(self, success: bool, error: Optional[str] = None):
        """标记完成"""
        self.status = TaskStatus.SUCCESS if success else TaskStatus.FAILED
        self.error = error
        self.end_time = datetime.now()
        self.context["_execution_end"] = self.end_time.isoformat()
        self.context["_execution_time"] = self.execution_time
        
        if self.on_complete:
            try:
                self.on_complete(self)
            except Exception as e:
                logger.error("Execution on_complete callback error: %s", e)
    
    def record_node_result(self, node_id: str, result: Any, execution_time: float):
        """记录节点结果"""
        self.node_results[node_id] = result
        self.node_times[node_id] = execution_time
        self.context[node_id] = {
            "result": result,
            "status": "success",
            "time": execution_time
        }
    
    def record_node_error(self, node_id: str, error: str, execution_time: float):
        """记录节点错误"""
        self.node_errors[node_id] = error
        self.node_times[node_id] = execution_time
        self.context[node_id] = {
            "error": error,
            "status": "failed",
            "time": execution_time
        }
    
    def get_node_result(self, node_id: str) -> Any:
        """获取节点结果"""
        return self.node_results.get(node_id)
    
    def get_summary(self) -> Dict[str, Any]:
        """获取执行摘要"""
        completed_nodes = len(self.node_results) + len(self.node_errors)
        return {
            "execution_id": self.execution_id,
            "dag_id": self.dag.dag_id,
            "status": self.status.value,
            "priority": self.priority.value,
            "triggered_by": self.triggered_by,
            "total_nodes": len(self.dag.nodes),
            "completed_nodes": completed_nodes,
            "successful_nodes": len(self.node_results),
            "failed_nodes": len(self.node_errors),
            "execution_time": self.execution_time,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "error": self.error
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "execution_id": self.execution_id,
            "dag_id": self.dag.dag_id,
            "dag_name": self.dag.name,
            "status": self.status.value,
            "priority": self.priority.value,
            "triggered_by": self.triggered_by,
            "trace_id": self.trace_id,
            "input_params": self.input_params,
            "node_results": self.node_results,
            "node_errors": self.node_errors,
            "node_times": self.node_times,
            "execution_time": self.execution_time,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "error": self.error
        }


class Orchestrator:
    """
    编排引擎 - 负责执行DAG流程

    特性：
    - 支持串行/并行执行
    - 支持条件分支
    - 支持异常重试（指数退避）
    - 支持熔断降级
    
    生产级增强：
    - 技能自动选择和绑定
    - 记忆系统集成
    - 监控追踪
    - 执行历史持久化
    - 优先级队列
    - 健康检查
    - 并发控制
    """

    def __init__(
        self,
        config: Optional[OrchestratorConfig] = None,
        memory_system: Optional[Any] = None,
        skill_registry: Optional[Any] = None
    ):
        self._config = config or OrchestratorConfig()
        self._dags: Dict[str, DAGDefinition] = {}
        self._executions: Dict[str, DAGExecution] = {}
        self._circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._lock = asyncio.Lock()
        
        # 执行队列
        self._execution_queue: List[Tuple[int, float, DAGExecution]] = []
        self._active_executions: Set[str] = set()
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 技能注册中心
        if skill_registry:
            self._skill_registry = skill_registry
        elif SKILLS_AVAILABLE and self._config.enable_skill_selection:
            self._skill_registry = get_skill_registry()
        else:
            self._skill_registry = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 后台任务
        self._queue_processor_task: Optional[asyncio.Task] = None
        self._running = False
        
        # 持久化路径
        self._persistence_path = Path(self._config.persistence_path)
        
        # 执行历史
        self._execution_history: List[Dict[str, Any]] = []
        
        # 统计
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "cancelled_executions": 0,
            "total_nodes_executed": 0,
            "total_retries": 0,
            "total_fallbacks": 0,
            "total_execution_time": 0.0
        }
        
        logger.info("Orchestrator initialized with config: %s", self._config)
    
    async def start(self):
        """启动编排引擎"""
        self._running = True
        
        # 加载持久化数据
        if self._config.enable_persistence:
            await self._load_from_disk()
        
        # 启动队列处理器
        self._queue_processor_task = asyncio.create_task(self._process_queue_loop())
        
        logger.info("Orchestrator started")
    
    async def stop(self):
        """停止编排引擎"""
        self._running = False
        
        # 停止队列处理器
        if self._queue_processor_task:
            self._queue_processor_task.cancel()
            try:
                await self._queue_processor_task
            except asyncio.CancelledError:
                pass
        
        # 保存持久化数据
        if self._config.enable_persistence:
            await self._save_to_disk()
        
        logger.info("Orchestrator stopped")

    # ========== DAG管理 ==========

    def register_dag(self, dag: DAGDefinition) -> bool:
        """注册DAG定义"""
        valid, errors = dag.validate()
        if not valid:
            logger.error("Invalid DAG %s: %s", dag.dag_id, errors)
            return False

        self._dags[dag.dag_id] = dag
        logger.info("Registered DAG: %s (v%s)", dag.dag_id, dag.version)
        return True
    
    def unregister_dag(self, dag_id: str) -> bool:
        """注销DAG定义"""
        if dag_id in self._dags:
            del self._dags[dag_id]
            logger.info("Unregistered DAG: %s", dag_id)
            return True
        return False

    def get_dag(self, dag_id: str) -> Optional[DAGDefinition]:
        """获取DAG定义"""
        return self._dags.get(dag_id)

    def list_dags(self) -> List[str]:
        """列出所有DAG"""
        return list(self._dags.keys())
    
    def list_dags_by_category(self, category: str) -> List[DAGDefinition]:
        """按类别列出DAG"""
        return [dag for dag in self._dags.values() if dag.category == category]
    
    def list_dags_by_tag(self, tag: str) -> List[DAGDefinition]:
        """按标签列出DAG"""
        return [dag for dag in self._dags.values() if tag in dag.tags]

    # ========== 熔断器管理 ==========

    def get_circuit_breaker(self, name: str) -> CircuitBreaker:
        """获取或创建熔断器"""
        if name not in self._circuit_breakers:
            self._circuit_breakers[name] = CircuitBreaker(
                name=name,
                failure_threshold=self._config.default_failure_threshold,
                success_threshold=self._config.default_success_threshold,
                timeout=self._config.default_circuit_timeout
            )
        return self._circuit_breakers[name]
    
    def reset_circuit_breaker(self, name: str) -> bool:
        """重置熔断器"""
        if name in self._circuit_breakers:
            self._circuit_breakers[name].force_close()
            return True
        return False
    
    def get_all_circuit_breakers(self) -> Dict[str, Dict[str, Any]]:
        """获取所有熔断器状态"""
        return {
            name: cb.get_stats()
            for name, cb in self._circuit_breakers.items()
        }

    # ========== 技能选择 ==========
    
    async def select_skill_for_task(
        self,
        task_description: str,
        required_capabilities: Optional[List[str]] = None  # pylint: disable=unused-argument
    ) -> Optional[str]:
        """为任务选择合适的技能"""
        if not self._skill_registry:
            return None
        
        try:
            # 获取所有可用技能
            skills = await self._skill_registry.list_skills()
            
            if not skills:
                return None
            
            # 简单的关键词匹配
            best_skill = None
            best_score = 0.0
            
            task_words = set(task_description.lower().split())
            
            for skill in skills:
                # 获取技能描述
                skill_info = await self._skill_registry.get_skill(skill)
                if not skill_info:
                    continue
                
                # 计算匹配分数
                skill_words = set()
                if hasattr(skill_info, 'description'):
                    skill_words.update(skill_info.description.lower().split())
                if hasattr(skill_info, 'name'):
                    skill_words.update(skill_info.name.lower().split())
                if hasattr(skill_info, 'tags'):
                    skill_words.update(tag.lower() for tag in (skill_info.tags or []))
                
                # 计算交集
                common_words = task_words & skill_words
                if skill_words:
                    score = len(common_words) / len(skill_words)
                    if score > best_score and score >= self._config.skill_match_threshold:
                        best_score = score
                        best_skill = skill
            
            return best_skill
            
        except Exception as e:
            logger.error("Skill selection error: %s", e)
            return None
    
    async def execute_skill(
        self,
        skill_id: str,
        params: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None  # pylint: disable=unused-argument
    ) -> Any:
        """执行技能"""
        if not self._skill_registry:
            raise ValueError("Skill registry not available")
        
        try:
            # context可用于后续扩展，如传递上下文到技能
            result = await self._skill_registry.execute(skill_id, params)
            return result
        except Exception as e:
            logger.error("Skill execution error: %s", e)
            raise

    # ========== DAG执行 ==========

    async def execute_dag(
        self,
        dag_id: str,
        input_params: Optional[Dict[str, Any]] = None,
        execution_id: Optional[str] = None,
        priority: ExecutionPriority = ExecutionPriority.NORMAL,
        triggered_by: str = "manual",
        wait: bool = True
    ) -> DAGExecution:
        """执行DAG流程"""
        dag = self._dags.get(dag_id)
        if not dag:
            raise ValueError(f"DAG not found: {dag_id}")
        
        if not dag.enabled:
            raise ValueError(f"DAG is disabled: {dag_id}")

        # 创建执行实例
        execution_id = execution_id or str(uuid.uuid4())
        trace_id = str(uuid.uuid4())
        
        execution = DAGExecution(
            execution_id=execution_id,
            dag=dag,
            input_params=input_params or {},
            priority=priority,
            trace_id=trace_id,
            triggered_by=triggered_by
        )

        async with self._lock:
            self._executions[execution_id] = execution

        if wait:
            # 直接执行
            return await self._execute_dag_internal_wrapper(execution)
        else:
            # 加入队列
            heapq.heappush(
                self._execution_queue,
                (-priority.value, time.time(), execution)
            )
            return execution
    
    async def _execute_dag_internal_wrapper(self, execution: DAGExecution) -> DAGExecution:
        """执行DAG包装器"""
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"dag_execute_{execution.dag.dag_id}",
                {"execution_id": execution.execution_id, "dag_id": execution.dag.dag_id}
            )
        
        start_time = time.time()
        self._stats["total_executions"] += 1
        self._active_executions.add(execution.execution_id)
        
        logger.info("Starting DAG execution: %s (dag=%s)", execution.execution_id, execution.dag.dag_id)

        try:
            execution.mark_started()
            execution.context["input"] = execution.input_params
            
            # 从记忆获取上下文
            if self._memory:
                memory_context = await self._memory.build_context(
                    query=execution.dag.description or execution.dag.name,
                    include_knowledge=True
                )
                execution.memory_context = memory_context
                execution.context["_memory"] = memory_context

            # 执行DAG
            await self._execute_dag_internal(execution)

            # 检查是否所有节点都成功
            all_success = all(
                n.status in (TaskStatus.SUCCESS, TaskStatus.SKIPPED)
                for n in execution.dag.nodes.values()
            )

            if all_success:
                execution.mark_completed(success=True)
                self._stats["successful_executions"] += 1
            else:
                failed_nodes = [
                    n.node_id for n in execution.dag.nodes.values()
                    if n.status == TaskStatus.FAILED
                ]
                execution.mark_completed(success=False, error=f"Failed nodes: {failed_nodes}")
                self._stats["failed_executions"] += 1

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("DAG execution failed: %s", e)
            execution.mark_completed(success=False, error=str(e))
            self._stats["failed_executions"] += 1
            
            if self._monitoring and span:
                span.log(f"Error: {str(e)}")

        finally:
            execution_time = time.time() - start_time
            self._stats["total_execution_time"] += execution_time
            self._active_executions.discard(execution.execution_id)
            
            # 更新DAG统计
            execution.dag.record_execution(
                success=execution.status == TaskStatus.SUCCESS,
                execution_time=execution_time
            )
            
            # 保存到执行历史
            if self._config.save_execution_history:
                self._add_to_history(execution)
            
            # 保存到记忆
            if self._memory:
                await self._memory.episodic.record_task(
                    task_id=execution.execution_id,
                    content={
                        "dag_id": execution.dag.dag_id,
                        "status": execution.status.value,
                        "result": execution.get_summary()
                    },
                    importance=0.6
                )
            
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)
            
            logger.info(
                "DAG execution completed: %s (status=%s, time=%.2fs)",
                execution.execution_id, execution.status.value, execution.execution_time
            )

        return execution
    
    async def _process_queue_loop(self):
        """处理执行队列"""
        while self._running:
            try:
                await asyncio.sleep(0.5)
                
                if not self._execution_queue:
                    continue
                
                # 检查并发限制
                if len(self._active_executions) >= self._config.max_concurrent_executions:
                    continue
                
                # 取出最高优先级的执行
                _, _, execution = heapq.heappop(self._execution_queue)
                
                # 异步执行
                asyncio.create_task(self._execute_dag_internal_wrapper(execution))
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Queue processor error: %s", e)

    async def _execute_dag_internal(self, execution: DAGExecution):
        """内部DAG执行逻辑"""
        dag = execution.dag

        # 重置所有节点状态
        for node in dag.nodes.values():
            node.reset()
            node.trace_id = execution.trace_id

        # 获取入口节点（使用node_id而不是TaskNode，因为dataclass不可哈希）
        pending_node_ids: Set[str] = {n.node_id for n in dag.get_entry_nodes()}
        completed_nodes: Set[str] = set()
        
        # 并发控制信号量
        semaphore = asyncio.Semaphore(dag.max_concurrent_nodes)

        while pending_node_ids:
            # 找出可以执行的节点（所有依赖都已完成）
            ready_nodes = []
            to_remove = []
            
            for node_id in pending_node_ids:
                node = dag.nodes[node_id]
                deps_completed = all(
                    d in completed_nodes for d in node.dependencies
                )
                # 检查依赖是否都成功
                deps_success = all(
                    dag.nodes[d].status in (TaskStatus.SUCCESS, TaskStatus.SKIPPED)
                    for d in node.dependencies
                    if d in dag.nodes
                )
                
                if deps_completed:
                    if deps_success:
                        ready_nodes.append(node)
                    else:
                        # 依赖失败，跳过此节点
                        node.status = TaskStatus.SKIPPED
                        node.error = "Dependency failed"
                        completed_nodes.add(node.node_id)
                    to_remove.append(node_id)
            
            # 移除已处理的节点
            for node_id in to_remove:
                pending_node_ids.discard(node_id)

            if not ready_nodes:
                # 没有可执行的节点
                if pending_node_ids:
                    logger.warning("No ready nodes found, remaining: %s", 
                                 list(pending_node_ids))
                break

            # 并行执行所有就绪的节点（带并发控制）
            async def execute_with_semaphore(n: TaskNode):
                async with semaphore:
                    await self._execute_node(n, execution)
            
            tasks = [execute_with_semaphore(node) for node in ready_nodes]
            await asyncio.gather(*tasks, return_exceptions=True)

            # 更新已完成节点
            for node in ready_nodes:
                completed_nodes.add(node.node_id)
                
                # 记录结果
                if node.status == TaskStatus.SUCCESS:
                    execution.record_node_result(node.node_id, node.result, node.execution_time)
                else:
                    execution.record_node_error(node.node_id, node.error or "Unknown error", node.execution_time)

                # 添加依赖此节点的后续节点
                for dependent in dag.get_dependent_nodes(node.node_id):
                    if dependent.node_id not in completed_nodes:
                        pending_node_ids.add(dependent.node_id)

    async def _execute_node(self, node: TaskNode, execution: DAGExecution):
        """执行单个节点"""
        logger.debug("Executing node: %s (type=%s)", node.node_id, node.node_type.value)
        
        # 触发回调
        if execution.on_node_start:
            try:
                execution.on_node_start(execution, node)
            except Exception as e:
                logger.error("on_node_start callback error: %s", e)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"node_execute_{node.node_id}",
                {"node_id": node.node_id, "node_type": node.node_type.value}
            )

        # 检查条件
        if node.condition:
            try:
                should_execute = node.condition(execution.context)
                if not should_execute:
                    node.status = TaskStatus.SKIPPED
                    logger.info("Node %s skipped due to condition", node.node_id)
                    if self._monitoring and span:
                        self._monitoring.tracer.finish_span(span)
                    return
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("Condition check failed for %s: %s", node.node_id, e)

        # 检查熔断器
        circuit_breaker = node.circuit_breaker or self.get_circuit_breaker(node.name)
        if not circuit_breaker.can_execute():
            logger.warning("Node %s blocked by circuit breaker", node.node_id)
            node.status = TaskStatus.BLOCKED
            node.error = "Circuit breaker is open"
            
            # 尝试降级
            if node.fallback:
                await self._execute_fallback(node, execution)
            else:
                node.status = TaskStatus.FAILED
            
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)
            return

        # 获取重试策略
        retry_policy = node.retry_policy or execution.dag.default_retry_policy or RetryPolicy(
            max_retries=self._config.default_max_retries,
            initial_delay=self._config.default_initial_delay,
            max_delay=self._config.default_max_delay,
            exponential_base=self._config.default_exponential_base
        )

        # 执行（带重试）
        node.mark_started()
        self._stats["total_nodes_executed"] += 1

        while node.retry_count <= retry_policy.max_retries:
            try:
                # 设置超时
                timeout = node.timeout or execution.dag.default_timeout

                # 根据节点类型执行
                if node.node_type == NodeType.SKILL and node.skill_id:
                    # 执行技能
                    result = await asyncio.wait_for(
                        self.execute_skill(node.skill_id, node.skill_params, execution.context),
                        timeout=timeout
                    )
                elif node.handler:
                    # 执行handler
                    if asyncio.iscoroutinefunction(node.handler):
                        result = await asyncio.wait_for(
                            node.handler(execution.context, execution.input_params),
                            timeout=timeout
                        )
                    else:
                        result = await asyncio.wait_for(
                            asyncio.to_thread(
                                node.handler,
                                execution.context,
                                execution.input_params
                            ),
                            timeout=timeout
                        )
                else:
                    raise ValueError(f"Node {node.node_id} has no handler or skill_id")

                # 成功
                node.mark_success(result)
                circuit_breaker.record_success()
                
                logger.info(
                    "Node %s completed successfully (time=%.2fs)",
                    node.node_id, node.execution_time
                )
                
                if self._monitoring and span:
                    self._monitoring.tracer.finish_span(span)
                
                # 触发回调
                if execution.on_node_complete:
                    try:
                        execution.on_node_complete(execution, node)
                    except Exception as e:
                        logger.error("on_node_complete callback error: %s", e)
                
                return

            except asyncio.TimeoutError as e:
                node.error = f"Timeout after {timeout}s"
                node.error_type = "TimeoutError"
                logger.warning("Node %s timed out", node.node_id)
                
                if not retry_policy.should_retry(e):
                    break

            except Exception as e:  # pylint: disable=broad-exception-caught
                node.error = str(e)
                node.error_type = type(e).__name__
                logger.warning(
                    "Node %s failed (attempt %d): %s",
                    node.node_id, node.retry_count + 1, e
                )
                
                if not retry_policy.should_retry(e):
                    break

            # 记录失败和重试
            circuit_breaker.record_failure()
            node.retry_count += 1
            node.total_retries += 1
            self._stats["total_retries"] += 1

            # 检查是否需要重试
            if node.retry_count <= retry_policy.max_retries:
                node.status = TaskStatus.RETRYING
                delay = retry_policy.get_delay(node.retry_count - 1)
                logger.info(
                    "Retrying node %s in %.2fs (attempt %d/%d)",
                    node.node_id, delay, node.retry_count, retry_policy.max_retries
                )
                await asyncio.sleep(delay)

        # 所有重试都失败
        node.mark_failure(node.error or "Unknown error", node.error_type)
        logger.error("Node %s failed after %d retries", node.node_id, retry_policy.max_retries)

        # 尝试降级
        if node.fallback:
            await self._execute_fallback(node, execution)
        
        if self._monitoring and span:
            span.log(f"Error: {node.error}")
            self._monitoring.tracer.finish_span(span)

    async def _execute_fallback(self, node: TaskNode, execution: DAGExecution):
        """执行降级处理"""
        logger.info("Executing fallback for node: %s", node.node_id)
        self._stats["total_fallbacks"] += 1
        
        try:
            if asyncio.iscoroutinefunction(node.fallback):
                result = await node.fallback(execution.context, node.error)
            else:
                result = node.fallback(execution.context, node.error)

            node.result = result
            node.status = TaskStatus.SUCCESS
            logger.info("Fallback for %s executed successfully", node.node_id)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Fallback for %s failed: %s", node.node_id, e)
            node.error = f"Fallback failed: {e}"

    # ========== 执行管理 ==========

    async def get_execution(self, execution_id: str) -> Optional[DAGExecution]:
        """获取执行实例"""
        return self._executions.get(execution_id)
    
    async def list_executions(
        self,
        dag_id: Optional[str] = None,
        status: Optional[TaskStatus] = None,
        limit: int = 100
    ) -> List[DAGExecution]:
        """列出执行实例"""
        executions = list(self._executions.values())
        
        if dag_id:
            executions = [e for e in executions if e.dag.dag_id == dag_id]
        if status:
            executions = [e for e in executions if e.status == status]
        
        # 按开始时间倒序
        executions.sort(key=lambda e: e.start_time or datetime.min, reverse=True)
        return executions[:limit]

    async def cancel_execution(self, execution_id: str) -> bool:
        """取消执行"""
        execution = self._executions.get(execution_id)
        if execution and execution.status == TaskStatus.RUNNING:
            execution.status = TaskStatus.CANCELLED
            for node in execution.dag.nodes.values():
                if node.status in (TaskStatus.PENDING, TaskStatus.RUNNING, TaskStatus.QUEUED):
                    node.status = TaskStatus.CANCELLED
            self._stats["cancelled_executions"] += 1
            return True
        return False
    
    async def retry_execution(self, execution_id: str) -> Optional[DAGExecution]:
        """重试执行"""
        execution = self._executions.get(execution_id)
        if not execution or execution.status not in (TaskStatus.FAILED, TaskStatus.CANCELLED):
            return None
        
        # 创建新的执行
        return await self.execute_dag(
            dag_id=execution.dag.dag_id,
            input_params=execution.input_params,
            priority=execution.priority,
            triggered_by="retry"
        )
    
    def _add_to_history(self, execution: DAGExecution):
        """添加到执行历史"""
        self._execution_history.append(execution.to_dict())
        
        # 限制历史大小
        if len(self._execution_history) > self._config.max_execution_history:
            self._execution_history = self._execution_history[-self._config.max_execution_history:]
    
    def get_execution_history(
        self,
        dag_id: Optional[str] = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """获取执行历史"""
        history = self._execution_history
        
        if dag_id:
            history = [h for h in history if h.get("dag_id") == dag_id]
        
        return history[-limit:]

    # ========== 持久化 ==========
    
    async def _save_to_disk(self):
        """保存到磁盘"""
        try:
            self._persistence_path.mkdir(parents=True, exist_ok=True)
            
            # 保存DAG定义
            dags_file = self._persistence_path / "dags.json"
            dags_data = {
                dag_id: dag.to_dict()
                for dag_id, dag in self._dags.items()
            }
            with open(dags_file, "w", encoding="utf-8") as f:
                json.dump(dags_data, f, ensure_ascii=False, indent=2)
            
            # 保存执行历史
            history_file = self._persistence_path / "history.json"
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(self._execution_history, f, ensure_ascii=False, indent=2)
            
            # 保存统计
            stats_file = self._persistence_path / "stats.json"
            with open(stats_file, "w", encoding="utf-8") as f:
                json.dump(self._stats, f, ensure_ascii=False, indent=2)
            
            logger.info("Orchestrator state saved to disk")
            
        except Exception as e:
            logger.error("Failed to save orchestrator state: %s", e)
    
    async def _load_from_disk(self):
        """从磁盘加载"""
        try:
            # 加载执行历史
            history_file = self._persistence_path / "history.json"
            if history_file.exists():
                with open(history_file, "r", encoding="utf-8") as f:
                    self._execution_history = json.load(f)
            
            # 加载统计
            stats_file = self._persistence_path / "stats.json"
            if stats_file.exists():
                with open(stats_file, "r", encoding="utf-8") as f:
                    saved_stats = json.load(f)
                    self._stats.update(saved_stats)
            
            logger.info("Orchestrator state loaded from disk")
            
        except Exception as e:
            logger.error("Failed to load orchestrator state: %s", e)

    # ========== 统计和健康检查 ==========

    async def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "registered_dags": len(self._dags),
            "active_executions": len(self._active_executions),
            "queued_executions": len(self._execution_queue),
            "total_executions_in_memory": len(self._executions),
            "circuit_breakers": {
                name: cb.get_stats()
                for name, cb in self._circuit_breakers.items()
            },
            "dag_stats": {
                dag_id: dag.get_stats()
                for dag_id, dag in self._dags.items()
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        issues = []
        
        # 检查活跃执行是否过多
        if len(self._active_executions) >= self._config.max_concurrent_executions:
            issues.append(f"Max concurrent executions reached: {len(self._active_executions)}")
        
        # 检查队列是否过长
        if len(self._execution_queue) >= self._config.execution_queue_size:
            issues.append(f"Execution queue full: {len(self._execution_queue)}")
        
        # 检查熔断器状态
        open_breakers = [
            name for name, cb in self._circuit_breakers.items()
            if cb.state == CircuitState.OPEN
        ]
        if open_breakers:
            issues.append(f"Open circuit breakers: {open_breakers}")
        
        return {
            "healthy": len(issues) == 0,
            "status": "healthy" if len(issues) == 0 else "degraded",
            "issues": issues,
            "active_executions": len(self._active_executions),
            "queued_executions": len(self._execution_queue),
            "registered_dags": len(self._dags),
            "memory_available": self._memory is not None,
            "skills_available": self._skill_registry is not None,
            "monitoring_available": self._monitoring is not None
        }


# ========== 便捷API ==========

class DAGBuilder:
    """
    DAG构建器 - 链式API构建DAG
    
    生产级增强：
    - 技能节点支持
    - 并行组
    - 条件分支
    - 子DAG
    - 验证
    """

    def __init__(
        self,
        dag_id: str,
        name: str,
        description: str = "",
        version: str = "1.0.0",
        author: str = "",
        category: str = "default",
        tags: Optional[List[str]] = None
    ):
        self._dag = DAGDefinition(
            dag_id=dag_id,
            name=name,
            description=description,
            version=version,
            author=author,
            category=category,
            tags=tags or []
        )
        self._node_counter = 0
        self._last_node_id: Optional[str] = None

    def add_task(
        self,
        name: str,
        handler: Callable,
        dependencies: Optional[List[str]] = None,
        condition: Optional[Callable[[dict], bool]] = None,
        retry_policy: Optional[RetryPolicy] = None,
        timeout: Optional[float] = None,
        fallback: Optional[Callable] = None,
        node_id: Optional[str] = None,
        priority: int = 0,
        tags: Optional[List[str]] = None,
        description: str = ""
    ) -> "DAGBuilder":
        """添加任务节点"""
        self._node_counter += 1
        nid = node_id or f"node_{self._node_counter}"

        node = TaskNode(
            node_id=nid,
            name=name,
            handler=handler,
            node_type=NodeType.TASK,
            dependencies=dependencies or [],
            condition=condition,
            retry_policy=retry_policy,
            timeout=timeout,
            fallback=fallback,
            priority=priority,
            tags=tags or [],
            description=description
        )
        self._dag.add_node(node)
        self._last_node_id = nid
        return self
    
    def add_skill(
        self,
        name: str,
        skill_id: str,
        skill_params: Optional[Dict[str, Any]] = None,
        dependencies: Optional[List[str]] = None,
        condition: Optional[Callable[[dict], bool]] = None,
        retry_policy: Optional[RetryPolicy] = None,
        timeout: Optional[float] = None,
        fallback: Optional[Callable] = None,
        node_id: Optional[str] = None,
        priority: int = 0,
        tags: Optional[List[str]] = None,
        description: str = ""
    ) -> "DAGBuilder":
        """添加技能节点"""
        self._node_counter += 1
        nid = node_id or f"skill_{self._node_counter}"

        node = TaskNode(
            node_id=nid,
            name=name,
            node_type=NodeType.SKILL,
            skill_id=skill_id,
            skill_params=skill_params or {},
            dependencies=dependencies or [],
            condition=condition,
            retry_policy=retry_policy,
            timeout=timeout,
            fallback=fallback,
            priority=priority,
            tags=tags or [],
            description=description
        )
        self._dag.add_node(node)
        self._last_node_id = nid
        return self
    
    def add_condition(
        self,
        name: str,
        condition: Callable[[dict], bool],
        if_true_node: str,
        if_false_node: Optional[str] = None,
        dependencies: Optional[List[str]] = None,
        node_id: Optional[str] = None
    ) -> "DAGBuilder":
        """添加条件分支节点"""
        self._node_counter += 1
        nid = node_id or f"condition_{self._node_counter}"
        
        # 条件节点的handler会返回下一个要执行的节点ID
        async def condition_handler(_context: dict, _params: dict) -> str:
            # 使用闭包中的condition函数
            if condition(_context):
                return if_true_node
            return if_false_node or ""
        
        node = TaskNode(
            node_id=nid,
            name=name,
            handler=condition_handler,
            node_type=NodeType.CONDITION,
            dependencies=dependencies or [],
            metadata={
                "if_true": if_true_node,
                "if_false": if_false_node
            }
        )
        self._dag.add_node(node)
        self._last_node_id = nid
        return self
    
    def add_parallel_group(
        self,
        name: str,
        node_ids: List[str],
        dependencies: Optional[List[str]] = None,
        node_id: Optional[str] = None
    ) -> "DAGBuilder":
        """添加并行组（标记一组节点可并行执行）"""
        self._node_counter += 1
        nid = node_id or f"parallel_{self._node_counter}"
        
        # 并行组节点只是一个标记，实际执行由Orchestrator处理
        async def parallel_handler(_context: dict, _params: dict) -> List[str]:
            return node_ids
        
        node = TaskNode(
            node_id=nid,
            name=name,
            handler=parallel_handler,
            node_type=NodeType.PARALLEL,
            dependencies=dependencies or [],
            metadata={"parallel_nodes": node_ids}
        )
        self._dag.add_node(node)
        self._last_node_id = nid
        return self
    
    def then(
        self,
        name: str,
        handler: Callable,
        **kwargs
    ) -> "DAGBuilder":
        """链式添加任务（依赖上一个节点）"""
        deps = [self._last_node_id] if self._last_node_id else []
        return self.add_task(name, handler, dependencies=deps, **kwargs)
    
    def then_skill(
        self,
        name: str,
        skill_id: str,
        skill_params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> "DAGBuilder":
        """链式添加技能（依赖上一个节点）"""
        deps = [self._last_node_id] if self._last_node_id else []
        return self.add_skill(name, skill_id, skill_params, dependencies=deps, **kwargs)

    def set_default_retry(self, policy: RetryPolicy) -> "DAGBuilder":
        """设置默认重试策略"""
        self._dag.default_retry_policy = policy
        return self

    def set_default_timeout(self, timeout: float) -> "DAGBuilder":
        """设置默认超时"""
        self._dag.default_timeout = timeout
        return self
    
    def set_priority(self, priority: ExecutionPriority) -> "DAGBuilder":
        """设置执行优先级"""
        self._dag.priority = priority
        return self
    
    def set_max_concurrent_nodes(self, max_nodes: int) -> "DAGBuilder":
        """设置最大并发节点数"""
        self._dag.max_concurrent_nodes = max_nodes
        return self
    
    def set_enabled(self, enabled: bool) -> "DAGBuilder":
        """设置是否启用"""
        self._dag.enabled = enabled
        return self
    
    def add_tag(self, tag: str) -> "DAGBuilder":
        """添加标签"""
        if tag not in self._dag.tags:
            self._dag.tags.append(tag)
        return self
    
    def set_metadata(self, key: str, value: Any) -> "DAGBuilder":
        """设置元数据"""
        self._dag.metadata[key] = value
        return self

    def build(self) -> DAGDefinition:
        """构建DAG"""
        # 验证
        valid, errors = self._dag.validate()
        if not valid:
            raise ValueError(f"Invalid DAG: {errors}")
        return self._dag
    
    def build_and_register(self, orchestrator_instance: Optional["Orchestrator"] = None) -> DAGDefinition:
        """构建并注册DAG"""
        dag = self.build()
        orch = orchestrator_instance or get_orchestrator()
        orch.register_dag(dag)
        return dag


# ========== 预定义DAG模板 ==========

def create_sequential_dag(
    dag_id: str,
    name: str,
    tasks: List[Tuple[str, Callable]],
    description: str = ""
) -> DAGDefinition:
    """创建顺序执行的DAG"""
    builder = DAGBuilder(dag_id, name, description)
    
    for task_name, handler in tasks:
        builder.then(task_name, handler)
    
    return builder.build()


def create_parallel_dag(
    dag_id: str,
    name: str,
    tasks: List[Tuple[str, Callable]],
    description: str = ""
) -> DAGDefinition:
    """创建并行执行的DAG"""
    builder = DAGBuilder(dag_id, name, description)
    
    for task_name, handler in tasks:
        builder.add_task(task_name, handler)  # 无依赖，并行执行
    
    return builder.build()


def create_fan_out_fan_in_dag(
    dag_id: str,
    name: str,
    start_task: Tuple[str, Callable],
    parallel_tasks: List[Tuple[str, Callable]],
    end_task: Tuple[str, Callable],
    description: str = ""
) -> DAGDefinition:
    """创建扇出-扇入模式的DAG"""
    builder = DAGBuilder(dag_id, name, description)
    
    # 起始任务
    start_name, start_handler = start_task
    builder.add_task(start_name, start_handler, node_id="start")
    
    # 并行任务
    parallel_ids = []
    for i, (task_name, handler) in enumerate(parallel_tasks):
        node_id = f"parallel_{i}"
        builder.add_task(task_name, handler, dependencies=["start"], node_id=node_id)
        parallel_ids.append(node_id)
    
    # 汇聚任务
    end_name, end_handler = end_task
    builder.add_task(end_name, end_handler, dependencies=parallel_ids, node_id="end")
    
    return builder.build()


# ========== 全局实例管理 ==========

_orchestrator: Optional[Orchestrator] = None


def get_orchestrator(
    config: Optional[OrchestratorConfig] = None,
    memory_system: Optional[Any] = None,
    skill_registry: Optional[Any] = None
) -> Orchestrator:
    """获取编排引擎"""
    global _orchestrator  # pylint: disable=global-statement
    
    if _orchestrator is None:
        _orchestrator = Orchestrator(
            config=config,
            memory_system=memory_system,
            skill_registry=skill_registry
        )
    
    return _orchestrator


def set_orchestrator(orchestrator_instance: Orchestrator):
    """设置编排引擎实例"""
    global _orchestrator  # pylint: disable=global-statement
    _orchestrator = orchestrator_instance


async def start_orchestrator():
    """启动编排引擎"""
    orch = get_orchestrator()
    await orch.start()


async def stop_orchestrator():
    """停止编排引擎"""
    orch = get_orchestrator()
    await orch.stop()


# ========== 装饰器 ==========

def dag_task(
    name: str,
    timeout: Optional[float] = None,
    retry_policy: Optional[RetryPolicy] = None,
    fallback: Optional[Callable] = None
):
    """DAG任务装饰器"""
    def decorator(func: Callable) -> Callable:
        func._dag_task_name = name  # type: ignore
        func._dag_task_timeout = timeout  # type: ignore
        func._dag_task_retry_policy = retry_policy  # type: ignore
        func._dag_task_fallback = fallback  # type: ignore
        return func
    return decorator


def skill_task(
    name: str,
    skill_id: str,
    skill_params: Optional[Dict[str, Any]] = None,
    timeout: Optional[float] = None
):
    """技能任务装饰器"""
    def decorator(func: Callable) -> Callable:
        func._skill_task_name = name  # type: ignore
        func._skill_task_id = skill_id  # type: ignore
        func._skill_task_params = skill_params or {}  # type: ignore
        func._skill_task_timeout = timeout  # type: ignore
        return func
    return decorator
