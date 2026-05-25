"""
多智能体协作框架

实现设计文档中的多智能体协作能力：
1. Supervisor Agent (监督者/协调者)
2. Worker Agents (工作智能体)
3. 通信机制 (共享记忆/消息传递/黑板系统)
4. 协作模式 (顺序/并行/委托)

生产级增强：
- 监控集成：追踪和指标
- 记忆系统：任务历史和上下文共享
- 健康检查：智能体状态监控
- 重试机制：任务失败自动重试
- 优先级队列：任务调度优化
- 超时控制：防止任务无限等待
"""

import asyncio
import heapq
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring, MonitoringManager  # noqa: F401
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    MonitoringManager = None  # type: ignore

# 记忆模块（可选）
try:
    from agent.memory import (  # noqa: F401
        MemorySystem, MemoryConfig, get_memory_system, MEMORY_AVAILABLE
    )
except ImportError:
    MEMORY_AVAILABLE = False
    MemorySystem = None  # type: ignore
    MemoryConfig = None  # type: ignore

# 核心模块
try:
    from agent.core import AgentCore, AgentConfig
    AGENT_CORE_AVAILABLE = True
except ImportError:
    AGENT_CORE_AVAILABLE = False
    AgentCore = None  # type: ignore
    AgentConfig = None  # type: ignore

logger = logging.getLogger(__name__)


# ========== 配置 ==========

@dataclass
class MultiAgentConfig:
    """多智能体系统配置"""
    # 任务配置
    default_task_timeout: float = 60.0
    max_task_retries: int = 3
    task_retry_delay: float = 1.0
    
    # 通信配置
    message_timeout: float = 30.0
    max_message_queue_size: int = 1000
    
    # 监督者配置
    max_concurrent_tasks: int = 10
    task_assignment_timeout: float = 5.0
    result_aggregation_timeout: float = 30.0
    
    # 工作智能体配置
    worker_heartbeat_interval: float = 10.0
    worker_max_idle_time: float = 300.0
    
    # 记忆配置
    enable_memory: bool = True
    share_memory_between_agents: bool = True
    
    # 监控配置
    enable_monitoring: bool = True
    
    # 健康检查
    health_check_interval: float = 30.0
    unhealthy_threshold: int = 3


# ========== 智能体角色 ==========

class AgentRole(str, Enum):
    """智能体角色"""
    SUPERVISOR = "supervisor"        # 监督者/协调者
    RESEARCHER = "researcher"        # 研究员
    CODER = "coder"                  # 开发者
    REVIEWER = "reviewer"            # 审核者
    ANALYST = "analyst"              # 分析师
    WRITER = "writer"                # 写作者
    EXECUTOR = "executor"            # 执行者
    PLANNER = "planner"              # 规划者
    CRITIC = "critic"                # 批评者
    CUSTOM = "custom"                # 自定义


class CommunicationType(str, Enum):
    """通信类型"""
    SHARED_MEMORY = "shared_memory"  # 共享记忆
    MESSAGE_PASSING = "message_passing"  # 消息传递
    BLACKBOARD = "blackboard"        # 黑板系统


class TaskStatus(str, Enum):
    """任务状态"""
    PENDING = "pending"
    QUEUED = "queued"
    ASSIGNED = "assigned"
    IN_PROGRESS = "in_progress"
    WAITING = "waiting"  # 等待依赖
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    RETRYING = "retrying"


class AgentStatus(str, Enum):
    """智能体状态"""
    IDLE = "idle"
    BUSY = "busy"
    PAUSED = "paused"
    ERROR = "error"
    OFFLINE = "offline"


class MessagePriority(int, Enum):
    """消息优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3


# ========== 数据模型 ==========

@dataclass
class AgentMessage:
    """智能体消息"""
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str = ""
    receiver: str = ""  # 空表示广播
    content: Any = None
    message_type: str = "text"  # text, task, result, query, heartbeat, error
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 生产级增强
    priority: MessagePriority = MessagePriority.NORMAL
    ttl_seconds: Optional[int] = None  # 消息存活时间
    reply_to: Optional[str] = None  # 回复的消息ID
    correlation_id: Optional[str] = None  # 关联ID（用于追踪）
    retry_count: int = 0
    
    def is_expired(self) -> bool:
        """检查消息是否过期"""
        if self.ttl_seconds is None:
            return False
        return datetime.now() > self.timestamp + timedelta(seconds=self.ttl_seconds)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "message_id": self.message_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "message_type": self.message_type,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
            "priority": self.priority.value,
            "ttl_seconds": self.ttl_seconds,
            "reply_to": self.reply_to,
            "correlation_id": self.correlation_id
        }


@dataclass
class AgentTask:
    """智能体任务"""
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    description: str = ""
    assigned_to: str = ""
    status: TaskStatus = TaskStatus.PENDING
    priority: int = 0
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    completed_at: Optional[datetime] = None
    error: Optional[str] = None
    
    # 生产级增强
    parent_task_id: Optional[str] = None  # 父任务ID
    subtask_ids: List[str] = field(default_factory=list)  # 子任务ID
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_count: int = 0
    retry_delay: float = 1.0
    started_at: Optional[datetime] = None
    last_activity_at: Optional[datetime] = None
    assigned_at: Optional[datetime] = None
    
    # 执行上下文
    context: Dict[str, Any] = field(default_factory=dict)
    result_metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 追踪
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    
    def __lt__(self, other: "AgentTask") -> bool:
        """优先级比较（用于堆排序）"""
        return self.priority > other.priority  # 高优先级在前
    
    def is_timeout(self) -> bool:
        """检查是否超时"""
        if self.started_at is None:
            return False
        return (datetime.now() - self.started_at).total_seconds() > self.timeout_seconds
    
    def can_retry(self) -> bool:
        """检查是否可以重试"""
        return self.retry_count < self.max_retries
    
    def mark_started(self):
        """标记任务开始"""
        self.started_at = datetime.now()
        self.last_activity_at = datetime.now()
        self.status = TaskStatus.IN_PROGRESS
    
    def mark_completed(self, output: Dict[str, Any]):
        """标记任务完成"""
        self.completed_at = datetime.now()
        self.last_activity_at = datetime.now()
        self.output_data = output
        self.status = TaskStatus.COMPLETED
    
    def mark_failed(self, error: str):
        """标记任务失败"""
        self.last_activity_at = datetime.now()
        self.error = error
        self.status = TaskStatus.FAILED
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "task_id": self.task_id,
            "description": self.description,
            "assigned_to": self.assigned_to,
            "status": self.status.value,
            "priority": self.priority,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "dependencies": self.dependencies,
            "created_at": self.created_at.isoformat(),
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "error": self.error,
            "retry_count": self.retry_count,
            "trace_id": self.trace_id
        }


@dataclass
class AgentProfile:
    """智能体配置"""
    agent_id: str
    name: str
    role: AgentRole
    description: str = ""
    capabilities: List[str] = field(default_factory=list)
    system_prompt: str = ""
    max_iterations: int = 10
    tools: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    # 生产级增强
    timeout: float = 60.0
    max_concurrent_tasks: int = 1
    priority_boost: int = 0  # 优先级加成
    tags: List[str] = field(default_factory=list)
    
    # 健康状态
    status: AgentStatus = AgentStatus.IDLE
    last_heartbeat: Optional[datetime] = None
    consecutive_failures: int = 0
    total_tasks_completed: int = 0
    total_tasks_failed: int = 0
    
    def is_healthy(self, heartbeat_timeout: float = 60.0) -> bool:
        """检查是否健康"""
        if self.status == AgentStatus.OFFLINE:
            return False
        if self.last_heartbeat and (datetime.now() - self.last_heartbeat).total_seconds() > heartbeat_timeout:
            return False
        return self.consecutive_failures < 3
    
    def record_success(self):
        """记录成功"""
        self.consecutive_failures = 0
        self.total_tasks_completed += 1
    
    def record_failure(self):
        """记录失败"""
        self.consecutive_failures += 1
        self.total_tasks_failed += 1
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "role": self.role.value,
            "description": self.description,
            "capabilities": self.capabilities,
            "status": self.status.value,
            "total_tasks_completed": self.total_tasks_completed,
            "total_tasks_failed": self.total_tasks_failed,
            "is_healthy": self.is_healthy()
        }


# ========== 通信通道 ==========

class CommunicationChannel(ABC):
    """通信通道抽象基类"""

    @abstractmethod
    async def send(self, message: AgentMessage):
        """发送消息"""

    @abstractmethod
    async def receive(self, agent_id: str, timeout: float = None) -> Optional[AgentMessage]:
        """接收消息"""

    @abstractmethod
    async def broadcast(self, message: AgentMessage):
        """广播消息"""
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""


class SharedMemoryChannel(CommunicationChannel):
    """
    共享记忆通道
    
    生产级增强：
    - 优先级消息队列
    - 消息过期清理
    - 监控集成
    """

    def __init__(
        self,
        max_messages: int = 1000,
        enable_monitoring: bool = True
    ):
        self._memory: Dict[str, Any] = {}
        self._messages: List[AgentMessage] = []
        self._max_messages = max_messages
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_sent": 0,
            "total_received": 0,
            "total_broadcasts": 0,
            "total_expired": 0
        }

    async def send(self, message: AgentMessage):
        """发送消息到共享内存"""
        async with self._lock:
            # 清理过期消息
            await self._cleanup_expired_internal()
            
            # 容量控制
            while len(self._messages) >= self._max_messages:
                self._messages.pop(0)
            
            self._messages.append(message)
            key = f"msg_{message.sender}_{message.receiver}_{len(self._messages)}"
            self._memory[key] = message
            self._stats["total_sent"] += 1
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("multi_agent_messages_sent")

    async def receive(self, agent_id: str, timeout: float = None) -> Optional[AgentMessage]:
        """从共享内存接收消息"""
        start_time = time.time()
        while True:
            async with self._lock:
                # 按优先级排序
                candidates = [
                    msg for msg in self._messages
                    if (msg.receiver == agent_id or msg.receiver == "") and not msg.is_expired()
                ]
                if candidates:
                    candidates.sort(key=lambda m: m.priority.value, reverse=True)
                    msg = candidates[0]
                    self._messages.remove(msg)
                    self._stats["total_received"] += 1
                    return msg

            if timeout and time.time() - start_time > timeout:
                return None

            await asyncio.sleep(0.1)

    async def broadcast(self, message: AgentMessage):
        """广播"""
        message.receiver = ""
        await self.send(message)
        self._stats["total_broadcasts"] += 1

    async def _cleanup_expired_internal(self):
        """清理过期消息"""
        expired = [msg for msg in self._messages if msg.is_expired()]
        for msg in expired:
            self._messages.remove(msg)
            self._stats["total_expired"] += 1

    def get(self, key: str) -> Any:
        """获取共享内存"""
        return self._memory.get(key)

    def set(self, key: str, value: Any):
        """设置共享内存"""
        self._memory[key] = value
    
    def delete(self, key: str) -> bool:
        """删除共享内存"""
        if key in self._memory:
            del self._memory[key]
            return True
        return False
    
    def keys(self) -> List[str]:
        """获取所有键"""
        return list(self._memory.keys())
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "current_messages": len(self._messages),
            "memory_keys": len(self._memory),
            "max_messages": self._max_messages
        }


class MessageQueue(CommunicationChannel):
    """
    消息队列通道
    
    生产级增强：
    - 优先级队列
    - 死信队列
    - 监控集成
    """

    def __init__(
        self,
        max_queue_size: int = 1000,
        enable_monitoring: bool = True
    ):
        self._queues: Dict[str, asyncio.PriorityQueue] = {}
        self._max_queue_size = max_queue_size
        self._dead_letter_queue: List[AgentMessage] = []
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_sent": 0,
            "total_received": 0,
            "total_broadcasts": 0,
            "total_dead_letters": 0
        }

    def _get_queue(self, agent_id: str) -> asyncio.PriorityQueue:
        """获取或创建优先级队列"""
        if agent_id not in self._queues:
            self._queues[agent_id] = asyncio.PriorityQueue(maxsize=self._max_queue_size)
        return self._queues[agent_id]

    async def send(self, message: AgentMessage):
        """发送消息"""
        if message.receiver:
            queue = self._get_queue(message.receiver)
            try:
                # 优先级队列：(优先级取反, 时间戳, 消息)
                priority_key = -message.priority.value
                await asyncio.wait_for(
                    queue.put((priority_key, message.timestamp.timestamp(), message)),
                    timeout=1.0
                )
                self._stats["total_sent"] += 1
            except (asyncio.TimeoutError, asyncio.QueueFull):
                # 队列满，加入死信队列
                self._dead_letter_queue.append(message)
                self._stats["total_dead_letters"] += 1
                logger.warning("Message queue full, added to dead letter queue")
        else:
            await self.broadcast(message)
        
        if self._monitoring:
            await self._monitoring.metrics.counter_inc("multi_agent_messages_sent")

    async def receive(self, agent_id: str, timeout: float = None) -> Optional[AgentMessage]:
        """接收消息"""
        queue = self._get_queue(agent_id)
        try:
            if timeout:
                _, _, message = await asyncio.wait_for(queue.get(), timeout=timeout)
            else:
                _, _, message = await queue.get()
            
            # 检查是否过期
            if message.is_expired():
                self._dead_letter_queue.append(message)
                self._stats["total_dead_letters"] += 1
                return None
            
            self._stats["total_received"] += 1
            return message
        except asyncio.TimeoutError:
            return None

    async def broadcast(self, message: AgentMessage):
        """广播消息"""
        self._stats["total_broadcasts"] += 1
        for agent_id in list(self._queues.keys()):
            msg_copy = AgentMessage(
                sender=message.sender,
                receiver=agent_id,
                content=message.content,
                message_type=message.message_type,
                metadata=message.metadata.copy(),
                priority=message.priority,
                correlation_id=message.correlation_id
            )
            await self.send(msg_copy)
    
    def get_dead_letters(self, limit: int = 100) -> List[AgentMessage]:
        """获取死信"""
        return self._dead_letter_queue[:limit]
    
    def clear_dead_letters(self):
        """清空死信队列"""
        self._dead_letter_queue.clear()
    
    def get_queue_sizes(self) -> Dict[str, int]:
        """获取各队列大小"""
        return {agent_id: queue.qsize() for agent_id, queue in self._queues.items()}
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "queue_count": len(self._queues),
            "queue_sizes": self.get_queue_sizes(),
            "dead_letter_count": len(self._dead_letter_queue)
        }


class Blackboard(CommunicationChannel):
    """
    黑板系统
    
    生产级增强：
    - 版本控制
    - 订阅通知
    - 历史记录
    - 监控集成
    """

    def __init__(
        self,
        max_history: int = 100,
        enable_monitoring: bool = True
    ):
        self._board: Dict[str, Any] = {}
        self._versions: Dict[str, int] = {}
        self._history: Dict[str, List[Tuple[datetime, Any]]] = {}
        self._max_history = max_history
        self._subscribers: Dict[str, List[Callable]] = {}
        self._messages: List[AgentMessage] = []
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_writes": 0,
            "total_reads": 0,
            "total_messages": 0,
            "total_notifications": 0
        }

    async def send(self, message: AgentMessage):
        """写入黑板"""
        async with self._lock:
            key = f"msg_{message.message_id}"
            self._board[key] = message
            self._messages.append(message)
            self._stats["total_messages"] += 1

            # 通知订阅者
            callbacks = self._subscribers.get(message.receiver, [])
            callbacks.extend(self._subscribers.get("*", []))  # 全局订阅者
            
            for callback in callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(message)
                    else:
                        callback(message)
                    self._stats["total_notifications"] += 1
                except Exception as e:
                    logger.error("Subscriber callback error: %s", e)

    async def receive(self, agent_id: str, timeout: float = None) -> Optional[AgentMessage]:
        """从黑板读取"""
        start_time = time.time()
        while True:
            async with self._lock:
                candidates = [
                    msg for msg in self._messages
                    if (msg.receiver == agent_id or msg.receiver == "") and not msg.is_expired()
                ]
                if candidates:
                    candidates.sort(key=lambda m: m.priority.value, reverse=True)
                    msg = candidates[0]
                    self._messages.remove(msg)
                    return msg

            if timeout and time.time() - start_time > timeout:
                return None

            await asyncio.sleep(0.1)

    async def broadcast(self, message: AgentMessage):
        """广播"""
        message.receiver = ""
        await self.send(message)

    def write(self, key: str, value: Any, track_history: bool = True):
        """写入黑板"""
        self._board[key] = value
        self._versions[key] = self._versions.get(key, 0) + 1
        self._stats["total_writes"] += 1
        
        # 记录历史
        if track_history:
            if key not in self._history:
                self._history[key] = []
            self._history[key].append((datetime.now(), value))
            
            # 限制历史长度
            if len(self._history[key]) > self._max_history:
                self._history[key] = self._history[key][-self._max_history:]

    def read(self, key: str) -> Any:
        """读取黑板"""
        self._stats["total_reads"] += 1
        return self._board.get(key)
    
    def read_with_version(self, key: str) -> Tuple[Any, int]:
        """读取黑板（带版本）"""
        return self._board.get(key), self._versions.get(key, 0)
    
    def get_history(self, key: str, limit: int = 10) -> List[Tuple[datetime, Any]]:
        """获取历史记录"""
        return self._history.get(key, [])[-limit:]
    
    def delete(self, key: str) -> bool:
        """删除键"""
        if key in self._board:
            del self._board[key]
            self._versions.pop(key, None)
            self._history.pop(key, None)
            return True
        return False

    def subscribe(self, agent_id: str, callback: Callable):
        """订阅消息"""
        if agent_id not in self._subscribers:
            self._subscribers[agent_id] = []
        self._subscribers[agent_id].append(callback)
    
    def unsubscribe(self, agent_id: str, callback: Callable = None):
        """取消订阅"""
        if agent_id in self._subscribers:
            if callback:
                self._subscribers[agent_id] = [
                    cb for cb in self._subscribers[agent_id] if cb != callback
                ]
            else:
                del self._subscribers[agent_id]
    
    def keys(self) -> List[str]:
        """获取所有键"""
        return list(self._board.keys())
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "board_size": len(self._board),
            "subscriber_count": sum(len(subs) for subs in self._subscribers.values()),
            "pending_messages": len(self._messages)
        }


# ========== 工作智能体 ==========

class WorkerAgent:
    """
    工作智能体
    
    生产级增强：
    - 记忆系统集成
    - 监控追踪
    - 心跳机制
    - 任务重试
    - 超时控制
    - 健康检查
    """

    def __init__(
        self,
        profile: AgentProfile,
        channel: CommunicationChannel,
        config: Optional[MultiAgentConfig] = None,
        memory_system: Optional[Any] = None
    ):
        self.profile = profile
        self.channel = channel
        self._config = config or MultiAgentConfig()
        self._running = False
        self._paused = False
        self._task_handler: Optional[Callable] = None
        self._current_task: Optional[AgentTask] = None
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 后台任务
        self._heartbeat_task: Optional[asyncio.Task] = None
        
        # 统计
        self._stats = {
            "tasks_executed": 0,
            "tasks_succeeded": 0,
            "tasks_failed": 0,
            "tasks_timeout": 0,
            "total_execution_time": 0.0,
            "messages_received": 0
        }

    def set_task_handler(self, handler: Callable):
        """设置任务处理器"""
        self._task_handler = handler

    async def start(self):
        """启动智能体"""
        self._running = True
        self.profile.status = AgentStatus.IDLE
        self.profile.last_heartbeat = datetime.now()
        
        logger.info("Agent %s started", self.profile.name)
        
        # 启动心跳任务
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        
        # 记录启动
        if self._memory:
            await self._memory.add_to_working(
                content={"event": "agent_started", "agent_id": self.profile.agent_id},
                task_id=f"agent_{self.profile.agent_id}",
                importance=0.3
            )

        while self._running:
            if self._paused:
                await asyncio.sleep(0.5)
                continue
            
            message = await self.channel.receive(self.profile.agent_id, timeout=1.0)
            if message:
                self._stats["messages_received"] += 1
                await self._handle_message(message)

    async def stop(self):
        """停止智能体"""
        self._running = False
        self.profile.status = AgentStatus.OFFLINE
        
        # 停止心跳
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        
        logger.info("Agent %s stopped", self.profile.name)
    
    async def pause(self):
        """暂停智能体"""
        self._paused = True
        self.profile.status = AgentStatus.PAUSED
    
    async def resume(self):
        """恢复智能体"""
        self._paused = False
        self.profile.status = AgentStatus.IDLE
    
    async def _heartbeat_loop(self):
        """心跳循环"""
        while self._running:
            try:
                await asyncio.sleep(self._config.worker_heartbeat_interval)
                self.profile.last_heartbeat = datetime.now()
                
                # 发送心跳消息
                await self.channel.send(AgentMessage(
                    sender=self.profile.agent_id,
                    receiver="supervisor",
                    content={
                        "status": self.profile.status.value,
                        "current_task": self._current_task.task_id if self._current_task else None
                    },
                    message_type="heartbeat"
                ))
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Heartbeat error: %s", e)

    async def _handle_message(self, message: AgentMessage):
        """处理消息"""
        logger.debug("Agent %s received message: %s", self.profile.name, message.message_type)

        if message.message_type == "task":
            await self._execute_task_with_retry(message.content)
        elif message.message_type == "query":
            await self._handle_query(message)
        elif message.message_type == "control":
            await self._handle_control(message)
    
    async def _handle_control(self, message: AgentMessage):
        """处理控制消息"""
        command = message.content.get("command") if isinstance(message.content, dict) else None
        
        if command == "pause":
            await self.pause()
        elif command == "resume":
            await self.resume()
        elif command == "cancel_task" and self._current_task:
            self._current_task.status = TaskStatus.CANCELLED
    
    async def _execute_task_with_retry(self, task: AgentTask):
        """执行任务（带重试）"""
        while task.can_retry():
            try:
                await self._execute_task(task)
                if task.status == TaskStatus.COMPLETED:
                    break
            except Exception as e:
                logger.error("Task execution error: %s", e)
                task.retry_count += 1
                task.status = TaskStatus.RETRYING
                
                if task.can_retry():
                    await asyncio.sleep(task.retry_delay * (2 ** (task.retry_count - 1)))
                else:
                    task.mark_failed(str(e))
                    break
        
        # 发送结果
        await self._send_result(task)

    async def _execute_task(self, task: AgentTask):
        """执行任务"""
        self._current_task = task
        self.profile.status = AgentStatus.BUSY
        task.mark_started()
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"worker_{self.profile.agent_id}_execute",
                {"task_id": task.task_id, "description": task.description[:100]}
            )
        
        logger.info("Agent %s executing task: %s", self.profile.name, task.description)
        start_time = time.time()

        try:
            # 从记忆获取上下文
            context = {}
            if self._memory:
                context = await self._memory.build_context(
                    query=task.description,
                    task_id=task.task_id,
                    include_knowledge=True
                )
                task.context["memory"] = context
            
            # 执行任务（带超时）
            result = await asyncio.wait_for(
                self._do_execute(task),
                timeout=task.timeout_seconds
            )
            
            task.mark_completed(result)
            self.profile.record_success()
            self._stats["tasks_succeeded"] += 1
            
            # 保存到记忆
            if self._memory:
                await self._memory.episodic.record_task(
                    task_id=task.task_id,
                    content={
                        "description": task.description,
                        "result": result,
                        "agent_id": self.profile.agent_id
                    },
                    importance=0.7
                )

        except asyncio.TimeoutError:
            task.status = TaskStatus.TIMEOUT
            task.error = f"Task timeout after {task.timeout_seconds}s"
            self.profile.record_failure()
            self._stats["tasks_timeout"] += 1
            logger.error("Task timeout: %s", task.task_id)
            
        except Exception as e:
            task.mark_failed(str(e))
            self.profile.record_failure()
            self._stats["tasks_failed"] += 1
            logger.error("Task failed: %s", e)
            
            if self._monitoring and span:
                span.log(f"Error: {str(e)}")
        
        finally:
            execution_time = time.time() - start_time
            self._stats["tasks_executed"] += 1
            self._stats["total_execution_time"] += execution_time
            
            task.result_metadata["execution_time"] = execution_time
            task.result_metadata["agent_id"] = self.profile.agent_id
            
            self._current_task = None
            self.profile.status = AgentStatus.IDLE
            
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)
    
    async def _do_execute(self, task: AgentTask) -> Dict[str, Any]:
        """实际执行任务"""
        if self._task_handler:
            return await self._task_handler(task, self.profile)
        return await self._default_task_handler(task)

    async def _default_task_handler(self, task: AgentTask) -> Dict[str, Any]:
        """默认任务处理器"""
        if not AGENT_CORE_AVAILABLE:
            return {"note": "AgentCore not available", "task": task.description}
        
        try:
            config = AgentConfig(
                max_iterations=self.profile.max_iterations,
                system_prompt=self.profile.system_prompt or ""
            )
            agent = AgentCore(config=config)
            
            # 传递上下文
            context = task.context.get("memory", {})
            result = await agent.run(task.description, context=context)
            return result
        except Exception as e:
            logger.error("Default task handler error: %s", e)
            raise
    
    async def _send_result(self, task: AgentTask):
        """发送结果"""
        await self.channel.send(AgentMessage(
            sender=self.profile.agent_id,
            receiver="supervisor",
            content=task,
            message_type="result",
            correlation_id=task.trace_id
        ))

    async def _handle_query(self, message: AgentMessage):
        """处理查询"""
        await self.channel.send(AgentMessage(
            sender=self.profile.agent_id,
            receiver=message.sender,
            content={
                "status": self.profile.status.value,
                "capabilities": self.profile.capabilities,
                "current_task": self._current_task.task_id if self._current_task else None,
                "stats": self.get_stats()
            },
            message_type="response",
            reply_to=message.message_id
        ))
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        avg_time = (
            self._stats["total_execution_time"] / self._stats["tasks_executed"]
            if self._stats["tasks_executed"] > 0 else 0
        )
        return {
            **self._stats,
            "avg_execution_time": avg_time,
            "success_rate": (
                self._stats["tasks_succeeded"] / self._stats["tasks_executed"]
                if self._stats["tasks_executed"] > 0 else 0
            ),
            "profile": self.profile.to_dict()
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        return {
            "healthy": self.profile.is_healthy(),
            "status": self.profile.status.value,
            "consecutive_failures": self.profile.consecutive_failures,
            "last_heartbeat": self.profile.last_heartbeat.isoformat() if self.profile.last_heartbeat else None,
            "current_task": self._current_task.task_id if self._current_task else None
        }


# ========== 监督者智能体 ==========

class SupervisorAgent:
    """
    监督者智能体

    负责：
    1. 任务分解
    2. 任务分配
    3. 进度监控
    4. 结果聚合
    
    生产级增强：
    - 优先级任务队列
    - 智能负载均衡
    - 死锁检测
    - 健康监控
    - 记忆系统集成
    """

    def __init__(
        self,
        profile: AgentProfile,
        channel: CommunicationChannel,
        config: Optional[MultiAgentConfig] = None,
        memory_system: Optional[Any] = None
    ):
        self.profile = profile
        self.channel = channel
        self._config = config or MultiAgentConfig()
        self._workers: Dict[str, WorkerAgent] = {}
        self._tasks: Dict[str, AgentTask] = {}
        self._task_queue: List[Tuple[int, float, AgentTask]] = []  # 优先级队列
        self._running = False
        self._task_decomposer: Optional[Callable] = None
        self._result_aggregator: Optional[Callable] = None
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 后台任务
        self._health_check_task: Optional[asyncio.Task] = None
        self._queue_processor_task: Optional[asyncio.Task] = None
        
        # 回调
        self._on_task_complete: Optional[Callable] = None
        self._on_task_failed: Optional[Callable] = None
        
        # 统计
        self._stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "failed_tasks": 0,
            "total_subtasks": 0,
            "total_execution_time": 0.0,
            "deadlocks_detected": 0
        }

    def set_task_decomposer(self, decomposer: Callable):
        """设置任务分解器"""
        self._task_decomposer = decomposer

    def set_result_aggregator(self, aggregator: Callable):
        """设置结果聚合器"""
        self._result_aggregator = aggregator
    
    def set_callbacks(
        self,
        on_complete: Optional[Callable] = None,
        on_failed: Optional[Callable] = None
    ):
        """设置回调"""
        self._on_task_complete = on_complete
        self._on_task_failed = on_failed

    def register_worker(self, worker: WorkerAgent):
        """注册工作智能体"""
        self._workers[worker.profile.agent_id] = worker
        logger.info("Registered worker: %s (%s)", worker.profile.name, worker.profile.role.value)
    
    def unregister_worker(self, agent_id: str):
        """注销工作智能体"""
        if agent_id in self._workers:
            del self._workers[agent_id]
            logger.info("Unregistered worker: %s", agent_id)

    async def start(self):
        """启动监督者"""
        self._running = True
        self.profile.status = AgentStatus.IDLE
        
        logger.info("Supervisor %s started with %d workers",
                   self.profile.name, len(self._workers))

        # 启动工作智能体
        for worker in self._workers.values():
            asyncio.create_task(worker.start())
        
        # 启动健康检查
        self._health_check_task = asyncio.create_task(self._health_check_loop())
        
        # 启动队列处理器
        self._queue_processor_task = asyncio.create_task(self._process_queue_loop())

        # 监听结果
        while self._running:
            message = await self.channel.receive("supervisor", timeout=1.0)
            if message:
                await self._handle_message(message)

    async def stop(self):
        """停止"""
        self._running = False
        
        # 停止后台任务
        for task in [self._health_check_task, self._queue_processor_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # 停止工作智能体
        for worker in self._workers.values():
            await worker.stop()
    
    async def _handle_message(self, message: AgentMessage):
        """处理消息"""
        if message.message_type == "result":
            await self._handle_result(message.content)
        elif message.message_type == "heartbeat":
            await self._handle_heartbeat(message)
        elif message.message_type == "error":
            await self._handle_error(message)
    
    async def _handle_heartbeat(self, message: AgentMessage):
        """处理心跳"""
        agent_id = message.sender
        if agent_id in self._workers:
            self._workers[agent_id].profile.last_heartbeat = datetime.now()
    
    async def _handle_error(self, message: AgentMessage):
        """处理错误"""
        logger.error("Worker error from %s: %s", message.sender, message.content)
    
    async def _health_check_loop(self):
        """健康检查循环"""
        while self._running:
            try:
                await asyncio.sleep(self._config.health_check_interval)
                await self._check_workers_health()
                await self._detect_deadlock()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Health check error: %s", e)
    
    async def _check_workers_health(self):
        """检查工作智能体健康状态"""
        for agent_id, worker in self._workers.items():
            if not worker.profile.is_healthy(self._config.worker_heartbeat_interval * 3):
                logger.warning("Worker %s is unhealthy", agent_id)
                worker.profile.status = AgentStatus.ERROR
    
    async def _detect_deadlock(self):
        """检测死锁"""
        # 检查是否有任务长时间处于等待状态
        waiting_tasks = [
            t for t in self._tasks.values()
            if t.status == TaskStatus.WAITING and t.started_at
        ]
        
        for task in waiting_tasks:
            wait_time = (datetime.now() - task.started_at).total_seconds()
            if wait_time > task.timeout_seconds:
                logger.warning("Potential deadlock detected for task: %s", task.task_id)
                self._stats["deadlocks_detected"] += 1
                task.status = TaskStatus.TIMEOUT
    
    async def _process_queue_loop(self):
        """处理任务队列"""
        while self._running:
            try:
                await asyncio.sleep(0.5)
                
                if not self._task_queue:
                    continue
                
                # 检查可用的工作智能体
                available_workers = [
                    w for w in self._workers.values()
                    if w.profile.status == AgentStatus.IDLE and w.profile.is_healthy()
                ]
                
                if not available_workers:
                    continue
                
                # 取出最高优先级任务
                _, _, task = heapq.heappop(self._task_queue)
                
                # 检查依赖
                if not self._check_dependencies(task):
                    # 放回队列
                    heapq.heappush(self._task_queue, (-task.priority, task.created_at.timestamp(), task))
                    continue
                
                # 分配任务
                await self._assign_task(task)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Queue processor error: %s", e)
    
    def _check_dependencies(self, task: AgentTask) -> bool:
        """检查依赖是否满足"""
        for dep_id in task.dependencies:
            dep_task = self._tasks.get(dep_id)
            if not dep_task or dep_task.status not in [TaskStatus.COMPLETED]:
                return False
        return True

    async def execute(
        self,
        task_description: str,
        context: Optional[dict] = None,
        priority: int = 0,
        timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        执行复杂任务
        """
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                "supervisor_execute",
                {"description": task_description[:100]}
            )
        
        start_time = time.time()
        trace_id = str(uuid.uuid4())
        self._stats["total_tasks"] += 1

        try:
            # 1. 从记忆获取相关上下文
            memory_context = {}
            if self._memory:
                memory_context = await self._memory.build_context(
                    query=task_description,
                    include_knowledge=True
                )
            
            combined_context = {**(context or {}), "memory": memory_context}

            # 2. 分解任务
            subtasks = await self._decompose_task(task_description, combined_context)
            
            # 设置追踪ID和优先级
            for task in subtasks:
                task.trace_id = trace_id
                task.priority = max(task.priority, priority)
                task.timeout_seconds = timeout or task.timeout_seconds
            
            logger.info("Decomposed into %d subtasks", len(subtasks))
            self._stats["total_subtasks"] += len(subtasks)

            # 3. 加入任务队列
            for task in subtasks:
                self._tasks[task.task_id] = task
                heapq.heappush(
                    self._task_queue,
                    (-task.priority, task.created_at.timestamp(), task)
                )

            # 4. 等待所有任务完成
            actual_timeout = timeout or self._config.result_aggregation_timeout * len(subtasks)
            await self._wait_for_completion(subtasks, timeout=actual_timeout)

            # 5. 聚合结果
            final_result = await self._aggregate_results(task_description, subtasks)

            success = all(t.status == TaskStatus.COMPLETED for t in subtasks)
            execution_time = time.time() - start_time
            self._stats["total_execution_time"] += execution_time
            
            if success:
                self._stats["completed_tasks"] += 1
                if self._on_task_complete:
                    await self._on_task_complete(task_description, final_result)
                
                # 保存到记忆
                if self._memory:
                    await self._memory.add_knowledge(
                        content=f"Task: {task_description}\nResult: {str(final_result)[:500]}",
                        metadata={"type": "task_result", "trace_id": trace_id},
                        importance=0.6
                    )
            else:
                self._stats["failed_tasks"] += 1
                if self._on_task_failed:
                    await self._on_task_failed(task_description, subtasks)

            return {
                "success": success,
                "result": final_result,
                "trace_id": trace_id,
                "subtasks": [t.to_dict() for t in subtasks],
                "metrics": {
                    "total_time": execution_time,
                    "subtask_count": len(subtasks),
                    "completed": sum(1 for t in subtasks if t.status == TaskStatus.COMPLETED),
                    "failed": sum(1 for t in subtasks if t.status == TaskStatus.FAILED),
                    "timeout": sum(1 for t in subtasks if t.status == TaskStatus.TIMEOUT)
                }
            }
        
        except Exception as e:
            logger.error("Task execution error: %s", e)
            self._stats["failed_tasks"] += 1
            
            if self._monitoring and span:
                span.log(f"Error: {str(e)}")
            
            return {
                "success": False,
                "error": str(e),
                "trace_id": trace_id
            }
        
        finally:
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)

    async def _decompose_task(
        self,
        task_description: str,
        context: Optional[dict]
    ) -> List[AgentTask]:
        """分解任务"""
        if self._task_decomposer:
            return await self._task_decomposer(task_description, context, self._workers)

        return await self._default_decompose(task_description, context)

    async def _default_decompose(
        self,
        task_description: str,
        context: Optional[dict] = None
    ) -> List[AgentTask]:
        """默认任务分解"""
        tasks = []
        task_ids = []

        # 如果有研究员，先做研究
        researcher = self._find_worker_by_role(AgentRole.RESEARCHER)
        if researcher:
            task = AgentTask(
                description=f"研究分析: {task_description}",
                priority=1,
                context=context or {}
            )
            tasks.append(task)
            task_ids.append(task.task_id)

        # 主任务
        coder = self._find_worker_by_role(AgentRole.CODER)
        executor = self._find_worker_by_role(AgentRole.EXECUTOR)
        main_worker = coder or executor or (list(self._workers.values())[0] if self._workers else None)

        if main_worker:
            task = AgentTask(
                description=task_description,
                priority=2,
                dependencies=task_ids.copy(),
                context=context or {}
            )
            tasks.append(task)
            task_ids.append(task.task_id)

        # 如果有审核者，最后审核
        reviewer = self._find_worker_by_role(AgentRole.REVIEWER)
        if reviewer:
            task = AgentTask(
                description=f"审核验证: {task_description}",
                priority=3,
                dependencies=task_ids.copy(),
                context=context or {}
            )
            tasks.append(task)

        return tasks if tasks else [AgentTask(description=task_description, context=context or {})]

    def _find_worker_by_role(self, role: AgentRole) -> Optional[WorkerAgent]:
        """按角色查找工作智能体"""
        for worker in self._workers.values():
            if worker.profile.role == role and worker.profile.is_healthy():
                return worker
        return None
    
    def _find_workers_by_capability(self, capability: str) -> List[WorkerAgent]:
        """按能力查找工作智能体"""
        return [
            w for w in self._workers.values()
            if capability in w.profile.capabilities and w.profile.is_healthy()
        ]

    async def _assign_task(self, task: AgentTask):
        """分配任务"""
        # 选择合适的工作智能体
        if not task.assigned_to:
            worker = self._select_worker(task)
            if worker:
                task.assigned_to = worker.profile.agent_id

        if not task.assigned_to:
            logger.warning("No worker available for task: %s", task.description)
            task.mark_failed("No worker available")
            return

        # 发送任务
        task.status = TaskStatus.ASSIGNED
        task.assigned_at = datetime.now()

        await self.channel.send(AgentMessage(
            sender="supervisor",
            receiver=task.assigned_to,
            content=task,
            message_type="task",
            priority=MessagePriority.HIGH if task.priority > 5 else MessagePriority.NORMAL,
            correlation_id=task.trace_id
        ))

    def _select_worker(self, task: AgentTask) -> Optional[WorkerAgent]:
        """智能选择工作智能体"""
        # 获取健康且空闲的工作智能体
        available_workers = [
            w for w in self._workers.values()
            if w.profile.status == AgentStatus.IDLE and w.profile.is_healthy()
        ]
        
        if not available_workers:
            # 尝试获取健康但忙碌的工作智能体
            available_workers = [
                w for w in self._workers.values()
                if w.profile.is_healthy()
            ]
        
        if not available_workers:
            return None

        # 基于描述关键词匹配角色
        description_lower = task.description.lower()
        
        role_keywords = {
            AgentRole.RESEARCHER: ["研究", "分析", "调查", "搜索"],
            AgentRole.CODER: ["代码", "开发", "编程", "实现"],
            AgentRole.REVIEWER: ["审核", "检查", "验证", "测试"],
            AgentRole.ANALYST: ["数据", "统计", "报告"],
            AgentRole.WRITER: ["写", "文档", "描述"]
        }
        
        for role, keywords in role_keywords.items():
            if any(kw in description_lower for kw in keywords):
                worker = self._find_worker_by_role(role)
                if worker and worker in available_workers:
                    return worker

        # 负载均衡：选择任务最少的
        return min(available_workers, key=lambda w: w.profile.total_tasks_completed)

    async def _wait_for_completion(
        self,
        tasks: List[AgentTask],
        timeout: float = 300.0
    ) -> List[AgentTask]:
        """等待所有任务完成"""
        start_time = time.time()
        terminal_statuses = {TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.TIMEOUT}

        while time.time() - start_time < timeout:
            all_done = all(t.status in terminal_statuses for t in tasks)
            if all_done:
                break
            await asyncio.sleep(0.5)
        
        # 标记超时的任务
        for task in tasks:
            if task.status not in terminal_statuses:
                task.status = TaskStatus.TIMEOUT

        return tasks

    async def _handle_result(self, task: AgentTask):
        """处理任务结果"""
        if task.task_id in self._tasks:
            self._tasks[task.task_id] = task
            logger.info("Task %s completed with status: %s",
                       task.task_id, task.status.value)
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"supervisor_task_{task.status.value}"
                )

    async def _aggregate_results(
        self,
        original_task: str,
        subtasks: List[AgentTask]
    ) -> Any:
        """聚合结果"""
        if self._result_aggregator:
            return await self._result_aggregator(original_task, subtasks)

        # 默认聚合
        results = []
        errors = []
        
        for task in subtasks:
            if task.status == TaskStatus.COMPLETED:
                results.append({
                    "task_id": task.task_id,
                    "description": task.description,
                    "output": task.output_data
                })
            elif task.error:
                errors.append({
                    "task_id": task.task_id,
                    "description": task.description,
                    "error": task.error
                })

        if len(results) == 1 and not errors:
            return results[0]["output"]

        return {
            "aggregated": True,
            "results": results,
            "errors": errors if errors else None
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "pending_tasks": len(self._task_queue),
            "active_tasks": len([t for t in self._tasks.values() if t.status == TaskStatus.IN_PROGRESS]),
            "worker_count": len(self._workers),
            "healthy_workers": len([w for w in self._workers.values() if w.profile.is_healthy()])
        }
    
    def get_worker_stats(self) -> Dict[str, Dict[str, Any]]:
        """获取所有工作智能体统计"""
        return {
            agent_id: worker.get_stats()
            for agent_id, worker in self._workers.items()
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        healthy_workers = [w for w in self._workers.values() if w.profile.is_healthy()]
        unhealthy_workers = [w for w in self._workers.values() if not w.profile.is_healthy()]
        
        issues = []
        if not healthy_workers:
            issues.append("No healthy workers available")
        if len(self._task_queue) > 100:
            issues.append(f"Task queue size: {len(self._task_queue)}")
        if self._stats["deadlocks_detected"] > 0:
            issues.append(f"Deadlocks detected: {self._stats['deadlocks_detected']}")
        
        return {
            "healthy": len(issues) == 0,
            "status": "healthy" if len(issues) == 0 else "degraded",
            "issues": issues,
            "workers": {
                "total": len(self._workers),
                "healthy": len(healthy_workers),
                "unhealthy": len(unhealthy_workers)
            },
            "tasks": {
                "pending": len(self._task_queue),
                "active": len([t for t in self._tasks.values() if t.status == TaskStatus.IN_PROGRESS])
            }
        }


# ========== 多智能体系统 ==========

class MultiAgentSystem:
    """
    多智能体系统

    管理整个多智能体协作环境
    
    生产级增强：
    - 统一配置管理
    - 记忆系统共享
    - 生命周期管理
    - 健康监控
    - 统计和指标
    """

    def __init__(
        self,
        communication_type: CommunicationType = CommunicationType.MESSAGE_PASSING,
        config: Optional[MultiAgentConfig] = None,
        memory_system: Optional[Any] = None
    ):
        self.communication_type = communication_type
        self._config = config or MultiAgentConfig()
        
        # 创建通信通道
        self._channel = self._create_channel()
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        self._supervisor: Optional[SupervisorAgent] = None
        self._workers: Dict[str, WorkerAgent] = {}
        self._running = False
        
        # 统计
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "start_time": None,
            "uptime_seconds": 0
        }

    def _create_channel(self) -> CommunicationChannel:
        """创建通信通道"""
        enable_monitoring = self._config.enable_monitoring
        
        if self.communication_type == CommunicationType.SHARED_MEMORY:
            return SharedMemoryChannel(
                max_messages=self._config.max_message_queue_size,
                enable_monitoring=enable_monitoring
            )
        elif self.communication_type == CommunicationType.BLACKBOARD:
            return Blackboard(enable_monitoring=enable_monitoring)
        
        return MessageQueue(
            max_queue_size=self._config.max_message_queue_size,
            enable_monitoring=enable_monitoring
        )

    def create_supervisor(
        self,
        name: str = "Supervisor",
        description: str = "协调者",
        **kwargs
    ) -> SupervisorAgent:
        """创建监督者"""
        profile = AgentProfile(
            agent_id="supervisor",
            name=name,
            role=AgentRole.SUPERVISOR,
            description=description,
            **kwargs
        )
        
        # 共享记忆系统
        memory = self._memory if self._config.share_memory_between_agents else None
        
        self._supervisor = SupervisorAgent(
            profile=profile,
            channel=self._channel,
            config=self._config,
            memory_system=memory
        )
        return self._supervisor

    def create_worker(
        self,
        agent_id: str,
        name: str,
        role: AgentRole,
        description: str = "",
        task_handler: Optional[Callable] = None,
        **kwargs
    ) -> WorkerAgent:
        """创建工作智能体"""
        profile = AgentProfile(
            agent_id=agent_id,
            name=name,
            role=role,
            description=description,
            **kwargs
        )
        
        # 共享记忆系统
        memory = self._memory if self._config.share_memory_between_agents else None
        
        worker = WorkerAgent(
            profile=profile,
            channel=self._channel,
            config=self._config,
            memory_system=memory
        )
        
        if task_handler:
            worker.set_task_handler(task_handler)
        
        self._workers[agent_id] = worker

        if self._supervisor:
            self._supervisor.register_worker(worker)

        return worker
    
    def remove_worker(self, agent_id: str) -> bool:
        """移除工作智能体"""
        if agent_id not in self._workers:
            return False
        
        self._workers.pop(agent_id)
        if self._supervisor:
            self._supervisor.unregister_worker(agent_id)
        
        logger.info("Removed worker: %s", agent_id)
        return True

    async def start(self):
        """启动系统"""
        if not self._supervisor:
            raise ValueError("No supervisor created")

        self._running = True
        self._stats["start_time"] = datetime.now()
        
        # 启动记忆系统后台任务
        if self._memory and hasattr(self._memory, 'start'):
            await self._memory.start()
        
        # 启动监督者（会自动启动工作智能体）
        asyncio.create_task(self._supervisor.start())
        
        logger.info("Multi-agent system started with %d workers", len(self._workers))

    async def stop(self):
        """停止系统"""
        self._running = False
        
        if self._supervisor:
            await self._supervisor.stop()
        
        # 停止记忆系统
        if self._memory and hasattr(self._memory, 'stop'):
            await self._memory.stop()
        
        # 计算运行时间
        if self._stats["start_time"]:
            self._stats["uptime_seconds"] = (datetime.now() - self._stats["start_time"]).total_seconds()
        
        logger.info("Multi-agent system stopped")

    async def execute(
        self,
        task: str,
        context: Optional[dict] = None,
        priority: int = 0,
        timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """执行任务"""
        if not self._supervisor:
            raise ValueError("No supervisor created")
        
        self._stats["total_executions"] += 1
        
        result = await self._supervisor.execute(task, context, priority, timeout)
        
        if result.get("success"):
            self._stats["successful_executions"] += 1
        else:
            self._stats["failed_executions"] += 1
        
        return result
    
    async def execute_batch(
        self,
        tasks: List[Tuple[str, Optional[dict]]],
        parallel: bool = False
    ) -> List[Dict[str, Any]]:
        """批量执行任务"""
        if parallel:
            coroutines = [self.execute(task, context) for task, context in tasks]
            return await asyncio.gather(*coroutines, return_exceptions=True)
        else:
            results = []
            for task, context in tasks:
                result = await self.execute(task, context)
                results.append(result)
            return results

    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        supervisor_stats = self._supervisor.get_stats() if self._supervisor else {}
        channel_stats = self._channel.get_stats()
        
        # 计算运行时间
        uptime = self._stats["uptime_seconds"]
        if self._running and self._stats["start_time"]:
            uptime = (datetime.now() - self._stats["start_time"]).total_seconds()
        
        return {
            **self._stats,
            "uptime_seconds": uptime,
            "communication_type": self.communication_type.value,
            "worker_count": len(self._workers),
            "memory_enabled": self._memory is not None,
            "monitoring_enabled": self._monitoring is not None,
            "supervisor": supervisor_stats,
            "channel": channel_stats,
            "workers": {
                agent_id: {
                    "name": w.profile.name,
                    "role": w.profile.role.value,
                    "status": w.profile.status.value,
                    "stats": w.get_stats()
                }
                for agent_id, w in self._workers.items()
            }
        }
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        issues = []
        
        if not self._supervisor:
            issues.append("No supervisor created")
        elif not self._running:
            issues.append("System not running")
        
        supervisor_health = self._supervisor.health_check() if self._supervisor else {"healthy": False}
        
        if not supervisor_health.get("healthy"):
            issues.extend(supervisor_health.get("issues", []))
        
        worker_health = {
            agent_id: worker.health_check()
            for agent_id, worker in self._workers.items()
        }
        
        unhealthy_workers = [
            agent_id for agent_id, health in worker_health.items()
            if not health.get("healthy")
        ]
        
        if unhealthy_workers:
            issues.append(f"Unhealthy workers: {unhealthy_workers}")
        
        return {
            "healthy": len(issues) == 0,
            "status": "healthy" if len(issues) == 0 else "degraded",
            "issues": issues,
            "supervisor": supervisor_health,
            "workers": worker_health
        }
    
    def get_memory_system(self) -> Optional[Any]:
        """获取记忆系统"""
        return self._memory
    
    def get_channel(self) -> CommunicationChannel:
        """获取通信通道"""
        return self._channel


# ========== 便捷函数 ==========

def create_research_team(
    config: Optional[MultiAgentConfig] = None,
    memory_system: Optional[Any] = None
) -> MultiAgentSystem:
    """创建研究团队"""
    system = MultiAgentSystem(
        CommunicationType.SHARED_MEMORY,
        config=config,
        memory_system=memory_system
    )

    system.create_supervisor(
        name="研究主管",
        description="协调研究任务",
        system_prompt="你是研究主管，负责协调研究员、分析师和审核员完成研究任务。"
    )

    system.create_worker(
        agent_id="researcher",
        name="研究员",
        role=AgentRole.RESEARCHER,
        description="负责信息搜索和数据分析",
        capabilities=["search", "data_collection", "summarize"],
        system_prompt="你是一个专业的研究员，擅长信息搜索和数据分析。请详细收集和整理相关信息。"
    )

    system.create_worker(
        agent_id="analyst",
        name="分析师",
        role=AgentRole.ANALYST,
        description="负责深入分析和报告撰写",
        capabilities=["analysis", "report", "visualization"],
        system_prompt="你是一个专业的分析师，擅长数据分析和报告撰写。请提供深入的分析见解。"
    )

    system.create_worker(
        agent_id="reviewer",
        name="审核员",
        role=AgentRole.REVIEWER,
        description="负责质量审核",
        capabilities=["review", "validation", "quality_check"],
        system_prompt="你是一个严谨的审核员，负责检查分析结果的准确性和完整性。"
    )

    return system


def create_dev_team(
    config: Optional[MultiAgentConfig] = None,
    memory_system: Optional[Any] = None
) -> MultiAgentSystem:
    """创建开发团队"""
    system = MultiAgentSystem(
        CommunicationType.MESSAGE_PASSING,
        config=config,
        memory_system=memory_system
    )

    system.create_supervisor(
        name="技术主管",
        description="协调开发任务",
        system_prompt="你是技术主管，负责协调开发者和代码审核员完成开发任务。"
    )

    system.create_worker(
        agent_id="coder",
        name="开发者",
        role=AgentRole.CODER,
        description="负责代码开发",
        capabilities=["coding", "debugging", "refactoring"],
        system_prompt="你是一个资深开发者，擅长编写高质量、可维护的代码。"
    )

    system.create_worker(
        agent_id="reviewer",
        name="代码审核",
        role=AgentRole.REVIEWER,
        description="负责代码审核",
        capabilities=["code_review", "security_check", "best_practices"],
        system_prompt="你是一个代码审核专家，擅长发现代码问题、安全漏洞和最佳实践违规。"
    )

    return system


def create_content_team(
    config: Optional[MultiAgentConfig] = None,
    memory_system: Optional[Any] = None
) -> MultiAgentSystem:
    """创建内容团队"""
    system = MultiAgentSystem(
        CommunicationType.BLACKBOARD,
        config=config,
        memory_system=memory_system
    )

    system.create_supervisor(
        name="内容主管",
        description="协调内容创作任务",
        system_prompt="你是内容主管，负责协调研究员、写作者和审核员完成内容创作任务。"
    )

    system.create_worker(
        agent_id="researcher",
        name="内容研究员",
        role=AgentRole.RESEARCHER,
        description="负责内容素材收集",
        capabilities=["research", "fact_check", "reference"],
        system_prompt="你是内容研究员，负责收集创作所需的素材和参考资料。"
    )

    system.create_worker(
        agent_id="writer",
        name="写作者",
        role=AgentRole.WRITER,
        description="负责内容创作",
        capabilities=["writing", "editing", "storytelling"],
        system_prompt="你是专业写作者，擅长创作引人入胜、结构清晰的内容。"
    )

    system.create_worker(
        agent_id="reviewer",
        name="内容审核",
        role=AgentRole.REVIEWER,
        description="负责内容审核",
        capabilities=["proofreading", "fact_check", "style_check"],
        system_prompt="你是内容审核员，负责检查内容的准确性、可读性和风格一致性。"
    )

    return system


def create_planning_team(
    config: Optional[MultiAgentConfig] = None,
    memory_system: Optional[Any] = None
) -> MultiAgentSystem:
    """创建规划团队"""
    system = MultiAgentSystem(
        CommunicationType.MESSAGE_PASSING,
        config=config,
        memory_system=memory_system
    )

    system.create_supervisor(
        name="规划主管",
        description="协调规划任务",
        system_prompt="你是规划主管，负责协调规划者、执行者和批评者完成复杂任务的规划和执行。"
    )

    system.create_worker(
        agent_id="planner",
        name="规划者",
        role=AgentRole.PLANNER,
        description="负责任务规划和分解",
        capabilities=["planning", "decomposition", "scheduling"],
        system_prompt="你是任务规划专家，擅长将复杂任务分解为可执行的步骤。"
    )

    system.create_worker(
        agent_id="executor",
        name="执行者",
        role=AgentRole.EXECUTOR,
        description="负责执行具体任务",
        capabilities=["execution", "tool_use", "automation"],
        system_prompt="你是任务执行者，负责按照计划执行具体的任务步骤。"
    )

    system.create_worker(
        agent_id="critic",
        name="批评者",
        role=AgentRole.CRITIC,
        description="负责计划和结果的批评评估",
        capabilities=["evaluation", "critique", "improvement"],
        system_prompt="你是批评者，负责评估计划的可行性和执行结果的质量，提出改进建议。"
    )

    return system


# ========== 全局实例管理 ==========

_multi_agent_systems: Dict[str, MultiAgentSystem] = {}


def register_system(name: str, system: MultiAgentSystem):
    """注册多智能体系统"""
    _multi_agent_systems[name] = system


def get_system(name: str) -> Optional[MultiAgentSystem]:
    """获取多智能体系统"""
    return _multi_agent_systems.get(name)


def list_systems() -> List[str]:
    """列出所有系统"""
    return list(_multi_agent_systems.keys())


async def shutdown_all_systems():
    """关闭所有系统"""
    for name, system in _multi_agent_systems.items():
        logger.info("Shutting down system: %s", name)
        await system.stop()
    _multi_agent_systems.clear()
