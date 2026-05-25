"""
LangGraph 编排器

统一管理 LangGraph 工作流的生命周期:
1. 图注册和管理
2. 会话管理
3. 执行调度
4. 状态持久化
5. 资源清理

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 优先级调度
- 批量执行
- 重试机制
- 回调通知
- 资源配额管理
"""

import asyncio
import logging
import time
import uuid
import heapq
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple
from enum import Enum

from .state import create_initial_state
from .builder import LangGraphBuilder
from .production import (
    MonitoredGraph,
    ProductionConfig,
    ProductionGraphBuilder,
)

# 监控模块（可选）
from common.monitoring import get_monitoring

# 记忆系统（可选）
from agent.memory import MemorySystem

logger = logging.getLogger(__name__)

# 默认配置
DEFAULT_SESSION_TTL = 3600.0  # 1小时
DEFAULT_CLEANUP_INTERVAL = 60.0  # 1分钟
DEFAULT_MAX_CONCURRENT = 100
DEFAULT_EXECUTION_TIMEOUT = 300.0  # 5分钟


# ========== 枚举 ==========

class GraphType(str, Enum):
    """图类型"""
    REACT = "react"
    PLAN_EXECUTE = "plan_execute"
    SUPERVISOR = "supervisor"
    REFLECTION = "reflection"
    TREE_OF_THOUGHT = "tree_of_thought"
    LATS = "lats"
    SELF_DISCOVER = "self_discover"
    REFLEXION = "reflexion"
    CUSTOM = "custom"


class SessionStatus(str, Enum):
    """会话状态"""
    CREATED = "created"
    QUEUED = "queued"       # 排队中
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"     # 超时


class ExecutionMode(str, Enum):
    """执行模式"""
    SYNC = "sync"           # 同步执行
    ASYNC = "async"         # 异步执行
    STREAM = "stream"       # 流式执行
    BACKGROUND = "background"  # 后台执行


class Priority(int, Enum):
    """执行优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    URGENT = 3


# ========== 数据结构 ==========

@dataclass
class GraphRegistration:
    """图注册信息"""
    graph_id: str
    graph_type: GraphType
    name: str
    description: str = ""
    config: dict = field(default_factory=dict)
    graph: Optional[Any] = None
    monitored_graph: Optional[MonitoredGraph] = None
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # 版本控制
    version: str = "1.0.0"
    tags: List[str] = field(default_factory=list)
    
    # 统计
    execution_count: int = 0
    success_count: int = 0
    error_count: int = 0
    timeout_count: int = 0
    total_duration: float = 0.0
    
    # 配额
    rate_limit: Optional[int] = None  # 每分钟最大执行次数
    last_execution_time: float = 0.0
    
    def get_success_rate(self) -> float:
        """获取成功率"""
        if self.execution_count == 0:
            return 0.0
        return self.success_count / self.execution_count
    
    def get_avg_duration(self) -> float:
        """获取平均执行时间"""
        if self.success_count == 0:
            return 0.0
        return self.total_duration / self.success_count


@dataclass
class Session:
    """会话信息"""
    session_id: str
    graph_id: str
    thread_id: str
    status: SessionStatus = SessionStatus.CREATED
    
    # 执行信息
    input_data: Optional[dict] = None
    current_state: Optional[dict] = None
    result: Optional[dict] = None
    error: Optional[str] = None
    
    # 时间
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    last_activity: str = field(default_factory=lambda: datetime.now().isoformat())
    
    # 配置
    timeout: float = DEFAULT_EXECUTION_TIMEOUT
    mode: ExecutionMode = ExecutionMode.ASYNC
    priority: Priority = Priority.NORMAL
    
    # 重试
    max_retries: int = 0
    retry_count: int = 0
    retry_delay: float = 1.0
    
    # 回调
    on_complete: Optional[Callable] = None
    on_error: Optional[Callable] = None
    on_progress: Optional[Callable] = None
    webhook_url: Optional[str] = None
    
    # 元数据
    metadata: dict = field(default_factory=dict)
    trace_id: Optional[str] = None
    
    def update_activity(self):
        """更新最后活动时间"""
        self.last_activity = datetime.now().isoformat()
    
    def can_retry(self) -> bool:
        """是否可以重试"""
        return self.retry_count < self.max_retries


@dataclass
class ExecutionRequest:
    """执行请求"""
    graph_id: str
    input_data: dict
    session_id: Optional[str] = None
    thread_id: Optional[str] = None
    mode: ExecutionMode = ExecutionMode.ASYNC
    timeout: float = DEFAULT_EXECUTION_TIMEOUT
    config: Optional[dict] = None
    priority: Priority = Priority.NORMAL
    max_retries: int = 0
    retry_delay: float = 1.0
    webhook_url: Optional[str] = None
    metadata: Optional[dict] = None


@dataclass
class ExecutionResult:
    """执行结果"""
    session_id: str
    graph_id: str
    status: SessionStatus
    result: Optional[dict] = None
    error: Optional[str] = None
    duration: float = 0.0
    iterations: int = 0
    retry_count: int = 0
    trace_id: Optional[str] = None
    
    def is_success(self) -> bool:
        """是否成功"""
        return self.status == SessionStatus.COMPLETED
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "session_id": self.session_id,
            "graph_id": self.graph_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "duration": self.duration,
            "iterations": self.iterations,
            "retry_count": self.retry_count,
            "trace_id": self.trace_id
        }


@dataclass
class BatchRequest:
    """批量执行请求"""
    requests: List[ExecutionRequest]
    parallel: bool = True  # 是否并行执行
    stop_on_error: bool = False  # 遇到错误是否停止
    max_parallel: int = 10  # 最大并行数


@dataclass
class BatchResult:
    """批量执行结果"""
    total: int
    success_count: int
    error_count: int
    results: List[ExecutionResult] = field(default_factory=list)
    duration: float = 0.0
    
    def get_success_rate(self) -> float:
        """获取成功率"""
        if self.total == 0:
            return 0.0
        return self.success_count / self.total


# ========== 编排器 ==========

class LangGraphOrchestrator:
    """
    LangGraph 编排器
    
    功能:
    1. 图管理: 注册、获取、删除图
    2. 会话管理: 创建、执行、暂停、恢复会话
    3. 资源管理: 超时清理、内存管理
    4. 统计监控: 执行统计、健康检查
    
    生产环境增强:
    - 优先级调度队列
    - 批量执行支持
    - 重试机制
    - 监控集成
    - 资源配额管理
    - 回调通知
    """
    
    def __init__(
        self,
        checkpointer: Optional[Any] = None,
        production_config: Optional[ProductionConfig] = None,
        llm_client: Optional[Any] = None,
        memory_system: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        max_concurrent_sessions: int = DEFAULT_MAX_CONCURRENT,
        session_ttl: float = DEFAULT_SESSION_TTL,
        cleanup_interval: float = DEFAULT_CLEANUP_INTERVAL,
        enable_monitoring: bool = True,
        enable_priority_queue: bool = True,
        max_queue_size: int = 1000
    ):
        """
        初始化编排器
        
        Args:
            checkpointer: 检查点存储器
            production_config: 生产配置
            llm_client: LLM客户端
            memory_system: 记忆系统
            tool_executor: 工具执行器
            max_concurrent_sessions: 最大并发会话数
            session_ttl: 会话TTL（秒）
            cleanup_interval: 清理间隔（秒）
            enable_monitoring: 是否启用监控
            enable_priority_queue: 是否启用优先级队列
            max_queue_size: 最大队列大小
        """
        self._checkpointer = checkpointer
        self._production_config = production_config or ProductionConfig()
        self._llm_client = llm_client
        self.max_concurrent_sessions = max_concurrent_sessions
        self.session_ttl = session_ttl
        self.cleanup_interval = cleanup_interval
        self._enable_priority_queue = enable_priority_queue
        self._max_queue_size = max_queue_size
        
        # 记忆系统
        self._memory_system = memory_system
        if not self._memory_system:
            try:
                self._memory_system = MemorySystem()
            except Exception as e:
                logger.warning("Failed to initialize default memory system: %s", e)

        # 工具执行器
        self._tool_executor = tool_executor
        if self._tool_executor is None:
            try:
                from agent.langgraph.skill_binding import create_tool_executor
                self._tool_executor = create_tool_executor()
            except ImportError:
                logger.debug("SkillToolBinder not available, tool execution disabled")
            except Exception as e:
                logger.warning("Failed to create default tool executor: %s", e)
        
        # 图注册表
        self._graphs: Dict[str, GraphRegistration] = {}
        
        # 会话存储
        self._sessions: Dict[str, Session] = {}
        
        # 执行任务
        self._running_tasks: Dict[str, asyncio.Task] = {}
        
        # 优先级队列: (priority, timestamp, session_id)
        self._priority_queue: List[Tuple[int, float, str]] = []
        self._queue_lock = asyncio.Lock()
        
        # 构建器
        self._builder = LangGraphBuilder(
            checkpointer=checkpointer,
            memory_system=self._memory_system,
            llm_client=llm_client
        )
        self._production_builder = ProductionGraphBuilder(config=self._production_config)
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 后台任务
        self._cleanup_task: Optional[asyncio.Task] = None
        self._queue_processor_task: Optional[asyncio.Task] = None
        self._started = False
        
        # 全局统计
        self._stats = {
            "total_executions": 0,
            "total_success": 0,
            "total_errors": 0,
            "total_timeouts": 0,
            "total_retries": 0,
            "total_duration": 0.0,
            "queue_depth": 0,
            "peak_concurrent": 0
        }
    
    # ========== 生命周期 ==========
    
    async def start(self):
        """启动编排器"""
        if self._started:
            return
        
        logger.info("Starting LangGraph orchestrator")
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("orchestrator_start")
        
        try:
            # 注册预定义图
            await self._register_builtin_graphs()
            
            # 启动清理任务
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            
            # 启动队列处理任务
            if self._enable_priority_queue:
                self._queue_processor_task = asyncio.create_task(self._process_queue_loop())
            
            self._started = True
            logger.info("LangGraph orchestrator started with %d builtin graphs", 
                       len(self._graphs))
            
            if self._monitoring and span:
                span.add_tag("graphs_registered", str(len(self._graphs)))
                
        except Exception as e:
            logger.error("Failed to start orchestrator: %s", e)
            if self._monitoring and span:
                span.add_tag("error", str(e))
            raise
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def stop(self, timeout: float = 30.0):
        """
        停止编排器
        
        Args:
            timeout: 等待任务完成的超时时间
        """
        if not self._started:
            return
        
        logger.info("Stopping LangGraph orchestrator")
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("orchestrator_stop")
        
        try:
            # 取消清理任务
            if self._cleanup_task:
                self._cleanup_task.cancel()
                try:
                    await asyncio.wait_for(self._cleanup_task, timeout=5.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
            
            # 取消队列处理任务
            if self._queue_processor_task:
                self._queue_processor_task.cancel()
                try:
                    await asyncio.wait_for(self._queue_processor_task, timeout=5.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
            
            # 取消所有运行中的任务
            running_count = len(self._running_tasks)
            for task in self._running_tasks.values():
                task.cancel()
            
            if self._running_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*self._running_tasks.values(), return_exceptions=True),
                        timeout=timeout
                    )
                except asyncio.TimeoutError:
                    logger.warning("Some tasks did not complete within timeout")
            
            # 更新会话状态
            for session in self._sessions.values():
                if session.status == SessionStatus.RUNNING:
                    session.status = SessionStatus.CANCELLED
                    session.error = "Orchestrator stopped"
            
            self._started = False
            logger.info("LangGraph orchestrator stopped, cancelled %d tasks", running_count)
            
            if self._monitoring and span:
                span.add_tag("cancelled_tasks", str(running_count))
                
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    @property
    def is_running(self) -> bool:
        """编排器是否运行中"""
        return self._started
    
    @property
    def active_sessions_count(self) -> int:
        """活跃会话数"""
        return sum(1 for s in self._sessions.values() if s.status == SessionStatus.RUNNING)
    
    @property
    def queue_depth(self) -> int:
        """队列深度"""
        return len(self._priority_queue)
    
    # ========== 图管理 ==========
    
    async def register_graph(
        self,
        graph_type: GraphType,
        name: str,
        description: str = "",
        config: Optional[dict] = None,
        graph: Optional[Any] = None,
        version: str = "1.0.0",
        tags: Optional[List[str]] = None,
        rate_limit: Optional[int] = None
    ) -> str:
        """
        注册图
        
        Args:
            graph_type: 图类型
            name: 图名称
            description: 图描述
            config: 图配置
            graph: 自定义图（仅 CUSTOM 类型）
            version: 版本号
            tags: 标签列表
            rate_limit: 速率限制（每分钟最大执行次数）
        
        Returns:
            图ID
        """
        graph_id = f"{graph_type.value}_{name}_{uuid.uuid4().hex[:8]}"
        config = config or {}
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("register_graph")
            span.add_tag("graph_type", graph_type.value)
            span.add_tag("name", name)
        
        try:
            # 构建图
            if graph is None:
                graph = self._build_graph(graph_type, config)
            
            # 包装为监控图
            monitored_graph = self._production_builder.wrap_graph(graph, name)
            
            # 注册
            registration = GraphRegistration(
                graph_id=graph_id,
                graph_type=graph_type,
                name=name,
                description=description,
                config=config,
                graph=graph,
                monitored_graph=monitored_graph,
                version=version,
                tags=tags or [],
                rate_limit=rate_limit
            )
            
            self._graphs[graph_id] = registration
            
            logger.info("Registered graph: %s (%s) version=%s", 
                       graph_id, graph_type.value, version)
            
            if self._monitoring and span:
                span.add_tag("graph_id", graph_id)
            
            return graph_id
            
        except Exception as e:
            logger.error("Failed to register graph %s: %s", name, e)
            if self._monitoring and span:
                span.add_tag("error", str(e))
            raise
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def get_graph(self, graph_id: str) -> Optional[GraphRegistration]:
        """获取图注册信息"""
        return self._graphs.get(graph_id)
    
    def get_graph_by_name(self, name: str) -> Optional[GraphRegistration]:
        """按名称获取图"""
        for reg in self._graphs.values():
            if reg.name == name:
                return reg
        return None
    
    def get_graphs_by_type(self, graph_type: GraphType) -> List[GraphRegistration]:
        """按类型获取图列表"""
        return [reg for reg in self._graphs.values() if reg.graph_type == graph_type]
    
    def get_graphs_by_tag(self, tag: str) -> List[GraphRegistration]:
        """按标签获取图列表"""
        return [reg for reg in self._graphs.values() if tag in reg.tags]
    
    def list_graphs(
        self,
        graph_type: Optional[GraphType] = None,
        tag: Optional[str] = None,
        include_stats: bool = True
    ) -> List[dict]:
        """
        列出所有已注册的图
        
        Args:
            graph_type: 过滤图类型
            tag: 过滤标签
            include_stats: 是否包含统计信息
        """
        graphs = self._graphs.values()
        
        if graph_type:
            graphs = [g for g in graphs if g.graph_type == graph_type]
        
        if tag:
            graphs = [g for g in graphs if tag in g.tags]
        
        result = []
        for reg in graphs:
            info = {
                "graph_id": reg.graph_id,
                "graph_type": reg.graph_type.value,
                "name": reg.name,
                "description": reg.description,
                "version": reg.version,
                "tags": reg.tags,
                "created_at": reg.created_at
            }
            
            if include_stats:
                info.update({
                    "execution_count": reg.execution_count,
                    "success_count": reg.success_count,
                    "error_count": reg.error_count,
                    "timeout_count": reg.timeout_count,
                    "success_rate": reg.get_success_rate(),
                    "avg_duration": reg.get_avg_duration()
                })
            
            result.append(info)
        
        return result
    
    def unregister_graph(self, graph_id: str) -> bool:
        """注销图"""
        if graph_id in self._graphs:
            # 检查是否有活跃会话
            active_sessions = [
                s for s in self._sessions.values()
                if s.graph_id == graph_id and s.status == SessionStatus.RUNNING
            ]
            if active_sessions:
                logger.warning("Cannot unregister graph %s: %d active sessions", 
                             graph_id, len(active_sessions))
                return False
            
            del self._graphs[graph_id]
            logger.info("Unregistered graph: %s", graph_id)
            return True
        return False
    
    def update_graph_config(self, graph_id: str, config: dict) -> bool:
        """更新图配置"""
        if graph_id in self._graphs:
            self._graphs[graph_id].config.update(config)
            logger.info("Updated config for graph: %s", graph_id)
            return True
        return False
    
    def set_graph_rate_limit(self, graph_id: str, rate_limit: Optional[int]) -> bool:
        """设置图的速率限制"""
        if graph_id in self._graphs:
            self._graphs[graph_id].rate_limit = rate_limit
            logger.info("Set rate limit for graph %s: %s", graph_id, rate_limit)
            return True
        return False
    
    def _check_rate_limit(self, graph_id: str) -> bool:
        """检查是否超过速率限制"""
        reg = self._graphs.get(graph_id)
        if not reg or not reg.rate_limit:
            return True  # 没有限制
        
        now = time.time()
        if now - reg.last_execution_time < 60.0:
            # 统计最近一分钟的执行次数（简化实现）
            recent_sessions = [
                s for s in self._sessions.values()
                if s.graph_id == graph_id and 
                s.started_at and 
                (now - datetime.fromisoformat(s.started_at).timestamp()) < 60
            ]
            if len(recent_sessions) >= reg.rate_limit:
                return False
        
        return True
    
    def _build_graph(self, graph_type: GraphType, config: dict) -> Any:
        """构建图"""
        logger.debug("Building graph of type: %s with config: %s", graph_type, config)
        
        if graph_type == GraphType.REACT:
            return self._builder.build_react_graph(
                max_iterations=config.get("max_iterations", 10),
                llm_client=self._llm_client
            )
        
        elif graph_type == GraphType.PLAN_EXECUTE:
            from agent.planner import PlanningStrategy
            strategy_str = config.get("strategy", "plan_execute")
            try:
                strategy = PlanningStrategy(strategy_str)
            except ValueError:
                strategy = PlanningStrategy.PLAN_EXECUTE
            return self._builder.build_plan_execute_graph(
                strategy=strategy,
                llm_client=self._llm_client
            )
        
        elif graph_type == GraphType.SUPERVISOR:
            return self._builder.build_supervisor_graph(
                workers=config.get("workers", ["researcher", "coder", "reviewer"]),
                llm_client=self._llm_client
            )
        
        elif graph_type == GraphType.REFLECTION:
            return self._builder.build_reflection_graph(
                max_revisions=config.get("max_revisions", 3),
                llm_client=self._llm_client
            )
        
        elif graph_type == GraphType.TREE_OF_THOUGHT:
            from .patterns import TreeOfThoughtPattern
            pattern = TreeOfThoughtPattern(
                branching_factor=config.get("branching_factor", 3),
                max_depth=config.get("max_depth", 4),
                beam_width=config.get("beam_width", 2),
                llm_client=self._llm_client,
                tool_executor=self._tool_executor,
                memory_system=self._memory_system,
                node_timeout=config.get("node_timeout", 30.0)
            )
            return pattern.build(
                checkpointer=self._checkpointer,
                interrupt_before=config.get("interrupt_before"),
                interrupt_after=config.get("interrupt_after"),
                debug=config.get("debug", False),
                enable_tracing=config.get("enable_tracing", True),
                graph_name=config.get("graph_name"),
                tags=config.get("tags"),
                metadata=config.get("metadata")
            )
        
        elif graph_type == GraphType.LATS:
            from .patterns import LATSPattern
            pattern = LATSPattern(
                max_iterations=config.get("max_iterations", 10),
                llm_client=self._llm_client,
                tool_executor=self._tool_executor,
                # LATS specific params
                exploration_weight=config.get("exploration_weight", 1.414),
                simulation_depth=config.get("simulation_depth", 5),
                num_actions=config.get("num_actions", 3)
            )
            return pattern.build(checkpointer=self._checkpointer)
        
        elif graph_type == GraphType.SELF_DISCOVER:
            from .patterns import SelfDiscoverPattern
            pattern = SelfDiscoverPattern(
                llm_client=self._llm_client,
                max_modules=config.get("max_modules", 5),
                tool_executor=self._tool_executor,
                memory_system=self._memory_system,
                node_timeout=config.get("node_timeout", 60.0),
                enable_meta_learning=config.get("enable_meta_learning", True)
            )
            return pattern.build(checkpointer=self._checkpointer)
        
        elif graph_type == GraphType.REFLEXION:
            from .patterns import ReflexionPattern
            pattern = ReflexionPattern(
                max_iterations=config.get("max_iterations", 3),
                llm_client=self._llm_client,
                tool_executor=self._tool_executor,
                memory_system=self._memory_system,
                node_timeout=config.get("node_timeout", 60.0),
                enable_experience_replay=config.get("enable_experience_replay", True)
            )
            return pattern.build(checkpointer=self._checkpointer)
        
        elif graph_type == GraphType.CUSTOM:
            raise ValueError("CUSTOM graph type requires a pre-built graph")
        
        else:
            raise ValueError(f"Unknown graph type: {graph_type}")
    
    async def _register_builtin_graphs(self):
        """注册内置图"""
        builtin_graphs = [
            (GraphType.REACT, "default_react", "默认 ReAct 循环智能体", 
             {"max_iterations": 10}, ["builtin", "react"]),
            (GraphType.PLAN_EXECUTE, "default_plan_execute", "默认计划-执行智能体",
             {"strategy": "plan_execute"}, ["builtin", "planning"]),
            (GraphType.REFLECTION, "default_reflection", "默认反思智能体",
             {"max_revisions": 3}, ["builtin", "reflection"]),
        ]
        
        for graph_type, name, description, config, tags in builtin_graphs:
            try:
                await self.register_graph(
                    graph_type=graph_type,
                    name=name,
                    description=description,
                    config=config,
                    tags=tags
                )
            except Exception as e:
                logger.error("Failed to register builtin graph %s: %s", name, e)
    
    # ========== 会话管理 ==========
    
    def create_session(
        self,
        graph_id: str,
        input_data: dict,
        mode: ExecutionMode = ExecutionMode.ASYNC,
        timeout: float = DEFAULT_EXECUTION_TIMEOUT,
        session_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        priority: Priority = Priority.NORMAL,
        max_retries: int = 0,
        retry_delay: float = 1.0,
        webhook_url: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> Session:
        """
        创建会话
        
        Args:
            graph_id: 图ID
            input_data: 输入数据
            mode: 执行模式
            timeout: 超时时间
            session_id: 自定义会话ID
            thread_id: 自定义线程ID
            priority: 执行优先级
            max_retries: 最大重试次数
            retry_delay: 重试延迟（秒）
            webhook_url: 回调URL
            metadata: 元数据
        
        Returns:
            会话对象
        """
        if graph_id not in self._graphs:
            raise ValueError(f"Graph not found: {graph_id}")
        
        if len(self._sessions) >= self.max_concurrent_sessions:
            raise RuntimeError("Maximum concurrent sessions reached")
        
        # 检查速率限制
        if not self._check_rate_limit(graph_id):
            raise RuntimeError(f"Rate limit exceeded for graph: {graph_id}")
        
        session_id = session_id or f"session_{uuid.uuid4().hex}"
        thread_id = thread_id or f"thread_{uuid.uuid4().hex}"
        trace_id = f"trace_{uuid.uuid4().hex[:16]}"
        
        session = Session(
            session_id=session_id,
            graph_id=graph_id,
            thread_id=thread_id,
            input_data=input_data,
            mode=mode,
            timeout=timeout,
            priority=priority,
            max_retries=max_retries,
            retry_delay=retry_delay,
            webhook_url=webhook_url,
            metadata=metadata or {},
            trace_id=trace_id
        )
        
        self._sessions[session_id] = session
        
        logger.info("Created session: %s for graph: %s (priority=%s)", 
                   session_id, graph_id, priority.name)
        
        if self._monitoring:
            self._monitoring.metrics.counter_inc("orchestrator_sessions_created")
        
        return session
    
    def get_session(self, session_id: str) -> Optional[Session]:
        """获取会话"""
        return self._sessions.get(session_id)
    
    def get_session_state(self, session_id: str) -> Optional[dict]:
        """获取会话当前状态"""
        session = self._sessions.get(session_id)
        if session:
            return {
                "session_id": session.session_id,
                "status": session.status.value,
                "current_state": session.current_state,
                "result": session.result,
                "error": session.error,
                "retry_count": session.retry_count
            }
        return None
    
    def list_sessions(
        self,
        status: Optional[SessionStatus] = None,
        graph_id: Optional[str] = None,
        priority: Optional[Priority] = None,
        include_state: bool = False
    ) -> List[dict]:
        """
        列出会话
        
        Args:
            status: 过滤状态
            graph_id: 过滤图ID
            priority: 过滤优先级
            include_state: 是否包含状态信息
        """
        sessions = list(self._sessions.values())
        
        if status:
            sessions = [s for s in sessions if s.status == status]
        
        if graph_id:
            sessions = [s for s in sessions if s.graph_id == graph_id]
        
        if priority:
            sessions = [s for s in sessions if s.priority == priority]
        
        result = []
        for s in sessions:
            info = {
                "session_id": s.session_id,
                "graph_id": s.graph_id,
                "status": s.status.value,
                "priority": s.priority.name,
                "created_at": s.created_at,
                "started_at": s.started_at,
                "completed_at": s.completed_at,
                "retry_count": s.retry_count,
                "trace_id": s.trace_id
            }
            
            if include_state:
                info["current_state"] = s.current_state
                info["result"] = s.result
                info["error"] = s.error
            
            result.append(info)
        
        return result
    
    async def delete_session(self, session_id: str, force: bool = False) -> bool:
        """
        删除会话
        
        Args:
            session_id: 会话ID
            force: 是否强制删除运行中的会话
        """
        if session_id not in self._sessions:
            return False
        
        session = self._sessions[session_id]
        
        # 检查是否正在运行
        if session.status == SessionStatus.RUNNING and not force:
            logger.warning("Cannot delete running session %s without force=True", session_id)
            return False
        
        # 取消运行中的任务
        if session_id in self._running_tasks:
            self._running_tasks[session_id].cancel()
            try:
                await asyncio.wait_for(self._running_tasks[session_id], timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            del self._running_tasks[session_id]
        
        # 从队列中移除
        async with self._queue_lock:
            self._priority_queue = [
                item for item in self._priority_queue if item[2] != session_id
            ]
            heapq.heapify(self._priority_queue)
        
        del self._sessions[session_id]
        logger.info("Deleted session: %s", session_id)
        
        if self._monitoring:
            self._monitoring.metrics.counter_inc("orchestrator_sessions_deleted")
        
        return True
    
    async def pause_session(self, session_id: str) -> bool:
        """暂停会话"""
        session = self._sessions.get(session_id)
        if not session:
            return False
        
        if session.status != SessionStatus.RUNNING:
            logger.warning("Cannot pause session %s with status %s", 
                         session_id, session.status.value)
            return False
        
        session.status = SessionStatus.PAUSED
        session.update_activity()
        
        # 取消运行中的任务
        if session_id in self._running_tasks:
            self._running_tasks[session_id].cancel()
            try:
                await asyncio.wait_for(self._running_tasks[session_id], timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            del self._running_tasks[session_id]
        
        logger.info("Paused session: %s", session_id)
        return True
    
    async def cancel_session(self, session_id: str) -> bool:
        """取消会话"""
        session = self._sessions.get(session_id)
        if not session:
            return False
        
        if session.status in [SessionStatus.COMPLETED, SessionStatus.CANCELLED]:
            return False
        
        session.status = SessionStatus.CANCELLED
        session.completed_at = datetime.now().isoformat()
        session.error = "Cancelled by user"
        
        # 取消运行中的任务
        if session_id in self._running_tasks:
            self._running_tasks[session_id].cancel()
            try:
                await asyncio.wait_for(self._running_tasks[session_id], timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            del self._running_tasks[session_id]
        
        # 从队列中移除
        async with self._queue_lock:
            self._priority_queue = [
                item for item in self._priority_queue if item[2] != session_id
            ]
            heapq.heapify(self._priority_queue)
        
        logger.info("Cancelled session: %s", session_id)
        
        # 触发回调
        await self._trigger_callback(session, "cancelled")
        
        return True
    
    # ========== 执行 ==========
    
    async def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """
        执行图
        
        Args:
            request: 执行请求
        
        Returns:
            执行结果
        """
        # 创建或获取会话
        if request.session_id and request.session_id in self._sessions:
            session = self._sessions[request.session_id]
        else:
            session = self.create_session(
                graph_id=request.graph_id,
                input_data=request.input_data,
                mode=request.mode,
                timeout=request.timeout,
                session_id=request.session_id,
                thread_id=request.thread_id,
                priority=request.priority,
                max_retries=request.max_retries,
                retry_delay=request.retry_delay,
                webhook_url=request.webhook_url,
                metadata=request.metadata
            )
        
        # 获取图
        registration = self._graphs.get(request.graph_id)
        if not registration:
            return ExecutionResult(
                session_id=session.session_id,
                graph_id=request.graph_id,
                status=SessionStatus.FAILED,
                error=f"Graph not found: {request.graph_id}",
                trace_id=session.trace_id
            )
        
        # 开始监控追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"execute_{registration.name}",
                trace_id=session.trace_id
            )
            span.add_tag("session_id", session.session_id)
            span.add_tag("graph_id", request.graph_id)
            span.add_tag("priority", request.priority.name)
        
        # 执行（带重试）
        result = await self._execute_with_retry(session, registration, request, span)
        
        # 完成监控追踪
        if self._monitoring and span:
            span.add_tag("status", result.status.value)
            span.add_tag("duration_ms", str(int(result.duration * 1000)))
            span.add_tag("retry_count", str(result.retry_count))
            await self._monitoring.tracer.finish_span(span)
        
        # 触发回调
        if result.is_success():
            await self._trigger_callback(session, "complete")
        else:
            await self._trigger_callback(session, "error")
        
        return result
    
    async def _execute_with_retry(
        self,
        session: Session,
        registration: GraphRegistration,
        request: ExecutionRequest,
        span: Optional[Any] = None
    ) -> ExecutionResult:
        """带重试的执行"""
        last_error = None
        
        while True:
            result = await self._execute_once(session, registration, request, span)
            
            if result.is_success():
                return result
            
            # 检查是否可以重试
            if not session.can_retry():
                return result
            
            # 更新重试计数
            session.retry_count += 1
            self._stats["total_retries"] += 1
            
            logger.warning("Retrying session %s (attempt %d/%d): %s",
                         session.session_id, session.retry_count, 
                         session.max_retries, result.error)
            
            if self._monitoring and span:
                span.add_tag(f"retry_{session.retry_count}", result.error or "")
            
            # 等待重试延迟
            await asyncio.sleep(session.retry_delay * session.retry_count)
            
            # 重置会话状态
            session.status = SessionStatus.RUNNING
            session.error = None
            last_error = result.error
        
        # 不应该到达这里，但作为保险
        return ExecutionResult(
            session_id=session.session_id,
            graph_id=request.graph_id,
            status=SessionStatus.FAILED,
            error=last_error or "Unknown error",
            retry_count=session.retry_count,
            trace_id=session.trace_id
        )
    
    async def _execute_once(
        self,
        session: Session,
        registration: GraphRegistration,
        request: ExecutionRequest,
        span: Optional[Any] = None  # pylint: disable=unused-argument
    ) -> ExecutionResult:
        """单次执行（span由上层_execute_with_retry管理）"""
        # 更新会话状态
        session.status = SessionStatus.RUNNING
        session.started_at = datetime.now().isoformat()
        session.update_activity()
        
        # 更新并发统计
        current_running = len(self._running_tasks)
        if current_running > self._stats["peak_concurrent"]:
            self._stats["peak_concurrent"] = current_running
        
        start_time = time.time()
        
        try:
            # 准备输入
            input_state = self._prepare_input(request.input_data)
            
            # 执行配置
            exec_config = {
                "configurable": {
                    "thread_id": session.thread_id
                }
            }
            if request.config:
                exec_config.update(request.config)
            
            # 执行
            graph = registration.monitored_graph or registration.graph
            
            result = await asyncio.wait_for(
                graph.ainvoke(input_state, exec_config),
                timeout=request.timeout
            )
            
            duration = time.time() - start_time
            
            # 更新图统计
            registration.execution_count += 1
            registration.success_count += 1
            registration.total_duration += duration
            registration.last_execution_time = time.time()
            
            # 更新全局统计
            self._stats["total_executions"] += 1
            self._stats["total_success"] += 1
            self._stats["total_duration"] += duration
            
            # 更新会话
            session.status = SessionStatus.COMPLETED
            session.completed_at = datetime.now().isoformat()
            session.result = result
            session.current_state = result
            
            if self._monitoring:
                self._monitoring.metrics.counter_inc("orchestrator_executions_success")
                self._monitoring.metrics.histogram_observe(
                    "orchestrator_execution_duration", duration
                )
            
            return ExecutionResult(
                session_id=session.session_id,
                graph_id=request.graph_id,
                status=SessionStatus.COMPLETED,
                result=self._normalize_result(result),
                duration=duration,
                iterations=result.get("iteration", 0),
                retry_count=session.retry_count,
                trace_id=session.trace_id
            )
            
        except asyncio.TimeoutError:
            duration = time.time() - start_time
            error = f"Execution timed out after {request.timeout}s"
            
            registration.execution_count += 1
            registration.timeout_count += 1
            
            self._stats["total_executions"] += 1
            self._stats["total_timeouts"] += 1
            
            session.status = SessionStatus.TIMEOUT
            session.error = error
            session.completed_at = datetime.now().isoformat()
            
            if self._monitoring:
                self._monitoring.metrics.counter_inc("orchestrator_executions_timeout")
            
            return ExecutionResult(
                session_id=session.session_id,
                graph_id=request.graph_id,
                status=SessionStatus.TIMEOUT,
                error=error,
                duration=duration,
                retry_count=session.retry_count,
                trace_id=session.trace_id
            )
            
        except Exception as e:
            duration = time.time() - start_time
            error = str(e)
            
            registration.execution_count += 1
            registration.error_count += 1
            
            self._stats["total_executions"] += 1
            self._stats["total_errors"] += 1
            
            session.status = SessionStatus.FAILED
            session.error = error
            session.completed_at = datetime.now().isoformat()
            
            logger.error("Execution error for session %s: %s", session.session_id, e)
            
            if self._monitoring:
                self._monitoring.metrics.counter_inc("orchestrator_executions_error")
            
            return ExecutionResult(
                session_id=session.session_id,
                graph_id=request.graph_id,
                status=SessionStatus.FAILED,
                error=error,
                duration=duration,
                retry_count=session.retry_count,
                trace_id=session.trace_id
            )
    
    async def execute_stream(
        self,
        request: ExecutionRequest
    ) -> AsyncIterator[dict]:
        """
        流式执行图
        
        Args:
            request: 执行请求
        
        Yields:
            执行中间状态
        """
        # 创建会话
        session = self.create_session(
            graph_id=request.graph_id,
            input_data=request.input_data,
            mode=ExecutionMode.STREAM,
            timeout=request.timeout,
            session_id=request.session_id,
            thread_id=request.thread_id,
            priority=request.priority,
            webhook_url=request.webhook_url,
            metadata=request.metadata
        )
        
        registration = self._graphs.get(request.graph_id)
        if not registration:
            yield {
                "type": "error",
                "session_id": session.session_id,
                "error": f"Graph not found: {request.graph_id}",
                "trace_id": session.trace_id
            }
            return
        
        session.status = SessionStatus.RUNNING
        session.started_at = datetime.now().isoformat()
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"stream_{registration.name}",
                trace_id=session.trace_id
            )
        
        start_time = time.time()
        chunk_count = 0
        
        try:
            input_state = self._prepare_input(request.input_data)
            exec_config = {"configurable": {"thread_id": session.thread_id}}
            
            graph = registration.monitored_graph or registration.graph
            
            # 发送开始事件
            yield {
                "type": "start",
                "session_id": session.session_id,
                "graph_id": request.graph_id,
                "trace_id": session.trace_id
            }
            
            async for chunk in graph.astream(input_state, exec_config):
                session.current_state = chunk
                session.update_activity()
                chunk_count += 1
                
                yield {
                    "type": "chunk",
                    "session_id": session.session_id,
                    "chunk_id": chunk_count,
                    "data": self._normalize_result(chunk)
                }
                
                # 通知进度回调
                if session.on_progress:
                    try:
                        session.on_progress(chunk_count, chunk)
                    except Exception as e:
                        logger.warning("Progress callback error: %s", e)
            
            duration = time.time() - start_time
            
            registration.execution_count += 1
            registration.success_count += 1
            registration.total_duration += duration
            
            self._stats["total_executions"] += 1
            self._stats["total_success"] += 1
            
            session.status = SessionStatus.COMPLETED
            session.completed_at = datetime.now().isoformat()
            
            yield {
                "type": "complete",
                "session_id": session.session_id,
                "duration": duration,
                "chunks": chunk_count
            }
            
            if self._monitoring and span:
                span.add_tag("status", "success")
                span.add_tag("chunks", str(chunk_count))
            
        except asyncio.TimeoutError:
            registration.execution_count += 1
            registration.timeout_count += 1
            
            self._stats["total_executions"] += 1
            self._stats["total_timeouts"] += 1
            
            session.status = SessionStatus.TIMEOUT
            session.error = f"Stream timeout after {request.timeout}s"
            
            yield {
                "type": "error",
                "session_id": session.session_id,
                "error": session.error
            }
            
            if self._monitoring and span:
                span.add_tag("status", "timeout")
            
        except Exception as e:
            registration.execution_count += 1
            registration.error_count += 1
            
            self._stats["total_executions"] += 1
            self._stats["total_errors"] += 1
            
            session.status = SessionStatus.FAILED
            session.error = str(e)
            
            yield {
                "type": "error",
                "session_id": session.session_id,
                "error": str(e)
            }
            
            if self._monitoring and span:
                span.add_tag("status", "error")
                span.add_tag("error", str(e))
                
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def execute_background(self, request: ExecutionRequest) -> str:
        """
        后台执行图
        
        Args:
            request: 执行请求
        
        Returns:
            会话ID
        """
        session = self.create_session(
            graph_id=request.graph_id,
            input_data=request.input_data,
            mode=ExecutionMode.BACKGROUND,
            timeout=request.timeout,
            session_id=request.session_id,
            thread_id=request.thread_id,
            priority=request.priority,
            max_retries=request.max_retries,
            retry_delay=request.retry_delay,
            webhook_url=request.webhook_url,
            metadata=request.metadata
        )
        
        # 如果启用优先级队列，加入队列
        if self._enable_priority_queue:
            await self._enqueue_session(session, request)
            return session.session_id
        
        # 否则直接创建后台任务
        task = asyncio.create_task(self._background_execute(session, request))
        self._running_tasks[session.session_id] = task
        
        return session.session_id
    
    async def _enqueue_session(
        self, 
        session: Session, 
        request: ExecutionRequest  # pylint: disable=unused-argument
    ):
        """将会话加入优先级队列（request保留用于未来扩展）"""
        if len(self._priority_queue) >= self._max_queue_size:
            raise RuntimeError("Queue is full")
        
        session.status = SessionStatus.QUEUED
        
        # 优先级越高，值越小（堆是最小堆）
        priority_value = -session.priority.value
        timestamp = time.time()
        
        async with self._queue_lock:
            heapq.heappush(
                self._priority_queue,
                (priority_value, timestamp, session.session_id)
            )
        
        self._stats["queue_depth"] = len(self._priority_queue)
        
        logger.debug("Enqueued session %s with priority %s", 
                    session.session_id, session.priority.name)
    
    async def _process_queue_loop(self):
        """队列处理循环"""
        while True:
            try:
                # 等待一段时间或直到有空闲容量
                await asyncio.sleep(0.1)
                
                # 检查是否有空闲容量
                running_count = len(self._running_tasks)
                if running_count >= self.max_concurrent_sessions:
                    continue
                
                # 从队列中取出任务
                session_id = await self._dequeue_session()
                if not session_id:
                    continue
                
                session = self._sessions.get(session_id)
                if not session or session.status != SessionStatus.QUEUED:
                    continue
                
                # 创建执行请求
                request = ExecutionRequest(
                    graph_id=session.graph_id,
                    input_data=session.input_data or {},
                    session_id=session.session_id,
                    thread_id=session.thread_id,
                    mode=session.mode,
                    timeout=session.timeout,
                    priority=session.priority,
                    max_retries=session.max_retries,
                    retry_delay=session.retry_delay,
                    webhook_url=session.webhook_url,
                    metadata=session.metadata
                )
                
                # 创建后台任务
                task = asyncio.create_task(self._background_execute(session, request))
                self._running_tasks[session.session_id] = task
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Queue processor error: %s", e)
    
    async def _dequeue_session(self) -> Optional[str]:
        """从队列中取出会话"""
        async with self._queue_lock:
            if not self._priority_queue:
                return None
            
            _, _, session_id = heapq.heappop(self._priority_queue)
            self._stats["queue_depth"] = len(self._priority_queue)
            return session_id
    
    async def _background_execute(
        self,
        session: Session,
        request: ExecutionRequest
    ):
        """后台执行任务"""
        try:
            result = await self.execute(request)
            
            if session.on_complete:
                try:
                    session.on_complete(result)
                except Exception as e:
                    logger.warning("Complete callback error: %s", e)
                
        except asyncio.CancelledError:
            session.status = SessionStatus.CANCELLED
            session.error = "Cancelled"
            await self._trigger_callback(session, "cancelled")
        except Exception as e:
            session.status = SessionStatus.FAILED
            session.error = str(e)
            
            if session.on_error:
                try:
                    session.on_error(e)
                except Exception as cb_error:
                    logger.warning("Error callback error: %s", cb_error)
        finally:
            if session.session_id in self._running_tasks:
                del self._running_tasks[session.session_id]
    
    # ========== 恢复 ==========
    
    async def resume(
        self,
        session_id: str,
        input_update: Optional[dict] = None,
        timeout: Optional[float] = None
    ) -> ExecutionResult:
        """
        恢复暂停的会话
        
        Args:
            session_id: 会话ID
            input_update: 输入更新
            timeout: 超时时间（默认使用会话原有超时）
        
        Returns:
            执行结果
        """
        session = self._sessions.get(session_id)
        if not session:
            return ExecutionResult(
                session_id=session_id,
                graph_id="",
                status=SessionStatus.FAILED,
                error=f"Session not found: {session_id}"
            )
        
        if session.status not in [SessionStatus.PAUSED, SessionStatus.FAILED]:
            return ExecutionResult(
                session_id=session_id,
                graph_id=session.graph_id,
                status=SessionStatus.FAILED,
                error=f"Cannot resume session with status: {session.status.value}",
                trace_id=session.trace_id
            )
        
        registration = self._graphs.get(session.graph_id)
        if not registration:
            return ExecutionResult(
                session_id=session_id,
                graph_id=session.graph_id,
                status=SessionStatus.FAILED,
                error=f"Graph not found: {session.graph_id}",
                trace_id=session.trace_id
            )
        
        session.status = SessionStatus.RUNNING
        session.update_activity()
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"resume_{registration.name}",
                trace_id=session.trace_id
            )
            span.add_tag("session_id", session_id)
        
        start_time = time.time()
        effective_timeout = timeout or session.timeout
        
        try:
            graph = registration.monitored_graph or registration.graph
            
            result = await asyncio.wait_for(
                graph.ainvoke(
                    input_update or {},
                    {"configurable": {"thread_id": session.thread_id}}
                ),
                timeout=effective_timeout
            )
            
            duration = time.time() - start_time
            
            session.status = SessionStatus.COMPLETED
            session.completed_at = datetime.now().isoformat()
            session.result = result
            session.current_state = result
            
            if self._monitoring and span:
                span.add_tag("status", "success")
            
            return ExecutionResult(
                session_id=session_id,
                graph_id=session.graph_id,
                status=SessionStatus.COMPLETED,
                result=self._normalize_result(result),
                duration=duration,
                iterations=result.get("iteration", 0),
                trace_id=session.trace_id
            )
            
        except asyncio.TimeoutError:
            duration = time.time() - start_time
            session.status = SessionStatus.TIMEOUT
            session.error = f"Resume timeout after {effective_timeout}s"
            
            if self._monitoring and span:
                span.add_tag("status", "timeout")
            
            return ExecutionResult(
                session_id=session_id,
                graph_id=session.graph_id,
                status=SessionStatus.TIMEOUT,
                error=session.error,
                duration=duration,
                trace_id=session.trace_id
            )
            
        except Exception as e:
            duration = time.time() - start_time
            session.status = SessionStatus.FAILED
            session.error = str(e)
            
            if self._monitoring and span:
                span.add_tag("status", "error")
                span.add_tag("error", str(e))
            
            return ExecutionResult(
                session_id=session_id,
                graph_id=session.graph_id,
                status=SessionStatus.FAILED,
                error=str(e),
                duration=duration,
                trace_id=session.trace_id
            )
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    # ========== 批量执行 ==========
    
    async def execute_batch(self, batch: BatchRequest) -> BatchResult:
        """
        批量执行图
        
        Args:
            batch: 批量请求
        
        Returns:
            批量执行结果
        """
        start_time = time.time()
        results: List[ExecutionResult] = []
        success_count = 0
        error_count = 0
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("execute_batch")
            span.add_tag("total", str(len(batch.requests)))
            span.add_tag("parallel", str(batch.parallel))
        
        try:
            if batch.parallel:
                # 并行执行
                results = await self._execute_batch_parallel(batch)
            else:
                # 顺序执行
                results = await self._execute_batch_sequential(batch)
            
            # 统计结果
            for result in results:
                if result.is_success():
                    success_count += 1
                else:
                    error_count += 1
            
            duration = time.time() - start_time
            
            if self._monitoring and span:
                span.add_tag("success", str(success_count))
                span.add_tag("error", str(error_count))
            
            return BatchResult(
                total=len(batch.requests),
                success_count=success_count,
                error_count=error_count,
                results=results,
                duration=duration
            )
            
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _execute_batch_parallel(self, batch: BatchRequest) -> List[ExecutionResult]:
        """并行批量执行"""
        semaphore = asyncio.Semaphore(batch.max_parallel)
        
        async def execute_with_semaphore(request: ExecutionRequest) -> ExecutionResult:
            async with semaphore:
                return await self.execute(request)
        
        tasks = [execute_with_semaphore(req) for req in batch.requests]
        
        if batch.stop_on_error:
            # 遇到错误停止
            results = []
            for coro in asyncio.as_completed(tasks):
                try:
                    result = await coro
                    results.append(result)
                    if not result.is_success():
                        # 取消剩余任务
                        for task in tasks:
                            if isinstance(task, asyncio.Task) and not task.done():
                                task.cancel()
                        break
                except asyncio.CancelledError:
                    pass
            return results
        else:
            # 执行所有任务
            return await asyncio.gather(*tasks, return_exceptions=False)
    
    async def _execute_batch_sequential(self, batch: BatchRequest) -> List[ExecutionResult]:
        """顺序批量执行"""
        results = []
        
        for request in batch.requests:
            result = await self.execute(request)
            results.append(result)
            
            if batch.stop_on_error and not result.is_success():
                break
        
        return results
    
    # ========== 工具方法 ==========
    
    def _prepare_input(self, input_data: dict) -> dict:
        """准备输入状态"""
        return create_initial_state(
            task_id=input_data.get("task_id", str(uuid.uuid4())),
            input_text=input_data.get("input", input_data.get("message", "")),
            max_iterations=input_data.get("max_iterations", 10),
            metadata=input_data.get("metadata", {})
        )
    
    def _normalize_result(self, result: dict) -> dict:
        """规范化结果"""
        if not isinstance(result, dict):
            return {"output": str(result)}
        
        steps = result.get("react_steps", [])
        normalized_steps = []
        for step in steps:
            if hasattr(step, 'model_dump'):
                normalized_steps.append(step.model_dump())
            elif isinstance(step, dict):
                normalized_steps.append(step)
            else:
                normalized_steps.append(str(step))
        
        return {
            "output": result.get("output"),
            "state": result.get("agent_state"),
            "steps": normalized_steps,
            "error": result.get("error"),
            "iterations": result.get("iteration", 0),
            "plan": result.get("plan"),
            "current_step_index": result.get("current_step_index")
        }
    
    async def _cleanup_loop(self):
        """清理循环"""
        while True:
            try:
                await asyncio.sleep(self.cleanup_interval)
                await self._cleanup_expired_sessions()
                await self._cleanup_stale_tasks()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Cleanup error: %s", e)
    
    async def _cleanup_expired_sessions(self):
        """清理过期会话"""
        now = datetime.now()
        expired = []
        
        for session_id, session in self._sessions.items():
            # 跳过运行中的会话
            if session.status == SessionStatus.RUNNING:
                continue
            
            # 检查创建时间
            created = datetime.fromisoformat(session.created_at)
            if (now - created).total_seconds() > self.session_ttl:
                expired.append(session_id)
                continue
            
            # 检查最后活动时间（更宽松的 TTL）
            last_activity = datetime.fromisoformat(session.last_activity)
            if (now - last_activity).total_seconds() > self.session_ttl * 2:
                expired.append(session_id)
        
        for session_id in expired:
            await self.delete_session(session_id, force=True)
        
        if expired:
            logger.info("Cleaned up %d expired sessions", len(expired))
            if self._monitoring:
                self._monitoring.metrics.counter_inc(
                    "orchestrator_sessions_cleaned", len(expired)
                )
    
    async def _cleanup_stale_tasks(self):
        """清理卡住的任务"""
        stale_tasks = []
        
        for session_id, _task in list(self._running_tasks.items()):
            session = self._sessions.get(session_id)
            if not session:
                stale_tasks.append(session_id)
                continue
            
            # 检查是否超过超时时间的 2 倍
            if session.started_at:
                started = datetime.fromisoformat(session.started_at)
                elapsed = (datetime.now() - started).total_seconds()
                if elapsed > session.timeout * 2:
                    stale_tasks.append(session_id)
        
        for session_id in stale_tasks:
            if session_id in self._running_tasks:
                self._running_tasks[session_id].cancel()
                try:
                    await asyncio.wait_for(self._running_tasks[session_id], timeout=1.0)
                except (asyncio.CancelledError, asyncio.TimeoutError):
                    pass
                del self._running_tasks[session_id]
            
            session = self._sessions.get(session_id)
            if session:
                session.status = SessionStatus.TIMEOUT
                session.error = "Task timed out (stale cleanup)"
        
        if stale_tasks:
            logger.warning("Cleaned up %d stale tasks", len(stale_tasks))
    
    # ========== 回调和通知 ==========
    
    async def _trigger_callback(self, session: Session, event: str):
        """
        触发会话回调
        
        Args:
            session: 会话
            event: 事件类型 (complete, error, cancelled)
        """
        # 触发本地回调
        callback = None
        if event == "complete" and session.on_complete:
            callback = session.on_complete
        elif event == "error" and session.on_error:
            callback = session.on_error
        
        if callback:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(session)
                else:
                    callback(session)
            except Exception as e:
                logger.warning("Callback error for session %s: %s", session.session_id, e)
        
        # 触发 Webhook
        if session.webhook_url:
            await self._send_webhook(session, event)
    
    async def _send_webhook(self, session: Session, event: str):
        """发送 Webhook 通知"""
        try:
            import aiohttp
            
            payload = {
                "event": event,
                "session_id": session.session_id,
                "graph_id": session.graph_id,
                "status": session.status.value,
                "trace_id": session.trace_id,
                "timestamp": datetime.now().isoformat()
            }
            
            if event == "complete":
                payload["result"] = self._normalize_result(session.result or {})
            elif event == "error":
                payload["error"] = session.error
            
            async with aiohttp.ClientSession() as http_session:
                async with http_session.post(
                    session.webhook_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=10)
                ) as response:
                    if response.status >= 400:
                        logger.warning("Webhook failed for session %s: %d", 
                                     session.session_id, response.status)
                    else:
                        logger.debug("Webhook sent for session %s", session.session_id)
                        
        except ImportError:
            logger.warning("aiohttp not available, skipping webhook")
        except Exception as e:
            logger.warning("Webhook error for session %s: %s", session.session_id, e)
    
    # ========== 统计 ==========
    
    def get_stats(self) -> dict:
        """获取编排器详细统计"""
        active_sessions = sum(
            1 for s in self._sessions.values()
            if s.status == SessionStatus.RUNNING
        )
        
        queued_sessions = sum(
            1 for s in self._sessions.values()
            if s.status == SessionStatus.QUEUED
        )
        
        # 按状态统计会话
        sessions_by_status = {}
        for status in SessionStatus:
            count = sum(1 for s in self._sessions.values() if s.status == status)
            if count > 0:
                sessions_by_status[status.value] = count
        
        # 按优先级统计
        sessions_by_priority = {}
        for priority in Priority:
            count = sum(1 for s in self._sessions.values() if s.priority == priority)
            if count > 0:
                sessions_by_priority[priority.name] = count
        
        # 图统计
        graph_stats = {}
        for reg in self._graphs.values():
            stats = {
                "execution_count": reg.execution_count,
                "success_count": reg.success_count,
                "error_count": reg.error_count,
                "timeout_count": reg.timeout_count,
                "success_rate": reg.get_success_rate(),
                "avg_duration": reg.get_avg_duration()
            }
            if reg.monitored_graph:
                stats["monitored"] = reg.monitored_graph.get_stats()
            graph_stats[reg.name] = stats
        
        # 计算平均执行时间
        avg_duration = 0.0
        if self._stats["total_success"] > 0:
            avg_duration = self._stats["total_duration"] / self._stats["total_success"]
        
        return {
            "orchestrator": {
                "status": "running" if self._started else "stopped",
                "total_graphs": len(self._graphs),
                "total_sessions": len(self._sessions),
                "active_sessions": active_sessions,
                "queued_sessions": queued_sessions,
                "running_tasks": len(self._running_tasks),
                "queue_depth": len(self._priority_queue),
                "capacity_used": len(self._sessions) / self.max_concurrent_sessions
            },
            "executions": {
                "total": self._stats["total_executions"],
                "success": self._stats["total_success"],
                "errors": self._stats["total_errors"],
                "timeouts": self._stats["total_timeouts"],
                "retries": self._stats["total_retries"],
                "avg_duration": avg_duration,
                "peak_concurrent": self._stats["peak_concurrent"]
            },
            "sessions_by_status": sessions_by_status,
            "sessions_by_priority": sessions_by_priority,
            "graphs": graph_stats
        }
    
    def get_graph_stats(self, graph_id: str) -> Optional[dict]:
        """获取单个图的统计"""
        reg = self._graphs.get(graph_id)
        if not reg:
            return None
        
        stats = {
            "graph_id": reg.graph_id,
            "name": reg.name,
            "type": reg.graph_type.value,
            "version": reg.version,
            "execution_count": reg.execution_count,
            "success_count": reg.success_count,
            "error_count": reg.error_count,
            "timeout_count": reg.timeout_count,
            "success_rate": reg.get_success_rate(),
            "avg_duration": reg.get_avg_duration(),
            "rate_limit": reg.rate_limit
        }
        
        if reg.monitored_graph:
            stats["monitored"] = reg.monitored_graph.get_stats()
        
        return stats
    
    def reset_stats(self):
        """重置统计"""
        self._stats = {
            "total_executions": 0,
            "total_success": 0,
            "total_errors": 0,
            "total_timeouts": 0,
            "total_retries": 0,
            "total_duration": 0.0,
            "queue_depth": 0,
            "peak_concurrent": 0
        }
        
        for reg in self._graphs.values():
            reg.execution_count = 0
            reg.success_count = 0
            reg.error_count = 0
            reg.timeout_count = 0
            reg.total_duration = 0.0
        
        logger.info("Statistics reset")
    
    def health_check(self) -> dict:
        """健康检查"""
        active_sessions = sum(
            1 for s in self._sessions.values()
            if s.status == SessionStatus.RUNNING
        )
        
        # 检查健康状态
        is_healthy = True
        issues = []
        
        if not self._started:
            is_healthy = False
            issues.append("Orchestrator not started")
        
        if len(self._sessions) >= self.max_concurrent_sessions:
            issues.append("Session capacity reached")
        
        if len(self._priority_queue) >= self._max_queue_size * 0.9:
            issues.append("Queue nearly full")
        
        # 检查图健康
        for reg in self._graphs.values():
            if reg.execution_count > 10 and reg.get_success_rate() < 0.5:
                issues.append(f"Graph {reg.name} has low success rate")
        
        status = "healthy"
        if issues:
            status = "degraded" if is_healthy else "unhealthy"
        
        return {
            "status": status,
            "is_running": self._started,
            "graphs_registered": len(self._graphs),
            "sessions_active": active_sessions,
            "sessions_queued": len(self._priority_queue),
            "capacity_remaining": self.max_concurrent_sessions - len(self._sessions),
            "queue_capacity_remaining": self._max_queue_size - len(self._priority_queue),
            "issues": issues,
            "timestamp": datetime.now().isoformat()
        }


# ========== 全局实例 ==========

_orchestrator: Optional[LangGraphOrchestrator] = None


def get_orchestrator() -> LangGraphOrchestrator:
    """获取编排器单例"""
    global _orchestrator  # pylint: disable=global-statement
    if _orchestrator is None:
        _orchestrator = LangGraphOrchestrator()
    return _orchestrator


async def init_orchestrator(**kwargs) -> LangGraphOrchestrator:
    """初始化编排器"""
    global _orchestrator  # pylint: disable=global-statement
    _orchestrator = LangGraphOrchestrator(**kwargs)
    await _orchestrator.start()
    return _orchestrator


async def shutdown_orchestrator():
    """关闭编排器"""
    global _orchestrator  # pylint: disable=global-statement
    if _orchestrator:
        await _orchestrator.stop()
        _orchestrator = None
