"""
MCP 服务器的 LangGraph 方法处理器

扩展现有 MCPServer，添加 LangGraph 相关方法：
- langgraph/invoke: 同步调用 LangGraph
- langgraph/stream: 流式调用
- langgraph/graphs: 列出可用图
- langgraph/state: 获取会话状态
- langgraph/resume: 恢复中断执行
- langgraph/build: 从工作流构建图

生产级特性：
- 监控与链路追踪集成
- 审计日志
- RBAC 权限控制
- 输入验证和安全护栏
- 超时控制和并发限制
- 错误处理和响应格式化
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Callable, Dict, Optional

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

@dataclass
class LangGraphHandlerConfig:
    """LangGraph 处理器配置"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_input_validation: bool = True
    
    # 性能
    default_timeout: float = 300.0  # 默认超时时间（秒）
    max_timeout: float = 3600.0  # 最大超时时间（秒）
    max_concurrent_invokes: int = 10  # 最大并发调用数
    max_concurrent_per_thread: int = 1  # 每线程最大并发
    
    # 缓存
    enable_graph_cache: bool = True
    graph_cache_ttl: int = 3600  # 图缓存 TTL（秒）
    
    # 重试
    enable_retry: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0


class HandlerErrorCode(str, Enum):
    """处理器错误码"""
    SUCCESS = "success"
    VALIDATION_ERROR = "validation_error"
    PERMISSION_DENIED = "permission_denied"
    NOT_FOUND = "not_found"
    TIMEOUT = "timeout"
    INTERNAL_ERROR = "internal_error"
    RATE_LIMITED = "rate_limited"
    INVALID_STATE = "invalid_state"


@dataclass
class HandlerResult:
    """处理器结果"""
    status: str = "success"
    code: HandlerErrorCode = HandlerErrorCode.SUCCESS
    result: Optional[Any] = None
    error: Optional[str] = None
    trace_id: Optional[str] = None
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        data = {
            "status": self.status,
            "code": self.code.value
        }
        if self.result is not None:
            data["result"] = self.result
        if self.error:
            data["error"] = self.error
        if self.trace_id:
            data["trace_id"] = self.trace_id
        if self.duration_ms > 0:
            data["duration_ms"] = round(self.duration_ms, 2)
        if self.metadata:
            data["metadata"] = self.metadata
        return data
    
    @classmethod
    def create_success(cls, result: Any, **kwargs) -> "HandlerResult":
        """创建成功结果"""
        return cls(status="success", code=HandlerErrorCode.SUCCESS, result=result, **kwargs)
    
    @classmethod
    def create_error(cls, error: str, code: HandlerErrorCode = HandlerErrorCode.INTERNAL_ERROR, **kwargs) -> "HandlerResult":
        """创建错误结果"""
        return cls(status="error", code=code, error=error, **kwargs)


# ========== 监控和安全工具 ==========

def _get_monitoring():
    """获取监控管理器"""
    try:
        from common.monitoring import get_monitoring
        return get_monitoring()
    except ImportError:
        return None


def _get_guardrails():
    """获取安全护栏"""
    try:
        from common.guardrails import get_guardrails
        return get_guardrails()
    except ImportError:
        return None


def _get_rbac():
    """获取 RBAC 系统"""
    try:
        from common.rbac import get_rbac
        return get_rbac()
    except ImportError:
        return None


async def _check_permission(
    user_id: Optional[str],
    resource_type: str,
    action: str,
    resource_id: str = "*"
) -> bool:
    """检查权限"""
    if not user_id:
        return True  # 未提供用户ID时跳过权限检查
    
    rbac = _get_rbac()
    if not rbac:
        return True  # RBAC 不可用时跳过
    
    try:
        from common.rbac import ResourceType, PermissionType
        
        # 转换资源类型
        res_type = ResourceType.from_string(resource_type) if hasattr(ResourceType, 'from_string') else ResourceType.WORKFLOW
        perm_type = PermissionType.from_string(action) if hasattr(PermissionType, 'from_string') else PermissionType.EXECUTE
        
        decision = await rbac.check_permission(
            user_id=user_id,
            resource_type=res_type,
            action=perm_type,
            resource_id=resource_id
        )
        return decision.allowed
    except Exception as e:
        logger.warning("Permission check failed: %s", e)
        return True  # 权限检查失败时默认允许


async def _validate_input(content: str, content_type: str = "text") -> tuple[bool, Optional[str]]:
    """验证输入"""
    guardrails = _get_guardrails()
    if not guardrails:
        return True, None
    
    try:
        from common.guardrails import ContentType
        
        ct = ContentType.TEXT
        if content_type == "prompt":
            ct = ContentType.PROMPT
        elif content_type == "code":
            ct = ContentType.CODE
        
        result = await guardrails.check_input(content, ct)
        if not result.passed:
            return False, f"Input validation failed: {result.risk_level.value}"
        return True, None
    except Exception as e:
        logger.warning("Input validation failed: %s", e)
        return True, None  # 验证失败时默认通过


class LangGraphHandlers:
    """
    LangGraph 方法处理器
    
    添加到 MCPServer._handlers 的扩展方法
    
    生产级特性：
    - 监控与链路追踪
    - 审计日志
    - 权限控制
    - 输入验证
    - 超时控制
    - 并发限制
    """
    
    def __init__(
        self,
        checkpointer: Optional[Any] = None,
        config: Optional[LangGraphHandlerConfig] = None
    ):
        """
        初始化处理器
        
        Args:
            checkpointer: LangGraph 检查点存储器
            config: 处理器配置
        """
        self._checkpointer = checkpointer
        self._config = config or LangGraphHandlerConfig()
        self._builder = None
        self._compiled_graphs: Dict[str, Any] = {}
        self._active_threads: Dict[str, dict] = {}
        self._graph_cache_times: Dict[str, datetime] = {}
        
        # 并发控制
        self._invoke_semaphore = asyncio.Semaphore(self._config.max_concurrent_invokes)
        self._thread_locks: Dict[str, asyncio.Lock] = {}
        
        # 统计
        self._stats = {
            "total_invokes": 0,
            "successful_invokes": 0,
            "failed_invokes": 0,
            "total_streams": 0,
            "total_builds": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "timeouts": 0,
            "permission_denied": 0
        }
        
        # 监控
        self._monitoring = _get_monitoring()
        
        logger.info("LangGraphHandlers initialized with config: %s", self._config)
    
    def _get_builder(self):
        """获取图构建器"""
        if self._builder is None:
            from agent.langgraph.builder import LangGraphBuilder
            
            if self._checkpointer is None:
                from agent.langgraph.checkpointer import create_simple_checkpointer
                self._checkpointer = create_simple_checkpointer()
            
            self._builder = LangGraphBuilder(checkpointer=self._checkpointer)
        
        return self._builder
    
    def get_handlers(self) -> Dict[str, Callable]:
        """
        返回处理器映射
        
        Returns:
            方法名到处理函数的映射
        """
        return {
            "langgraph/invoke": self.handle_invoke,
            "langgraph/stream": self.handle_stream,
            "langgraph/graphs": self.handle_list_graphs,
            "langgraph/state": self.handle_get_state,
            "langgraph/resume": self.handle_resume,
            "langgraph/build": self.handle_build_graph,
            "langgraph/stats": self.handle_stats,
            "langgraph/clear_thread": self.handle_clear_thread,
            "langgraph/clear_cache": self.handle_clear_cache,
        }
    
    async def handle_stats(self, params: dict) -> dict:
        """
        获取统计信息
        
        请求参数:
        - user_id: 用户ID（用于权限检查）
        
        Returns:
            统计信息
        """
        user_id = params.get("user_id")
        
        # 权限检查（需要管理权限）
        if self._config.enable_rbac and user_id:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="workflow",
                action="admin",
                resource_id="*"
            )
            if not has_perm:
                return HandlerResult.create_error(
                    error="Permission denied: admin access required",
                    code=HandlerErrorCode.PERMISSION_DENIED
                ).to_dict()
        
        return HandlerResult.create_success(result=self.get_stats()).to_dict()
    
    async def handle_clear_thread(self, params: dict) -> dict:
        """
        清除线程数据
        
        请求参数:
        - thread_id: 线程ID
        - user_id: 用户ID（用于权限检查）
        
        Returns:
            清除结果
        """
        thread_id = params.get("thread_id")
        user_id = params.get("user_id")
        
        if not thread_id:
            return HandlerResult.create_error(
                error="thread_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR
            ).to_dict()
        
        # 权限检查
        if self._config.enable_rbac and user_id:
            thread_info = self._active_threads.get(thread_id)
            if thread_info:
                thread_user = thread_info.get("user_id")
                if thread_user and thread_user != user_id:
                    has_perm = await _check_permission(
                        user_id=user_id,
                        resource_type="workflow",
                        action="admin",
                        resource_id="*"
                    )
                    if not has_perm:
                        return HandlerResult.create_error(
                            error="Permission denied: not thread owner",
                            code=HandlerErrorCode.PERMISSION_DENIED
                        ).to_dict()
        
        success = self.clear_thread(thread_id)
        
        if success:
            return HandlerResult.create_success(
                result={"cleared": True, "thread_id": thread_id}
            ).to_dict()
        else:
            return HandlerResult.create_error(
                error="Thread not found",
                code=HandlerErrorCode.NOT_FOUND
            ).to_dict()
    
    async def handle_clear_cache(self, params: dict) -> dict:
        """
        清除图缓存
        
        请求参数:
        - graph_name: 图名称（可选，不提供则清除所有）
        - user_id: 用户ID（用于权限检查）
        
        Returns:
            清除结果
        """
        graph_name = params.get("graph_name")
        user_id = params.get("user_id")
        
        # 权限检查（需要管理权限）
        if self._config.enable_rbac and user_id:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="workflow",
                action="admin",
                resource_id=graph_name or "*"
            )
            if not has_perm:
                return HandlerResult.create_error(
                    error="Permission denied: admin access required",
                    code=HandlerErrorCode.PERMISSION_DENIED
                ).to_dict()
        
        count = self.clear_graph_cache(graph_name)
        
        return HandlerResult.create_success(
            result={"cleared_count": count, "graph_name": graph_name}
        ).to_dict()
    
    async def _check_permission_wrapper(
        self, 
        user_id: Optional[str], 
        graph_name: str, 
        trace_id: str
    ) -> Optional[dict]:
        """Wrapper for permission check"""
        if self._config.enable_rbac:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="workflow",
                action="execute",
                resource_id=graph_name
            )
            if not has_perm:
                self._stats["permission_denied"] += 1
                return HandlerResult.create_error(
                    error=f"Permission denied for graph: {graph_name}",
                    code=HandlerErrorCode.PERMISSION_DENIED,
                    trace_id=trace_id
                ).to_dict()
        return None

    async def _validate_input_wrapper(
        self, 
        input_state: dict, 
        trace_id: str
    ) -> Optional[dict]:
        """Wrapper for input validation"""
        if self._config.enable_input_validation:
            input_text = input_state.get("input") or input_state.get("message") or ""
            if input_text:
                is_valid, validation_error = await _validate_input(input_text, "prompt")
                if not is_valid:
                    return HandlerResult.create_error(
                        error=validation_error or "Input validation failed",
                        code=HandlerErrorCode.VALIDATION_ERROR,
                        trace_id=trace_id
                    ).to_dict()
        return None

    async def _execute_graph(
        self,
        graph_name: str,
        config: dict,
        input_state: dict,
        thread_id: Optional[str],
        timeout: float,
        user_id: Optional[str],
        tenant_id: str,
        trace_id: str,
        start_time: float
    ) -> dict:
        """Execute the graph with timeout and locking"""
        # 获取线程锁（确保同一线程不会并发执行）
        if thread_id:
            if thread_id not in self._thread_locks:
                self._thread_locks[thread_id] = asyncio.Lock()
            thread_lock = self._thread_locks[thread_id]
        else:
            thread_lock = asyncio.Lock()  # 临时锁
        
        # 并发控制
        async with self._invoke_semaphore:
            async with thread_lock:
                # 获取或创建图
                graph = self._get_or_create_graph(graph_name, config)
                
                # 构建执行配置
                run_config = {}
                if thread_id:
                    run_config["configurable"] = {"thread_id": thread_id}
                
                # 规范化输入
                normalized_input = self._normalize_input(input_state)
                
                # 带超时执行图
                try:
                    result = await asyncio.wait_for(
                        graph.ainvoke(normalized_input, run_config),
                        timeout=timeout
                    )
                except asyncio.TimeoutError:
                    self._stats["timeouts"] += 1
                    return HandlerResult.create_error(
                        error=f"Execution timed out after {timeout}s",
                        code=HandlerErrorCode.TIMEOUT,
                        trace_id=trace_id,
                        duration_ms=(time.time() - start_time) * 1000
                    ).to_dict()
                
                # 记录活跃线程
                if thread_id:
                    self._active_threads[thread_id] = {
                        "graph_name": graph_name,
                        "last_state": result,
                        "updated_at": datetime.now().isoformat(),
                        "user_id": user_id,
                        "tenant_id": tenant_id
                    }
                
                return result

    async def _handle_success(
        self,
        result: Any,
        graph_name: str,
        thread_id: Optional[str],
        tenant_id: str,
        user_id: Optional[str],
        trace_id: str,
        start_time: float
    ) -> dict:
        """Handle successful execution"""
        duration_ms = (time.time() - start_time) * 1000
        self._stats["successful_invokes"] += 1
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.histogram_observe(
                "langgraph_invoke_duration_seconds",
                duration_ms / 1000,
                {"graph_name": graph_name, "status": "success"}
            )
            await self._monitoring.metrics.counter_inc(
                "langgraph_invoke_total",
                1,
                {"graph_name": graph_name, "status": "success"}
            )
        
        # 审计日志
        if self._monitoring and self._config.enable_audit:
            await self._monitoring.audit.log(
                action="langgraph.invoke",
                user_id=user_id or "anonymous",
                resource_type="langgraph",
                resource_id=graph_name,
                success=True,
                details={
                    "thread_id": thread_id,
                    "duration_ms": duration_ms,
                    "tenant_id": tenant_id
                }
            )
        
        return HandlerResult.create_success(
            result=self._normalize_output(result),
            trace_id=trace_id,
            duration_ms=duration_ms,
            metadata={"thread_id": thread_id, "graph_name": graph_name}
        ).to_dict()

    async def _handle_failure(
        self,
        error: Exception,
        graph_name: str,
        thread_id: Optional[str],
        tenant_id: str,
        user_id: Optional[str],
        trace_id: str,
        start_time: float
    ) -> dict:
        """Handle failed execution"""
        self._stats["failed_invokes"] += 1
        duration_ms = (time.time() - start_time) * 1000
        
        logger.error("LangGraph invoke error: %s", error, exc_info=True)
        
        # 记录错误指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "langgraph_invoke_total",
                1,
                {"graph_name": graph_name, "status": "error"}
            )
        
        # 审计日志
        if self._monitoring and self._config.enable_audit:
            await self._monitoring.audit.log(
                action="langgraph.invoke",
                user_id=user_id or "anonymous",
                resource_type="langgraph",
                resource_id=graph_name,
                success=False,
                details={
                    "thread_id": thread_id,
                    "error": str(error),
                    "tenant_id": tenant_id
                }
            )
        
        return HandlerResult.create_error(
            error=str(error),
            code=HandlerErrorCode.INTERNAL_ERROR,
            trace_id=trace_id,
            duration_ms=duration_ms
        ).to_dict()

    async def handle_invoke(self, params: dict) -> dict:
        """
        调用 LangGraph
        
        请求参数:
        - graph_name: 图名称 (react/plan_execute/supervisor/reflection/custom)
        - input: 输入状态
        - thread_id: 线程ID（用于会话持久化）
        - config: 额外配置
        - timeout: 超时时间（秒）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        
        Returns:
            执行结果
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"lg-{int(time.time() * 1000)}"
        
        graph_name = params.get("graph_name", "react")
        input_state = params.get("input", {})
        thread_id = params.get("thread_id")
        config = params.get("config", {})
        timeout = min(
            params.get("timeout", self._config.default_timeout),
            self._config.max_timeout
        )
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        
        self._stats["total_invokes"] += 1
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"langgraph.invoke.{graph_name}",
                trace_id=trace_id,
                tags={
                    "graph_name": graph_name,
                    "thread_id": thread_id or "",
                    "tenant_id": tenant_id
                }
            )
        
        try:
            # 权限检查
            perm_error = await self._check_permission_wrapper(user_id, graph_name, trace_id)
            if perm_error:
                return perm_error
            
            # 输入验证
            validation_error = await self._validate_input_wrapper(input_state, trace_id)
            if validation_error:
                return validation_error
            
            # 执行图
            result = await self._execute_graph(
                graph_name, config, input_state, thread_id, timeout, user_id, tenant_id, trace_id, start_time
            )
            
            # 检查是否是错误结果 (超时等)
            if isinstance(result, dict) and result.get("status") == "error":
                return result
            
            return await self._handle_success(
                result, graph_name, thread_id, tenant_id, user_id, trace_id, start_time
            )
            
        except Exception as e:
            return await self._handle_failure(
                e, graph_name, thread_id, tenant_id, user_id, trace_id, start_time
            )
            
        finally:
            # 完成追踪
            if span:
                span.finish()
    
    async def handle_stream(self, params: dict) -> AsyncIterator[dict]:
        """
        流式调用 LangGraph
        
        请求参数:
        - graph_name: 图名称
        - input: 输入状态
        - thread_id: 线程ID
        - config: 额外配置
        - timeout: 超时时间（秒）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        
        Yields:
            流式事件
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"lg-stream-{int(time.time() * 1000)}"
        
        graph_name = params.get("graph_name", "react")
        input_state = params.get("input", {})
        thread_id = params.get("thread_id")
        config = params.get("config", {})
        timeout = min(
            params.get("timeout", self._config.default_timeout),
            self._config.max_timeout
        )
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        
        self._stats["total_streams"] += 1
        event_count = 0
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"langgraph.stream.{graph_name}",
                trace_id=trace_id,
                tags={
                    "graph_name": graph_name,
                    "thread_id": thread_id or "",
                    "tenant_id": tenant_id
                }
            )
        
        try:
            # 权限检查
            if self._config.enable_rbac:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="execute",
                    resource_id=graph_name
                )
                if not has_perm:
                    self._stats["permission_denied"] += 1
                    yield {
                        "event": "error",
                        "error": f"Permission denied for graph: {graph_name}",
                        "code": HandlerErrorCode.PERMISSION_DENIED.value,
                        "trace_id": trace_id
                    }
                    return
            
            # 输入验证
            if self._config.enable_input_validation:
                input_text = input_state.get("input") or input_state.get("message") or ""
                if input_text:
                    is_valid, validation_error = await _validate_input(input_text, "prompt")
                    if not is_valid:
                        yield {
                            "event": "error",
                            "error": validation_error or "Input validation failed",
                            "code": HandlerErrorCode.VALIDATION_ERROR.value,
                            "trace_id": trace_id
                        }
                        return
            
            # 发送开始事件
            yield {
                "event": "start",
                "trace_id": trace_id,
                "graph_name": graph_name,
                "thread_id": thread_id,
                "timestamp": datetime.now().isoformat()
            }
            
            # 并发控制
            async with self._invoke_semaphore:
                graph = self._get_or_create_graph(graph_name, config)
                
                run_config = {}
                if thread_id:
                    run_config["configurable"] = {"thread_id": thread_id}
                
                normalized_input = self._normalize_input(input_state)
                
                # 创建超时任务
                async def stream_with_timeout():
                    async for event in graph.astream_events(
                        normalized_input,
                        run_config,
                        version="v2"
                    ):
                        yield event
                
                try:
                    # 使用 asyncio.timeout 进行超时控制（Python 3.11+）
                    # 对于较旧版本，使用手动超时检查
                    deadline = time.time() + timeout
                    
                    async for event in stream_with_timeout():
                        # 检查超时
                        if time.time() > deadline:
                            self._stats["timeouts"] += 1
                            yield {
                                "event": "error",
                                "error": f"Stream timed out after {timeout}s",
                                "code": HandlerErrorCode.TIMEOUT.value,
                                "trace_id": trace_id
                            }
                            return
                        
                        event_count += 1
                        yield {
                            "event": event.get("event", ""),
                            "name": event.get("name", ""),
                            "data": event.get("data"),
                            "run_id": event.get("run_id"),
                            "trace_id": trace_id,
                            "sequence": event_count
                        }
                        
                except asyncio.CancelledError:
                    yield {
                        "event": "cancelled",
                        "trace_id": trace_id
                    }
                    raise
            
            # 发送完成事件
            duration_ms = (time.time() - start_time) * 1000
            yield {
                "event": "end",
                "trace_id": trace_id,
                "event_count": event_count,
                "duration_ms": round(duration_ms, 2),
                "timestamp": datetime.now().isoformat()
            }
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "langgraph_stream_duration_seconds",
                    duration_ms / 1000,
                    {"graph_name": graph_name, "status": "success"}
                )
                await self._monitoring.metrics.counter_inc(
                    "langgraph_stream_events_total",
                    event_count,
                    {"graph_name": graph_name}
                )
                
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error("LangGraph stream error: %s", e, exc_info=True)
            
            # 记录错误指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "langgraph_stream_errors_total",
                    1,
                    {"graph_name": graph_name}
                )
            
            yield {
                "event": "error",
                "error": str(e),
                "code": HandlerErrorCode.INTERNAL_ERROR.value,
                "trace_id": trace_id,
                "duration_ms": round(duration_ms, 2)
            }
            
        finally:
            # 完成追踪
            if span:
                span.add_tag("event_count", str(event_count))
                span.finish()
    
    async def handle_list_graphs(self, params: dict) -> dict:
        """
        列出可用图
        
        请求参数:
        - user_id: 用户ID（用于过滤可访问的图）
        - include_stats: 是否包含统计信息
        
        Returns:
            可用图列表
        """
        user_id = params.get("user_id")
        include_stats = params.get("include_stats", False)
        
        builtin_graphs = [
            {
                "name": "react",
                "description": "ReAct 循环 - 思考-行动-观察循环，基于现有 AgentCore",
                "type": "builtin",
                "features": ["tool_calling", "memory", "streaming"],
                "version": "1.0.0",
                "status": "stable"
            },
            {
                "name": "plan_execute",
                "description": "Plan-and-Execute - 先规划再执行，基于现有 Planner",
                "type": "builtin",
                "features": ["planning", "replanning", "step_execution"],
                "version": "1.0.0",
                "status": "stable"
            },
            {
                "name": "supervisor",
                "description": "Supervisor 多智能体 - 监督者协调工作者，基于现有 MultiAgent",
                "type": "builtin",
                "features": ["multi_agent", "task_delegation", "collaboration"],
                "version": "1.0.0",
                "status": "stable"
            },
            {
                "name": "reflection",
                "description": "反思智能体 - 生成-批判-修订循环",
                "type": "builtin",
                "features": ["self_critique", "iterative_improvement"],
                "version": "1.0.0",
                "status": "stable"
            },
            {
                "name": "tree_of_thought",
                "description": "思维树 - 多路径探索搜索最优解",
                "type": "builtin",
                "features": ["multi_path", "beam_search", "evaluation"],
                "version": "1.0.0",
                "status": "experimental"
            },
            {
                "name": "lats",
                "description": "语言智能体树搜索 - MCTS驱动的智能体",
                "type": "builtin",
                "features": ["mcts", "reflection", "reward_driven"],
                "version": "1.0.0",
                "status": "experimental"
            },
            {
                "name": "self_discover",
                "description": "自我发现智能体 - 动态发现推理能力",
                "type": "builtin",
                "features": ["meta_learning", "capability_discovery"],
                "version": "1.0.0",
                "status": "experimental"
            },
        ]
        
        # 过滤用户可访问的图
        accessible_graphs = []
        for graph in builtin_graphs:
            if self._config.enable_rbac and user_id:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="read",
                    resource_id=graph["name"]
                )
                if not has_perm:
                    continue
            accessible_graphs.append(graph)
        
        # 添加自定义图
        custom_graphs = []
        for name in self._compiled_graphs.keys():
            if name not in ["react", "plan_execute", "supervisor", "reflection", "tree_of_thought", "lats", "self_discover"]:
                # 检查权限
                if self._config.enable_rbac and user_id:
                    has_perm = await _check_permission(
                        user_id=user_id,
                        resource_type="workflow",
                        action="read",
                        resource_id=name
                    )
                    if not has_perm:
                        continue
                
                cache_time = self._graph_cache_times.get(name)
                custom_graphs.append({
                    "name": name,
                    "description": f"Custom graph: {name}",
                    "type": "custom",
                    "cached_at": cache_time.isoformat() if cache_time else None
                })
        
        result = {
            "graphs": accessible_graphs + custom_graphs,
            "total": len(accessible_graphs) + len(custom_graphs),
            "builtin_count": len(accessible_graphs),
            "custom_count": len(custom_graphs)
        }
        
        # 添加统计信息
        if include_stats:
            result["stats"] = {
                "total_invokes": self._stats["total_invokes"],
                "successful_invokes": self._stats["successful_invokes"],
                "failed_invokes": self._stats["failed_invokes"],
                "active_threads": len(self._active_threads),
                "cached_graphs": len(self._compiled_graphs)
            }
        
        return result
    
    async def handle_get_state(self, params: dict) -> dict:
        """
        获取会话状态
        
        请求参数:
        - thread_id: 线程ID
        - graph_name: 图名称（可选）
        - user_id: 用户ID（用于权限检查）
        
        Returns:
            会话状态
        """
        trace_id = params.get("trace_id") or f"lg-state-{int(time.time() * 1000)}"
        thread_id = params.get("thread_id")
        graph_name = params.get("graph_name")
        user_id = params.get("user_id")
        
        if not thread_id:
            return HandlerResult.create_error(
                error="thread_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        try:
            # 从活跃线程获取
            thread_info = None
            if thread_id in self._active_threads:
                thread_info = self._active_threads[thread_id]
                if not graph_name:
                    graph_name = thread_info.get("graph_name", "react")
                
                # 权限检查：验证用户是否有权访问此线程
                if self._config.enable_rbac and user_id:
                    thread_user = thread_info.get("user_id")
                    # thread_tenant can be used for tenant-level permission checks
                    
                    # 检查是否是线程所有者或有管理权限
                    if thread_user and thread_user != user_id:
                        has_perm = await _check_permission(
                            user_id=user_id,
                            resource_type="workflow",
                            action="admin",
                            resource_id=graph_name or "react"
                        )
                        if not has_perm:
                            self._stats["permission_denied"] += 1
                            return HandlerResult.create_error(
                                error="Permission denied: not thread owner",
                                code=HandlerErrorCode.PERMISSION_DENIED,
                                trace_id=trace_id
                            ).to_dict()
            
            if not graph_name:
                graph_name = "react"
            
            graph = self._get_or_create_graph(graph_name, {})
            
            # 获取图状态
            state = await graph.aget_state(
                {"configurable": {"thread_id": thread_id}}
            )
            
            if state:
                result_data = {
                    "state": self._normalize_output(state.values) if state.values else None,
                    "next": list(state.next) if state.next else [],
                    "thread_id": thread_id,
                    "graph_name": graph_name
                }
                
                # 添加线程元信息
                if thread_info:
                    result_data["thread_info"] = {
                        "updated_at": thread_info.get("updated_at"),
                        "tenant_id": thread_info.get("tenant_id")
                    }
                
                return HandlerResult.create_success(
                    result=result_data,
                    trace_id=trace_id
                ).to_dict()
            else:
                return HandlerResult.create_error(
                    error="No state found for this thread",
                    code=HandlerErrorCode.NOT_FOUND,
                    trace_id=trace_id,
                    metadata={"thread_id": thread_id}
                ).to_dict()
                
        except Exception as e:
            logger.error("Get state error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id,
                metadata={"thread_id": thread_id}
            ).to_dict()
    
    async def handle_resume(self, params: dict) -> dict:
        """
        恢复中断的执行
        
        用于人机协作场景，在审批或反馈后继续执行
        
        请求参数:
        - thread_id: 线程ID
        - input: 恢复时的输入/反馈
        - graph_name: 图名称（可选）
        - timeout: 超时时间（秒）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        
        Returns:
            执行结果
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"lg-resume-{int(time.time() * 1000)}"
        
        thread_id = params.get("thread_id")
        input_update = params.get("input", {})
        graph_name = params.get("graph_name")
        timeout = min(
            params.get("timeout", self._config.default_timeout),
            self._config.max_timeout
        )
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        
        if not thread_id:
            return HandlerResult.create_error(
                error="thread_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="langgraph.resume",
                trace_id=trace_id,
                tags={
                    "thread_id": thread_id,
                    "tenant_id": tenant_id
                }
            )
        
        try:
            # 从活跃线程获取图名称和验证权限
            thread_info = None
            if thread_id in self._active_threads:
                thread_info = self._active_threads[thread_id]
                if not graph_name:
                    graph_name = thread_info.get("graph_name", "react")
                
                # 权限检查
                if self._config.enable_rbac and user_id:
                    thread_user = thread_info.get("user_id")
                    if thread_user and thread_user != user_id:
                        has_perm = await _check_permission(
                            user_id=user_id,
                            resource_type="workflow",
                            action="execute",
                            resource_id=graph_name or "react"
                        )
                        if not has_perm:
                            self._stats["permission_denied"] += 1
                            return HandlerResult.create_error(
                                error="Permission denied: not thread owner",
                                code=HandlerErrorCode.PERMISSION_DENIED,
                                trace_id=trace_id
                            ).to_dict()
            
            if not graph_name:
                graph_name = "react"
            
            # 输入验证
            if self._config.enable_input_validation and input_update:
                input_text = input_update.get("input") or input_update.get("message") or ""
                if input_text:
                    is_valid, validation_error = await _validate_input(input_text, "prompt")
                    if not is_valid:
                        return HandlerResult.create_error(
                            error=validation_error or "Input validation failed",
                            code=HandlerErrorCode.VALIDATION_ERROR,
                            trace_id=trace_id
                        ).to_dict()
            
            # 获取线程锁
            if thread_id not in self._thread_locks:
                self._thread_locks[thread_id] = asyncio.Lock()
            thread_lock = self._thread_locks[thread_id]
            
            # 并发控制
            async with self._invoke_semaphore:
                async with thread_lock:
                    graph = self._get_or_create_graph(graph_name, {})
                    
                    # 规范化输入
                    normalized_input = self._normalize_input(input_update) if input_update else None
                    
                    # 带超时恢复执行
                    try:
                        result = await asyncio.wait_for(
                            graph.ainvoke(
                                normalized_input,
                                {"configurable": {"thread_id": thread_id}}
                            ),
                            timeout=timeout
                        )
                    except asyncio.TimeoutError:
                        self._stats["timeouts"] += 1
                        return HandlerResult.create_error(
                            error=f"Resume timed out after {timeout}s",
                            code=HandlerErrorCode.TIMEOUT,
                            trace_id=trace_id,
                            duration_ms=(time.time() - start_time) * 1000
                        ).to_dict()
                    
                    # 更新活跃线程
                    self._active_threads[thread_id] = {
                        "graph_name": graph_name,
                        "last_state": result,
                        "updated_at": datetime.now().isoformat(),
                        "user_id": user_id or (thread_info.get("user_id") if thread_info else None),
                        "tenant_id": tenant_id
                    }
            
            duration_ms = (time.time() - start_time) * 1000
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "langgraph_resume_duration_seconds",
                    duration_ms / 1000,
                    {"graph_name": graph_name, "status": "success"}
                )
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="langgraph.resume",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=thread_id,
                    success=True,
                    details={
                        "graph_name": graph_name,
                        "duration_ms": duration_ms,
                        "tenant_id": tenant_id
                    }
                )
            
            return HandlerResult.create_success(
                result=self._normalize_output(result),
                trace_id=trace_id,
                duration_ms=duration_ms,
                metadata={"thread_id": thread_id, "graph_name": graph_name}
            ).to_dict()
            
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error("Resume error: %s", e, exc_info=True)
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="langgraph.resume",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=thread_id,
                    success=False,
                    details={"error": str(e), "tenant_id": tenant_id}
                )
            
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id,
                duration_ms=duration_ms,
                metadata={"thread_id": thread_id}
            ).to_dict()
            
        finally:
            if span:
                span.finish()
    
    async def handle_build_graph(self, params: dict) -> dict:
        """
        从工作流定义构建图
        
        将现有 workflow.yaml 转换为 LangGraph
        
        请求参数:
        - name: 图名称
        - workflow_yaml: 工作流 YAML 定义
        - workflow_dict: 工作流字典定义（与 workflow_yaml 二选一）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        - description: 图描述（可选）
        
        Returns:
            构建结果
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"lg-build-{int(time.time() * 1000)}"
        
        graph_name = params.get("name")
        workflow_yaml = params.get("workflow_yaml")
        workflow_dict = params.get("workflow_dict")
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        description = params.get("description", "")
        
        self._stats["total_builds"] += 1
        
        if not graph_name:
            return HandlerResult.create_error(
                error="name is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        if not workflow_yaml and not workflow_dict:
            return HandlerResult.create_error(
                error="workflow_yaml or workflow_dict is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 验证图名称格式
        import re
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_-]*$', graph_name):
            return HandlerResult.create_error(
                error="Invalid graph name format. Use alphanumeric, underscore, or hyphen.",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="langgraph.build",
                trace_id=trace_id,
                tags={
                    "graph_name": graph_name,
                    "tenant_id": tenant_id
                }
            )
        
        try:
            # 权限检查
            if self._config.enable_rbac:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="create",
                    resource_id=graph_name
                )
                if not has_perm:
                    self._stats["permission_denied"] += 1
                    return HandlerResult.create_error(
                        error=f"Permission denied to create graph: {graph_name}",
                        code=HandlerErrorCode.PERMISSION_DENIED,
                        trace_id=trace_id
                    ).to_dict()
            
            # 输入验证（验证 YAML/Dict 内容）
            if self._config.enable_input_validation and workflow_yaml:
                is_valid, validation_error = await _validate_input(workflow_yaml, "code")
                if not is_valid:
                    return HandlerResult.create_error(
                        error=validation_error or "Workflow YAML validation failed",
                        code=HandlerErrorCode.VALIDATION_ERROR,
                        trace_id=trace_id
                    ).to_dict()
            
            from agent.workflow import WorkflowDefinition
            
            # 解析工作流定义
            if workflow_yaml:
                workflow = WorkflowDefinition.from_yaml(workflow_yaml)
            else:
                workflow = WorkflowDefinition.from_dict(workflow_dict)
            
            # 构建图
            builder = self._get_builder()
            graph = builder.from_workflow(workflow)
            
            # 存储编译后的图
            self._compiled_graphs[graph_name] = graph
            self._graph_cache_times[graph_name] = datetime.now()
            
            duration_ms = (time.time() - start_time) * 1000
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "langgraph_build_total",
                    1,
                    {"status": "success", "tenant_id": tenant_id}
                )
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="langgraph.build",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=graph_name,
                    success=True,
                    details={
                        "workflow_id": workflow.workflow_id,
                        "workflow_name": workflow.name,
                        "steps_count": len(workflow.steps),
                        "duration_ms": duration_ms,
                        "tenant_id": tenant_id
                    }
                )
            
            return HandlerResult.create_success(
                result={
                    "graph_name": graph_name,
                    "workflow_id": workflow.workflow_id,
                    "workflow_name": workflow.name,
                    "steps_count": len(workflow.steps),
                    "description": description
                },
                trace_id=trace_id,
                duration_ms=duration_ms
            ).to_dict()
            
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            logger.error("Build graph error: %s", e, exc_info=True)
            
            # 记录错误指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "langgraph_build_total",
                    1,
                    {"status": "error", "tenant_id": tenant_id}
                )
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="langgraph.build",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=graph_name,
                    success=False,
                    details={"error": str(e), "tenant_id": tenant_id}
                )
            
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id,
                duration_ms=duration_ms
            ).to_dict()
            
        finally:
            if span:
                span.finish()
    
    def _get_or_create_graph(self, name: str, config: dict) -> Any:
        """
        获取或创建图
        
        Args:
            name: 图名称
            config: 配置
        
        Returns:
            编译后的图
        """
        # 检查缓存
        if name in self._compiled_graphs:
            # 检查缓存是否过期
            if self._config.enable_graph_cache:
                cache_time = self._graph_cache_times.get(name)
                if cache_time:
                    age_seconds = (datetime.now() - cache_time).total_seconds()
                    if age_seconds < self._config.graph_cache_ttl:
                        self._stats["cache_hits"] += 1
                        return self._compiled_graphs[name]
                    else:
                        # 缓存过期，删除
                        del self._compiled_graphs[name]
                        del self._graph_cache_times[name]
                        self._stats["cache_misses"] += 1
                else:
                    self._stats["cache_hits"] += 1
                    return self._compiled_graphs[name]
            else:
                return self._compiled_graphs[name]
        
        self._stats["cache_misses"] += 1
        builder = self._get_builder()
        
        # 内置图
        if name == "react":
            graph = builder.build_react_graph(
                max_iterations=config.get("max_iterations", 10),
                enable_memory=config.get("enable_memory", True)
            )
        elif name == "plan_execute":
            from agent.planner import PlanningStrategy
            strategy = PlanningStrategy(config.get("strategy", "plan_execute"))
            graph = builder.build_plan_execute_graph(strategy=strategy)
        elif name == "supervisor":
            workers = config.get("workers", ["researcher", "coder", "reviewer"])
            graph = builder.build_supervisor_graph(workers=workers)
        elif name == "reflection":
            max_revisions = config.get("max_revisions", 3)
            graph = builder.build_reflection_graph(max_revisions=max_revisions)
        elif name == "tree_of_thought":
            from agent.langgraph.patterns import TreeOfThoughtPattern
            pattern = TreeOfThoughtPattern(
                branching_factor=config.get("branching_factor", 3),
                max_depth=config.get("max_depth", 4),
                beam_width=config.get("beam_width", 2)
            )
            graph = pattern.build(checkpointer=self._checkpointer)
        elif name == "lats":
            from agent.langgraph.patterns import LATSPattern
            pattern = LATSPattern(
                max_iterations=config.get("max_iterations", 10)
            )
            graph = pattern.build(checkpointer=self._checkpointer)
        elif name == "self_discover":
            from agent.langgraph.patterns import SelfDiscoverPattern
            pattern = SelfDiscoverPattern(
                max_modules=config.get("max_modules", 5)
            )
            graph = pattern.build(checkpointer=self._checkpointer)
        else:
            raise ValueError(f"Unknown graph: {name}")
        
        # 缓存
        self._compiled_graphs[name] = graph
        self._graph_cache_times[name] = datetime.now()
        return graph
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "total_invokes": self._stats["total_invokes"],
            "successful_invokes": self._stats["successful_invokes"],
            "failed_invokes": self._stats["failed_invokes"],
            "total_streams": self._stats["total_streams"],
            "total_builds": self._stats["total_builds"],
            "cache_hits": self._stats["cache_hits"],
            "cache_misses": self._stats["cache_misses"],
            "timeouts": self._stats["timeouts"],
            "permission_denied": self._stats["permission_denied"],
            "active_threads": len(self._active_threads),
            "cached_graphs": len(self._compiled_graphs),
            "success_rate": (
                self._stats["successful_invokes"] / self._stats["total_invokes"]
                if self._stats["total_invokes"] > 0 else 0.0
            )
        }
    
    def clear_thread(self, thread_id: str) -> bool:
        """清除线程数据"""
        if thread_id in self._active_threads:
            del self._active_threads[thread_id]
            if thread_id in self._thread_locks:
                del self._thread_locks[thread_id]
            return True
        return False
    
    def clear_graph_cache(self, graph_name: Optional[str] = None) -> int:
        """清除图缓存"""
        if graph_name:
            if graph_name in self._compiled_graphs:
                del self._compiled_graphs[graph_name]
                if graph_name in self._graph_cache_times:
                    del self._graph_cache_times[graph_name]
                return 1
            return 0
        else:
            count = len(self._compiled_graphs)
            self._compiled_graphs.clear()
            self._graph_cache_times.clear()
            return count
    
    def _normalize_input(self, input_state: dict) -> dict:
        """
        规范化输入状态
        
        Args:
            input_state: 原始输入
        
        Returns:
            规范化的 LangGraphState
        """
        from agent.core import AgentState as CoreAgentState
        
        # 提取输入文本
        input_text = input_state.get("input") or input_state.get("message") or ""
        
        return {
            "task_id": input_state.get("task_id", ""),
            "input": input_text,
            "messages": input_state.get("messages", []),
            "agent_state": CoreAgentState.IDLE,
            "react_steps": [],
            "current_thinking": None,
            "plan": None,
            "current_step_index": 0,
            "working_memory": [],
            "retrieved_context": [],
            "output": None,
            "error": None,
            "iteration": 0,
            "max_iterations": input_state.get("max_iterations", 10),
            "metadata": input_state.get("metadata", {})
        }
    
    def _normalize_output(self, result: dict) -> dict:
        """
        规范化输出结果
        
        Args:
            result: 原始结果
        
        Returns:
            规范化的输出
        """
        if result is None:
            return {}
        
        # 处理 ReActStep 列表
        steps = []
        for step in result.get("react_steps", []):
            if hasattr(step, 'model_dump'):
                steps.append(step.model_dump())
            elif isinstance(step, dict):
                steps.append(step)
            else:
                steps.append(str(step))
        
        # 处理计划
        plan_info = None
        if result.get("plan"):
            plan = result["plan"]
            if hasattr(plan, 'model_dump'):
                plan_info = plan.model_dump()
            elif isinstance(plan, dict):
                plan_info = plan
        
        return {
            "output": result.get("output"),
            "steps": steps,
            "state": result.get("agent_state").value if hasattr(result.get("agent_state"), 'value') else result.get("agent_state"),
            "error": result.get("error"),
            "plan": plan_info,
            "metrics": {
                "iterations": result.get("iteration", 0),
                "plan_steps": len(plan_info.get("steps", [])) if plan_info else 0
            }
        }


# ========== 集成函数 ==========

def extend_mcp_server(
    server,
    checkpointer: Optional[Any] = None,
    config: Optional[LangGraphHandlerConfig] = None
):
    """
    扩展 MCPServer 以支持 LangGraph
    
    在 main.py 中调用:
        from mcp.langgraph_handlers import extend_mcp_server
        extend_mcp_server(mcp_server)
    
    Args:
        server: MCPServer 实例
        checkpointer: 检查点存储器（可选）
        config: 处理器配置（可选）
    
    Returns:
        LangGraphHandlers 实例
    """
    handlers = LangGraphHandlers(checkpointer=checkpointer, config=config)
    
    # 添加处理器
    for method, handler in handlers.get_handlers().items():
        server._handlers[method] = handler
    
    logger.info("LangGraph handlers registered to MCP server (production mode)")
    
    return handlers


def create_langgraph_handlers(
    checkpointer: Optional[Any] = None,
    config: Optional[LangGraphHandlerConfig] = None
) -> LangGraphHandlers:
    """
    创建 LangGraph 处理器实例
    
    Args:
        checkpointer: 检查点存储器
        config: 处理器配置
    
    Returns:
        LangGraphHandlers 实例
    """
    return LangGraphHandlers(checkpointer=checkpointer, config=config)


# ========== 基于编排器的增强处理器 ==========

@dataclass
class OrchestratorConfig:
    """编排器处理器配置"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_input_validation: bool = True
    
    # 性能
    default_timeout: float = 300.0
    max_timeout: float = 3600.0


class OrchestratorHandlers:
    """
    基于编排器的 LangGraph 处理器
    
    提供完整的生产环境功能：
    - 图注册与管理
    - 会话管理
    - 执行调度
    - 监控统计
    - 权限控制
    - 审计日志
    """
    
    def __init__(
        self,
        orchestrator: Optional[Any] = None,
        config: Optional[OrchestratorConfig] = None
    ):
        """
        初始化处理器
        
        Args:
            orchestrator: LangGraphOrchestrator 实例
            config: 处理器配置
        """
        self._orchestrator = orchestrator
        self._config = config or OrchestratorConfig()
        self._monitoring = _get_monitoring()
        
        # 统计
        self._stats = {
            "total_executions": 0,
            "successful_executions": 0,
            "failed_executions": 0,
            "total_registrations": 0,
            "permission_denied": 0
        }
        
        logger.info("OrchestratorHandlers initialized")
    
    def _get_orchestrator(self):
        """获取编排器"""
        if self._orchestrator is None:
            from agent.langgraph.orchestrator import get_orchestrator
            self._orchestrator = get_orchestrator()
        return self._orchestrator
    
    def get_handlers(self) -> Dict[str, Callable]:
        """返回处理器映射"""
        return {
            "langgraph/orchestrator/register": self.handle_register_graph,
            "langgraph/orchestrator/execute": self.handle_execute,
            "langgraph/orchestrator/session": self.handle_get_session,
            "langgraph/orchestrator/sessions": self.handle_list_sessions,
            "langgraph/orchestrator/resume": self.handle_resume,
            "langgraph/orchestrator/cancel": self.handle_cancel,
            "langgraph/orchestrator/stats": self.handle_stats,
            "langgraph/orchestrator/health": self.handle_health,
        }
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        return dict(self._stats)
    
    async def handle_register_graph(self, params: dict) -> dict:
        """
        注册新图
        
        请求参数:
        - graph_type: 图类型 (react/plan_execute/supervisor/reflection/etc.)
        - name: 图名称
        - description: 描述（可选）
        - config: 图配置（可选）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"orch-reg-{int(time.time() * 1000)}"
        
        graph_type_str = params.get("graph_type", "react")
        name = params.get("name", "")
        description = params.get("description", "")
        config = params.get("config", {})
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        
        self._stats["total_registrations"] += 1
        
        if not name:
            return HandlerResult.create_error(
                error="name is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 验证名称格式
        import re
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_-]*$', name):
            return HandlerResult.create_error(
                error="Invalid graph name format",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="orchestrator.register",
                trace_id=trace_id,
                tags={"graph_type": graph_type_str, "name": name, "tenant_id": tenant_id}
            )
        
        try:
            # 权限检查
            if self._config.enable_rbac:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="create",
                    resource_id=name
                )
                if not has_perm:
                    self._stats["permission_denied"] += 1
                    return HandlerResult.create_error(
                        error=f"Permission denied to register graph: {name}",
                        code=HandlerErrorCode.PERMISSION_DENIED,
                        trace_id=trace_id
                    ).to_dict()
            
            from agent.langgraph.orchestrator import GraphType
            
            graph_type = GraphType(graph_type_str)
            orchestrator = self._get_orchestrator()
            
            graph_id = await orchestrator.register_graph(
                graph_type=graph_type,
                name=name,
                description=description,
                config=config
            )
            
            duration_ms = (time.time() - start_time) * 1000
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "orchestrator_register_total",
                    1,
                    {"graph_type": graph_type_str, "status": "success"}
                )
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="orchestrator.register",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=graph_id,
                    success=True,
                    details={
                        "name": name,
                        "graph_type": graph_type_str,
                        "tenant_id": tenant_id
                    }
                )
            
            return HandlerResult.create_success(
                result={
                    "graph_id": graph_id,
                    "graph_type": graph_type_str,
                    "name": name
                },
                trace_id=trace_id,
                duration_ms=duration_ms
            ).to_dict()
            
        except Exception as e:
            logger.error("Register graph error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
            
        finally:
            if span:
                span.finish()
    
    async def handle_execute(self, params: dict) -> dict:
        """
        执行图
        
        请求参数:
        - graph_id: 图ID
        - input: 输入数据
        - session_id: 会话ID（可选）
        - thread_id: 线程ID（可选）
        - mode: 执行模式 (sync/async/background)
        - timeout: 超时时间（可选）
        - user_id: 用户ID（用于权限检查）
        - tenant_id: 租户ID
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"orch-exec-{int(time.time() * 1000)}"
        
        graph_id = params.get("graph_id")
        input_data = params.get("input", {})
        session_id = params.get("session_id")
        thread_id = params.get("thread_id")
        mode_str = params.get("mode", "async")
        timeout = min(
            params.get("timeout", self._config.default_timeout),
            self._config.max_timeout
        )
        user_id = params.get("user_id")
        tenant_id = params.get("tenant_id", "default")
        
        self._stats["total_executions"] += 1
        
        if not graph_id:
            return HandlerResult.create_error(
                error="graph_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="orchestrator.execute",
                trace_id=trace_id,
                tags={"graph_id": graph_id, "mode": mode_str, "tenant_id": tenant_id}
            )
        
        try:
            # 权限检查
            if self._config.enable_rbac:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="execute",
                    resource_id=graph_id
                )
                if not has_perm:
                    self._stats["permission_denied"] += 1
                    return HandlerResult.create_error(
                        error=f"Permission denied for graph: {graph_id}",
                        code=HandlerErrorCode.PERMISSION_DENIED,
                        trace_id=trace_id
                    ).to_dict()
            
            # 输入验证
            if self._config.enable_input_validation:
                input_text = input_data.get("input") or input_data.get("message") or ""
                if input_text:
                    is_valid, validation_error = await _validate_input(input_text, "prompt")
                    if not is_valid:
                        return HandlerResult.create_error(
                            error=validation_error or "Input validation failed",
                            code=HandlerErrorCode.VALIDATION_ERROR,
                            trace_id=trace_id
                        ).to_dict()
            
            from agent.langgraph.orchestrator import ExecutionRequest, ExecutionMode
            
            mode = ExecutionMode(mode_str)
            orchestrator = self._get_orchestrator()
            
            request = ExecutionRequest(
                graph_id=graph_id,
                input_data=input_data,
                session_id=session_id,
                thread_id=thread_id,
                mode=mode,
                timeout=timeout
            )
            
            if mode == ExecutionMode.BACKGROUND:
                sid = await orchestrator.execute_background(request)
                
                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    await self._monitoring.audit.log(
                        action="orchestrator.execute.background",
                        user_id=user_id or "anonymous",
                        resource_type="langgraph",
                        resource_id=graph_id,
                        success=True,
                        details={"session_id": sid, "tenant_id": tenant_id}
                    )
                
                return HandlerResult.create_success(
                    result={"session_id": sid, "mode": "background"},
                    trace_id=trace_id,
                    metadata={"started": True}
                ).to_dict()
            else:
                result = await orchestrator.execute(request)
                duration_ms = (time.time() - start_time) * 1000
                
                is_success = result.status.value in ("completed", "success")
                if is_success:
                    self._stats["successful_executions"] += 1
                else:
                    self._stats["failed_executions"] += 1
                
                # 记录指标
                if self._monitoring:
                    await self._monitoring.metrics.histogram_observe(
                        "orchestrator_execute_duration_seconds",
                        duration_ms / 1000,
                        {"graph_id": graph_id, "status": result.status.value}
                    )
                
                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    await self._monitoring.audit.log(
                        action="orchestrator.execute",
                        user_id=user_id or "anonymous",
                        resource_type="langgraph",
                        resource_id=graph_id,
                        success=is_success,
                        details={
                            "session_id": result.session_id,
                            "status": result.status.value,
                            "duration_ms": duration_ms,
                            "iterations": result.iterations,
                            "tenant_id": tenant_id
                        }
                    )
                
                return HandlerResult.create_success(
                    result={
                        "session_id": result.session_id,
                        "execution_status": result.status.value,
                        "result": result.result,
                        "error": result.error,
                        "duration": result.duration,
                        "iterations": result.iterations
                    },
                    trace_id=trace_id,
                    duration_ms=duration_ms
                ).to_dict()
                
        except Exception as e:
            self._stats["failed_executions"] += 1
            logger.error("Execute error: %s", e, exc_info=True)
            
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id,
                duration_ms=(time.time() - start_time) * 1000
            ).to_dict()
            
        finally:
            if span:
                span.finish()
    
    async def handle_get_session(self, params: dict) -> dict:
        """
        获取会话详情
        
        请求参数:
        - session_id: 会话ID
        - user_id: 用户ID（用于权限检查）
        """
        trace_id = params.get("trace_id") or f"orch-session-{int(time.time() * 1000)}"
        session_id = params.get("session_id")
        user_id = params.get("user_id")
        
        if not session_id:
            return HandlerResult.create_error(
                error="session_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        try:
            orchestrator = self._get_orchestrator()
            session = orchestrator.get_session(session_id)
            
            if session:
                # 权限检查（检查是否是会话所有者或有管理权限）
                if self._config.enable_rbac and user_id:
                    session_user = getattr(session, 'user_id', None)
                    if session_user and session_user != user_id:
                        has_perm = await _check_permission(
                            user_id=user_id,
                            resource_type="workflow",
                            action="admin",
                            resource_id=session.graph_id
                        )
                        if not has_perm:
                            return HandlerResult.create_error(
                                error="Permission denied: not session owner",
                                code=HandlerErrorCode.PERMISSION_DENIED,
                                trace_id=trace_id
                            ).to_dict()
                
                return HandlerResult.create_success(
                    result={
                        "session_id": session.session_id,
                        "graph_id": session.graph_id,
                        "session_status": session.status.value,
                        "created_at": session.created_at,
                        "started_at": session.started_at,
                        "completed_at": session.completed_at,
                        "error": session.error
                    },
                    trace_id=trace_id
                ).to_dict()
            
            return HandlerResult.create_error(
                error="Session not found",
                code=HandlerErrorCode.NOT_FOUND,
                trace_id=trace_id
            ).to_dict()
            
        except Exception as e:
            logger.error("Get session error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
    
    async def handle_list_sessions(self, params: dict) -> dict:
        """
        列出会话
        
        请求参数:
        - status: 会话状态过滤（可选）
        - graph_id: 图ID过滤（可选）
        - user_id: 用户ID（用于权限检查）
        - limit: 返回数量限制（可选）
        - offset: 偏移量（可选）
        """
        trace_id = params.get("trace_id") or f"orch-sessions-{int(time.time() * 1000)}"
        status_str = params.get("status")
        graph_id = params.get("graph_id")
        user_id = params.get("user_id")
        limit = params.get("limit", 100)
        offset = params.get("offset", 0)
        
        try:
            # 权限检查（如果指定了 graph_id，检查该图的读权限；否则检查通用工作流读权限）
            if self._config.enable_rbac and user_id:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="workflow",
                    action="read",
                    resource_id=graph_id or "*"
                )
                if not has_perm:
                    return HandlerResult.create_error(
                        error="Permission denied to list sessions",
                        code=HandlerErrorCode.PERMISSION_DENIED,
                        trace_id=trace_id
                    ).to_dict()
            
            from agent.langgraph.orchestrator import SessionStatus
            
            status = SessionStatus(status_str) if status_str else None
            
            orchestrator = self._get_orchestrator()
            sessions = orchestrator.list_sessions(status=status, graph_id=graph_id)
            
            # 分页
            total = len(sessions)
            sessions = sessions[offset:offset + limit]
            
            return HandlerResult.create_success(
                result={
                    "sessions": sessions,
                    "total": total,
                    "limit": limit,
                    "offset": offset,
                    "has_more": offset + limit < total
                },
                trace_id=trace_id
            ).to_dict()
            
        except Exception as e:
            logger.error("List sessions error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
    
    async def handle_resume(self, params: dict) -> dict:
        """
        恢复会话
        
        请求参数:
        - session_id: 会话ID
        - input: 恢复时的输入/反馈
        - user_id: 用户ID（用于权限检查）
        - timeout: 超时时间（可选）
        """
        start_time = time.time()
        trace_id = params.get("trace_id") or f"orch-resume-{int(time.time() * 1000)}"
        
        session_id = params.get("session_id")
        input_update = params.get("input")
        user_id = params.get("user_id")
        timeout = min(
            params.get("timeout", self._config.default_timeout),
            self._config.max_timeout
        )
        
        if not session_id:
            return HandlerResult.create_error(
                error="session_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="orchestrator.resume",
                trace_id=trace_id,
                tags={"session_id": session_id}
            )
        
        try:
            orchestrator = self._get_orchestrator()
            
            # 权限检查
            if self._config.enable_rbac and user_id:
                session = orchestrator.get_session(session_id)
                if session:
                    session_user = getattr(session, 'user_id', None)
                    if session_user and session_user != user_id:
                        has_perm = await _check_permission(
                            user_id=user_id,
                            resource_type="workflow",
                            action="execute",
                            resource_id=session.graph_id
                        )
                        if not has_perm:
                            return HandlerResult.create_error(
                                error="Permission denied: not session owner",
                                code=HandlerErrorCode.PERMISSION_DENIED,
                                trace_id=trace_id
                            ).to_dict()
            
            # 输入验证
            if self._config.enable_input_validation and input_update:
                input_text = input_update.get("input") or input_update.get("message") or ""
                if input_text:
                    is_valid, validation_error = await _validate_input(input_text, "prompt")
                    if not is_valid:
                        return HandlerResult.create_error(
                            error=validation_error or "Input validation failed",
                            code=HandlerErrorCode.VALIDATION_ERROR,
                            trace_id=trace_id
                        ).to_dict()
            
            # 带超时恢复
            try:
                result = await asyncio.wait_for(
                    orchestrator.resume(session_id, input_update),
                    timeout=timeout
                )
            except asyncio.TimeoutError:
                return HandlerResult.create_error(
                    error=f"Resume timed out after {timeout}s",
                    code=HandlerErrorCode.TIMEOUT,
                    trace_id=trace_id
                ).to_dict()
            
            duration_ms = (time.time() - start_time) * 1000
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="orchestrator.resume",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=session_id,
                    success=True,
                    details={"duration_ms": duration_ms}
                )
            
            return HandlerResult.create_success(
                result={
                    "execution_status": result.status.value,
                    "result": result.result,
                    "error": result.error
                },
                trace_id=trace_id,
                duration_ms=duration_ms
            ).to_dict()
            
        except Exception as e:
            logger.error("Resume error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
            
        finally:
            if span:
                span.finish()
    
    async def handle_cancel(self, params: dict) -> dict:
        """
        取消会话
        
        请求参数:
        - session_id: 会话ID
        - user_id: 用户ID（用于权限检查）
        - reason: 取消原因（可选）
        """
        trace_id = params.get("trace_id") or f"orch-cancel-{int(time.time() * 1000)}"
        session_id = params.get("session_id")
        user_id = params.get("user_id")
        reason = params.get("reason", "")
        
        if not session_id:
            return HandlerResult.create_error(
                error="session_id is required",
                code=HandlerErrorCode.VALIDATION_ERROR,
                trace_id=trace_id
            ).to_dict()
        
        try:
            orchestrator = self._get_orchestrator()
            
            # 权限检查
            if self._config.enable_rbac and user_id:
                session = orchestrator.get_session(session_id)
                if session:
                    session_user = getattr(session, 'user_id', None)
                    if session_user and session_user != user_id:
                        has_perm = await _check_permission(
                            user_id=user_id,
                            resource_type="workflow",
                            action="admin",
                            resource_id=session.graph_id if session else "*"
                        )
                        if not has_perm:
                            return HandlerResult.create_error(
                                error="Permission denied: not session owner",
                                code=HandlerErrorCode.PERMISSION_DENIED,
                                trace_id=trace_id
                            ).to_dict()
            
            success = await orchestrator.delete_session(session_id)
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="orchestrator.cancel",
                    user_id=user_id or "anonymous",
                    resource_type="langgraph",
                    resource_id=session_id,
                    success=success,
                    details={"reason": reason}
                )
            
            if success:
                return HandlerResult.create_success(
                    result={"cancelled": True, "session_id": session_id},
                    trace_id=trace_id
                ).to_dict()
            else:
                return HandlerResult.create_error(
                    error="Session not found",
                    code=HandlerErrorCode.NOT_FOUND,
                    trace_id=trace_id
                ).to_dict()
                
        except Exception as e:
            logger.error("Cancel error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
    
    async def handle_stats(self, params: dict) -> dict:
        """
        获取统计信息
        
        请求参数:
        - user_id: 用户ID（用于权限检查）
        """
        trace_id = params.get("trace_id") or f"orch-stats-{int(time.time() * 1000)}"
        user_id = params.get("user_id")
        
        # 权限检查（需要管理权限）
        if self._config.enable_rbac and user_id:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="workflow",
                action="admin",
                resource_id="*"
            )
            if not has_perm:
                return HandlerResult.create_error(
                    error="Permission denied: admin access required",
                    code=HandlerErrorCode.PERMISSION_DENIED,
                    trace_id=trace_id
                ).to_dict()
        
        try:
            orchestrator = self._get_orchestrator()
            orchestrator_stats = orchestrator.get_stats()
            
            # 合并处理器统计
            combined_stats = {
                "orchestrator": orchestrator_stats,
                "handler": self.get_stats()
            }
            
            return HandlerResult.create_success(
                result=combined_stats,
                trace_id=trace_id
            ).to_dict()
            
        except Exception as e:
            logger.error("Stats error: %s", e, exc_info=True)
            return HandlerResult.create_error(
                error=str(e),
                code=HandlerErrorCode.INTERNAL_ERROR,
                trace_id=trace_id
            ).to_dict()
    
    async def handle_health(self, params: dict) -> dict:
        """
        健康检查
        
        请求参数:
        - detailed: 是否返回详细信息（可选）
        """
        trace_id = params.get("trace_id") or f"orch-health-{int(time.time() * 1000)}"
        detailed = params.get("detailed", False)
        
        try:
            orchestrator = self._get_orchestrator()
            health = orchestrator.health_check()
            
            result = {
                "healthy": health.get("healthy", True),
                "timestamp": datetime.now().isoformat()
            }
            
            if detailed:
                result["details"] = health
                result["handler_stats"] = self.get_stats()
            
            return HandlerResult.create_success(
                result=result,
                trace_id=trace_id
            ).to_dict()
            
        except Exception as e:
            logger.error("Health check error: %s", e, exc_info=True)
            return HandlerResult.create_success(
                result={
                    "healthy": False,
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                trace_id=trace_id
            ).to_dict()


def extend_mcp_server_with_orchestrator(
    server,
    orchestrator: Optional[Any] = None,
    config: Optional[OrchestratorConfig] = None
):
    """
    扩展 MCPServer 以支持基于编排器的 LangGraph
    
    Args:
        server: MCPServer 实例
        orchestrator: LangGraphOrchestrator 实例
        config: 处理器配置（可选）
    
    Returns:
        OrchestratorHandlers 实例
    """
    handlers = OrchestratorHandlers(orchestrator=orchestrator, config=config)
    
    for method, handler in handlers.get_handlers().items():
        server._handlers[method] = handler
    
    logger.info("LangGraph orchestrator handlers registered to MCP server (production mode)")
    
    return handlers


# ========== 便捷函数 ==========

def get_default_langgraph_config() -> LangGraphHandlerConfig:
    """获取默认的 LangGraph 处理器配置"""
    return LangGraphHandlerConfig()


def get_default_orchestrator_config() -> OrchestratorConfig:
    """获取默认的编排器处理器配置"""
    return OrchestratorConfig()
