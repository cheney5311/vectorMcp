"""
LangGraph 生产环境增强

提供生产环境所需的增强功能:
1. 监控集成 - 与现有 Monitoring 模块集成
2. 错误处理和重试 - 弹性执行
3. 人机协作 - 与现有 HumanInTheLoop 模块集成
4. 安全护栏 - 与现有 Guardrails 模块集成
5. 超时控制 - 执行超时管理
"""

import asyncio
import logging
import time
import functools
from dataclasses import dataclass
from typing import Any, Callable, Optional, TypeVar
from contextlib import asynccontextmanager

# 复用现有模块
from common.monitoring import get_monitoring
from agent.human_loop import HumanInTheLoop, ApprovalStatus
from common.guardrails import Guardrails

from agent.core import AgentState as CoreAgentState
from .state import LangGraphState

logger = logging.getLogger(__name__)

T = TypeVar('T')


# ========== 配置 ==========

@dataclass
class ProductionConfig:
    """生产环境配置"""
    # 监控
    enable_monitoring: bool = True
    metrics_prefix: str = "langgraph"
    
    # 重试
    enable_retry: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_backoff: float = 2.0
    
    # 超时
    node_timeout: float = 60.0
    graph_timeout: float = 300.0
    
    # 人机协作
    enable_human_approval: bool = True
    approval_timeout: float = 3600.0
    
    # 安全护栏
    enable_guardrails: bool = True
    
    # 日志
    log_level: str = "INFO"
    log_node_execution: bool = True


# ========== 监控增强 ==========

class MonitoredGraph:
    """
    带监控的 LangGraph 包装器
    
    集成现有 Monitoring 模块，提供:
    - 节点执行指标
    - 图执行追踪
    - 错误统计
    - 批量执行
    - 健康检查
    """
    
    def __init__(
        self,
        graph: Any,
        name: str,
        config: Optional[ProductionConfig] = None,
        max_concurrent: int = 10
    ):
        """
        初始化监控图
        
        Args:
            graph: 原始 LangGraph
            name: 图名称
            config: 生产配置
            max_concurrent: 最大并发数
        """
        self.graph = graph
        self.name = name
        self.config = config or ProductionConfig()
        self._max_concurrent = max_concurrent
        
        self._monitoring = get_monitoring() if self.config.enable_monitoring else None
        
        # 统计
        self._execution_count = 0
        self._success_count = 0
        self._error_count = 0
        self._timeout_count = 0
        self._total_duration = 0.0
        self._min_duration = float('inf')
        self._max_duration = 0.0
        
        # 错误分类
        self._errors_by_type: dict[str, int] = {}
        
        # 并发控制
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._active_executions = 0
        
        # 状态
        self._is_healthy = True
        self._last_error: Optional[str] = None
        self._last_error_time: Optional[float] = None
    
    @asynccontextmanager
    async def _trace_execution(self, thread_id: str, input_data: dict):
        """追踪执行上下文"""
        start_time = time.time()
        span = None
        
        try:
            # 并发控制
            async with self._semaphore:
                self._active_executions += 1
                
                if self._monitoring:
                    # 使用 tracer 开始追踪
                    span = self._monitoring.tracer.start_trace(
                        operation_name=f"langgraph.{self.name}"
                    )
                    # 添加标签
                    span.add_tag("thread_id", thread_id)
                    span.add_tag("input_keys", ",".join(str(k) for k in input_data.keys()))
                    span.add_tag("active_executions", str(self._active_executions))
                
                self._execution_count += 1
                yield
                
                self._success_count += 1
                self._is_healthy = True
                
        except asyncio.TimeoutError as e:
            self._error_count += 1
            self._timeout_count += 1
            self._record_error("TimeoutError", str(e))
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(
                    span,
                    status="error",
                    error=f"Timeout: {e}"
                )
            raise
            
        except Exception as e:
            self._error_count += 1
            error_type = type(e).__name__
            self._record_error(error_type, str(e))
            
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(
                    span,
                    status="error",
                    error=str(e)
                )
            raise
            
        finally:
            self._active_executions -= 1
            duration = time.time() - start_time
            self._total_duration += duration
            self._min_duration = min(self._min_duration, duration)
            self._max_duration = max(self._max_duration, duration)
            
            if self._monitoring:
                # 记录指标
                await self._monitoring.metrics.histogram_observe(
                    f"{self.config.metrics_prefix}.{self.name}.duration",
                    duration,
                    labels={"graph_name": self.name},
                    description=f"Execution duration for {self.name}"
                )
                await self._monitoring.metrics.gauge_set(
                    f"{self.config.metrics_prefix}.{self.name}.execution_count",
                    self._execution_count,
                    labels={"graph_name": self.name},
                    description=f"Total executions for {self.name}"
                )
                await self._monitoring.metrics.gauge_set(
                    f"{self.config.metrics_prefix}.{self.name}.active_executions",
                    self._active_executions,
                    labels={"graph_name": self.name},
                    description=f"Active executions for {self.name}"
                )
                await self._monitoring.metrics.gauge_set(
                    f"{self.config.metrics_prefix}.{self.name}.error_count",
                    self._error_count,
                    labels={"graph_name": self.name},
                    description=f"Error count for {self.name}"
                )
                
                if span:
                    # 完成跨度
                    await self._monitoring.tracer.finish_span(span, status="ok")
    
    def _record_error(self, error_type: str, error_msg: str):
        """记录错误"""
        self._errors_by_type[error_type] = self._errors_by_type.get(error_type, 0) + 1
        self._last_error = error_msg
        self._last_error_time = time.time()
        
        # 连续错误检测
        if self._error_count > self._success_count and self._execution_count > 5:
            self._is_healthy = False
    
    async def ainvoke(
        self,
        input_data: dict,
        config: Optional[dict] = None,
        **kwargs
    ) -> dict:
        """
        异步调用图（带监控）
        
        Args:
            input_data: 输入数据
            config: 运行配置
            **kwargs: 其他参数
        
        Returns:
            执行结果
        """
        config = config or {}
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        
        async with self._trace_execution(thread_id, input_data):
            result = await self.graph.ainvoke(input_data, config, **kwargs)
            return result
    
    async def astream(
        self,
        input_data: dict,
        config: Optional[dict] = None,
        **kwargs
    ):
        """
        流式调用图（带监控）
        """
        config = config or {}
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        
        async with self._trace_execution(thread_id, input_data):
            async for chunk in self.graph.astream(input_data, config, **kwargs):
                yield chunk
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        avg_duration = (
            self._total_duration / self._execution_count
            if self._execution_count > 0 else 0.0
        )
        
        return {
            "name": self.name,
            "execution_count": self._execution_count,
            "success_count": self._success_count,
            "error_count": self._error_count,
            "timeout_count": self._timeout_count,
            "success_rate": self._success_count / max(self._execution_count, 1),
            "average_duration": avg_duration,
            "min_duration": self._min_duration if self._min_duration != float('inf') else 0.0,
            "max_duration": self._max_duration,
            "active_executions": self._active_executions,
            "errors_by_type": dict(self._errors_by_type),
            "is_healthy": self._is_healthy,
            "last_error": self._last_error,
            "last_error_time": self._last_error_time
        }
    
    async def ainvoke_batch(
        self,
        inputs: list[dict],
        config: Optional[dict] = None,
        **kwargs
    ) -> list[dict]:
        """
        批量异步调用图
        
        Args:
            inputs: 输入数据列表
            config: 运行配置
            **kwargs: 其他参数
        
        Returns:
            执行结果列表
        """
        tasks = [
            self.ainvoke(input_data, config, **kwargs)
            for input_data in inputs
        ]
        return await asyncio.gather(*tasks, return_exceptions=True)
    
    def health_check(self) -> dict:
        """
        健康检查
        
        Returns:
            健康状态信息
        """
        issues = []
        
        # 检查错误率
        if self._execution_count > 0:
            error_rate = self._error_count / self._execution_count
            if error_rate > 0.5:
                issues.append(f"High error rate: {error_rate:.2%}")
        
        # 检查超时率
        if self._execution_count > 0:
            timeout_rate = self._timeout_count / self._execution_count
            if timeout_rate > 0.3:
                issues.append(f"High timeout rate: {timeout_rate:.2%}")
        
        # 检查最近错误
        if self._last_error_time:
            time_since_error = time.time() - self._last_error_time
            if time_since_error < 60:  # 最近一分钟内有错误
                issues.append(f"Recent error ({time_since_error:.1f}s ago): {self._last_error}")
        
        return {
            "healthy": self._is_healthy and len(issues) == 0,
            "issues": issues,
            "stats": self.get_stats()
        }
    
    def reset_stats(self):
        """重置统计"""
        self._execution_count = 0
        self._success_count = 0
        self._error_count = 0
        self._timeout_count = 0
        self._total_duration = 0.0
        self._min_duration = float('inf')
        self._max_duration = 0.0
        self._errors_by_type.clear()
        self._is_healthy = True
        self._last_error = None
        self._last_error_time = None


# ========== 重试增强 ==========

class RetryableNode:
    """
    可重试的节点包装器
    
    为节点添加重试能力和监控
    """
    
    def __init__(
        self,
        node: Callable,
        config: Optional[ProductionConfig] = None,
        on_retry: Optional[Callable] = None,
        node_name: Optional[str] = None,
        enable_monitoring: bool = True
    ):
        """
        初始化可重试节点
        
        Args:
            node: 原始节点函数
            config: 生产配置
            on_retry: 重试回调
            node_name: 节点名称（用于监控）
            enable_monitoring: 是否启用监控
        """
        self.node = node
        self.config = config or ProductionConfig()
        self.on_retry = on_retry
        self.node_name = node_name or getattr(node, '__name__', 'unknown_node')
        
        self._monitoring = get_monitoring() if enable_monitoring else None
        
        # 统计
        self._retry_count = 0
        self._total_retries = 0
        self._success_count = 0
        self._failure_count = 0
        self._last_error = None
        self._errors_by_attempt: dict[int, int] = {}
    
    async def __call__(self, state: LangGraphState) -> dict:
        """执行节点（带重试和监控）"""
        last_error = None
        delay = self.config.retry_delay
        start_time = time.time()
        span = None
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"retry_node.{self.node_name}"
            )
            span.add_tag("max_retries", str(self.config.max_retries))
        
        try:
            for attempt in range(self.config.max_retries + 1):
                try:
                    # 执行带超时的节点
                    result = await asyncio.wait_for(
                        self._execute(state),
                        timeout=self.config.node_timeout
                    )
                    
                    # 成功
                    self._success_count += 1
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"retry_node.{self.node_name}.success",
                            labels={"attempt": str(attempt + 1)},
                            description=f"Success count for {self.node_name}"
                        )
                        if span:
                            span.add_tag("attempts", str(attempt + 1))
                            span.add_tag("success", "true")
                    return result
                    
                except asyncio.TimeoutError:
                    last_error = TimeoutError(
                        f"Node execution timed out after {self.config.node_timeout}s"
                    )
                    self._errors_by_attempt[attempt] = self._errors_by_attempt.get(attempt, 0) + 1
                    logger.warning(
                        "Node %s timeout on attempt %d/%d",
                        self.node_name, attempt + 1, self.config.max_retries + 1
                    )
                    
                except Exception as e:
                    last_error = e
                    self._errors_by_attempt[attempt] = self._errors_by_attempt.get(attempt, 0) + 1
                    logger.warning(
                        "Node %s error on attempt %d/%d: %s",
                        self.node_name, attempt + 1, self.config.max_retries + 1, e
                    )
                
                # 是否继续重试
                if attempt < self.config.max_retries:
                    self._retry_count += 1
                    self._total_retries += 1
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            f"retry_node.{self.node_name}.retry",
                            labels={"attempt": str(attempt + 1)},
                            description=f"Retry count for {self.node_name}"
                        )
                    
                    if self.on_retry:
                        self.on_retry(attempt, last_error)
                    
                    await asyncio.sleep(delay)
                    delay *= self.config.retry_backoff
            
            # 所有重试失败
            self._failure_count += 1
            self._last_error = last_error
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"retry_node.{self.node_name}.failure",
                    labels={"error_type": type(last_error).__name__},
                    description=f"Failure count for {self.node_name}"
                )
                if span:
                    span.add_tag("success", "false")
                    span.add_tag("error", str(last_error))
            
            return {
                "error": str(last_error),
                "agent_state": CoreAgentState.ERROR,
                "metadata": {
                    "retry_attempts": self.config.max_retries + 1,
                    "node_name": self.node_name
                }
            }
        finally:
            duration = time.time() - start_time
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    f"retry_node.{self.node_name}.duration",
                    duration,
                    labels={"node_name": self.node_name},
                    description=f"Execution duration for {self.node_name}"
                )
                if span:
                    await self._monitoring.tracer.finish_span(span, status="ok")
    
    async def _execute(self, state: LangGraphState) -> dict:
        """执行节点"""
        # 检查是否为协程函数或可调用对象的 __call__ 是异步的
        if asyncio.iscoroutinefunction(self.node):
            return await self.node(state)
        
        # 对于类实例，检查 __call__ 方法
        if hasattr(self.node, '__call__'):
            call_method = getattr(self.node, '__call__', None)
            if asyncio.iscoroutinefunction(call_method):
                return await self.node(state)
        
        # 尝试调用并检查结果是否为协程
        result = self.node(state)
        if asyncio.iscoroutine(result):
            return await result
        return result
    
    def get_retry_stats(self) -> dict:
        """获取重试统计"""
        total_attempts = self._success_count + self._failure_count
        return {
            "node_name": self.node_name,
            "success_count": self._success_count,
            "failure_count": self._failure_count,
            "total_retries": self._total_retries,
            "success_rate": self._success_count / max(total_attempts, 1),
            "avg_retries_per_call": self._total_retries / max(total_attempts, 1),
            "errors_by_attempt": dict(self._errors_by_attempt),
            "last_error": str(self._last_error) if self._last_error else None
        }
    
    def reset_stats(self):
        """重置统计"""
        self._retry_count = 0
        self._total_retries = 0
        self._success_count = 0
        self._failure_count = 0
        self._last_error = None
        self._errors_by_attempt.clear()


def with_retry(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0
):
    """
    重试装饰器
    
    用法:
        @with_retry(max_retries=3)
        async def my_node(state):
            ...
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(state: LangGraphState) -> dict:
            last_error = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    if asyncio.iscoroutinefunction(func):
                        return await func(state)
                    return func(state)
                except Exception as e:
                    last_error = e
                    if attempt < max_retries:
                        await asyncio.sleep(current_delay)
                        current_delay *= backoff
            
            return {
                "error": str(last_error),
                "agent_state": CoreAgentState.ERROR
            }
        
        return wrapper
    return decorator


# ========== 人机协作增强 ==========

class HumanApprovalNode:
    """
    人机审批节点
    
    集成现有 HumanInTheLoop 模块
    """
    
    def __init__(
        self,
        approval_type: str = "action",
        approvers: Optional[list[str]] = None,
        config: Optional[ProductionConfig] = None,
        human_loop: Optional[Any] = None
    ):
        """
        初始化审批节点
        
        Args:
            approval_type: 审批类型
            approvers: 审批人列表
            config: 生产配置
            human_loop: HumanInTheLoop 实例
        """
        self.approval_type = approval_type
        self.approvers = approvers or []
        self.config = config or ProductionConfig()
        
        if human_loop:
            self._human_loop = human_loop
        else:
            self._human_loop = HumanInTheLoop()
    
    async def __call__(self, state: LangGraphState) -> dict:
        """请求人工审批"""
        if not self._human_loop:
            logger.warning("Skipping approval - HumanInTheLoop not available")
            return {
                "metadata": {
                    **state.get("metadata", {}),
                    "approval_skipped": True
                }
            }
        
        try:
            # 提交审批请求
            request = await self._human_loop.request_approval(
                operation=f"审批请求: {self.approval_type}",
                details={
                    "request_type": self.approval_type,
                    "task_id": state.get("task_id", ""),
                    "current_state": state.get("agent_state"),
                    "current_output": state.get("output", "")[:500] if state.get("output") else None,
                    "description": f"需要审批: {state.get('input', '')[:100]}"
                },
                approvers=self.approvers,
                timeout=self.config.approval_timeout
            )
            
            # 等待审批结果
            result = await self._human_loop.approvals.wait_for_approval(
                request.request_id,
                timeout=self.config.approval_timeout
            )
            
            if result.status == ApprovalStatus.APPROVED:
                # 获取最后的批准决定
                last_decision = result.decisions[-1] if result.decisions else {}
                return {
                    "metadata": {
                        **state.get("metadata", {}),
                        "approval_status": "approved",
                        "approved_by": last_decision.get("approver"),
                        "approval_comment": last_decision.get("comments")
                    }
                }
            else:
                last_decision = result.decisions[-1] if result.decisions else {}
                return {
                    "agent_state": CoreAgentState.WAITING,
                    "metadata": {
                        **state.get("metadata", {}),
                        "approval_status": result.status.value,
                        "rejection_reason": last_decision.get("reason", "Rejected or timed out")
                    }
                }
                
        except asyncio.TimeoutError:
            return {
                "agent_state": CoreAgentState.WAITING,
                "metadata": {
                    **state.get("metadata", {}),
                    "approval_status": "timeout"
                }
            }
        except Exception as e:
            logger.error("Approval error: %s", e)
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }


def require_approval(
    approval_type: str = "action",
    approvers: Optional[list[str]] = None
):
    """
    审批装饰器
    
    用法:
        @require_approval(approval_type="critical_action")
        async def critical_node(state):
            ...
    """
    def decorator(func: Callable) -> Callable:
        approval_node = HumanApprovalNode(
            approval_type=approval_type,
            approvers=approvers
        )
        
        @functools.wraps(func)
        async def wrapper(state: LangGraphState) -> dict:
            # 首先请求审批
            approval_result = await approval_node(state)
            
            # 如果审批未通过，返回审批结果
            approval_status = approval_result.get("metadata", {}).get("approval_status")
            if approval_status != "approved":
                return approval_result
            
            # 执行原始函数
            state_with_approval = {**state, **approval_result}
            if asyncio.iscoroutinefunction(func):
                return await func(state_with_approval)
            return func(state_with_approval)
        
        return wrapper
    return decorator


# ========== 安全护栏增强 ==========

class GuardrailedNode:
    """
    带安全护栏的节点
    
    集成现有 Guardrails 模块
    """
    
    def __init__(
        self,
        node: Callable,
        config: Optional[ProductionConfig] = None,
        guardrails: Optional[Any] = None
    ):
        """
        初始化安全节点
        
        Args:
            node: 原始节点
            config: 生产配置
            guardrails: Guardrails 实例
        """
        self.node = node
        self.config = config or ProductionConfig()
        
        if guardrails:
            self._guardrails = guardrails
        else:
            self._guardrails = Guardrails()
    
    async def __call__(self, state: LangGraphState) -> dict:
        """执行带护栏的节点"""
        # 输入验证
        if self._guardrails and state.get("input"):
            try:
                validation = await self._guardrails.check_input(state["input"])
                if not validation.passed:
                    return {
                        "error": f"Input validation failed: {validation.issues}",
                        "agent_state": CoreAgentState.ERROR
                    }
            except Exception as e:
                logger.warning("Guardrails input validation error: %s", e)
        
        # 执行节点
        if asyncio.iscoroutinefunction(self.node):
            result = await self.node(state)
        elif hasattr(self.node, '__call__') and asyncio.iscoroutinefunction(getattr(self.node, '__call__', None)):
            result = await self.node(state)
        else:
            result = self.node(state)
            if asyncio.iscoroutine(result):
                result = await result
        
        # 输出过滤
        if self._guardrails and result.get("output"):
            try:
                filtered = await self._guardrails.filter_output(result["output"])
                if filtered.modified_content:
                    result["output"] = filtered.modified_content
                    result["metadata"] = {
                        **result.get("metadata", {}),
                        "output_filtered": True,
                        "filter_issues": filtered.issues
                    }
            except Exception as e:
                logger.warning("Guardrails output filter error: %s", e)
        
        return result


def with_guardrails(func: Callable) -> Callable:
    """
    安全护栏装饰器
    
    用法:
        @with_guardrails
        async def my_node(state):
            ...
    """
    guardrailed = GuardrailedNode(func)
    
    @functools.wraps(func)
    async def wrapper(state: LangGraphState) -> dict:
        return await guardrailed(state)
    
    return wrapper


# ========== 超时控制 ==========

class TimeoutNode:
    """
    带超时控制和监控的节点
    """
    
    def __init__(
        self,
        node: Callable,
        timeout: float = 60.0,
        on_timeout: Optional[Callable] = None,
        node_name: Optional[str] = None,
        enable_monitoring: bool = True
    ):
        """
        初始化超时节点
        
        Args:
            node: 原始节点
            timeout: 超时时间（秒）
            on_timeout: 超时回调
            node_name: 节点名称（用于监控）
            enable_monitoring: 是否启用监控
        """
        self.node = node
        self.timeout = timeout
        self.on_timeout = on_timeout
        self.node_name = node_name or getattr(node, '__name__', 'unknown_node')
        
        self._monitoring = get_monitoring() if enable_monitoring else None
        
        # 统计
        self._execution_count = 0
        self._success_count = 0
        self._timeout_count = 0
        self._total_duration = 0.0
        self._last_timeout_time: Optional[float] = None
    
    async def __call__(self, state: LangGraphState) -> dict:
        """执行带超时和监控的节点"""
        start_time = time.time()
        span = None
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"timeout_node.{self.node_name}"
            )
            span.add_tag("timeout", str(self.timeout))
        
        self._execution_count += 1
        
        try:
            # 调用节点
            call_result = self.node(state)
            
            # 如果结果是协程，等待它
            if asyncio.iscoroutine(call_result):
                result = await asyncio.wait_for(call_result, timeout=self.timeout)
            else:
                # 同步函数，结果已经返回
                result = call_result
            
            self._success_count += 1
            if self._monitoring and span:
                span.add_tag("success", "true")
            
            return result
            
        except asyncio.TimeoutError:
            self._timeout_count += 1
            self._last_timeout_time = time.time()
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"timeout_node.{self.node_name}.timeout",
                    labels={"node_name": self.node_name},
                    description=f"Timeout count for {self.node_name}"
                )
                if span:
                    span.add_tag("success", "false")
                    span.add_tag("timeout", "true")
            
            if self.on_timeout:
                self.on_timeout(state)
            
            return {
                "error": f"Execution timed out after {self.timeout}s",
                "agent_state": CoreAgentState.ERROR,
                "metadata": {
                    "timeout": self.timeout,
                    "node_name": self.node_name
                }
            }
        
        except Exception as e:
            if self._monitoring and span:
                span.add_tag("success", "false")
                span.add_tag("error", str(e))
            raise
        
        finally:
            duration = time.time() - start_time
            self._total_duration += duration
            
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    f"timeout_node.{self.node_name}.duration",
                    duration,
                    labels={"node_name": self.node_name},
                    description=f"Execution duration for {self.node_name}"
                )
                if span:
                    await self._monitoring.tracer.finish_span(span, status="ok")
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        avg_duration = (
            self._total_duration / self._execution_count
            if self._execution_count > 0 else 0.0
        )
        return {
            "node_name": self.node_name,
            "timeout_seconds": self.timeout,
            "execution_count": self._execution_count,
            "success_count": self._success_count,
            "timeout_count": self._timeout_count,
            "timeout_rate": self._timeout_count / max(self._execution_count, 1),
            "average_duration": avg_duration,
            "last_timeout_time": self._last_timeout_time
        }
    
    def reset_stats(self):
        """重置统计"""
        self._execution_count = 0
        self._success_count = 0
        self._timeout_count = 0
        self._total_duration = 0.0
        self._last_timeout_time = None


def with_timeout(timeout: float = 60.0):
    """
    超时装饰器
    
    用法:
        @with_timeout(30.0)
        async def my_node(state):
            ...
    """
    def decorator(func: Callable) -> Callable:
        timeout_node = TimeoutNode(func, timeout=timeout)
        
        @functools.wraps(func)
        async def wrapper(state: LangGraphState) -> dict:
            return await timeout_node(state)
        
        return wrapper
    return decorator


# ========== 生产图构建器 ==========

class ProductionGraphBuilder:
    """
    生产环境图构建器
    
    提供便捷的方式构建带有所有生产增强的图
    """
    
    def __init__(self, config: Optional[ProductionConfig] = None):
        """
        初始化构建器
        
        Args:
            config: 生产配置
        """
        self.config = config or ProductionConfig()
        
        # 跟踪已创建的节点和图
        self._wrapped_nodes: dict[str, Any] = {}
        self._wrapped_graphs: dict[str, MonitoredGraph] = {}
    
    def wrap_node(
        self,
        node: Callable,
        node_name: Optional[str] = None,
        enable_retry: bool = True,
        enable_timeout: bool = True,
        enable_guardrails: bool = True,
        require_approval_type: Optional[str] = None,
        custom_timeout: Optional[float] = None,
        on_retry: Optional[Callable] = None,
        on_timeout: Optional[Callable] = None
    ) -> Callable:
        """
        包装节点添加生产特性
        
        Args:
            node: 原始节点
            node_name: 节点名称
            enable_retry: 启用重试
            enable_timeout: 启用超时
            enable_guardrails: 启用护栏
            require_approval_type: 需要的审批类型
            custom_timeout: 自定义超时时间
            on_retry: 重试回调
            on_timeout: 超时回调
        
        Returns:
            包装后的节点
        """
        node_name = node_name or getattr(node, '__name__', 'unknown_node')
        wrapped = node
        timeout_val = custom_timeout if custom_timeout is not None else self.config.node_timeout
        
        # 超时
        if enable_timeout:
            wrapped = TimeoutNode(
                wrapped,
                timeout=timeout_val,
                node_name=node_name,
                on_timeout=on_timeout
            )
        
        # 重试
        if enable_retry:
            wrapped = RetryableNode(
                wrapped,
                config=self.config,
                node_name=node_name,
                on_retry=on_retry
            )
        
        # 护栏
        if enable_guardrails and self.config.enable_guardrails:
            wrapped = GuardrailedNode(wrapped, config=self.config)
        
        # 审批
        if require_approval_type and self.config.enable_human_approval:
            original_wrapped = wrapped
            approval = HumanApprovalNode(
                approval_type=require_approval_type,
                config=self.config
            )
            
            async def with_approval(state):
                approval_result = await approval(state)
                if approval_result.get("metadata", {}).get("approval_status") != "approved":
                    return approval_result
                return await original_wrapped({**state, **approval_result})
            
            wrapped = with_approval
        
        # 记录
        self._wrapped_nodes[node_name] = wrapped
        
        return wrapped
    
    def wrap_graph(
        self,
        graph: Any,
        name: str,
        max_concurrent: int = 10
    ) -> MonitoredGraph:
        """
        包装图添加监控
        
        Args:
            graph: 原始图
            name: 图名称
            max_concurrent: 最大并发数
        
        Returns:
            MonitoredGraph 实例
        """
        monitored = MonitoredGraph(
            graph,
            name,
            config=self.config,
            max_concurrent=max_concurrent
        )
        self._wrapped_graphs[name] = monitored
        return monitored
    
    def get_all_stats(self) -> dict:
        """获取所有统计信息"""
        node_stats = {}
        for name, node in self._wrapped_nodes.items():
            if hasattr(node, 'get_stats'):
                node_stats[name] = node.get_stats()
            elif hasattr(node, 'get_retry_stats'):
                node_stats[name] = node.get_retry_stats()
        
        graph_stats = {}
        for name, graph in self._wrapped_graphs.items():
            graph_stats[name] = graph.get_stats()
        
        return {
            "nodes": node_stats,
            "graphs": graph_stats
        }
    
    def health_check(self) -> dict:
        """执行整体健康检查"""
        issues = []
        
        for name, graph in self._wrapped_graphs.items():
            graph_health = graph.health_check()
            if not graph_health["healthy"]:
                issues.extend([f"{name}: {issue}" for issue in graph_health["issues"]])
        
        return {
            "healthy": len(issues) == 0,
            "issues": issues,
            "graphs_count": len(self._wrapped_graphs),
            "nodes_count": len(self._wrapped_nodes)
        }
    
    def reset_all_stats(self):
        """重置所有统计"""
        for node in self._wrapped_nodes.values():
            if hasattr(node, 'reset_stats'):
                node.reset_stats()
        
        for graph in self._wrapped_graphs.values():
            graph.reset_stats()


# ========== 便捷函数 ==========

def create_production_graph(
    graph: Any,
    name: str,
    config: Optional[ProductionConfig] = None
) -> MonitoredGraph:
    """
    创建生产环境图
    
    便捷函数，快速创建带监控的图
    """
    return MonitoredGraph(graph, name, config=config)


def get_production_builder(
    config: Optional[ProductionConfig] = None
) -> ProductionGraphBuilder:
    """
    获取生产图构建器
    """
    return ProductionGraphBuilder(config=config)
