"""
LangGraph 图构建器

支持：
1. 从现有 WorkflowDefinition 转换为 LangGraph
2. 预定义图模式（ReAct、Plan-Execute、Supervisor）
3. 高级模式（Tree of Thought、LATS、Self-Discover、Reflexion）
4. 自定义图构建

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 超时控制
- 错误处理和重试
- 配置验证
"""

import asyncio
import logging
import time
from typing import Any, Callable, Optional

from langgraph.graph import StateGraph, END

from agent.core import AgentState as CoreAgentState, AgentConfig
from agent.planner import PlanningStrategy
from agent.workflow import WorkflowDefinition, WorkflowStep, StepType

from .state import (
    # 核心状态类型
    LangGraphState,
    MultiAgentState,
    PlanExecuteState,
    ReflectionState,
    WorkflowState,
    # 高级状态类型（用于 patterns 模块）
    TreeOfThoughtState,
    LATSState,
    SelfDiscoverState,
    ReflexionState,
    # 状态工厂函数
    create_initial_state,
    create_multi_agent_state,
    create_reflection_state,
    create_plan_execute_state,
    # 高级状态工厂（预留给 patterns 模块）
    create_tree_of_thought_state,
    create_lats_state,
    create_self_discover_state,
    create_reflexion_state,
    # 状态工具函数
    validate_state,
    validate_state_transition,
    merge_states,
    copy_state,
    reset_state,
    create_state_snapshot,
    restore_from_snapshot,
    get_state_summary,
    extract_execution_history,
    STATE_VERSION,
    STATE_TYPES,
)
from .nodes import (
    # 核心节点类
    AgentNode,
    SkillNode,
    PlannerNode,
    # 节点工厂
    NodeFactory,
    # 包装函数
    wrap_node_with_timeout,
    wrap_node_with_retry,
)

# 监控模块（可选）
from common.monitoring import get_monitoring

logger = logging.getLogger(__name__)


class LangGraphBuilder:
    """
    LangGraph 图构建器
    
    支持：
    1. 从现有 WorkflowDefinition 转换
    2. 预定义模式（ReAct、Plan-Execute、Supervisor）
    3. 高级模式（Tree of Thought、LATS、Self-Discover、Reflexion）
    4. 自定义图构建
    """
    
    def __init__(
        self,
        checkpointer: Optional[Any] = None,
        node_timeout: float = 60.0,
        enable_monitoring: bool = True,
        memory_system: Optional[Any] = None,
        llm_client: Optional[Any] = None,
        enable_state_validation: bool = True,
        enable_node_retry: bool = True,
        max_node_retries: int = 2,
        retry_delay: float = 0.5
    ):
        """
        初始化构建器
        
        Args:
            checkpointer: LangGraph 检查点存储器
            node_timeout: 节点默认超时时间（秒）
            enable_monitoring: 是否启用监控
            memory_system: 记忆系统实例
            llm_client: 默认 LLM 客户端
            enable_state_validation: 是否启用状态验证
            enable_node_retry: 是否启用节点重试
            max_node_retries: 最大重试次数
            retry_delay: 重试间隔（秒）
        """
        self.checkpointer = checkpointer
        self.node_timeout = node_timeout
        self._memory = memory_system
        self._llm_client = llm_client
        self._enable_state_validation = enable_state_validation
        self._enable_node_retry = enable_node_retry
        self._max_node_retries = max_node_retries
        self._retry_delay = retry_delay
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 节点工厂 - 统一管理节点创建
        self._node_factory = NodeFactory(
            llm_client=llm_client,
            memory_system=memory_system,
            default_timeout=node_timeout,
            enable_monitoring=enable_monitoring
        )
        
        # 构建的图缓存
        self._built_graphs: dict[str, Any] = {}
        
        # 状态快照存储
        self._state_snapshots: dict[str, dict] = {}
        
        # 统计信息
        self._build_count = 0
        self._total_build_time = 0.0
        self._validation_errors: list[dict] = []
        
        logger.info(
            "LangGraphBuilder initialized: timeout=%.1fs, validation=%s, retry=%s, version=%s",
            node_timeout, enable_state_validation, enable_node_retry, STATE_VERSION
        )

    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[dict[str, str]] = None):
        """异步记录指标（非阻塞）"""
        if not self._monitoring or not self._monitoring.metrics:
            return

        async def _record():
            try:
                metric_func = getattr(self._monitoring.metrics, method, None)
                if metric_func:
                    if labels:
                        await metric_func(name, value, labels=labels)
                    else:
                        await metric_func(name, value)
            except Exception as e:
                logger.warning("Failed to record metric %s: %s", name, e)

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_record())
        except RuntimeError:
            # 如果没有运行中的事件循环（例如在同步初始化期间），我们可能需要跳过或使用其他方式
            # 对于构建阶段的指标，如果是同步上下文且无循环，暂时忽略或仅日志
            logger.debug("Skipping metric %s (no running loop)", name)
    
    # ========== 工作流转换 ==========
    
    def from_workflow(
        self,
        workflow: WorkflowDefinition,
        cache_key: Optional[str] = None
    ) -> Any:
        """
        从现有 WorkflowDefinition 转换为 LangGraph
        
        将 workflow.yaml 定义的工作流转换为 StateGraph
        
        Args:
            workflow: 工作流定义
            cache_key: 缓存键，用于复用已构建的图
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        # ========== 高级模式调度 ==========
        # 根据 category 或 tags 自动选择特定的图构建方法
        
        category = workflow.category.lower() if workflow.category else ""
        tags = set(workflow.tags or [])
        variables = workflow.variables or {}
        
        # 1. Tree of Thought
        if category == "tree_of_thought" or "tree_of_thought" in tags:
            compiled = self.build_tree_of_thought_graph(
                branching_factor=int(variables.get("branching_factor", 3)),
                max_depth=int(variables.get("max_depth", 4)),
                beam_width=int(variables.get("beam_width", 2)),
                llm_client=self._llm_client,
                cache_key=cache_key,
                graph_name=workflow.name,
                tags=workflow.tags,
                metadata=workflow.metadata
            )
            return compiled
            
        # 2. LATS (Language Agent Tree Search)
        elif category == "lats" or "lats" in tags:
            compiled = self.build_lats_graph(
                max_iterations=int(variables.get("max_iterations", 10)),
                exploration_weight=float(variables.get("exploration_weight", 1.414)),
                num_actions=int(variables.get("num_actions", 3)),
                simulation_depth=int(variables.get("simulation_depth", 5)),
                llm_client=self._llm_client,
                cache_key=cache_key
            )
            return compiled
            
        # 3. Reflexion
        elif category == "reflexion" or "reflexion" in tags:
            compiled = self.build_reflexion_graph(
                max_iterations=int(variables.get("max_iterations", 3)),
                llm_client=self._llm_client,
                enable_experience_replay=bool(variables.get("enable_experience_replay", True)),
                cache_key=cache_key
            )
            return compiled
            
        # 4. Self-Discover
        elif category == "self_discover" or "self_discover" in tags:
            compiled = self.build_self_discover_graph(
                max_modules=int(variables.get("max_modules", 5)),
                enable_meta_learning=bool(variables.get("enable_meta_learning", True)),
                llm_client=self._llm_client,
                cache_key=cache_key
            )
            return compiled
            
        # 5. Plan & Execute
        elif category == "plan_execute" or "plan_execute" in tags:
            compiled = self.build_plan_execute_graph(
                max_replans=int(variables.get("max_replans", 3)),
                llm_client=self._llm_client,
                cache_key=cache_key,
                task_id=variables.get("task_id")
            )
            return compiled
            
        # 6. Supervisor Multi-Agent
        elif category == "supervisor" or "supervisor" in tags:
            workers = variables.get("workers", [])
            compiled = self.build_supervisor_graph(
                workers=workers,
                worker_configs=variables.get("worker_configs"),
                max_rounds=int(variables.get("max_rounds", 10)),
                llm_client=self._llm_client,
                cache_key=cache_key,
                task_id=variables.get("task_id")
            )
            return compiled
            
        # 7. ReAct (Standard Agent)
        elif category == "react" or "react" in tags:
            compiled = self.build_react_graph(
                max_iterations=int(variables.get("max_iterations", 10)),
                llm_client=self._llm_client,
                cache_key=cache_key,
                task_id=variables.get("task_id")
            )
            return compiled
        
        # ========== 标准工作流转换 ==========
        
        start_time = time.time()
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("build_workflow_graph")
            span.add_tag("workflow_id", workflow.workflow_id)
            span.add_tag("workflow_name", workflow.name)
        
        try:
            graph = StateGraph(WorkflowState)
            
            # 添加初始化节点
            async def init_workflow(_state: WorkflowState) -> dict:
                return {
                    "workflow_id": workflow.workflow_id,
                    "workflow_name": workflow.name,
                    "variables": workflow.variables.copy(),
                    "step_results": {},
                    "start_time": time.time()
                }
            
            graph.add_node("__init__", init_workflow)
            
            # 转换每个步骤为节点
            step_ids = []
            for step in workflow.steps:
                node = self._step_to_node(step)
                # 包装节点以添加超时控制
                wrapped_node = self._wrap_node_with_timeout(node, step.step_id)
                graph.add_node(step.step_id, wrapped_node)
                step_ids.append(step.step_id)
            
            # 设置边和条件
            graph.set_entry_point("__init__")
            
            if step_ids:
                graph.add_edge("__init__", step_ids[0])
                
                for i, step in enumerate(workflow.steps):
                    if step.conditions:
                        # 条件分支
                        graph.add_conditional_edges(
                            step.step_id,
                            self._build_condition_router(step.conditions, step_ids),
                            self._get_condition_targets(step.conditions, step_ids)
                        )
                    elif i < len(workflow.steps) - 1:
                        # 顺序执行
                        graph.add_edge(step.step_id, workflow.steps[i + 1].step_id)
                    else:
                        # 最后一步
                        graph.add_edge(step.step_id, END)
            else:
                graph.add_edge("__init__", END)
            
            compiled = graph.compile(checkpointer=self.checkpointer)
            
            # 更新统计
            build_time = time.time() - start_time
            self._build_count += 1
            self._total_build_time += build_time
            
            # 缓存
            if cache_key:
                self._built_graphs[cache_key] = compiled
            
            logger.info(
                "Built workflow graph: %s with %d steps in %.2fs",
                workflow.name, len(step_ids), build_time
            )
            
            if self._monitoring:
                self._record_metric_async(
                    "counter_inc",
                    "langgraph_build_total",
                    labels={"type": "workflow", "name": workflow.name}
                )
                self._record_metric_async(
                    "histogram_observe",
                    "langgraph_build_duration_seconds",
                    build_time,
                    labels={"type": "workflow"}
                )
            
            return compiled
            
        except Exception as e:
            logger.error("Failed to build workflow graph: %s", e)
            if self._monitoring:
                self._record_metric_async(
                    "counter_inc",
                    "langgraph_build_error_total",
                    labels={"type": "workflow", "error": type(e).__name__}
                )
                if span:
                    span.add_tag("error", str(e))
            raise
        finally:
            pass  # 同步函数中不能使用 await
    
    def _wrap_node_with_timeout(
        self,
        node: Callable,
        node_id: str,
        timeout: Optional[float] = None
    ) -> Callable:
        """
        包装节点以添加超时控制、监控和错误处理
        
        特性：
        1. 超时控制
        2. 监控集成（Trace & Metrics）
        3. 错误捕获和标准化返回
        """
        actual_timeout = timeout or self.node_timeout
        
        async def wrapped_node(state: LangGraphState) -> dict:
            start_time = time.time()
            span = None
            
            # 开启 Trace
            if self._monitoring:
                span = self._monitoring.tracer.start_trace(f"node_execution.{node_id}")
                span.add_tag("node_id", node_id)
                span.add_tag("timeout", str(actual_timeout))
            
            try:
                # 执行节点逻辑
                result = await asyncio.wait_for(
                    node(state),
                    timeout=actual_timeout
                )
                
                # 记录成功指标
                duration = time.time() - start_time
                if self._monitoring:
                    self._record_metric_async(
                        "histogram_observe",
                        "langgraph_node_duration_seconds",
                        duration,
                        labels={"node_id": node_id, "status": "success"}
                    )
                    span.add_tag("duration", str(duration))
                    await self._monitoring.tracer.finish_span(span)
                
                return result
                
            except asyncio.TimeoutError:
                duration = time.time() - start_time
                logger.error("Node %s timed out after %.1fs", node_id, actual_timeout)
                
                # 记录超时指标
                if self._monitoring:
                    self._record_metric_async(
                        "counter_inc",
                        "langgraph_node_timeout_total",
                        labels={"node_id": node_id}
                    )
                    if span:
                        await self._monitoring.tracer.finish_span(span, status="error", error=f"Timeout after {actual_timeout}s")
                
                return {
                    "error": f"Node {node_id} timed out after {actual_timeout}s",
                    "agent_state": CoreAgentState.ERROR,
                    "execution_time": duration
                }
                
            except Exception as e:
                duration = time.time() - start_time
                logger.error("Node %s failed: %s", node_id, e, exc_info=True)
                
                # 记录错误指标
                if self._monitoring:
                    self._record_metric_async(
                        "counter_inc",
                        "langgraph_node_error_total",
                        labels={"node_id": node_id, "error_type": type(e).__name__}
                    )
                    if span:
                        await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                
                return {
                    "error": str(e),
                    "agent_state": CoreAgentState.ERROR,
                    "execution_time": duration
                }
        
        return wrapped_node
    
    def _step_to_node(self, step: WorkflowStep) -> Callable:
        """将工作流步骤转换为 LangGraph 节点"""
        if step.type == StepType.SKILL:
            skill_id = step.config.get("skill_id", step.step_id)
            return SkillNode(skill_id)
        
        elif step.type == StepType.AGENT:
            config = AgentConfig(**step.config) if step.config else AgentConfig()
            return AgentNode(agent_config=config)
        
        elif step.type == StepType.APPROVAL:
            return self._create_approval_node(step)
        
        elif step.type == StepType.DELAY:
            return self._create_delay_node(step)
        
        elif step.type == StepType.WEBHOOK:
            return self._create_webhook_node(step)
        
        else:
            return self._create_passthrough_node()
    
    def _build_condition_router(
        self,
        conditions: list[dict],
        step_ids: list[str]
    ) -> Callable[[LangGraphState], str]:
        """构建条件路由函数"""
        def router(state: LangGraphState) -> str:
            for condition in conditions:
                if_expr = condition.get("if")
                if if_expr and self._evaluate_condition(if_expr, state):
                    goto = condition.get("goto", END)
                    return goto if goto in step_ids or goto == END else END
            
            # 默认分支
            for condition in conditions:
                if "else" in condition:
                    goto = condition.get("else", END)
                    return goto if goto in step_ids or goto == END else END
            
            return END
        
        return router
    
    def _get_condition_targets(
        self,
        conditions: list[dict],
        step_ids: list[str]
    ) -> dict[str, str]:
        """获取条件分支的目标映射"""
        targets = {}
        for condition in conditions:
            if "goto" in condition:
                goto = condition["goto"]
                if goto in step_ids:
                    targets[goto] = goto
            if "else" in condition:
                else_goto = condition["else"]
                if else_goto in step_ids:
                    targets[else_goto] = else_goto
        targets[END] = END
        return targets
    
    def _evaluate_condition(
        self,
        condition: Optional[str],
        state: LangGraphState
    ) -> bool:
        """评估条件表达式"""
        if condition is None:
            return False
        
        import re
        
        # 简单的模板替换
        result = condition
        
        # 替换 steps.xxx.result 格式
        step_pattern = r'\{\{\s*steps\.(\w+)\.(\w+)\s*\}\}'
        for match in re.finditer(step_pattern, condition):
            step_id = match.group(1)
            attr = match.group(2)
            step_results = state.get("step_results", {})
            value = step_results.get(step_id, {}).get(attr, "")
            result = result.replace(match.group(0), repr(value))
        
        # 替换 state.xxx 格式
        state_pattern = r'\{\{\s*(\w+)\s*\}\}'
        for match in re.finditer(state_pattern, result):
            key = match.group(1)
            value = state.get(key, "")
            result = result.replace(match.group(0), repr(value))
        
        try:
            # 安全评估：只允许比较操作
            # 生产环境应使用更安全的表达式评估器
            return bool(eval(result))  # pylint: disable=eval-used
        except Exception:
            return False
    
    def _create_approval_node(self, step: WorkflowStep) -> Callable:
        """创建审批节点"""
        async def approval_node(state: LangGraphState) -> dict:
            return {
                "agent_state": CoreAgentState.WAITING,
                "metadata": {
                    **state.get("metadata", {}),
                    "approval_required": True,
                    "approvers": step.config.get("approvers", []),
                    "timeout": step.config.get("timeout", 3600),
                    "step_id": step.step_id
                }
            }
        return approval_node
    
    def _create_delay_node(self, step: WorkflowStep) -> Callable:
        """创建延迟节点"""
        async def delay_node(_state: LangGraphState) -> dict:
            delay_seconds = step.config.get("seconds", 0)
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            return {}
        
        return delay_node
    
    def _create_webhook_node(self, step: WorkflowStep) -> Callable:
        """创建 Webhook 节点"""
        async def webhook_node(state: LangGraphState) -> dict:
            import httpx
            
            url = step.config.get("url", "")
            method = step.config.get("method", "POST")
            payload = step.config.get("payload", {})
            
            # 替换变量
            url = self._substitute_variables(url, state)
            payload = self._substitute_dict_variables(payload, state)
            
            try:
                async with httpx.AsyncClient() as client:
                    if method.upper() == "GET":
                        response = await client.get(url, params=payload)
                    else:
                        response = await client.post(url, json=payload)
                    
                    return {
                        "step_results": {
                            step.step_id: {
                                "status_code": response.status_code,
                                "body": response.text
                            }
                        }
                    }
            except Exception as e:
                return {"error": str(e)}
        
        return webhook_node
    
    def _create_passthrough_node(self) -> Callable:
        """创建透传节点"""
        async def passthrough(_state: LangGraphState) -> dict:
            return {}
        return passthrough
    
    def _substitute_variables(self, text: str, state: LangGraphState) -> str:
        """替换文本中的变量"""
        import re
        
        pattern = r'\{\{\s*(\w+(?:\.\w+)*)\s*\}\}'
        
        def replace(match):
            path = match.group(1).split('.')
            value = state
            for key in path:
                if isinstance(value, dict):
                    value = value.get(key, "")
                else:
                    value = getattr(value, key, "")
            return str(value)
        
        return re.sub(pattern, replace, text)
    
    def _substitute_dict_variables(
        self,
        data: dict,
        state: LangGraphState
    ) -> dict:
        """替换字典中的变量"""
        result = {}
        for key, value in data.items():
            if isinstance(value, str):
                result[key] = self._substitute_variables(value, state)
            elif isinstance(value, dict):
                result[key] = self._substitute_dict_variables(value, state)
            else:
                result[key] = value
        return result
    
    # ========== 预定义图模式 ==========
    
    def build_react_graph(
        self,
        agent_config: Optional[AgentConfig] = None,
        max_iterations: int = 10,
        enable_memory: bool = True,
        llm_client: Optional[Any] = None,
        cache_key: Optional[str] = None,
        enable_retry: Optional[bool] = None,
        task_id: Optional[str] = None
    ) -> Any:
        """
        构建 ReAct 循环图
        
        基于现有 AgentCore 的 ReAct 实现
        
        Args:
            agent_config: 智能体配置
            max_iterations: 最大迭代次数
            enable_memory: 是否启用记忆检索
            llm_client: LLM客户端
            cache_key: 缓存键
            enable_retry: 是否启用节点重试（覆盖全局设置）
            task_id: 任务ID（用于初始状态）
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached ReAct graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        start_time = time.time()
        use_retry = enable_retry if enable_retry is not None else self._enable_node_retry
        actual_llm = llm_client or self._llm_client
        
        config = agent_config or AgentConfig(max_iterations=max_iterations)
        
        graph = StateGraph(LangGraphState)
        
        # 使用状态工厂创建初始状态
        async def init_react(_state: LangGraphState) -> dict:
            initial = create_initial_state(
                task_id=task_id,
                input_text=_state.get("input", ""),
                max_iterations=max_iterations
            )
            # 只返回需要更新的字段
            return {
                "task_id": initial["task_id"],
                "trace_id": initial["trace_id"],
                "span_id": initial["span_id"],
                "start_time": initial["start_time"],
                "last_update": initial["last_update"],
                "iteration": 0,
                "agent_state": CoreAgentState.IDLE,
                "state_version": STATE_VERSION
            }
        
        graph.add_node("__init__", init_react)
        
        # 使用节点工厂创建节点
        if enable_memory:
            memory_node = self._node_factory.create_memory_node(
                memory_system=self._memory,
                retrieve_k=5
            )
            graph.add_node("memory", memory_node)
        
        # 创建智能体节点
        agent_node = self._node_factory.create_agent_node(
            name="react_agent",
            config=config,
            llm_client=actual_llm
        )
        
        # 根据配置决定是否添加重试包装
        if use_retry:
            wrapped_agent = wrap_node_with_retry(
                wrap_node_with_timeout(agent_node, self.node_timeout),
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
        else:
            wrapped_agent = self._wrap_node_with_timeout(agent_node, "agent")
        
        graph.add_node("agent", wrapped_agent)
        
        # 添加状态验证节点（可选）
        if self._enable_state_validation:
            async def validate_state_node(state: LangGraphState) -> dict:
                is_valid, errors = validate_state(state)
                if not is_valid:
                    logger.warning("State validation errors: %s", errors)
                    self._validation_errors.append({
                        "time": time.time(),
                        "errors": errors,
                        "task_id": state.get("task_id")
                    })
                return {"last_update": time.time()}
            
            graph.add_node("__validate__", validate_state_node)
        
        # 路由函数（增强版）
        def should_continue(state: LangGraphState) -> str:
            agent_state = state.get("agent_state")
            
            # 验证状态转换
            if self._enable_state_validation and agent_state:
                prev_state = state.get("metadata", {}).get("prev_agent_state")
                if prev_state and not validate_state_transition(prev_state, agent_state):
                    logger.warning("Invalid state transition: %s -> %s", prev_state, agent_state)
            
            if agent_state == CoreAgentState.FINISHED:
                return "end"
            if agent_state == CoreAgentState.ERROR:
                return "end"
            if state.get("iteration", 0) >= max_iterations:
                logger.warning("Max iterations reached: %d", max_iterations)
                return "end"
            if state.get("output"):
                return "end"
            
            return "continue"
        
        # 设置边
        graph.set_entry_point("__init__")
        
        if enable_memory:
            graph.add_edge("__init__", "memory")
            if self._enable_state_validation:
                graph.add_edge("memory", "__validate__")
                graph.add_edge("__validate__", "agent")
            else:
                graph.add_edge("memory", "agent")
        else:
            if self._enable_state_validation:
                graph.add_edge("__init__", "__validate__")
                graph.add_edge("__validate__", "agent")
            else:
                graph.add_edge("__init__", "agent")
        
        graph.add_conditional_edges(
            "agent",
            should_continue,
            {"continue": "agent", "end": END}
        )
        
        compiled = graph.compile(checkpointer=self.checkpointer)
        
        # 更新统计和缓存
        build_time = time.time() - start_time
        self._build_count += 1
        self._total_build_time += build_time
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        logger.info(
            "Built ReAct graph in %.2fs (memory=%s, retry=%s, validation=%s)",
            build_time, enable_memory, use_retry, self._enable_state_validation
        )
        
        if self._monitoring:
            self._record_metric_async(
                "counter_inc",
                "langgraph_build_total",
                labels={"type": "react"}
            )
            self._record_metric_async(
                "histogram_observe",
                "langgraph_build_duration_seconds",
                build_time,
                labels={"type": "react"}
            )
        
        return compiled
    
    def build_plan_execute_graph(
        self,
        strategy: PlanningStrategy = PlanningStrategy.PLAN_EXECUTE,
        max_replans: int = 3,
        llm_client: Optional[Any] = None,
        cache_key: Optional[str] = None,
        enable_retry: Optional[bool] = None,
        task_id: Optional[str] = None,
        enable_progress_tracking: bool = True
    ) -> Any:
        """
        构建 Plan-and-Execute 图
        
        基于现有 Planner 模块
        
        Args:
            strategy: 规划策略
            max_replans: 最大重规划次数
            llm_client: LLM客户端
            cache_key: 缓存键
            enable_retry: 是否启用节点重试
            task_id: 任务ID
            enable_progress_tracking: 是否启用进度跟踪
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached Plan-Execute graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        start_time = time.time()
        use_retry = enable_retry if enable_retry is not None else self._enable_node_retry
        actual_llm = llm_client or self._llm_client
        
        graph = StateGraph(PlanExecuteState)
        
        # 使用状态工厂创建初始状态
        async def init_plan_execute(_state: PlanExecuteState) -> dict:
            initial = create_plan_execute_state(
                task_id=task_id,
                input_text=_state.get("input", ""),
                max_replans=max_replans,
                strategy=strategy
            )
            return {
                "task_id": initial["task_id"],
                "trace_id": initial["trace_id"],
                "span_id": initial["span_id"],
                "start_time": initial["start_time"],
                "last_update": initial["last_update"],
                "current_step_index": 0,
                "replan_count": 0,
                "max_replans": max_replans,
                "should_replan": False,
                "plan_version": 0,
                "total_steps": 0,
                "completed_steps": 0,
                "progress_percentage": 0.0,
                "planning_strategy": strategy,
                "state_version": STATE_VERSION
            }
        
        graph.add_node("__init__", init_plan_execute)
        
        # 使用节点工厂创建节点
        memory_node = self._node_factory.create_memory_node(
            memory_system=self._memory,
            retrieve_k=5
        )
        graph.add_node("memory", memory_node)
        
        planner_node = self._node_factory.create_planner_node(
            strategy=strategy,
            llm_client=actual_llm
        )
        
        # 根据配置添加重试包装
        if use_retry:
            wrapped_planner = wrap_node_with_retry(
                self._wrap_node_with_timeout(planner_node, "planner"),
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
        else:
            wrapped_planner = self._wrap_node_with_timeout(planner_node, "planner")
        
        graph.add_node("planner", wrapped_planner)
        
        executor_node = self._create_plan_executor(actual_llm)
        wrapped_executor = self._wrap_node_with_timeout(executor_node, "executor")
        if use_retry:
            wrapped_executor = wrap_node_with_retry(
                wrapped_executor,
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
        graph.add_node("executor", wrapped_executor)
        
        replanner_node = self._create_replanner(actual_llm)
        graph.add_node("replanner", self._wrap_node_with_timeout(replanner_node, "replanner"))
        
        # 进度跟踪节点（可选）
        if enable_progress_tracking:
            async def update_progress(state: PlanExecuteState) -> dict:
                plan = state.get("plan")
                if plan is None:
                    return {}
                
                steps_list = list(plan.steps) if plan.steps else []
                total = len(steps_list)
                completed = state.get("current_step_index", 0)
                
                progress = (completed / total * 100) if total > 0 else 0
                
                return {
                    "total_steps": total,
                    "completed_steps": completed,
                    "progress_percentage": round(progress, 1),
                    "last_update": time.time()
                }
            
            graph.add_node("__progress__", update_progress)
        
        # 状态验证节点（可选）
        if self._enable_state_validation:
            async def validate_plan_state(state: PlanExecuteState) -> dict:
                is_valid, errors = validate_state(state)
                if not is_valid:
                    logger.warning("Plan state validation errors: %s", errors)
                    self._validation_errors.append({
                        "time": time.time(),
                        "errors": errors,
                        "task_id": state.get("task_id"),
                        "step_index": state.get("current_step_index")
                    })
                return {}
            
            graph.add_node("__validate__", validate_plan_state)
        
        # 路由函数（增强版）
        def should_continue_or_replan(state: PlanExecuteState) -> str:
            # 检查是否有错误需要重规划
            if state.get("should_replan"):
                replan_count = state.get("replan_count", 0)
                if replan_count < max_replans:
                    logger.info("Replanning (attempt %d/%d): %s", 
                               replan_count + 1, max_replans, state.get("replan_reason"))
                    return "replan"
                logger.warning("Max replans reached: %d", max_replans)
                return "end"
            
            # 检查计划是否完成
            plan = state.get("plan")
            if plan is None:
                return "end"
            
            current_idx = state.get("current_step_index", 0)
            steps_list = list(plan.steps) if plan.steps else []
            if current_idx >= len(steps_list):
                return "end"
            
            return "execute"
        
        # 设置边
        graph.set_entry_point("__init__")
        graph.add_edge("__init__", "memory")
        graph.add_edge("memory", "planner")
        
        if enable_progress_tracking:
            graph.add_edge("planner", "__progress__")
            if self._enable_state_validation:
                graph.add_edge("__progress__", "__validate__")
                graph.add_edge("__validate__", "executor")
            else:
                graph.add_edge("__progress__", "executor")
        else:
            if self._enable_state_validation:
                graph.add_edge("planner", "__validate__")
                graph.add_edge("__validate__", "executor")
            else:
                graph.add_edge("planner", "executor")
        
        graph.add_conditional_edges(
            "executor",
            should_continue_or_replan,
            {"execute": "executor", "replan": "replanner", "end": END}
        )
        graph.add_edge("replanner", "executor")
        
        compiled = graph.compile(checkpointer=self.checkpointer)
        
        # 更新统计和缓存
        build_time = time.time() - start_time
        self._build_count += 1
        self._total_build_time += build_time
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        logger.info(
            "Built Plan-Execute graph in %.2fs (strategy=%s, max_replans=%d, progress=%s)",
            build_time, strategy.value, max_replans, enable_progress_tracking
        )
        
        if self._monitoring:
            self._record_metric_async(
                "counter_inc",
                "langgraph_build_total",
                labels={"type": "plan_execute"}
            )
            self._record_metric_async(
                "histogram_observe",
                "langgraph_build_duration_seconds",
                build_time,
                labels={"type": "plan_execute"}
            )
        
        return compiled
    
    def _create_plan_executor(self, llm_client: Optional[Any] = None) -> Callable:
        """创建计划执行器节点"""
        try:
            from skills.executor import get_skill_executor
            from skills.models import SkillRequest
            import uuid
            
            skill_executor = get_skill_executor()
        except ImportError:
            skill_executor = None
            SkillRequest = None
        
        async def execute_step(state: PlanExecuteState) -> dict:
            plan = state.get("plan")
            idx = state.get("current_step_index", 0)
            
            if plan is None:
                return {"agent_state": CoreAgentState.FINISHED}
            
            # 显式转换为列表以满足静态分析
            steps_list = list(plan.steps) if plan.steps else []
            if idx >= len(steps_list):
                return {"agent_state": CoreAgentState.FINISHED}
            
            step = steps_list[idx]
            step.start()
            
            try:
                if step.action and skill_executor and SkillRequest:
                    # 创建标准化的技能请求
                    request = SkillRequest(
                        skill_id=step.action,
                        task_id=state.get("task_id", str(uuid.uuid4())),
                        request_id=str(uuid.uuid4()),
                        params=step.action_input or {}
                    )
                    result = await skill_executor.execute(request)
                    output = result.result if hasattr(result, 'result') else str(result)
                    step.complete(output)
                else:
                    # 使用 Agent 执行
                    agent_node = AgentNode(llm_client=llm_client)
                    work_state = dict(state)
                    work_state["input"] = step.description
                    result = await agent_node(work_state)
                    step.complete(result.get("output", ""))
                
                from agent.core import ReActStep
                return {
                    "current_step_index": idx + 1,
                    "react_steps": [
                        ReActStep(
                            step=idx + 1,
                            thought=step.description,
                            action=step.action,
                            action_input=step.action_input,
                            observation=str(step.result)[:500]
                        )
                    ],
                    "should_replan": False
                }
            except Exception as e:
                step.fail(str(e))
                return {
                    "error": str(e),
                    "should_replan": True,
                    "replan_reason": str(e)
                }
        
        return execute_step
    
    def _create_replanner(self, llm_client: Optional[Any] = None) -> Callable:
        """创建重规划节点"""
        async def replan(state: PlanExecuteState) -> dict:
            planner_node = PlannerNode(llm_client=llm_client)
            
            # 添加执行历史到上下文
            context = {
                "previous_plan": state.get("plan"),
                "executed_steps": state.get("react_steps"),
                "error": state.get("error"),
                "replan_reason": state.get("replan_reason")
            }
            
            # 更新输入，包含重规划上下文
            new_input = f"""
原始任务: {state.get('input', '')}

之前的执行情况:
{context}

请重新规划以完成任务。
"""
            
            new_state = dict(state)
            new_state["input"] = new_input
            new_state["retrieved_context"] = [context]
            
            result = await planner_node(new_state)
            
            return {
                **result,
                "current_step_index": 0,
                "error": None,
                "should_replan": False,
                "replan_count": state.get("replan_count", 0) + 1
            }
        
        return replan
    
    def build_supervisor_graph(
        self,
        workers: list[str],
        worker_configs: Optional[dict[str, dict]] = None,
        llm_client: Optional[Any] = None,
        max_rounds: int = 10,
        enable_human_interrupt: bool = True,
        cache_key: Optional[str] = None,
        enable_retry: Optional[bool] = None,
        task_id: Optional[str] = None,
        enable_deadlock_detection: bool = True
    ) -> Any:
        """
        构建 Supervisor 多智能体图
        
        基于现有 MultiAgentSystem
        
        Args:
            workers: 工作智能体名称列表
            worker_configs: 工作者配置字典 {name: config}
            llm_client: LLM客户端
            max_rounds: 最大轮次
            enable_human_interrupt: 是否启用人工干预
            cache_key: 缓存键
            enable_retry: 是否启用节点重试
            task_id: 任务ID
            enable_deadlock_detection: 是否启用死锁检测
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached Supervisor graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        start_time = time.time()
        use_retry = enable_retry if enable_retry is not None else self._enable_node_retry
        actual_llm = llm_client or self._llm_client
        
        from agent.multi_agent import AgentRole
        
        graph = StateGraph(MultiAgentState)
        
        # 使用状态工厂创建初始状态
        async def init_supervisor(_state: MultiAgentState) -> dict:
            initial = create_multi_agent_state(
                task_id=task_id,
                input_text=_state.get("input", ""),
                agents=workers,
                max_rounds=max_rounds
            )
            return {
                "task_id": initial["task_id"],
                "trace_id": initial["trace_id"],
                "span_id": initial["span_id"],
                "start_time": initial["start_time"],
                "last_update": initial["last_update"],
                "rounds_completed": 0,
                "max_rounds": max_rounds,
                "available_agents": workers,
                "agent_status": {w: "idle" for w in workers},
                "collaboration_results": {},
                "supervisor_decisions": [],
                "delegation_count": 0,
                "state_version": STATE_VERSION
            }
        
        graph.add_node("__init__", init_supervisor)
        
        # 使用节点工厂创建监督者节点
        supervisor_node = self._node_factory.create_supervisor_node(
            workers=workers,
            llm_client=actual_llm,
            max_rounds=max_rounds,
            detect_deadlock=enable_deadlock_detection
        )
        
        if use_retry:
            wrapped_supervisor = wrap_node_with_retry(
                self._wrap_node_with_timeout(supervisor_node, "supervisor"),
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
        else:
            wrapped_supervisor = self._wrap_node_with_timeout(supervisor_node, "supervisor")
        
        graph.add_node("supervisor", wrapped_supervisor)
        
        # 使用节点工厂创建工作者节点
        worker_configs = worker_configs or {}
        for worker in workers:
            config = worker_configs.get(worker, {})
            worker_node = self._node_factory.create_worker_node(
                name=worker,
                role=config.get("role", AgentRole.EXECUTOR),
                system_prompt=config.get("system_prompt"),
                llm_client=actual_llm,
                max_iterations=config.get("max_iterations", 5)
            )
            
            if use_retry:
                wrapped_worker = wrap_node_with_retry(
                    self._wrap_node_with_timeout(worker_node, worker),
                    max_retries=self._max_node_retries,
                    retry_delay=self._retry_delay
                )
            else:
                wrapped_worker = self._wrap_node_with_timeout(worker_node, worker)
            
            graph.add_node(worker, wrapped_worker)
        
        # 状态验证节点（可选）
        if self._enable_state_validation:
            async def validate_multi_agent_state(state: MultiAgentState) -> dict:
                is_valid, errors = validate_state(state)
                if not is_valid:
                    logger.warning("Multi-agent state validation errors: %s", errors)
                    self._validation_errors.append({
                        "time": time.time(),
                        "errors": errors,
                        "task_id": state.get("task_id"),
                        "current_agent": state.get("current_agent")
                    })
                return {"last_update": time.time()}
            
            graph.add_node("__validate__", validate_multi_agent_state)
        
        # 路由函数（增强版）
        def route_to_worker(state: MultiAgentState) -> str:
            next_agent = state.get("next_action", "")
            current_round = state.get("rounds_completed", 0)
            
            # 检查最大轮次
            if current_round >= max_rounds:
                logger.warning("Max rounds reached: %d", max_rounds)
                return END
            
            if next_agent == "FINISH":
                logger.info("Supervisor decided to finish")
                return END
            if next_agent in workers:
                logger.debug("Routing to worker: %s", next_agent)
                return next_agent
            
            return "supervisor"
        
        # 设置边
        graph.set_entry_point("__init__")
        
        if self._enable_state_validation:
            graph.add_edge("__init__", "__validate__")
            graph.add_edge("__validate__", "supervisor")
        else:
            graph.add_edge("__init__", "supervisor")
        
        # 监督者到工作者的条件边
        targets = {worker: worker for worker in workers}
        targets[END] = END
        targets["supervisor"] = "supervisor"
        
        graph.add_conditional_edges(
            "supervisor",
            route_to_worker,
            targets
        )
        
        # 每个工作者完成后更新轮次和状态，然后返回监督者
        async def increment_round_and_update(state: MultiAgentState) -> dict:
            current_round = state.get("rounds_completed", 0)
            return {
                "rounds_completed": current_round + 1,
                "last_update": time.time()
            }
        
        for worker in workers:
            # 通过中间节点更新轮次
            round_node = f"_round_{worker}"
            graph.add_node(round_node, increment_round_and_update)
            graph.add_edge(worker, round_node)
            graph.add_edge(round_node, "supervisor")
        
        interrupt_before = ["supervisor"] if enable_human_interrupt else []
        
        compiled = graph.compile(
            checkpointer=self.checkpointer,
            interrupt_before=interrupt_before
        )
        
        # 更新统计和缓存
        build_time = time.time() - start_time
        self._build_count += 1
        self._total_build_time += build_time
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        logger.info(
            "Built Supervisor graph with %d workers in %.2fs (max_rounds=%d, human_interrupt=%s)",
            len(workers), build_time, max_rounds, enable_human_interrupt
        )
        
        if self._monitoring:
            self._record_metric_async(
                "counter_inc",
                "langgraph_build_total",
                labels={"type": "supervisor"}
            )
            self._record_metric_async(
                "histogram_observe",
                "langgraph_build_duration_seconds",
                build_time,
                labels={"type": "supervisor"}
            )
        
        return compiled
    
    def build_reflection_graph(
        self,
        max_revisions: int = 3,
        llm_client: Optional[Any] = None,
        approval_threshold: float = 0.8,
        cache_key: Optional[str] = None,
        enable_retry: Optional[bool] = None,
        task_id: Optional[str] = None,
        enable_quality_tracking: bool = True
    ) -> Any:
        """
        构建反思智能体图
        
        实现生成-批判-修订循环
        
        Args:
            max_revisions: 最大修订次数
            llm_client: LLM客户端
            approval_threshold: 批准阈值（0-1）
            cache_key: 缓存键
            enable_retry: 是否启用节点重试
            task_id: 任务ID
            enable_quality_tracking: 是否启用质量跟踪
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached Reflection graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        start_time = time.time()
        use_retry = enable_retry if enable_retry is not None else self._enable_node_retry
        actual_llm = llm_client or self._llm_client
        
        graph = StateGraph(ReflectionState)
        
        # 使用状态工厂创建初始状态
        async def init_reflection(_state: ReflectionState) -> dict:
            initial = create_reflection_state(
                task_id=task_id,
                input_text=_state.get("input", ""),
                max_revisions=max_revisions,
                approval_threshold=approval_threshold
            )
            return {
                "task_id": initial["task_id"],
                "trace_id": initial["trace_id"],
                "span_id": initial["span_id"],
                "start_time": initial["start_time"],
                "last_update": initial["last_update"],
                "revision_count": 0,
                "max_revisions": max_revisions,
                "evaluation_scores": {},
                "overall_score": 0.0,
                "is_approved": False,
                "approval_threshold": approval_threshold,
                "quality_metrics": {},
                "improvement_rate": 0.0,
                "reflections": [],
                "improvements": [],
                "state_version": STATE_VERSION
            }
        
        graph.add_node("__init__", init_reflection)
        
        # 使用节点工厂创建生成器节点
        generator = self._node_factory.create_agent_node(
            name="generator",
            config=AgentConfig(name="generator"),
            llm_client=actual_llm
        )
        
        # 批评者配置（结构化输出）
        critic_config = AgentConfig(
            name="critic",
            system_prompt=f"""你是一个严格的评审专家。
分析响应的质量，请以 JSON 格式返回评估：

{{
    "scores": {{
        "accuracy": 0.0-1.0,
        "completeness": 0.0-1.0,
        "clarity": 0.0-1.0,
        "relevance": 0.0-1.0
    }},
    "overall_score": 0.0-1.0,
    "is_approved": true/false (overall_score >= {approval_threshold}),
    "strengths": ["优点1", "优点2"],
    "weaknesses": ["缺点1", "缺点2"],
    "suggestions": ["改进建议1", "改进建议2"]
}}

如果 overall_score >= {approval_threshold}，设置 is_approved 为 true。"""
        )
        critic = self._node_factory.create_agent_node(
            name="critic",
            config=critic_config,
            llm_client=actual_llm
        )
        
        # 生成节点（增强版）
        async def generate(state: ReflectionState) -> dict:
            work_state = copy_state(state)
            if state.get("critique"):
                # 如果有批评，修改输入以包含反馈
                work_state["input"] = f"""
原始任务: {state.get('input', '')}

当前草稿:
{state.get('draft', '')}

批评意见:
{state.get('critique', '')}

请根据批评意见修订你的响应。
"""
            
            result = await generator(work_state)
            
            new_revision_count = state.get("revision_count", 0) + (1 if state.get("critique") else 0)
            
            return {
                "draft": result.get("output", ""),
                "revision_count": new_revision_count,
                "last_update": time.time()
            }
        
        # 批评节点（增强版）
        async def critique(state: ReflectionState) -> dict:
            import re
            import json as json_module
            
            work_state = copy_state(state)
            work_state["input"] = f"""
任务: {state.get('input', '')}

当前响应:
{state.get('draft', '')}

请评估这个响应。
"""
            result = await critic(work_state)
            critique_output = result.get("output", "")
            
            # 尝试解析评分
            evaluation_scores = {}
            overall_score = 0.0
            is_approved = False
            quality_metrics = {}
            
            json_match = re.search(r'\{[\s\S]*\}', critique_output)
            if json_match:
                try:
                    parsed = json_module.loads(json_match.group())
                    evaluation_scores = parsed.get("scores", {})
                    overall_score = parsed.get("overall_score", 0.0)
                    is_approved = parsed.get("is_approved", False)
                    quality_metrics = {
                        "strengths": parsed.get("strengths", []),
                        "weaknesses": parsed.get("weaknesses", []),
                        "suggestions": parsed.get("suggestions", [])
                    }
                except json_module.JSONDecodeError:
                    pass
            
            # 降级检查
            if "APPROVED" in critique_output.upper():
                is_approved = True
            
            # 计算改进率
            prev_score = state.get("overall_score", 0.0)
            improvement_rate = 0.0
            if prev_score > 0:
                improvement_rate = (overall_score - prev_score) / prev_score
            
            # 记录反思历史
            reflection_entry = {
                "revision": state.get("revision_count", 0),
                "score": overall_score,
                "critique_summary": critique_output[:200],
                "timestamp": time.time()
            }
            
            return {
                "critique": critique_output,
                "evaluation_scores": evaluation_scores,
                "overall_score": overall_score,
                "is_approved": is_approved,
                "quality_metrics": quality_metrics,
                "improvement_rate": improvement_rate,
                "reflections": [reflection_entry],
                "last_update": time.time()
            }
        
        # 根据配置添加重试包装
        if use_retry:
            wrapped_generate = wrap_node_with_retry(
                self._wrap_node_with_timeout(generate, "generate"),
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
            wrapped_critique = wrap_node_with_retry(
                self._wrap_node_with_timeout(critique, "critique"),
                max_retries=self._max_node_retries,
                retry_delay=self._retry_delay
            )
        else:
            wrapped_generate = self._wrap_node_with_timeout(generate, "generate")
            wrapped_critique = self._wrap_node_with_timeout(critique, "critique")
        
        graph.add_node("generate", wrapped_generate)
        graph.add_node("critique", wrapped_critique)
        
        # 质量跟踪节点（可选）
        if enable_quality_tracking:
            async def track_quality(state: ReflectionState) -> dict:
                # 记录改进历史
                improvement = {
                    "revision": state.get("revision_count", 0),
                    "overall_score": state.get("overall_score", 0.0),
                    "evaluation_scores": state.get("evaluation_scores", {}),
                    "improvement_rate": state.get("improvement_rate", 0.0),
                    "timestamp": time.time()
                }
                return {
                    "improvements": [improvement]
                }
            
            graph.add_node("__track_quality__", track_quality)
        
        # 状态验证节点（可选）
        if self._enable_state_validation:
            async def validate_reflection_state(state: ReflectionState) -> dict:
                is_valid, errors = validate_state(state)
                if not is_valid:
                    logger.warning("Reflection state validation errors: %s", errors)
                    self._validation_errors.append({
                        "time": time.time(),
                        "errors": errors,
                        "task_id": state.get("task_id"),
                        "revision_count": state.get("revision_count")
                    })
                return {}
            
            graph.add_node("__validate__", validate_reflection_state)
        
        # 路由函数（增强版）
        def should_continue(state: ReflectionState) -> str:
            if state.get("is_approved"):
                logger.info("Draft approved with score %.2f", state.get("overall_score", 0))
                return "end"
            if state.get("revision_count", 0) >= max_revisions:
                logger.warning("Max revisions reached: %d (score: %.2f)", 
                             max_revisions, state.get("overall_score", 0))
                return "end"
            
            return "revise"
        
        # 设置边
        graph.set_entry_point("__init__")
        
        if self._enable_state_validation:
            graph.add_edge("__init__", "__validate__")
            graph.add_edge("__validate__", "generate")
        else:
            graph.add_edge("__init__", "generate")
        
        graph.add_edge("generate", "critique")
        
        if enable_quality_tracking:
            graph.add_edge("critique", "__track_quality__")
            graph.add_conditional_edges(
                "__track_quality__",
                should_continue,
                {"revise": "generate", "end": END}
            )
        else:
            graph.add_conditional_edges(
                "critique",
                should_continue,
                {"revise": "generate", "end": END}
            )
        
        compiled = graph.compile(checkpointer=self.checkpointer)
        
        # 更新统计和缓存
        build_time = time.time() - start_time
        self._build_count += 1
        self._total_build_time += build_time
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        logger.info(
            "Built Reflection graph in %.2fs (max_revisions=%d, threshold=%.2f, quality_tracking=%s)",
            build_time, max_revisions, approval_threshold, enable_quality_tracking
        )
        
        if self._monitoring:
            self._record_metric_async(
                "counter_inc",
                "langgraph_build_total",
                labels={"type": "reflection"}
            )
            self._record_metric_async(
                "histogram_observe",
                "langgraph_build_duration_seconds",
                build_time,
                labels={"type": "reflection"}
            )
        
        return compiled
    
    # ========== 高级图模式 ==========
    
    def build_tree_of_thought_graph(
        self,
        branching_factor: int = 3,
        max_depth: int = 4,
        beam_width: int = 2,
        llm_client: Optional[Any] = None,
        cache_key: Optional[str] = None,
        interrupt_before: Optional[list[str]] = None,
        interrupt_after: Optional[list[str]] = None,
        debug: bool = False,
        enable_tracing: bool = True,
        graph_name: Optional[str] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict] = None
    ) -> Any:
        """
        构建思维树图
        
        Args:
            branching_factor: 分支因子
            max_depth: 最大深度
            beam_width: 束宽度
            llm_client: LLM客户端
            cache_key: 缓存键
            interrupt_before: 在这些节点执行前中断（用于人机交互或调试）
            interrupt_after: 在这些节点执行后中断
            debug: 是否启用调试模式
            enable_tracing: 是否启用链路追踪
            graph_name: 图名称（用于标识和日志）
            tags: 标签列表（用于分类和过滤）
            metadata: 自定义元数据
        
        Returns:
            编译后的 LangGraph
        """
        # 检查缓存
        if cache_key and cache_key in self._built_graphs:
            logger.debug("Using cached Tree of Thought graph: %s", cache_key)
            return self._built_graphs[cache_key]
        
        from .patterns.tree_of_thought import TreeOfThoughtPattern
        
        pattern = TreeOfThoughtPattern(
            branching_factor=branching_factor,
            max_depth=max_depth,
            beam_width=beam_width,
            llm_client=llm_client,
            node_timeout=self.node_timeout,
            memory_system=self._memory
        )
        
        compiled = pattern.build(
            checkpointer=self.checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after,
            debug=debug,
            enable_tracing=enable_tracing,
            graph_name=graph_name or cache_key,
            tags=tags,
            metadata=metadata
        )
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        self._build_count += 1
        logger.info("Built Tree of Thought graph: %s", graph_name or cache_key or "unnamed")
        
        return compiled
    
    def build_lats_graph(
        self,
        max_iterations: int = 10,
        exploration_weight: float = 1.414,
        num_actions: int = 3,
        simulation_depth: int = 5,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        cache_key: Optional[str] = None
    ) -> Any:
        """
        构建 Language Agent Tree Search 图
        
        Args:
            max_iterations: 最大迭代次数
            exploration_weight: 探索权重
            num_actions: 每次扩展生成的动作数
            simulation_depth: 模拟深度
            llm_client: LLM客户端
            tool_executor: 工具执行器
            cache_key: 缓存键
        
        Returns:
            编译后的 LangGraph
        """
        from .patterns.lats import LATSPattern
        
        pattern = LATSPattern(
            max_iterations=max_iterations,
            exploration_weight=exploration_weight,
            num_actions=num_actions,
            simulation_depth=simulation_depth,
            llm_client=llm_client,
            tool_executor=tool_executor
        )
        
        compiled = pattern.build(checkpointer=self.checkpointer)
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        self._build_count += 1
        logger.info("Built LATS graph")
        
        return compiled
    
    def build_self_discover_graph(
        self,
        max_modules: int = 5,
        enable_meta_learning: bool = True,
        llm_client: Optional[Any] = None,
        cache_key: Optional[str] = None
    ) -> Any:
        """
        构建 Self-Discover 图
        
        Args:
            max_modules: 最大选择模块数
            enable_meta_learning: 是否启用元学习
            llm_client: LLM客户端
            cache_key: 缓存键
        
        Returns:
            编译后的 LangGraph
        """
        from .patterns.self_discover import SelfDiscoverPattern
        
        pattern = SelfDiscoverPattern(
            max_modules=max_modules,
            enable_meta_learning=enable_meta_learning,
            llm_client=llm_client,
            node_timeout=self.node_timeout,
            memory_system=self._memory
        )
        
        compiled = pattern.build(checkpointer=self.checkpointer)
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        self._build_count += 1
        logger.info("Built Self-Discover graph")
        
        return compiled
    
    def build_reflexion_graph(
        self,
        max_iterations: int = 3,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        enable_experience_replay: bool = True,
        cache_key: Optional[str] = None
    ) -> Any:
        """
        构建 Reflexion 图（带细粒度反馈的反思）
        
        Args:
            max_iterations: 最大迭代次数
            llm_client: LLM客户端
            tool_executor: 工具执行器
            enable_experience_replay: 是否启用经验回放
            cache_key: 缓存键
        
        Returns:
            编译后的 LangGraph
        """
        from .patterns.reflection import ReflexionPattern
        
        pattern = ReflexionPattern(
            max_iterations=max_iterations,
            llm_client=llm_client,
            tool_executor=tool_executor,
            enable_experience_replay=enable_experience_replay,
            node_timeout=self.node_timeout,
            memory_system=self._memory
        )
        
        compiled = pattern.build(checkpointer=self.checkpointer)
        
        if cache_key:
            self._built_graphs[cache_key] = compiled
        
        self._build_count += 1
        logger.info("Built Reflexion graph")
        
        return compiled
    
    # ========== 辅助方法 ==========
    
    def get_statistics(self) -> dict:
        """获取构建器统计信息"""
        return {
            "build_count": self._build_count,
            "total_build_time": round(self._total_build_time, 2),
            "avg_build_time": round(self._total_build_time / max(self._build_count, 1), 3),
            "cached_graphs": len(self._built_graphs),
            "cached_graph_keys": list(self._built_graphs.keys()),
            "node_timeout": self.node_timeout,
            "monitoring_enabled": self._monitoring is not None,
            "state_validation_enabled": self._enable_state_validation,
            "node_retry_enabled": self._enable_node_retry,
            "validation_errors_count": len(self._validation_errors),
            "state_snapshots_count": len(self._state_snapshots),
            "state_version": STATE_VERSION
        }
    
    def get_node_statistics(self) -> dict:
        """获取所有节点的统计信息"""
        return self._node_factory.get_all_statistics()
    
    def reset_statistics(self):
        """重置所有统计信息"""
        self._build_count = 0
        self._total_build_time = 0.0
        self._validation_errors.clear()
        self._node_factory.reset_all_statistics()
        logger.info("All statistics reset")
    
    def clear_cache(self):
        """清除图缓存"""
        self._built_graphs.clear()
        logger.info("Graph cache cleared")
    
    def get_cached_graph(self, cache_key: str) -> Optional[Any]:
        """获取缓存的图"""
        return self._built_graphs.get(cache_key)
    
    def list_available_patterns(self) -> list[str]:
        """列出可用的图模式"""
        return [
            "react",
            "plan_execute",
            "supervisor",
            "reflection",
            "tree_of_thought",
            "lats",
            "self_discover",
            "reflexion"
        ]
    
    def list_state_types(self) -> list[str]:
        """列出可用的状态类型"""
        return list(STATE_TYPES.keys())
    
    def get_validation_errors(self) -> list[dict]:
        """获取状态验证错误历史"""
        return list(self._validation_errors)
    
    def clear_validation_errors(self):
        """清除验证错误历史"""
        self._validation_errors.clear()
        logger.info("Validation errors cleared")
    
    # ========== 状态快照管理 ==========
    
    def create_snapshot(self, state: dict, snapshot_id: Optional[str] = None) -> str:
        """
        创建状态快照
        
        Args:
            state: 要保存的状态
            snapshot_id: 可选的快照ID
        
        Returns:
            快照ID
        """
        snapshot = create_state_snapshot(state, snapshot_id)
        snap_id = snapshot["snapshot_id"]
        self._state_snapshots[snap_id] = snapshot
        logger.debug("Created state snapshot: %s", snap_id)
        return snap_id
    
    def restore_snapshot(self, snapshot_id: str) -> Optional[dict]:
        """
        从快照恢复状态
        
        Args:
            snapshot_id: 快照ID
        
        Returns:
            恢复的状态，如果快照不存在则返回 None
        """
        snapshot = self._state_snapshots.get(snapshot_id)
        if snapshot is None:
            logger.warning("Snapshot not found: %s", snapshot_id)
            return None
        
        return restore_from_snapshot(snapshot)
    
    def list_snapshots(self) -> list[dict]:
        """列出所有快照"""
        return [
            {
                "snapshot_id": snap["snapshot_id"],
                "timestamp": snap["timestamp"],
                "task_id": snap["state"].get("task_id"),
                "state_version": snap.get("state_version", "unknown")
            }
            for snap in self._state_snapshots.values()
        ]
    
    def delete_snapshot(self, snapshot_id: str) -> bool:
        """删除快照"""
        if snapshot_id in self._state_snapshots:
            del self._state_snapshots[snapshot_id]
            logger.debug("Deleted snapshot: %s", snapshot_id)
            return True
        return False
    
    def clear_snapshots(self):
        """清除所有快照"""
        count = len(self._state_snapshots)
        self._state_snapshots.clear()
        logger.info("Cleared %d snapshots", count)
    
    # ========== 状态工具方法 ==========
    
    def get_state_summary(self, state: dict) -> dict:
        """获取状态摘要"""
        return get_state_summary(state)
    
    def extract_history(self, state: dict) -> list[dict]:
        """从状态提取执行历史"""
        return extract_execution_history(state)
    
    def merge_state_updates(self, base_state: dict, *updates: dict) -> dict:
        """
        合并多个状态更新
        
        Args:
            base_state: 基础状态
            *updates: 多个更新字典
        
        Returns:
            合并后的状态
        """
        result = copy_state(base_state)
        for update in updates:
            result = merge_states(result, update)
        return result
    
    def reset_state(self, state: dict, keep_fields: Optional[list[str]] = None) -> dict:
        """
        重置状态（保留指定字段）
        
        Args:
            state: 原状态
            keep_fields: 要保留的字段列表
        
        Returns:
            重置后的状态
        """
        return reset_state(state, keep_fields)
    
    def validate_state(self, state: dict, required_fields: Optional[list[str]] = None) -> tuple:
        """
        验证状态完整性
        
        Args:
            state: 待验证的状态
            required_fields: 必需字段列表
        
        Returns:
            (is_valid, errors) 元组
        """
        return validate_state(state, required_fields)
    
    # ========== 图构建工具 ==========
    
    def build_by_name(
        self,
        pattern_name: str,
        llm_client: Optional[Any] = None,
        **kwargs
    ) -> Any:
        """
        按名称构建图
        
        Args:
            pattern_name: 模式名称
            llm_client: LLM客户端
            **kwargs: 额外参数
        
        Returns:
            编译后的 LangGraph
        """
        builders = {
            "react": self.build_react_graph,
            "plan_execute": self.build_plan_execute_graph,
            "supervisor": self.build_supervisor_graph,
            "reflection": self.build_reflection_graph,
            "tree_of_thought": self.build_tree_of_thought_graph,
            "lats": self.build_lats_graph,
            "self_discover": self.build_self_discover_graph,
            "reflexion": self.build_reflexion_graph,
        }
        
        if pattern_name not in builders:
            raise ValueError(f"Unknown pattern: {pattern_name}. Available: {list(builders.keys())}")
        
        return builders[pattern_name](llm_client=llm_client, **kwargs)
    
    def create_state(self, pattern_name: str, **kwargs) -> dict:
        """
        创建特定模式的初始状态
        
        Args:
            pattern_name: 模式名称
            **kwargs: 状态参数
            
        Returns:
            初始状态字典
        """
        factories = {
            "react": create_initial_state,
            "plan_execute": create_plan_execute_state,
            "supervisor": create_multi_agent_state,
            "reflection": create_reflection_state,
            "tree_of_thought": create_tree_of_thought_state,
            "lats": create_lats_state,
            "self_discover": create_self_discover_state,
            "reflexion": create_reflexion_state,
        }
        
        factory = factories.get(pattern_name)
        if not factory:
            raise ValueError(f"Unknown pattern: {pattern_name}. Available: {list(factories.keys())}")
            
        return factory(**kwargs)
    
    def get_state_class(self, pattern_name: str) -> type:
        """
        获取特定模式的状态类
        
        Args:
            pattern_name: 模式名称
            
        Returns:
            状态类
        """
        types = {
            "react": LangGraphState,
            "plan_execute": PlanExecuteState,
            "supervisor": MultiAgentState,
            "reflection": ReflectionState,
            "tree_of_thought": TreeOfThoughtState,
            "lats": LATSState,
            "self_discover": SelfDiscoverState,
            "reflexion": ReflexionState,
            "workflow": WorkflowState,
        }
        return types.get(pattern_name, LangGraphState)

    def get_node_factory(self) -> NodeFactory:
        """获取节点工厂实例"""
        return self._node_factory
    
    def get_created_nodes(self) -> list[str]:
        """获取已创建的节点列表"""
        return self._node_factory.list_nodes()


# ========== 便捷函数 ==========

def create_react_agent(
    llm_client: Optional[Any] = None,
    max_iterations: int = 10,
    checkpointer: Optional[Any] = None,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建 ReAct 智能体
    
    便捷函数，快速创建一个 ReAct 循环智能体
    
    Args:
        llm_client: LLM客户端
        max_iterations: 最大迭代次数
        checkpointer: 检查点存储器
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_react_graph
        
    Returns:
        编译后的 LangGraph
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_react_graph(
        max_iterations=max_iterations,
        llm_client=llm_client,
        **kwargs
    )


def create_plan_execute_agent(
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    max_replans: int = 3,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建 Plan-Execute 智能体
    
    便捷函数，快速创建一个计划-执行智能体
    
    Args:
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        max_replans: 最大重规划次数
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_plan_execute_graph
        
    Returns:
        编译后的 LangGraph
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_plan_execute_graph(
        llm_client=llm_client,
        max_replans=max_replans,
        **kwargs
    )


def create_supervisor_agent(
    workers: list[str],
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    worker_configs: Optional[dict[str, dict]] = None,
    max_rounds: int = 10,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建 Supervisor 多智能体
    
    便捷函数，快速创建一个监督者多智能体系统
    
    Args:
        workers: 工作者名称列表
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        worker_configs: 工作者配置
        max_rounds: 最大轮次
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_supervisor_graph
        
    Returns:
        编译后的 LangGraph
    """
    if not workers:
        raise ValueError("Workers list cannot be empty")
        
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_supervisor_graph(
        workers=workers,
        llm_client=llm_client,
        worker_configs=worker_configs,
        max_rounds=max_rounds,
        **kwargs
    )


def create_tree_of_thought_agent(
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    branching_factor: int = 3,
    max_depth: int = 4,
    beam_width: int = 2,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建思维树智能体
    
    便捷函数，快速创建一个思维树搜索智能体
    
    Args:
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        branching_factor: 分支因子
        max_depth: 最大深度
        beam_width: 束宽度
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_tree_of_thought_graph
        
    Returns:
        编译后的 LangGraph
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_tree_of_thought_graph(
        llm_client=llm_client,
        branching_factor=branching_factor,
        max_depth=max_depth,
        beam_width=beam_width,
        **kwargs
    )


def create_lats_agent(
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    tool_executor: Optional[Callable] = None,
    max_iterations: int = 10,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建 LATS 智能体
    
    便捷函数，快速创建一个 Language Agent Tree Search 智能体
    
    Args:
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        tool_executor: 工具执行器
        max_iterations: 最大迭代次数
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_lats_graph
        
    Returns:
        编译后的 LangGraph
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_lats_graph(
        llm_client=llm_client,
        tool_executor=tool_executor,
        max_iterations=max_iterations,
        **kwargs
    )


def create_self_discover_agent(
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    max_modules: int = 5,
    enable_meta_learning: bool = True,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    创建 Self-Discover 智能体
    
    便捷函数，快速创建一个自我发现智能体
    
    Args:
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        max_modules: 最大模块数
        enable_meta_learning: 是否启用元学习
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数传递给 build_self_discover_graph
        
    Returns:
        编译后的 LangGraph
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_self_discover_graph(
        llm_client=llm_client,
        max_modules=max_modules,
        enable_meta_learning=enable_meta_learning,
        **kwargs
    )


def create_agent_by_type(
    agent_type: str,
    llm_client: Optional[Any] = None,
    checkpointer: Optional[Any] = None,
    node_timeout: float = 60.0,
    memory_system: Optional[Any] = None,
    enable_monitoring: bool = True,
    **kwargs
) -> Any:
    """
    按类型创建智能体
    
    Args:
        agent_type: 智能体类型
        llm_client: LLM客户端
        checkpointer: 检查点存储器
        node_timeout: 节点超时时间
        memory_system: 记忆系统
        enable_monitoring: 是否启用监控
        **kwargs: 额外参数
    
    Returns:
        编译后的智能体图
        
    Raises:
        ValueError: 如果 agent_type 未知
    """
    builder = LangGraphBuilder(
        checkpointer=checkpointer, 
        node_timeout=node_timeout, 
        memory_system=memory_system,
        enable_monitoring=enable_monitoring
    )
    return builder.build_by_name(agent_type, llm_client=llm_client, **kwargs)
