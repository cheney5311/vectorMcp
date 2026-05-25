"""
LangGraph 节点适配器

封装现有 AgentCore、SkillExecutor、Planner、Memory 等模块，
使其可以作为 LangGraph 图中的节点使用。

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 超时控制
- 错误处理和重试
- 执行统计
- 工具列表缓存
"""

import asyncio
import logging
import time
from typing import Any, Callable, Dict, List, Optional

# 复用现有核心模块
from agent.core import (
    AgentCore,
    AgentConfig,
    AgentState as CoreAgentState,
    ReActStep,
)
from agent.planner import Planner, PlanningStrategy
from agent.memory import MemorySystem
from agent.multi_agent import (
    AgentTask,
    TaskStatus,
    AgentRole,
)

from .state import (
    LangGraphState,
    MultiAgentState,
)

# 监控模块（可选）
from common.monitoring import get_monitoring

logger = logging.getLogger(__name__)

# 默认超时时间
DEFAULT_NODE_TIMEOUT = 60.0


class AgentNode:
    """
    智能体节点 - 封装 AgentCore
    
    将现有的 AgentCore 封装为 LangGraph 节点，
    实现单步思考-行动循环。
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 执行统计
    - 工具列表缓存
    """
    
    def __init__(
        self,
        agent_config: Optional[AgentConfig] = None,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        name: str = "agent",
        timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True,
        cache_tools: bool = True
    ):
        """
        初始化智能体节点
        
        Args:
            agent_config: 智能体配置
            llm_client: LLM客户端
            tool_executor: 工具执行器（可选，默认使用技能执行器）
            name: 节点名称
            timeout: 操作超时时间（秒）
            enable_monitoring: 是否启用监控
            cache_tools: 是否缓存工具列表
        """
        self.config = agent_config or AgentConfig()
        self.name = name
        self._llm_client = llm_client
        self._tool_executor = tool_executor
        self._agent: Optional[AgentCore] = None
        self._timeout = timeout
        self._cache_tools = cache_tools
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 工具缓存
        self._tools_cache: Optional[List[dict]] = None
        self._tools_cache_time: float = 0
        self._tools_cache_ttl: float = 300.0  # 5分钟
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "action_count": 0
        }
    
    def _get_or_create_agent(self) -> AgentCore:
        """获取或创建 Agent 实例"""
        if self._agent is None:
            # 如果没有提供工具执行器，使用技能执行器
            tool_executor = self._tool_executor
            if tool_executor is None:
                tool_executor = self._create_skill_executor()
            
            self._agent = AgentCore(
                config=self.config,
                llm_client=self._llm_client,
                tool_executor=tool_executor
            )
        return self._agent
    
    def _create_skill_executor(self) -> Callable:
        """创建基于技能注册中心的工具执行器"""
        try:
            from skills.executor import get_skill_executor
            from skills.models import SkillRequest
            import uuid
            
            executor = get_skill_executor()
            
            async def skill_tool_executor(action: str, params: dict) -> Any:
                # 创建标准化的技能请求
                request = SkillRequest(
                    skill_id=action,
                    task_id=str(uuid.uuid4()),
                    request_id=str(uuid.uuid4()),
                    params=params
                )
                result = await executor.execute(request)
                if hasattr(result, 'result'):
                    return result.result
                return result
            
            return skill_tool_executor
        except ImportError:
            logger.warning("Skills module not available, using mock executor")
            
            async def mock_executor(action: str, params: dict) -> str:
                return f"[Mock] Executed {action} with {params}"
            
            return mock_executor
    
    async def __call__(self, state: LangGraphState) -> dict:
        """
        执行 Agent 思考-行动循环的单步
        
        Args:
            state: 当前 LangGraph 状态
        
        Returns:
            状态更新字典
        """
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"agent_node_{self.name}")
            span.add_tag("iteration", str(state.get("iteration", 0)))
        
        try:
            agent = self._get_or_create_agent()
            
            # 构建消息列表
            messages = self._build_messages(state)
            
            # 获取可用工具（使用缓存）
            tools = self._get_tools_cached()
            
            # 执行思考（带超时）
            try:
                thinking = await asyncio.wait_for(
                    agent._think(messages, tools=tools),
                    timeout=self._timeout
                )
            except asyncio.TimeoutError:
                logger.error("Agent thinking timeout after %.1fs", self._timeout)
                self._stats["timeout_count"] += 1
                return {
                    "error": f"Thinking timeout after {self._timeout}s",
                    "agent_state": CoreAgentState.ERROR
                }
            except Exception as e:
                logger.error("Agent thinking error: %s", e)
                self._stats["error_count"] += 1
                if self._monitoring and span:
                    span.add_tag("error", str(e))
                return {
                    "error": str(e),
                    "agent_state": CoreAgentState.ERROR
                }
            
            # 构建状态更新
            new_state: Dict[str, Any] = {
                "current_thinking": thinking,
                "agent_state": CoreAgentState.THINKING
            }
            
            # 检查是否完成
            if thinking.is_finished:
                new_state["output"] = thinking.final_answer
                new_state["agent_state"] = CoreAgentState.FINISHED
                self._stats["success_count"] += 1
                return new_state
            
            # 执行动作
            if thinking.action:
                new_state["agent_state"] = CoreAgentState.ACTING
                self._stats["action_count"] += 1
                
                try:
                    action_result = await asyncio.wait_for(
                        agent._act(thinking.action, thinking.action_input or {}),
                        timeout=self._timeout
                    )
                    
                    # 处理观察结果
                    observation = agent._observe(action_result)
                    
                    # 记录步骤
                    step = ReActStep(
                        step=state.get("iteration", 0) + 1,
                        thought=thinking.thought,
                        action=thinking.action,
                        action_input=thinking.action_input,
                        observation=observation
                    )
                    
                    new_state["react_steps"] = [step]
                    new_state["iteration"] = state.get("iteration", 0) + 1
                    new_state["agent_state"] = CoreAgentState.OBSERVING
                    
                    # 更新消息
                    new_state["messages"] = [
                        {
                            "role": "assistant",
                            "content": f"思考: {thinking.thought}\n行动: {thinking.action}"
                        },
                        {
                            "role": "user",
                            "content": f"观察: {observation}"
                        }
                    ]
                    
                    if self._monitoring:
                        span.add_tag("action", thinking.action)
                    
                except asyncio.TimeoutError:
                    logger.error("Agent action timeout after %.1fs", self._timeout)
                    self._stats["timeout_count"] += 1
                    new_state["error"] = f"Action timeout after {self._timeout}s"
                    new_state["agent_state"] = CoreAgentState.ERROR
                except Exception as e:
                    logger.error("Agent action error: %s", e)
                    self._stats["error_count"] += 1
                    new_state["error"] = str(e)
                    new_state["agent_state"] = CoreAgentState.ERROR
            
            return new_state
            
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def _get_tools_cached(self) -> List[dict]:
        """获取工具列表（带缓存）"""
        if self._cache_tools:
            now = time.time()
            if self._tools_cache is not None and (now - self._tools_cache_time) < self._tools_cache_ttl:
                return self._tools_cache
        
        tools = self._get_tools()
        
        if self._cache_tools:
            self._tools_cache = tools
            self._tools_cache_time = time.time()
        
        return tools
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["success_rate"] = stats["success_count"] / stats["call_count"]
        else:
            stats["avg_time"] = 0.0
            stats["success_rate"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "action_count": 0
        }
    
    def clear_tools_cache(self):
        """清除工具缓存"""
        self._tools_cache = None
        self._tools_cache_time = 0
    
    def _build_messages(self, state: LangGraphState) -> list[dict]:
        """从状态构建消息列表"""
        messages = []
        
        # 系统提示词
        system_prompt = self.config.system_prompt
        if not system_prompt:
            system_prompt = self._default_system_prompt()
        
        messages.append({"role": "system", "content": system_prompt})
        
        # 添加上下文
        if state.get("retrieved_context"):
            context_str = "\n".join([
                str(ctx) for ctx in state["retrieved_context"][:5]
            ])
            messages.append({
                "role": "system",
                "content": f"相关上下文:\n{context_str}"
            })
        
        # 添加用户输入
        if state.get("input"):
            messages.append({"role": "user", "content": state["input"]})
        
        # 添加历史消息
        if state.get("messages"):
            messages.extend(state["messages"])
        
        return messages
    
    def _default_system_prompt(self) -> str:
        """默认系统提示词"""
        return """你是一个智能助手，能够通过调用工具来完成用户的任务。

请按照以下格式进行思考和行动：

思考: 分析当前情况，决定下一步行动
行动: 调用工具名称
行动输入: {"参数": "值"}

当你认为任务已完成时，直接给出最终答案：
最终答案: 你的回答

注意事项：
1. 每次只执行一个行动
2. 仔细分析工具返回的结果
3. 如果遇到错误，尝试其他方法
4. 任务完成后给出清晰的最终答案"""
    
    def _get_tools(self) -> list[dict]:
        """从技能注册中心获取可用工具"""
        try:
            from skills.registry import get_skill_registry
            
            registry = get_skill_registry()
            
            # 异步获取技能列表
            async def get_skills():
                return await registry.list_skills()
            
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # 如果已有事件循环，返回空列表（工具将在需要时获取）
                    return []
                skills = loop.run_until_complete(get_skills())
            except RuntimeError:
                skills = asyncio.run(get_skills())
            
            tools = []
            for skill in skills:
                tools.append({
                    "type": "function",
                    "function": {
                        "name": skill.skill_id,
                        "description": skill.description,
                        "parameters": skill.to_json_schema() if hasattr(skill, 'to_json_schema') else {}
                    }
                })
            return tools
        except Exception as e:
            logger.warning("Failed to get tools from registry: %s", e)
            return []


class SkillNode:
    """
    技能节点 - 封装 SkillExecutor
    
    将单个技能封装为 LangGraph 节点
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 重试机制
    - 执行统计
    """
    
    def __init__(
        self,
        skill_id: str,
        params_key: str = "skill_params",
        timeout: float = DEFAULT_NODE_TIMEOUT,
        max_retries: int = 2,
        enable_monitoring: bool = True
    ):
        """
        初始化技能节点
        
        Args:
            skill_id: 技能ID
            params_key: 从状态中获取参数的键名
            timeout: 执行超时时间（秒）
            max_retries: 最大重试次数
            enable_monitoring: 是否启用监控
        """
        self.skill_id = skill_id
        self.params_key = params_key
        self._executor = None
        self._timeout = timeout
        self._max_retries = max_retries
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "retry_count": 0,
            "timeout_count": 0,
            "total_time": 0.0
        }
    
    def _get_executor(self):
        """获取技能执行器"""
        if self._executor is None:
            try:
                from skills.executor import get_skill_executor
                self._executor = get_skill_executor()
            except ImportError:
                logger.error("Skills module not available")
                raise
        return self._executor
    
    async def __call__(self, state: LangGraphState) -> dict:
        """
        执行技能
        
        Args:
            state: 当前状态
        
        Returns:
            状态更新字典
        """
        import uuid
        from skills.models import SkillRequest
        
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"skill_node_{self.skill_id}")
        
        try:
            executor = self._get_executor()
            
            # 从状态中提取参数
            params = state.get("metadata", {}).get(self.params_key, {})
            
            # 支持从 context 中获取参数
            if not params and state.get("context"):
                params = state["context"].get(self.params_key, {})
            
            last_error = None
            
            # 重试循环
            for attempt in range(self._max_retries + 1):
                try:
                    # 创建标准化的技能请求
                    request = SkillRequest(
                        skill_id=self.skill_id,
                        task_id=state.get("task_id", str(uuid.uuid4())),
                        request_id=str(uuid.uuid4()),
                        params=params
                    )
                    
                    result = await asyncio.wait_for(
                        executor.execute(request),
                        timeout=self._timeout
                    )
                    
                    output = result.result if hasattr(result, 'result') else str(result)
                    
                    self._stats["success_count"] += 1
                    
                    if self._monitoring and span:
                        span.add_tag("status", "success")
                        span.add_tag("attempts", str(attempt + 1))
                    
                    return {
                        "output": output,
                        "agent_state": CoreAgentState.OBSERVING,
                        "react_steps": [
                            ReActStep(
                                step=state.get("iteration", 0) + 1,
                                thought=f"执行技能: {self.skill_id}",
                                action=self.skill_id,
                                action_input=params,
                                observation=str(output)[:500]
                            )
                        ]
                    }
                    
                except asyncio.TimeoutError:
                    last_error = f"Skill execution timeout after {self._timeout}s"
                    self._stats["timeout_count"] += 1
                    logger.warning("Skill %s timeout (attempt %d)", self.skill_id, attempt + 1)
                except Exception as e:
                    last_error = str(e)
                    logger.warning("Skill %s error (attempt %d): %s", self.skill_id, attempt + 1, e)
                
                if attempt < self._max_retries:
                    self._stats["retry_count"] += 1
                    await asyncio.sleep(0.5 * (attempt + 1))  # 指数退避
            
            # 所有重试都失败
            self._stats["error_count"] += 1
            logger.error("Skill %s failed after %d attempts: %s", 
                        self.skill_id, self._max_retries + 1, last_error)
            
            if self._monitoring and span:
                span.add_tag("status", "error")
                span.add_tag("error", str(last_error))
            
            return {
                "error": last_error,
                "agent_state": CoreAgentState.ERROR
            }
            
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["success_rate"] = stats["success_count"] / stats["call_count"]
        else:
            stats["avg_time"] = 0.0
            stats["success_rate"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "retry_count": 0,
            "timeout_count": 0,
            "total_time": 0.0
        }


class PlannerNode:
    """
    规划节点 - 封装 Planner
    
    生成任务执行计划
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 计划验证
    - 执行统计
    """
    
    def __init__(
        self,
        strategy: PlanningStrategy = PlanningStrategy.PLAN_EXECUTE,
        llm_client: Optional[Any] = None,
        timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True,
        validate_plan: bool = True
    ):
        """
        初始化规划节点
        
        Args:
            strategy: 规划策略
            llm_client: LLM客户端
            timeout: 规划超时时间（秒）
            enable_monitoring: 是否启用监控
            validate_plan: 是否验证生成的计划
        """
        self.strategy = strategy
        self._planner = Planner(llm_client=llm_client)
        self._timeout = timeout
        self._validate_plan = validate_plan
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "avg_steps": 0.0,
            "total_steps": 0
        }
    
    async def __call__(self, state: LangGraphState) -> dict:
        """
        生成执行计划
        
        Args:
            state: 当前状态
        
        Returns:
            状态更新字典
        """
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("planner_node")
            span.add_tag("strategy", self.strategy.value)
        
        task = state.get("input", "")
        context = state.get("retrieved_context", [])
        
        try:
            plan = await asyncio.wait_for(
                self._planner.create_plan(
                    task=task,
                    strategy=self.strategy,
                    context=context
                ),
                timeout=self._timeout
            )
            
            # 验证计划
            if self._validate_plan and plan:
                is_valid, issues = self._validate_generated_plan(plan)
                if not is_valid:
                    logger.warning("Plan validation issues: %s", issues)
                    if self._monitoring and span:
                        span.add_tag("validation_issues", str(issues))
            
            # 统计步骤数
            steps_count = len(list(plan.steps)) if plan and plan.steps else 0
            self._stats["total_steps"] += steps_count
            self._stats["success_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("steps_count", str(steps_count))
            
            return {
                "plan": plan,
                "current_step_index": 0,
                "planning_strategy": self.strategy,
                "agent_state": CoreAgentState.THINKING
            }
            
        except asyncio.TimeoutError:
            logger.error("Planning timeout after %.1fs", self._timeout)
            self._stats["timeout_count"] += 1
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", "timeout")
            
            return {
                "error": f"Planning timeout after {self._timeout}s",
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Planning error: %s", e)
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", str(e))
            
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def _validate_generated_plan(self, plan) -> tuple:
        """验证生成的计划"""
        issues = []
        
        if not plan:
            issues.append("Plan is None")
            return False, issues
        
        steps = list(plan.steps) if plan.steps else []
        
        if not steps:
            issues.append("Plan has no steps")
        
        for i, step in enumerate(steps):
            if not step.description:
                issues.append(f"Step {i} has no description")
        
        return len(issues) == 0, issues
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["success_rate"] = stats["success_count"] / stats["call_count"]
            if stats["success_count"] > 0:
                stats["avg_steps"] = stats["total_steps"] / stats["success_count"]
        else:
            stats["avg_time"] = 0.0
            stats["success_rate"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "avg_steps": 0.0,
            "total_steps": 0
        }


class MemoryNode:
    """
    记忆节点 - 封装 MemorySystem
    
    检索相关上下文和管理记忆
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 多类型记忆检索
    - 执行统计
    """
    
    def __init__(
        self,
        memory_system: Optional[MemorySystem] = None,
        retrieve_k: int = 5,
        timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True,
        include_episodic: bool = True
    ):
        """
        初始化记忆节点
        
        Args:
            memory_system: 记忆系统实例
            retrieve_k: 检索数量
            timeout: 检索超时时间（秒）
            enable_monitoring: 是否启用监控
            include_episodic: 是否包含情景记忆
        """
        self._memory = memory_system
        self.retrieve_k = retrieve_k
        self._timeout = timeout
        self._include_episodic = include_episodic
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "total_retrieved": 0
        }
    
    def _get_memory(self) -> MemorySystem:
        """获取记忆系统"""
        if self._memory is None:
            self._memory = MemorySystem()
        return self._memory
    
    async def __call__(self, state: LangGraphState) -> dict:
        """
        检索记忆
        
        Args:
            state: 当前状态
        
        Returns:
            状态更新字典
        """
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("memory_node")
        
        memory = self._get_memory()
        query = state.get("input", "")
        
        try:
            retrieved = []
            working = []
            
            # 并行检索多种记忆
            tasks = []
            
            # 语义记忆检索
            async def search_semantic():
                results = await memory.semantic.search(query, k=self.retrieve_k)
                return [
                    {
                        "type": "semantic",
                        "content": item.content,
                        "score": getattr(item, 'importance', 0.5)
                    }
                    for item in results
                ]
            
            tasks.append(search_semantic())
            
            # 工作记忆获取
            async def get_working():
                items = await memory.working.get_all()
                return [item for item in items]
            
            tasks.append(get_working())
            
            # 情景记忆检索（可选）
            if self._include_episodic:
                async def search_episodic():
                    try:
                        results = await memory.episodic.search(query, k=self.retrieve_k // 2)
                        return [
                            {
                                "type": "episodic",
                                "content": item.content,
                                "score": getattr(item, 'importance', 0.5)
                            }
                            for item in results
                        ]
                    except Exception:
                        return []
                
                tasks.append(search_episodic())
            
            # 带超时执行
            results = await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=self._timeout
            )
            
            # 处理结果
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.warning("Memory retrieval task %d failed: %s", i, result)
                    continue
                
                if i == 0:  # semantic
                    retrieved.extend(result)
                elif i == 1:  # working
                    working = result
                elif i == 2:  # episodic
                    retrieved.extend(result)
            
            # 按分数排序
            retrieved.sort(key=lambda x: x.get("score", 0), reverse=True)
            retrieved = retrieved[:self.retrieve_k]
            
            self._stats["success_count"] += 1
            self._stats["total_retrieved"] += len(retrieved)
            
            if self._monitoring and span:
                span.add_tag("retrieved_count", str(len(retrieved)))
                span.add_tag("working_count", str(len(working)))
            
            return {
                "retrieved_context": retrieved,
                "working_memory": working
            }
            
        except asyncio.TimeoutError:
            logger.warning("Memory retrieval timeout after %.1fs", self._timeout)
            self._stats["timeout_count"] += 1
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", "timeout")
            
            return {
                "retrieved_context": [],
                "working_memory": []
            }
        except Exception as e:
            logger.warning("Memory retrieval error: %s", e)
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", str(e))
            
            return {
                "retrieved_context": [],
                "working_memory": []
            }
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["avg_retrieved"] = stats["total_retrieved"] / stats["call_count"]
        else:
            stats["avg_time"] = 0.0
            stats["avg_retrieved"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "total_retrieved": 0
        }


class SupervisorNode:
    """
    监督者节点 - 封装 SupervisorAgent
    
    协调和委派任务给工作智能体
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 决策历史分析
    - 死锁检测
    - 执行统计
    """
    
    def __init__(
        self,
        workers: List[str],
        llm_client: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True,
        max_rounds: int = 10,
        detect_deadlock: bool = True
    ):
        """
        初始化监督者节点
        
        Args:
            workers: 工作智能体名称列表
            llm_client: LLM客户端
            system_prompt: 系统提示词
            timeout: 决策超时时间（秒）
            enable_monitoring: 是否启用监控
            max_rounds: 最大轮次（防止无限循环）
            detect_deadlock: 是否检测死锁
        """
        self.workers = workers
        self._llm_client = llm_client
        self._system_prompt = system_prompt or self._default_system_prompt()
        self._timeout = timeout
        self._max_rounds = max_rounds
        self._detect_deadlock = detect_deadlock
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "finish_count": 0,
            "delegation_count": 0,
            "deadlock_count": 0
        }
        
        # 决策历史（用于死锁检测）
        self._recent_decisions: List[str] = []
    
    def _default_system_prompt(self) -> str:
        """默认监督者提示词"""
        workers_str = ", ".join(self.workers)
        return f"""你是一个任务协调者，负责分配任务给以下工作者：{workers_str}

根据当前任务状态，决定下一步应该由哪个工作者处理：
1. 分析任务需求和当前进度
2. 选择最合适的工作者
3. 如果任务已完成，返回 "FINISH"

请以 JSON 格式返回你的决策：
{{"next": "worker_name", "task": "任务描述", "reason": "选择原因"}}

或者如果任务完成：
{{"next": "FINISH", "summary": "完成总结"}}"""
    
    async def __call__(self, state: MultiAgentState) -> dict:
        """
        监督者决策
        
        Args:
            state: 当前多智能体状态
        
        Returns:
            状态更新字典
        """
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("supervisor_node")
        
        # 检查是否超过最大轮次
        current_round = len(state.get("supervisor_decisions", []))
        if current_round >= self._max_rounds:
            logger.warning("Max rounds reached: %d", self._max_rounds)
            if self._monitoring and span:
                span.add_tag("reason", "max_rounds")
            return {
                "next_action": "FINISH",
                "error": f"Max rounds ({self._max_rounds}) reached",
                "agent_state": CoreAgentState.FINISHED
            }
        
        # 构建决策上下文
        context = self._build_context(state)
        
        try:
            if self._llm_client:
                # 使用 LLM 进行决策（带超时）
                response = await asyncio.wait_for(
                    self._llm_client.chat([
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": context}
                    ]),
                    timeout=self._timeout
                )
                
                content = response.content if hasattr(response, 'content') else str(response)
                decision = self._parse_decision(content)
            else:
                # 简单轮询策略
                decision = self._simple_routing(state)
            
            # 死锁检测
            if self._detect_deadlock:
                is_deadlock = self._check_deadlock(decision.get("next", "FINISH"))
                if is_deadlock:
                    self._stats["deadlock_count"] += 1
                    logger.warning("Potential deadlock detected, forcing FINISH")
                    if self._monitoring and span:
                        span.add_tag("deadlock", "true")
                    decision = {"next": "FINISH", "summary": "Deadlock detected, forcing completion"}
            
            # 更新状态
            new_state: Dict[str, Any] = {
                "current_agent": decision.get("next", "FINISH"),
                "next_action": decision.get("next", "FINISH"),
                "supervisor_decisions": [decision]
            }
            
            # 统计
            if decision.get("next") == "FINISH":
                self._stats["finish_count"] += 1
            else:
                self._stats["delegation_count"] += 1
            
            # 如果分配了任务，创建任务对象
            if decision.get("next") and decision["next"] != "FINISH":
                task = AgentTask(
                    description=decision.get("task", state.get("input", "")),
                    assigned_to=decision["next"],
                    status=TaskStatus.ASSIGNED,
                    input_data={"context": context}
                )
                new_state["task_assignments"] = {decision["next"]: task}
            
            self._stats["success_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("decision", decision.get("next", "FINISH"))
                span.add_tag("round", str(current_round + 1))
            
            return new_state
            
        except asyncio.TimeoutError:
            logger.error("Supervisor decision timeout after %.1fs", self._timeout)
            self._stats["timeout_count"] += 1
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", "timeout")
            
            return {
                "error": f"Decision timeout after {self._timeout}s",
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Supervisor decision error: %s", e)
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("error", str(e))
            
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def _check_deadlock(self, next_worker: str) -> bool:
        """检测潜在的死锁（重复循环）"""
        self._recent_decisions.append(next_worker)
        
        # 保留最近的决策历史
        if len(self._recent_decisions) > 10:
            self._recent_decisions = self._recent_decisions[-10:]
        
        # 检测重复模式
        if len(self._recent_decisions) >= 4:
            # 检查是否在两个 worker 之间循环
            recent = self._recent_decisions[-4:]
            if recent[0] == recent[2] and recent[1] == recent[3] and recent[0] != recent[1]:
                return True
        
        # 检查同一个 worker 被连续调用
        if len(self._recent_decisions) >= 3:
            recent = self._recent_decisions[-3:]
            if recent[0] == recent[1] == recent[2] and recent[0] != "FINISH":
                return True
        
        return False
    
    def _build_context(self, state: MultiAgentState) -> str:
        """构建决策上下文"""
        parts = [f"原始任务: {state.get('input', '')}"]
        
        # 添加已完成的工作
        if state.get("collaboration_results"):
            parts.append("\n已完成的工作:")
            for agent, result in state["collaboration_results"].items():
                result_str = str(result)[:200]
                parts.append(f"- {agent}: {result_str}")
        
        # 添加历史决策
        if state.get("supervisor_decisions"):
            parts.append("\n历史决策:")
            for decision in state["supervisor_decisions"][-3:]:
                parts.append(f"- {decision}")
        
        # 添加当前轮次信息
        current_round = len(state.get("supervisor_decisions", []))
        parts.append(f"\n当前轮次: {current_round + 1}/{self._max_rounds}")
        
        return "\n".join(parts)
    
    def _parse_decision(self, content: str) -> dict:
        """解析 LLM 返回的决策"""
        import json
        import re
        
        # 尝试提取 JSON
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        
        # 降级处理：检查关键词
        content_lower = content.lower()
        if "finish" in content_lower:
            return {"next": "FINISH", "summary": content}
        
        # 查找工作者名称
        for worker in self.workers:
            if worker.lower() in content_lower:
                return {"next": worker, "task": content, "reason": "keyword match"}
        
        # 默认返回第一个工作者
        return {"next": self.workers[0] if self.workers else "FINISH", "task": content}
    
    def _simple_routing(self, state: MultiAgentState) -> dict:
        """简单轮询路由策略"""
        completed = set(state.get("collaboration_results", {}).keys())
        
        for worker in self.workers:
            if worker not in completed:
                return {"next": worker, "task": state.get("input", ""), "reason": "round-robin"}
        
        return {"next": "FINISH", "summary": "All workers completed"}
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["finish_rate"] = stats["finish_count"] / stats["call_count"]
        else:
            stats["avg_time"] = 0.0
            stats["finish_rate"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "finish_count": 0,
            "delegation_count": 0,
            "deadlock_count": 0
        }
        self._recent_decisions = []
    
    def get_worker_stats(self, state: MultiAgentState) -> dict:
        """获取工作者统计"""
        stats = {}
        for worker in self.workers:
            stats[worker] = {
                "completed": worker in state.get("collaboration_results", {}),
                "assigned": worker in state.get("task_assignments", {})
            }
        return stats


class WorkerNode:
    """
    工作者节点 - 封装 WorkerAgent
    
    执行特定任务的专家智能体
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 任务验证
    - 执行统计
    """
    
    def __init__(
        self,
        name: str,
        role: AgentRole = AgentRole.EXECUTOR,
        system_prompt: Optional[str] = None,
        llm_client: Optional[Any] = None,
        timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True,
        max_iterations: int = 5
    ):
        """
        初始化工作者节点
        
        Args:
            name: 工作者名称
            role: 工作者角色
            system_prompt: 系统提示词
            llm_client: LLM客户端
            timeout: 执行超时时间（秒）
            enable_monitoring: 是否启用监控
            max_iterations: 单次执行最大迭代次数
        """
        self.name = name
        self.role = role
        self._system_prompt = system_prompt
        self._timeout = timeout
        self._max_iterations = max_iterations
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 创建内部 AgentNode
        self._agent_node = AgentNode(
            agent_config=AgentConfig(
                name=name,
                max_iterations=max_iterations,
                system_prompt=system_prompt or f"你是{name}，专注于{role.value}任务。"
            ),
            llm_client=llm_client,
            name=name,
            timeout=timeout,
            enable_monitoring=enable_monitoring
        )
        
        # 执行统计
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "no_task_count": 0
        }
    
    async def __call__(self, state: MultiAgentState) -> dict:
        """
        执行工作者任务
        
        Args:
            state: 当前多智能体状态
        
        Returns:
            状态更新字典
        """
        start_time = time.time()
        self._stats["call_count"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"worker_node_{self.name}")
            span.add_tag("role", self.role.value)
        
        try:
            # 获取分配给此工作者的任务
            task = state.get("task_assignments", {}).get(self.name)
            
            if task:
                # 更新输入为任务描述
                work_state = dict(state)
                work_state["input"] = task.description
                
                if self._monitoring and span:
                    span.add_tag("task", task.description[:100])
            else:
                # 没有分配任务，使用原始输入
                work_state = state
                self._stats["no_task_count"] += 1
                
                if self._monitoring and span:
                    span.add_tag("no_task", "true")
            
            # 执行 Agent 逻辑（带超时）
            result = await asyncio.wait_for(
                self._agent_node(work_state),
                timeout=self._timeout
            )
            
            # 将结果添加到协作结果中
            if result.get("output"):
                result["collaboration_results"] = {
                    self.name: result["output"]
                }
                self._stats["success_count"] += 1
                
                if self._monitoring and span:
                    span.add_tag("status", "success")
                    span.add_tag("output_length", str(len(str(result["output"]))))
            else:
                # 没有输出但也没有错误
                if result.get("error"):
                    self._stats["error_count"] += 1
                    if self._monitoring and span:
                        span.add_tag("status", "error")
                        span.add_tag("error", str(result.get("error"))[:100])
                else:
                    if self._monitoring and span:
                        span.add_tag("status", "no_output")
            
            return result
            
        except asyncio.TimeoutError:
            logger.error("Worker %s timeout after %.1fs", self.name, self._timeout)
            self._stats["timeout_count"] += 1
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("status", "timeout")
            
            return {
                "error": f"Worker {self.name} timeout after {self._timeout}s",
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Worker %s error: %s", self.name, e)
            self._stats["error_count"] += 1
            
            if self._monitoring and span:
                span.add_tag("status", "error")
                span.add_tag("error", str(e)[:100])
            
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            elapsed = time.time() - start_time
            self._stats["total_time"] += elapsed
            
            if self._monitoring and span:
                span.add_tag("duration_ms", str(int(elapsed * 1000)))
                await self._monitoring.tracer.finish_span(span)
    
    def get_statistics(self) -> dict:
        """获取执行统计"""
        stats = dict(self._stats)
        if stats["call_count"] > 0:
            stats["avg_time"] = stats["total_time"] / stats["call_count"]
            stats["success_rate"] = stats["success_count"] / stats["call_count"]
        else:
            stats["avg_time"] = 0.0
            stats["success_rate"] = 0.0
        return stats
    
    def reset_statistics(self):
        """重置统计"""
        self._stats = {
            "call_count": 0,
            "success_count": 0,
            "error_count": 0,
            "timeout_count": 0,
            "total_time": 0.0,
            "no_task_count": 0
        }
        self._agent_node.reset_statistics()


# ============================================================================
# 节点工厂类
# ============================================================================

class NodeFactory:
    """
    节点工厂 - 统一创建各类 LangGraph 节点
    
    提供便捷的节点创建方法，支持配置共享和默认值管理
    """
    
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        memory_system: Optional[MemorySystem] = None,
        default_timeout: float = DEFAULT_NODE_TIMEOUT,
        enable_monitoring: bool = True
    ):
        """
        初始化节点工厂
        
        Args:
            llm_client: 默认 LLM 客户端
            memory_system: 默认记忆系统
            default_timeout: 默认超时时间
            enable_monitoring: 是否默认启用监控
        """
        self._llm_client = llm_client
        self._memory_system = memory_system
        self._default_timeout = default_timeout
        self._enable_monitoring = enable_monitoring
        
        # 已创建的节点注册表
        self._nodes: Dict[str, Any] = {}
    
    def create_agent_node(
        self,
        name: str = "agent",
        config: Optional[AgentConfig] = None,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        timeout: Optional[float] = None,
        **kwargs
    ) -> AgentNode:
        """创建智能体节点"""
        node = AgentNode(
            agent_config=config,
            llm_client=llm_client or self._llm_client,
            tool_executor=tool_executor,
            name=name,
            timeout=timeout or self._default_timeout,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring),
            cache_tools=kwargs.get("cache_tools", True)
        )
        self._nodes[f"agent_{name}"] = node
        return node
    
    def create_skill_node(
        self,
        skill_id: str,
        params_key: str = "skill_params",
        timeout: Optional[float] = None,
        max_retries: int = 2,
        **kwargs
    ) -> SkillNode:
        """创建技能节点"""
        node = SkillNode(
            skill_id=skill_id,
            params_key=params_key,
            timeout=timeout or self._default_timeout,
            max_retries=max_retries,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring)
        )
        self._nodes[f"skill_{skill_id}"] = node
        return node
    
    def create_planner_node(
        self,
        strategy: PlanningStrategy = PlanningStrategy.PLAN_EXECUTE,
        llm_client: Optional[Any] = None,
        timeout: Optional[float] = None,
        **kwargs
    ) -> PlannerNode:
        """创建规划节点"""
        node = PlannerNode(
            strategy=strategy,
            llm_client=llm_client or self._llm_client,
            timeout=timeout or self._default_timeout,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring),
            validate_plan=kwargs.get("validate_plan", True)
        )
        self._nodes["planner"] = node
        return node
    
    def create_memory_node(
        self,
        memory_system: Optional[MemorySystem] = None,
        retrieve_k: int = 5,
        timeout: Optional[float] = None,
        **kwargs
    ) -> MemoryNode:
        """创建记忆节点"""
        node = MemoryNode(
            memory_system=memory_system or self._memory_system,
            retrieve_k=retrieve_k,
            timeout=timeout or self._default_timeout,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring),
            include_episodic=kwargs.get("include_episodic", True)
        )
        self._nodes["memory"] = node
        return node
    
    def create_supervisor_node(
        self,
        workers: List[str],
        llm_client: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        timeout: Optional[float] = None,
        max_rounds: int = 10,
        **kwargs
    ) -> SupervisorNode:
        """创建监督者节点"""
        node = SupervisorNode(
            workers=workers,
            llm_client=llm_client or self._llm_client,
            system_prompt=system_prompt,
            timeout=timeout or self._default_timeout,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring),
            max_rounds=max_rounds,
            detect_deadlock=kwargs.get("detect_deadlock", True)
        )
        self._nodes["supervisor"] = node
        return node
    
    def create_worker_node(
        self,
        name: str,
        role: AgentRole = AgentRole.EXECUTOR,
        system_prompt: Optional[str] = None,
        llm_client: Optional[Any] = None,
        timeout: Optional[float] = None,
        max_iterations: int = 5,
        **kwargs
    ) -> WorkerNode:
        """创建工作者节点"""
        node = WorkerNode(
            name=name,
            role=role,
            system_prompt=system_prompt,
            llm_client=llm_client or self._llm_client,
            timeout=timeout or self._default_timeout,
            enable_monitoring=kwargs.get("enable_monitoring", self._enable_monitoring),
            max_iterations=max_iterations
        )
        self._nodes[f"worker_{name}"] = node
        return node
    
    def get_node(self, node_id: str) -> Optional[Any]:
        """获取已创建的节点"""
        return self._nodes.get(node_id)
    
    def list_nodes(self) -> List[str]:
        """列出所有已创建的节点"""
        return list(self._nodes.keys())
    
    def get_all_statistics(self) -> Dict[str, dict]:
        """获取所有节点的统计信息"""
        stats = {}
        for node_id, node in self._nodes.items():
            if hasattr(node, "get_statistics"):
                stats[node_id] = node.get_statistics()
        return stats
    
    def reset_all_statistics(self):
        """重置所有节点的统计"""
        for node in self._nodes.values():
            if hasattr(node, "reset_statistics"):
                node.reset_statistics()


# ============================================================================
# 便捷函数
# ============================================================================

def create_react_nodes(
    llm_client: Optional[Any] = None,
    memory_system: Optional[MemorySystem] = None,
    timeout: float = DEFAULT_NODE_TIMEOUT
) -> Dict[str, Any]:
    """
    创建 ReAct 模式所需的节点集合
    
    Returns:
        包含 memory, agent 节点的字典
    """
    factory = NodeFactory(
        llm_client=llm_client,
        memory_system=memory_system,
        default_timeout=timeout
    )
    
    return {
        "memory": factory.create_memory_node(),
        "agent": factory.create_agent_node()
    }


def create_plan_execute_nodes(
    llm_client: Optional[Any] = None,
    memory_system: Optional[MemorySystem] = None,
    strategy: PlanningStrategy = PlanningStrategy.PLAN_EXECUTE,
    timeout: float = DEFAULT_NODE_TIMEOUT
) -> Dict[str, Any]:
    """
    创建 Plan-Execute 模式所需的节点集合
    
    Returns:
        包含 memory, planner, agent 节点的字典
    """
    factory = NodeFactory(
        llm_client=llm_client,
        memory_system=memory_system,
        default_timeout=timeout
    )
    
    return {
        "memory": factory.create_memory_node(),
        "planner": factory.create_planner_node(strategy=strategy),
        "agent": factory.create_agent_node()
    }


def create_supervisor_nodes(
    workers: List[str],
    llm_client: Optional[Any] = None,
    timeout: float = DEFAULT_NODE_TIMEOUT
) -> Dict[str, Any]:
    """
    创建 Supervisor 模式所需的节点集合
    
    Args:
        workers: 工作者名称列表
    
    Returns:
        包含 supervisor 和各工作者节点的字典
    """
    factory = NodeFactory(
        llm_client=llm_client,
        default_timeout=timeout
    )
    
    nodes: Dict[str, Any] = {
        "supervisor": factory.create_supervisor_node(workers=workers)
    }
    
    for worker_name in workers:
        nodes[worker_name] = factory.create_worker_node(name=worker_name)
    
    return nodes


def wrap_node_with_timeout(
    node: Callable,
    timeout: float,
    error_handler: Optional[Callable] = None
) -> Callable:
    """
    为节点添加超时包装
    
    Args:
        node: 原始节点函数
        timeout: 超时时间（秒）
        error_handler: 可选的错误处理函数
    
    Returns:
        包装后的节点函数
    """
    async def wrapped_node(state: Any) -> dict:
        try:
            return await asyncio.wait_for(node(state), timeout=timeout)
        except asyncio.TimeoutError:
            logger.error("Node execution timeout after %.1fs", timeout)
            if error_handler:
                return error_handler(state, TimeoutError(f"Timeout after {timeout}s"))
            return {
                "error": f"Node timeout after {timeout}s",
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Node execution error: %s", e)
            if error_handler:
                return error_handler(state, e)
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
    
    return wrapped_node


def wrap_node_with_retry(
    node: Callable,
    max_retries: int = 2,
    retry_delay: float = 0.5
) -> Callable:
    """
    为节点添加重试包装
    
    Args:
        node: 原始节点函数
        max_retries: 最大重试次数
        retry_delay: 重试间隔（秒）
    
    Returns:
        包装后的节点函数
    """
    async def wrapped_node(state: Any) -> dict:
        last_error = None
        
        for attempt in range(max_retries + 1):
            try:
                return await node(state)
            except Exception as e:
                last_error = e
                logger.warning("Node execution failed (attempt %d): %s", attempt + 1, e)
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay * (attempt + 1))
        
        logger.error("Node execution failed after %d attempts", max_retries + 1)
        return {
            "error": str(last_error),
            "agent_state": CoreAgentState.ERROR
        }
    
    return wrapped_node
