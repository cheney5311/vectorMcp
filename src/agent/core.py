"""
智能体核心 - ReAct循环、状态机、工具调用

实现产业级智能体的核心逻辑：
1. ReAct Loop: 思考 -> 行动 -> 观察 -> 循环
2. 状态机: 管理智能体生命周期
3. 工具调用: 标准化的技能执行
4. 错误处理: 重试、降级、熔断

生产级增强：
- 监控集成：执行追踪和指标
- 记忆系统：上下文管理
- 人机协作：审批和干预
- 详细统计：执行指标
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, AsyncIterator, Callable, Optional

from pydantic import BaseModel, Field

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# 记忆系统（可选）
try:
    from agent.memory import MemorySystem, MemoryType
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False

# 人机协作（可选）
try:
    from agent.human_loop import HumanInTheLoop, ApprovalStatus
    HUMAN_LOOP_AVAILABLE = True
except ImportError:
    HUMAN_LOOP_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 状态定义 ==========

class AgentState(str, Enum):
    """智能体状态"""
    IDLE = "idle"           # 空闲，等待任务
    THINKING = "thinking"   # 思考中，调用LLM
    ACTING = "acting"       # 执行中，调用工具
    OBSERVING = "observing" # 观察中，处理结果
    WAITING = "waiting"     # 等待中，人工审批
    FINISHED = "finished"   # 已完成
    ERROR = "error"         # 错误状态


class ThinkingResult(BaseModel):
    """思考结果"""
    thought: str = Field(..., description="思考内容")
    action: Optional[str] = Field(default=None, description="要执行的动作")
    action_input: Optional[dict] = Field(default=None, description="动作参数")
    final_answer: Optional[str] = Field(default=None, description="最终答案")
    is_finished: bool = Field(default=False, description="是否完成")


class ActionResult(BaseModel):
    """行动结果"""
    action: str
    result: Any
    success: bool = True
    error: Optional[str] = None
    execution_time: float = 0.0


class ReActStep(BaseModel):
    """ReAct步骤记录"""
    step: int
    thought: str
    action: Optional[str] = None
    action_input: Optional[dict] = None
    observation: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


# ========== 配置 ==========

@dataclass
class AgentConfig:
    """智能体配置"""
    agent_id: str = field(default_factory=lambda: f"agent-{uuid.uuid4().hex[:8]}")
    name: str = "默认智能体"
    description: str = ""
    
    # 执行控制
    max_iterations: int = 10
    timeout: float = 120.0
    step_timeout: float = 30.0  # 单步超时
    
    # 功能开关
    enable_memory: bool = True
    enable_planning: bool = False
    enable_reflection: bool = False
    enable_monitoring: bool = True
    enable_human_approval: bool = False
    
    # 系统提示词
    system_prompt: str = ""
    
    # 工具配置
    available_tools: list[str] = field(default_factory=list)
    require_approval_tools: list[str] = field(default_factory=list)  # 需要审批的工具
    
    # 模型配置
    model_provider: str = "openai"  # openai, anthropic, kimi
    model_name: Optional[str] = None
    temperature: float = 0.7
    
    # 重试配置
    max_retries: int = 2
    retry_delay: float = 1.0
    
    # 日志配置
    log_thoughts: bool = True
    log_actions: bool = True


@dataclass
class ExecutionStats:
    """执行统计"""
    total_steps: int = 0
    thinking_time: float = 0.0
    action_time: float = 0.0
    total_time: float = 0.0
    successful_actions: int = 0
    failed_actions: int = 0
    retries: int = 0
    tokens_used: int = 0
    memory_retrievals: int = 0
    human_approvals: int = 0


# ========== 智能体核心 ==========

class AgentCore:
    """
    智能体核心
    
    实现 ReAct (Reasoning + Acting) 循环：
    1. 接收用户输入
    2. 思考: 调用LLM分析问题，决定下一步行动
    3. 行动: 调用工具执行操作
    4. 观察: 处理工具返回结果
    5. 循环: 直到完成任务或达到最大迭代次数
    
    生产级增强：
    - 监控集成：执行追踪和指标
    - 记忆系统：上下文管理
    - 人机协作：审批和干预
    - 详细统计：执行指标
    
    使用示例:
        agent = AgentCore(config)
        result = await agent.run("帮我查询天气")
    """
    
    def __init__(
        self,
        config: Optional[AgentConfig] = None,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Callable] = None,
        memory: Optional[Any] = None,
        human_loop: Optional[Any] = None
    ):
        """
        初始化智能体
        
        Args:
            config: 智能体配置
            llm_client: LLM客户端（可选，不提供则自动创建）
            tool_executor: 工具执行器（可选）
            memory: 记忆系统（可选）
            human_loop: 人机协作模块（可选）
        """
        self.config = config or AgentConfig()
        self._llm_client = llm_client
        self._tool_executor = tool_executor
        
        # 记忆系统
        if memory:
            self._memory = memory
        elif MEMORY_AVAILABLE and self.config.enable_memory:
            self._memory = MemorySystem()
        else:
            self._memory = None
        
        # 人机协作
        if human_loop:
            self._human_loop = human_loop
        elif HUMAN_LOOP_AVAILABLE and self.config.enable_human_approval:
            self._human_loop = HumanInTheLoop()
        else:
            self._human_loop = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self.config.enable_monitoring else None

        # 状态管理
        self._state = AgentState.IDLE
        self._current_task_id: Optional[str] = None
        self._current_session_id: Optional[str] = None
   
        # 执行记录
        self._steps: list[ReActStep] = []
        self._start_time: Optional[float] = None
        
        # 执行统计
        self._stats = ExecutionStats()
        self._total_runs = 0
        self._successful_runs = 0
        self._failed_runs = 0
    
        # 回调函数
        self._on_state_change: Optional[Callable] = None
        self._on_step: Optional[Callable] = None
        self._on_thought: Optional[Callable] = None
        self._on_action: Optional[Callable] = None
        
        # 可用工具缓存
        self._tools_cache: Optional[list[dict]] = None
        self._tools_cache_time: Optional[float] = None
        self._tools_cache_ttl = 300.0  # 5分钟

        logger.info("Agent initialized: %s (memory=%s, human_loop=%s, monitoring=%s)", 
                   self.config.agent_id,
                   self._memory is not None,
                   self._human_loop is not None,
                   self._monitoring is not None)
    
    @property
    def state(self) -> AgentState:
        """当前状态"""
        return self._state
    
    @property
    def agent_id(self) -> str:
        """智能体ID"""
        return self.config.agent_id
    
    def _set_state(self, new_state: AgentState):
        """设置状态"""
        old_state = self._state
        self._state = new_state
        logger.debug("Agent %s: %s -> %s", self.agent_id, old_state.value, new_state.value)
        
        if self._on_state_change:
            try:
                self._on_state_change(old_state, new_state)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("State change callback error: %s", e)
    
    async def run(
        self,
        input_text: str,
        context: Optional[dict] = None,
        tools: Optional[list[dict]] = None,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> dict[str, Any]:
        """
        运行智能体
        
        Args:
            input_text: 用户输入
            context: 上下文信息
            tools: 可用工具列表
            session_id: 会话ID（用于记忆管理）
            user_id: 用户ID（用于审计）
        
        Returns:
            执行结果，包含最终答案、执行步骤、指标等
        """
        self._current_task_id = str(uuid.uuid4())
        self._current_session_id = session_id or str(uuid.uuid4())
        self._steps = []
        self._start_time = time.time()
        self._stats = ExecutionStats()
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"agent.{self.agent_id}.run"
            )
            span.add_tag("task_id", self._current_task_id)
            span.add_tag("session_id", self._current_session_id)
            if user_id:
                span.add_tag("user_id", user_id)
        
        logger.info(
            "Agent %s starting task %s: %s",
            self.agent_id, self._current_task_id, input_text[:100]
        )
        
        self._total_runs += 1
        
        try:
            # 从记忆系统检索相关上下文
            memory_context = await self._retrieve_memory_context(input_text)
            if memory_context:
                context = {**(context or {}), "memory": memory_context}
                self._stats.memory_retrievals += 1
            
            # 初始化消息
            messages = self._build_initial_messages(input_text, context)
            
            # ReAct 循环
            iteration = 0
            final_answer = None
            
            while iteration < self.config.max_iterations:
                iteration += 1
                self._stats.total_steps = iteration
                
                # 检查超时
                if self._check_timeout():
                    raise TimeoutError(f"Agent execution timed out after {self.config.timeout}s")
                
                # 1. 思考
                self._set_state(AgentState.THINKING)
                thinking_start = time.time()
                
                thinking_result = await self._think_with_retry(messages, tools)
                
                self._stats.thinking_time += time.time() - thinking_start
                
                # 触发思考回调
                if self._on_thought:
                    try:
                        self._on_thought(thinking_result)
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logger.warning("Thought callback error: %s", e)
                
                # 记录步骤
                step = ReActStep(
                    step=iteration,
                    thought=thinking_result.thought,
                    action=thinking_result.action,
                    action_input=thinking_result.action_input
                )
                
                # 2. 检查是否完成
                if thinking_result.is_finished:
                    final_answer = thinking_result.final_answer
                    step.observation = "Task completed"
                    self._steps.append(step)
                    break
                
                # 3. 行动
                if thinking_result.action:
                    self._set_state(AgentState.ACTING)
                    action_start = time.time()
                    
                    # 检查是否需要人工审批
                    if await self._requires_approval(thinking_result.action):
                        self._set_state(AgentState.WAITING)
                        approved = await self._request_action_approval(
                            thinking_result.action,
                            thinking_result.action_input or {}
                        )
                        if not approved:
                            step.observation = "Action rejected by human review"
                            self._steps.append(step)
                            continue
                        self._stats.human_approvals += 1
                        self._set_state(AgentState.ACTING)
                    
                    action_result = await self._act_with_retry(
                        thinking_result.action,
                        thinking_result.action_input or {}
                    )
                    
                    self._stats.action_time += time.time() - action_start
                    
                    if action_result.success:
                        self._stats.successful_actions += 1
                    else:
                        self._stats.failed_actions += 1
                    
                    # 触发行动回调
                    if self._on_action:
                        try:
                            self._on_action(action_result)
                        except Exception as e:  # pylint: disable=broad-exception-caught
                            logger.warning("Action callback error: %s", e)
                    
                    # 4. 观察
                    self._set_state(AgentState.OBSERVING)
                    observation = self._observe(action_result)
                    step.observation = observation
                    
                    # 更新消息
                    messages = self._update_messages(
                        messages, thinking_result, observation
                    )
                
                self._steps.append(step)
                
                # 触发步骤回调
                if self._on_step:
                    try:
                        self._on_step(step)
                    except Exception as e:  # pylint: disable=broad-exception-caught
                        logger.warning("Step callback error: %s", e)
            
            # 完成
            self._set_state(AgentState.FINISHED)
            self._successful_runs += 1
            
            # 保存执行记录到记忆
            await self._save_to_memory(input_text, final_answer, self._steps)
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "agent_runs_total",
                    labels={"agent_id": self.agent_id, "status": "success"}
                )
                await self._monitoring.metrics.histogram_observe(
                    "agent_run_duration_seconds",
                    time.time() - self._start_time,
                    labels={"agent_id": self.agent_id}
                )
            
            if span:
                span.add_tag("status", "success")
                span.add_tag("steps", str(len(self._steps)))
                await self._monitoring.tracer.finish_span(span, status="ok")
            
            self._stats.total_time = time.time() - self._start_time
            
            return self._build_result(
                success=True,
                final_answer=final_answer or "达到最大迭代次数，未能完成任务",
                input_text=input_text
            )
            
        except Exception as e:
            logger.error("Agent %s error: %s", self.agent_id, e)
            self._set_state(AgentState.ERROR)
            self._failed_runs += 1
            
            # 记录错误指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "agent_runs_total",
                    labels={"agent_id": self.agent_id, "status": "error"}
                )
            
            if span:
                span.add_tag("status", "error")
                span.add_tag("error", str(e))
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
            
            self._stats.total_time = time.time() - self._start_time
            
            return self._build_result(
                success=False,
                final_answer=None,
                input_text=input_text,
                error=str(e)
            )
        
        finally:
            self._current_task_id = None
            self._current_session_id = None
    
    def _build_initial_messages(
        self,
        input_text: str,
        context: Optional[dict]
    ) -> list[dict]:
        """构建初始消息"""
        messages = []
        
        # 系统提示词
        system_prompt = self.config.system_prompt or self._default_system_prompt()
        if context:
            system_prompt += f"\n\n当前上下文：\n{json.dumps(context, ensure_ascii=False, indent=2)}"
        
        messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": input_text})
        
        return messages
    
    def _default_system_prompt(self) -> str:
        """默认系统提示词"""
        return """你是一个智能助手，能够通过调用工具来完成用户的任务。

请按照以下格式进行思考和行动：

思考: 分析当前情况，决定下一步行动
行动: 调用工具名称
行动输入: {"参数": "值"}
观察: 工具返回的结果

当你认为任务已完成时，直接给出最终答案：
最终答案: 你的回答

注意事项：
1. 每次只执行一个行动
2. 仔细分析工具返回的结果
3. 如果遇到错误，尝试其他方法
4. 任务完成后给出清晰的最终答案"""
    
    async def _think(
        self,
        messages: list[dict],
        tools: Optional[list[dict]]
    ) -> ThinkingResult:
        """
        思考阶段
        
        调用LLM分析问题，决定下一步行动
        """
        if self._llm_client is None:
            # 模拟思考结果（用于测试）
            return ThinkingResult(
                thought="我需要分析用户的请求并决定下一步行动",
                is_finished=True,
                final_answer="抱歉，LLM客户端未配置，无法处理请求"
            )
        
        try:
            # 调用LLM
            response = await self._llm_client.chat(messages, tools=tools)
            
            # 解析响应
            content = response.content if hasattr(response, 'content') else str(response)
            
            # 检查是否有工具调用
            if hasattr(response, 'tool_calls') and response.tool_calls:
                tool_call = response.tool_calls[0]
                return ThinkingResult(
                    thought=content or "决定调用工具",
                    action=tool_call.get('function', {}).get('name'),
                    action_input=json.loads(
                        tool_call.get('function', {}).get('arguments', '{}')
                    )
                )
            
            # 解析文本响应
            return self._parse_thinking_response(content)
            
        except Exception as e:
            logger.error("Thinking error: %s", e)
            return ThinkingResult(
                thought=f"思考过程出错: {e}",
                is_finished=True,
                final_answer=f"抱歉，处理请求时出错: {e}"
            )
    
    def _parse_thinking_response(self, content: str) -> ThinkingResult:
        """解析思考响应"""
        # 检查是否有最终答案
        if "最终答案:" in content or "Final Answer:" in content:
            # 提取最终答案
            for marker in ["最终答案:", "Final Answer:"]:
                if marker in content:
                    answer = content.split(marker, 1)[1].strip()
                    return ThinkingResult(
                        thought=content.split(marker, 1)[0].strip(),
                        is_finished=True,
                        final_answer=answer
                    )
        
        # 检查是否有行动
        action = None
        action_input = None
        thought = content
        
        # 尝试提取行动
        for marker in ["行动:", "Action:"]:
            if marker in content:
                parts = content.split(marker, 1)
                thought = parts[0].strip()
                action_part = parts[1].strip()
                
                # 提取行动名称
                action_lines = action_part.split("\n")
                action = action_lines[0].strip()
                
                # 提取行动输入
                for input_marker in ["行动输入:", "Action Input:"]:
                    if input_marker in action_part:
                        input_str = action_part.split(input_marker, 1)[1].strip()
                        # 尝试解析JSON
                        try:
                            # 查找JSON部分
                            start = input_str.find('{')
                            end = input_str.rfind('}') + 1
                            if start >= 0 and end > start:
                                action_input = json.loads(input_str[start:end])
                        except json.JSONDecodeError:
                            action_input = {"input": input_str.split("\n")[0]}
                break
        
        return ThinkingResult(
            thought=thought,
            action=action,
            action_input=action_input
        )
    
    async def _act(self, action: str, action_input: dict) -> ActionResult:
        """
        行动阶段
        
        调用工具执行操作
        """
        start_time = time.time()
        
        try:
            if self._tool_executor is None:
                return ActionResult(
                    action=action,
                    result=f"工具 {action} 未配置",
                    success=False,
                    error="Tool executor not configured"
                )
            
            # 执行工具
            result = await self._tool_executor(action, action_input)
            
            return ActionResult(
                action=action,
                result=result,
                success=True,
                execution_time=time.time() - start_time
            )
            
        except Exception as e:
            logger.error("Action error: %s - %s", action, e)
            return ActionResult(
                action=action,
                result=None,
                success=False,
                error=str(e),
                execution_time=time.time() - start_time
            )
    
    def _observe(self, action_result: ActionResult) -> str:
        """
        观察阶段
        
        处理工具返回的结果
        """
        if action_result.success:
            result = action_result.result
            if isinstance(result, dict):
                return json.dumps(result, ensure_ascii=False, indent=2)
            return str(result)
        else:
            return f"工具执行失败: {action_result.error}"
    
    def _update_messages(
        self,
        messages: list[dict],
        thinking: ThinkingResult,
        observation: str
    ) -> list[dict]:
        """更新消息列表"""
        # 添加助手思考
        assistant_content = f"思考: {thinking.thought}"
        if thinking.action:
            assistant_content += f"\n行动: {thinking.action}"
            if thinking.action_input:
                assistant_content += f"\n行动输入: {json.dumps(thinking.action_input, ensure_ascii=False)}"
        
        messages.append({"role": "assistant", "content": assistant_content})
        
        # 添加观察结果
        messages.append({"role": "user", "content": f"观察: {observation}"})
        
        return messages
    
    def _check_timeout(self) -> bool:
        """检查是否超时"""
        if self._start_time is None:
            return False
        return time.time() - self._start_time > self.config.timeout
    
    # ========== 记忆系统集成 ==========
    
    async def _retrieve_memory_context(self, query: str) -> Optional[dict]:
        """
        从记忆系统检索相关上下文
        
        Args:
            query: 查询文本
        
        Returns:
            相关上下文字典
        """
        if not self._memory:
            return None
        
        try:
            # 检索相关记忆
            results = await self._memory.retrieve(
                query=query,
                top_k=5,
                session_id=self._current_session_id
            )
            
            if not results:
                return None
            
            return {
                "relevant_memories": [
                    {
                        "content": item.content,
                        "type": item.type.value if hasattr(item.type, 'value') else str(item.type),
                        "importance": item.importance
                    }
                    for item in results
                ]
            }
        except Exception as e:
            logger.warning("Failed to retrieve memory context: %s", e)
            return None
    
    async def _save_to_memory(
        self,
        input_text: str,
        output: Optional[str],
        steps: list[ReActStep]
    ):
        """
        保存执行记录到记忆系统
        
        Args:
            input_text: 用户输入
            output: 最终输出
            steps: 执行步骤
        """
        if not self._memory:
            return
        
        try:
            # 保存为情景记忆
            memory_content = {
                "task_id": self._current_task_id,
                "input": input_text,
                "output": output,
                "steps_count": len(steps),
                "success": output is not None
            }
            
            await self._memory.add(
                content=memory_content,
                memory_type=MemoryType.EPISODIC if MEMORY_AVAILABLE else "episodic",
                session_id=self._current_session_id,
                task_id=self._current_task_id,
                metadata={
                    "agent_id": self.agent_id,
                    "execution_time": self._stats.total_time
                }
            )
        except Exception as e:
            logger.warning("Failed to save to memory: %s", e)
    
    # ========== 人机协作集成 ==========
    
    async def _requires_approval(self, action: str) -> bool:
        """
        检查行动是否需要人工审批
        
        Args:
            action: 行动名称
        
        Returns:
            是否需要审批
        """
        if not self.config.enable_human_approval:
            return False
        
        if not self._human_loop:
            return False
        
        # 检查是否在需要审批的工具列表中
        return action in self.config.require_approval_tools
    
    async def _request_action_approval(
        self,
        action: str,
        action_input: dict
    ) -> bool:
        """
        请求人工审批行动
        
        Args:
            action: 行动名称
            action_input: 行动参数
        
        Returns:
            是否批准
        """
        if not self._human_loop:
            return True
        
        try:
            request = await self._human_loop.request_approval(
                operation=f"执行工具: {action}",
                details={
                    "action": action,
                    "input": action_input,
                    "task_id": self._current_task_id,
                    "agent_id": self.agent_id
                },
                timeout=self.config.timeout / 2  # 使用一半超时时间
            )
            
            # 等待审批结果
            result = await self._human_loop.approvals.wait_for_approval(
                request.request_id,
                timeout=self.config.timeout / 2
            )
            
            return result.status == ApprovalStatus.APPROVED
            
        except Exception as e:
            logger.warning("Approval request failed: %s", e)
            # 默认不批准
            return False
    
    # ========== 重试逻辑 ==========
    
    async def _think_with_retry(
        self,
        messages: list[dict],
        tools: Optional[list[dict]]
    ) -> ThinkingResult:
        """
        带重试的思考
        
        Args:
            messages: 消息列表
            tools: 工具列表
        
        Returns:
            思考结果
        """
        last_error = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                # 带超时执行
                result = await asyncio.wait_for(
                    self._think(messages, tools),
                    timeout=self.config.step_timeout
                )
                return result
                
            except asyncio.TimeoutError:
                last_error = TimeoutError(f"Thinking timed out after {self.config.step_timeout}s")
                logger.warning(
                    "Thinking timeout on attempt %d/%d",
                    attempt + 1, self.config.max_retries + 1
                )
                
            except Exception as e:
                last_error = e
                logger.warning(
                    "Thinking error on attempt %d/%d: %s",
                    attempt + 1, self.config.max_retries + 1, e
                )
            
            if attempt < self.config.max_retries:
                self._stats.retries += 1
                await asyncio.sleep(self.config.retry_delay)
        
        # 所有重试失败
        return ThinkingResult(
            thought=f"思考失败: {last_error}",
            is_finished=True,
            final_answer=f"抱歉，处理请求时出错: {last_error}"
        )
    
    async def _act_with_retry(
        self,
        action: str,
        action_input: dict
    ) -> ActionResult:
        """
        带重试的行动
        
        Args:
            action: 行动名称
            action_input: 行动参数
        
        Returns:
            行动结果
        """
        last_error = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                # 带超时执行
                result = await asyncio.wait_for(
                    self._act(action, action_input),
                    timeout=self.config.step_timeout
                )
                
                if result.success:
                    return result
                
                # 行动失败但没有异常
                last_error = Exception(result.error or "Action failed")
                
            except asyncio.TimeoutError:
                last_error = TimeoutError(f"Action timed out after {self.config.step_timeout}s")
                logger.warning(
                    "Action %s timeout on attempt %d/%d",
                    action, attempt + 1, self.config.max_retries + 1
                )
                
            except Exception as e:
                last_error = e
                logger.warning(
                    "Action %s error on attempt %d/%d: %s",
                    action, attempt + 1, self.config.max_retries + 1, e
                )
            
            if attempt < self.config.max_retries:
                self._stats.retries += 1
                await asyncio.sleep(self.config.retry_delay)
        
        # 所有重试失败
        return ActionResult(
            action=action,
            result=None,
            success=False,
            error=str(last_error)
        )
    
    def _build_result(
        self,
        success: bool,
        final_answer: Optional[str],
        input_text: str,
        error: Optional[str] = None
    ) -> dict[str, Any]:
        """构建返回结果"""
        execution_time = time.time() - self._start_time if self._start_time else 0
        
        return {
            "agent_id": self.agent_id,
            "task_id": self._current_task_id,
            "session_id": self._current_session_id,
            "success": success,
            "input": input_text,
            "output": final_answer,
            "error": error,
            "steps": [step.model_dump() for step in self._steps],
            "metrics": {
                "total_steps": len(self._steps),
                "execution_time": round(execution_time, 3),
                "thinking_time": round(self._stats.thinking_time, 3),
                "action_time": round(self._stats.action_time, 3),
                "successful_actions": self._stats.successful_actions,
                "failed_actions": self._stats.failed_actions,
                "retries": self._stats.retries,
                "memory_retrievals": self._stats.memory_retrievals,
                "human_approvals": self._stats.human_approvals,
                "state": self._state.value
            }
        }
    
    # ========== 统计和状态 ==========
    
    def get_stats(self) -> dict[str, Any]:
        """获取智能体统计信息"""
        return {
            "agent_id": self.agent_id,
            "name": self.config.name,
            "state": self._state.value,
            "total_runs": self._total_runs,
            "successful_runs": self._successful_runs,
            "failed_runs": self._failed_runs,
            "success_rate": round(
                self._successful_runs / max(1, self._total_runs), 4
            ),
            "current_stats": {
                "total_steps": self._stats.total_steps,
                "thinking_time": round(self._stats.thinking_time, 3),
                "action_time": round(self._stats.action_time, 3),
                "total_time": round(self._stats.total_time, 3),
                "successful_actions": self._stats.successful_actions,
                "failed_actions": self._stats.failed_actions,
                "retries": self._stats.retries,
                "memory_retrievals": self._stats.memory_retrievals,
                "human_approvals": self._stats.human_approvals
            },
            "config": {
                "max_iterations": self.config.max_iterations,
                "timeout": self.config.timeout,
                "enable_memory": self.config.enable_memory,
                "enable_monitoring": self.config.enable_monitoring
            }
        }
    
    def get_current_task(self) -> Optional[dict]:
        """获取当前任务信息"""
        if not self._current_task_id:
            return None
        
        return {
            "task_id": self._current_task_id,
            "session_id": self._current_session_id,
            "state": self._state.value,
            "steps_completed": len(self._steps),
            "elapsed_time": time.time() - self._start_time if self._start_time else 0
        }
    
    def reset_stats(self):
        """重置统计信息"""
        self._total_runs = 0
        self._successful_runs = 0
        self._failed_runs = 0
        self._stats = ExecutionStats()
    
    # ========== 回调设置 ==========
    
    def on_state_change(self, callback: Callable):
        """设置状态变化回调"""
        self._on_state_change = callback
    
    def on_step(self, callback: Callable):
        """设置步骤完成回调"""
        self._on_step = callback
    
    def on_thought(self, callback: Callable):
        """设置思考回调"""
        self._on_thought = callback
    
    def on_action(self, callback: Callable):
        """设置行动回调"""
        self._on_action = callback
    
    # ========== 工具管理 ==========
    
    def set_tools(self, tools: list[dict]):
        """
        设置可用工具
        
        Args:
            tools: 工具定义列表
        """
        self._tools_cache = tools
        self._tools_cache_time = time.time()
    
    def get_tools(self) -> Optional[list[dict]]:
        """获取缓存的工具"""
        if self._tools_cache is None:
            return None
        
        # 检查缓存是否过期
        if self._tools_cache_time and \
           time.time() - self._tools_cache_time > self._tools_cache_ttl:
            self._tools_cache = None
            self._tools_cache_time = None
            return None
        
        return self._tools_cache
    
    def validate_tool(self, tool_name: str, tool_input: dict) -> tuple[bool, Optional[str]]:
        """
        验证工具调用
        
        Args:
            tool_name: 工具名称
            tool_input: 工具输入
        
        Returns:
            (是否有效, 错误信息)
        """
        tools = self.get_tools()
        
        if not tools:
            # 没有工具定义，跳过验证
            return True, None
        
        # 查找工具定义
        tool_def = None
        for tool in tools:
            if tool.get("type") == "function":
                func = tool.get("function", {})
                if func.get("name") == tool_name:
                    tool_def = func
                    break
        
        if not tool_def:
            return False, f"Unknown tool: {tool_name}"
        
        # 验证必需参数
        params = tool_def.get("parameters", {})
        required = params.get("required", [])
        properties = params.get("properties", {})
        
        for req_param in required:
            if req_param not in tool_input:
                return False, f"Missing required parameter: {req_param}"
        
        # 验证参数类型（简单验证）
        for param_name, param_value in tool_input.items():
            if param_name in properties:
                expected_type = properties[param_name].get("type")
                if expected_type == "string" and not isinstance(param_value, str):
                    return False, f"Parameter {param_name} should be string"
                elif expected_type == "number" and not isinstance(param_value, (int, float)):
                    return False, f"Parameter {param_name} should be number"
                elif expected_type == "boolean" and not isinstance(param_value, bool):
                    return False, f"Parameter {param_name} should be boolean"
        
        return True, None
    
    # ========== 流式执行 ==========
    
    async def run_stream(
        self,
        input_text: str,
        context: Optional[dict] = None,
        tools: Optional[list[dict]] = None,
        session_id: Optional[str] = None
    ) -> AsyncIterator[dict]:
        """
        流式运行智能体
        
        Args:
            input_text: 用户输入
            context: 上下文信息
            tools: 可用工具列表
            session_id: 会话ID
        
        Yields:
            执行事件字典
        """
        self._current_task_id = str(uuid.uuid4())
        self._current_session_id = session_id or str(uuid.uuid4())
        self._steps = []
        self._start_time = time.time()
        self._stats = ExecutionStats()
        
        yield {
            "event": "start",
            "task_id": self._current_task_id,
            "session_id": self._current_session_id,
            "timestamp": datetime.now().isoformat()
        }
        
        self._total_runs += 1
        
        try:
            # 从记忆系统检索上下文
            memory_context = await self._retrieve_memory_context(input_text)
            if memory_context:
                context = {**(context or {}), "memory": memory_context}
                yield {"event": "memory_retrieved", "count": len(memory_context.get("relevant_memories", []))}
            
            messages = self._build_initial_messages(input_text, context)
            
            iteration = 0
            final_answer = None
            
            while iteration < self.config.max_iterations:
                iteration += 1
                self._stats.total_steps = iteration
                
                if self._check_timeout():
                    yield {"event": "timeout", "elapsed": time.time() - self._start_time}
                    raise TimeoutError(f"Agent execution timed out after {self.config.timeout}s")
                
                # 思考
                self._set_state(AgentState.THINKING)
                yield {"event": "thinking_start", "step": iteration}
                
                thinking_start = time.time()
                thinking_result = await self._think_with_retry(messages, tools)
                self._stats.thinking_time += time.time() - thinking_start
                
                yield {
                    "event": "thought",
                    "step": iteration,
                    "thought": thinking_result.thought,
                    "action": thinking_result.action,
                    "is_finished": thinking_result.is_finished
                }
                
                step = ReActStep(
                    step=iteration,
                    thought=thinking_result.thought,
                    action=thinking_result.action,
                    action_input=thinking_result.action_input
                )
                
                if thinking_result.is_finished:
                    final_answer = thinking_result.final_answer
                    step.observation = "Task completed"
                    self._steps.append(step)
                    yield {"event": "finished", "answer": final_answer}
                    break
                
                if thinking_result.action:
                    # 检查审批
                    if await self._requires_approval(thinking_result.action):
                        self._set_state(AgentState.WAITING)
                        yield {
                            "event": "approval_required",
                            "action": thinking_result.action,
                            "input": thinking_result.action_input
                        }
                        
                        approved = await self._request_action_approval(
                            thinking_result.action,
                            thinking_result.action_input or {}
                        )
                        
                        if not approved:
                            step.observation = "Action rejected by human review"
                            self._steps.append(step)
                            yield {"event": "approval_rejected", "action": thinking_result.action}
                            continue
                        
                        self._stats.human_approvals += 1
                        yield {"event": "approval_granted", "action": thinking_result.action}
                    
                    # 执行行动
                    self._set_state(AgentState.ACTING)
                    yield {"event": "action_start", "action": thinking_result.action}
                    
                    action_start = time.time()
                    action_result = await self._act_with_retry(
                        thinking_result.action,
                        thinking_result.action_input or {}
                    )
                    self._stats.action_time += time.time() - action_start
                    
                    if action_result.success:
                        self._stats.successful_actions += 1
                    else:
                        self._stats.failed_actions += 1
                    
                    yield {
                        "event": "action_result",
                        "action": thinking_result.action,
                        "success": action_result.success,
                        "execution_time": action_result.execution_time
                    }
                    
                    # 观察
                    self._set_state(AgentState.OBSERVING)
                    observation = self._observe(action_result)
                    step.observation = observation
                    
                    yield {"event": "observation", "observation": observation[:500]}
                    
                    messages = self._update_messages(messages, thinking_result, observation)
                
                self._steps.append(step)
            
            self._set_state(AgentState.FINISHED)
            self._successful_runs += 1
            
            await self._save_to_memory(input_text, final_answer, self._steps)
            
            self._stats.total_time = time.time() - self._start_time
            
            yield {
                "event": "complete",
                "success": True,
                "final_answer": final_answer or "达到最大迭代次数",
                "metrics": {
                    "total_steps": len(self._steps),
                    "total_time": round(self._stats.total_time, 3),
                    "thinking_time": round(self._stats.thinking_time, 3),
                    "action_time": round(self._stats.action_time, 3)
                }
            }
            
        except Exception as e:
            logger.error("Agent %s stream error: %s", self.agent_id, e)
            self._set_state(AgentState.ERROR)
            self._failed_runs += 1
            
            yield {
                "event": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
        
        finally:
            self._current_task_id = None
            self._current_session_id = None
    
    # ========== 状态控制 ==========
    
    def reset(self):
        """重置智能体状态"""
        self._state = AgentState.IDLE
        self._current_task_id = None
        self._current_session_id = None
        self._steps = []
        self._start_time = None
        self._stats = ExecutionStats()
    
    async def stop(self):
        """停止当前任务"""
        if self._state in (AgentState.THINKING, AgentState.ACTING):
            self._set_state(AgentState.FINISHED)
            logger.info("Agent %s stopped", self.agent_id)
    
    async def pause(self):
        """暂停当前任务"""
        if self._state in (AgentState.THINKING, AgentState.ACTING):
            self._set_state(AgentState.WAITING)
            logger.info("Agent %s paused", self.agent_id)
    
    async def resume(self):
        """恢复暂停的任务"""
        if self._state == AgentState.WAITING:
            self._set_state(AgentState.THINKING)
            logger.info("Agent %s resumed", self.agent_id)


# ========== 工厂函数 ==========

_agents: dict[str, AgentCore] = {}


def create_agent(
    config: Optional[AgentConfig] = None,
    **kwargs
) -> AgentCore:
    """创建智能体"""
    agent = AgentCore(config=config, **kwargs)
    _agents[agent.agent_id] = agent
    return agent


def get_agent(agent_id: str) -> Optional[AgentCore]:
    """获取智能体"""
    return _agents.get(agent_id)


def list_agents() -> list[str]:
    """列出所有智能体"""
    return list(_agents.keys())


def remove_agent(agent_id: str) -> bool:
    """移除智能体"""
    if agent_id in _agents:
        del _agents[agent_id]
        return True
    return False
