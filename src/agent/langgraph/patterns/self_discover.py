"""
自我发现智能体模式 (Self-Discover)

分析智能体自身的能力，动态发现和组合解决问题的方法。

核心思想:
1. 选择 (SELECT): 从推理模块库中选择相关模块
2. 适应 (ADAPT): 调整模块以适应具体任务
3. 实现 (IMPLEMENT): 将模块组合成具体的推理结构
4. 执行 (EXECUTE): 使用发现的结构解决问题

- 监控集成（链路追踪、指标记录）
- 记忆系统集成（持久化学习到的结构）
- 超时控制
- 结构化输出解析

参考论文: Self-Discover: Large Language Models Self-Compose Reasoning Structures
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Optional

from langgraph.graph import StateGraph, END

from agent.langgraph.state import (
    SelfDiscoverState,
    create_self_discover_state
)

from agent.core import AgentCore, AgentConfig, AgentState as CoreAgentState

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring, AuditAction
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    AuditAction = None  # type: ignore

# 记忆系统（可选）
from agent.memory import MemorySystem

logger = logging.getLogger(__name__)


# ========== 推理模块库 ==========

REASONING_MODULES = {
    "critical_thinking": {
        "name": "批判性思维",
        "description": "质疑假设，评估证据，识别偏见",
        "prompt": "让我批判性地分析这个问题..."
    },
    "decomposition": {
        "name": "问题分解",
        "description": "将复杂问题分解为更小、更易管理的部分",
        "prompt": "让我把这个问题分解为几个部分..."
    },
    "analogical": {
        "name": "类比推理",
        "description": "通过与已知情况的相似性来理解新问题",
        "prompt": "这让我想到一个类似的情况..."
    },
    "step_by_step": {
        "name": "逐步推理",
        "description": "按顺序一步一步地解决问题",
        "prompt": "让我一步一步来思考..."
    },
    "abstraction": {
        "name": "抽象思维",
        "description": "从具体到一般，找出核心原理",
        "prompt": "从更抽象的层面来看..."
    },
    "hypothesis": {
        "name": "假设验证",
        "description": "提出假设并进行测试",
        "prompt": "如果我假设...那么..."
    },
    "backward": {
        "name": "逆向推理",
        "description": "从目标倒推到起点",
        "prompt": "如果我从结果倒推..."
    },
    "pattern": {
        "name": "模式识别",
        "description": "识别问题中的规律和模式",
        "prompt": "我注意到这里有个模式..."
    },
    "elimination": {
        "name": "排除法",
        "description": "排除不可能的选项，缩小范围",
        "prompt": "通过排除不可能的情况..."
    },
    "synthesis": {
        "name": "综合分析",
        "description": "整合多个信息源得出结论",
        "prompt": "综合以上信息..."
    },
    "causal": {
        "name": "因果推理",
        "description": "分析因果关系",
        "prompt": "这是因为...导致了..."
    },
    "meta_cognition": {
        "name": "元认知",
        "description": "思考自己的思考过程",
        "prompt": "让我反思一下我的推理过程..."
    }
}


# ========== 数据结构 ==========

@dataclass
class DiscoveredCapability:
    """
    发现的能力
    
    表示智能体发现的一种推理能力
    """
    module_id: str
    name: str
    description: str
    adapted_prompt: str
    relevance_score: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "module_id": self.module_id,
            "name": self.name,
            "description": self.description,
            "adapted_prompt": self.adapted_prompt,
            "relevance_score": self.relevance_score
        }


@dataclass
class ReasoningStructure:
    """
    推理结构
    
    智能体发现的用于解决特定问题的推理结构
    """
    name: str
    description: str
    modules: list[DiscoveredCapability]
    execution_order: list[str]  # 模块ID的执行顺序
    composition_rules: list[str]  # 组合规则
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "modules": [m.to_dict() for m in self.modules],
            "execution_order": self.execution_order,
            "composition_rules": self.composition_rules
        }



# ========== 自我发现模式 ==========

class SelfDiscoverPattern:
    """
    自我发现模式
    
    实现四阶段的自我发现过程:
    1. SELECT: 选择相关的推理模块
    2. ADAPT: 适应模块到具体任务
    3. IMPLEMENT: 组合模块成推理结构
    4. EXECUTE: 使用结构解决问题
    
    生产环境增强:
    - 监控集成
    - 记忆系统持久化
    - 超时控制
    """
    
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        reasoning_modules: Optional[dict] = None,
        max_modules: int = 5,
        enable_meta_learning: bool = True,
        node_timeout: float = 60.0,
        tool_executor: Optional[Callable] = None,
        memory_system: Optional[Any] = None
    ):
        """
        初始化自我发现模式
        
        Args:
            llm_client: LLM客户端
            reasoning_modules: 自定义推理模块库
            max_modules: 最大选择模块数
            enable_meta_learning: 是否启用元学习
            node_timeout: 节点超时时间（秒）
            tool_executor: 工具执行器
            memory_system: 记忆系统实例
        """
        self._llm_client = llm_client
        self.reasoning_modules = reasoning_modules or REASONING_MODULES
        self.max_modules = max_modules
        self.enable_meta_learning = enable_meta_learning
        self.node_timeout = node_timeout
        self._tool_executor = tool_executor
        
        # 监控
        self._monitoring = get_monitoring()
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        else:
            self._memory = MemorySystem()
        
        # 学到的结构缓存（内存）
        self._learned_structures: dict[str, ReasoningStructure] = {}
        
        # 评估缓存
        self._eval_cache: dict = {}
        
        # 待持久化的模块
        self._pending_module_persists: list = []
        
        # 创建智能体
        self._selector = AgentCore(
            config=AgentConfig(
                name="module_selector",
                system_prompt=self._selector_system_prompt()
            ),
            llm_client=llm_client
        )
        
        self._adapter = AgentCore(
            config=AgentConfig(
                name="module_adapter",
                system_prompt=self._adapter_system_prompt()
            ),
            llm_client=llm_client
        )
        
        self._implementer = AgentCore(
            config=AgentConfig(
                name="structure_implementer",
                system_prompt=self._implementer_system_prompt()
            ),
            llm_client=llm_client
        )
        
        self._executor = AgentCore(
            config=AgentConfig(
                name="structure_executor",
                system_prompt=self._executor_system_prompt()
            ),
            llm_client=llm_client,
            tool_executor=tool_executor
        )
    
    def _selector_system_prompt(self) -> str:
        """
        选择器系统提示词
        
        功能：
        生成用于指导 Module Selector 智能体的系统提示词。
        该提示词会列出所有可用的推理模块，并指导智能体根据任务特性选择最合适的模块。
        
        输出要求：
        必须返回一个纯 JSON 数组，包含选中的 module_id。
        """
        modules_str = "\n".join([
            f"- {k}: {v['name']} - {v['description']}"
            for k, v in self.reasoning_modules.items()
        ])
        
        return f"""你是一个专业的推理模块选择专家。
你的任务是分析给定的问题，从以下可用的推理模块库中选择最能有效解决该问题的模块组合（最多 {self.max_modules} 个）。

## 可用推理模块库
{modules_str}

## 选择原则
1. **相关性**: 选中的模块必须直接有助于解决当前问题的核心挑战。
2. **互补性**: 模块之间应相互补充，覆盖问题的不同方面（例如：分解+批判性思维）。
3. **精简性**: 不要选择冗余的模块，保持推理路径清晰。

## 输出格式
请严格只返回一个包含选中模块 ID 的 JSON 数组。不要包含任何 Markdown 标记（如 ```json）或解释性文字。

示例输出：
["critical_thinking", "decomposition", "step_by_step"]
"""
    
    def _adapter_system_prompt(self) -> str:
        """
        适配器系统提示词
        
        功能：
        生成用于指导 Module Adapter 智能体的系统提示词。
        该提示词指导智能体如何将通用的推理模块转化为针对具体任务的专用指令。
        
        输出要求：
        必须返回一个纯 JSON 数组，包含每个适配后的模块详情。
        """
        return """你是一个专业的推理模块适配专家。
你的任务是将选定的通用推理模块“翻译”并“定制”为针对当前特定任务的具体可执行指令。

## 适配原则
1. **具体化**: 不要只说“批判性思考”，而要说“批判性地分析[具体任务中的假设]”。
2. **操作性**: 将抽象概念转化为具体的行动步骤或思考问题。
3. **针对性**: 确保每个适配后的提示词都紧扣任务的核心挑战。

## 输出格式
请严格只返回一个有效的 JSON 数组。不要包含 Markdown 标记。格式如下：

[
    {
        "module_id": "模块ID (必须与输入一致)",
        "adapted_prompt": "具体化、针对当前任务重写的提示词",
        "application": "该模块在解决此任务时的具体用途说明",
        "relevance_score": <0.0-1.0, 浮点数, 表示该模块对任务的重要性>
    },
    ...
]
"""
    
    def _implementer_system_prompt(self) -> str:
        """
        实现器系统提示词
        
        功能：
        生成用于指导 Structure Implementer 智能体的系统提示词。
        该提示词指导智能体如何将多个独立的、已适配的推理模块组合成一个连贯的、可执行的推理结构。
        
        输出要求：
        必须返回一个纯 JSON 对象，描述推理结构的各个方面。
        """
        return """你是一个专业的推理结构架构师。
你的任务是将一系列已针对特定任务“适配”过的推理模块，精心编排成一个逻辑严密、执行高效的完整推理结构（Reasoning Structure）。

## 设计原则
1. **逻辑流**: 确保模块之间的执行顺序符合人类解决问题的自然逻辑（例如：先分解，再分析，后综合）。
2. **数据流**: 明确上一个模块的输出如何作为下一个模块的输入。
3. **完整性**: 结构必须能够覆盖从问题输入到最终答案输出的整个过程。

## 输出格式
请严格只返回一个有效的 JSON 对象。不要包含 Markdown 标记。格式如下：

{
    "name": "<给这个推理结构起一个简洁明了的名字>",
    "description": "<一句话描述这个结构的核心思路>",
    "execution_order": ["<module_id_1>", "<module_id_2>", ...],
    "composition_rules": [
        "<规则1: 模块1的输出应重点关注...传给模块2>",
        "<规则2: 最终综合时应权衡...>"
    ],
    "expected_workflow": "<简要描述预期的执行流程步骤>"
}
"""
    
    def _executor_system_prompt(self) -> str:
        """
        执行器系统提示词
        
        功能：
        生成用于指导 Structure Executor 智能体的系统提示词。
        该提示词指导智能体严格按照设计好的推理结构（Reasoning Structure）一步步解决问题。
        
        输出要求：
        必须清晰地展示每个模块的执行过程和输出，最终给出明确的答案。
        """
        return """你是一个严谨的结构化推理执行专家。
你的任务是严格遵循给定的“推理结构”，利用“适配后的模块”指令，一步步地解决问题。

## 执行原则
1. **严格依从**: 必须完全按照`execution_order`指定的顺序执行，不得跳过步骤。
2. **状态保持**: 密切关注上一步的输出，将其作为下一步的输入上下文。
3. **显式推理**: 在执行每个模块时，请明确标注模块名称，并展示你的思考过程。
4. **最终综合**: 在所有步骤完成后，综合生成一个清晰、直接的最终答案。

## 输出格式
请按以下 Markdown 格式输出你的执行过程：

## 模块执行
### 1. [模块名称/ID]
**思考过程**:
...
**关键结论**:
...

### 2. [下一个模块名称/ID]
**思考过程**:
...
**关键结论**:
...

(以此类推...)

## 最终答案
[在此处给出最终的、经过综合的解答]
"""
    
    def build(self, checkpointer: Optional[Any] = None, interrupt_before: Optional[list[str]] = None, interrupt_after: Optional[list[str]] = None) -> Any:
        """
        构建自我发现图 (Self-Discover Graph)
        
        Args:
            checkpointer: 状态检查点存储器，用于持久化和恢复状态
            interrupt_before: 在这些节点执行前中断（用于人机交互或调试）
            interrupt_after: 在这些节点执行后中断
        
        Returns:
            编译后的 LangGraph Runnable
        """
        graph = StateGraph(SelfDiscoverState)
        
        # 添加节点 (Core Stages)
        graph.add_node("init", self._initialize)
        graph.add_node("select", self._select_modules)
        graph.add_node("adapt", self._adapt_modules)
        graph.add_node("implement", self._implement_structure)
        graph.add_node("execute", self._execute_structure)
        graph.add_node("finalize", self._finalize)
        
        # 设置入口
        graph.set_entry_point("init")
        
        # 添加边 (Linear Flow)
        # 初始化 -> 选择模块
        graph.add_edge("init", "select")
        
        # 选择 -> 适配 (如果选择了模块)
        # 这里可以加入条件边，如果选择为空则跳过后续步骤，但当前逻辑中 _select_modules 至少会返回默认模块
        graph.add_edge("select", "adapt")
        
        # 适配 -> 实现结构
        graph.add_edge("adapt", "implement")
        
        # 实现 -> 执行
        graph.add_edge("implement", "execute")
        
        # 执行 -> 最终化 (保存结果和元学习)
        graph.add_edge("execute", "finalize")
        
        # 最终化 -> 结束
        graph.add_edge("finalize", END)
        
        # 编译图，支持中断点配置
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after
        )
    
    async def _initialize(self, state: SelfDiscoverState) -> dict:
        """
        初始化阶段
        
        执行流程：
        1. 获取任务输入，记录开始时间
        2. 初始化 SelfDiscoverState
        3. 检查是否有可复用的推理结构（Meta-Learning）：
           - 优先检查内存缓存（基于任务类型相似度匹配）
           - 检查记忆系统（基于语义搜索匹配）
        4. 如果找到匹配的高置信度结构，标记为 `reused_structure=True` 并直接返回，后续步骤可跳过选择/适配/实现阶段
        5. 初始化监控追踪
        """
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        start_time = time.time()
        
        logger.info("Initializing Self-Discover for task: %s", task[:50])
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_init")
            span.add_tag("task_length", str(len(task)))
            await self._monitoring.metrics.counter_inc(
                "self_discover_init_total",
                labels={"status": "started"}
            )
        
        try:
            # 使用工厂创建初始状态
            initial_state = create_self_discover_state(
                task_id=state.get("task_id"),
                input_text=task,
                available_modules=self.reasoning_modules
            )
            
            # 检查是否有已学习的结构可以复用
            reused_structure = None
            reused = False
            
            if self.enable_meta_learning:
                # 1. 先检查内存缓存
                # 遍历缓存的结构，查找相似的任务类型
                for task_type, structure in self._learned_structures.items():
                    if self._is_similar_task(task, task_type):
                        logger.info("Reusing cached structure for task type: %s", task_type)
                        reused_structure = structure.to_dict()
                        reused = True
                        if self._monitoring:
                            await self._monitoring.metrics.counter_inc(
                                "self_discover_structure_reuse", 
                                labels={"source": "cache"}
                            )
                        break
                
                # 2. 如果内存没有，检查记忆系统
                if not reused and self._memory:
                    try:
                        results = await self._memory.semantic.search(
                            query=task,
                            k=1,
                            filters={"type": "self_discover_structure"}
                        )
                        # 只有置信度较高时才复用 (>0.75)
                        if results and results[0].importance > 0.75:
                            content = results[0].content
                            if isinstance(content, dict) and "reasoning_structure" in content:
                                logger.info("Reusing structure from memory system (score=%.2f)", results[0].importance)
                                reused_structure = content["reasoning_structure"]
                                reused = True
                                if self._monitoring:
                                    await self._monitoring.metrics.counter_inc(
                                        "self_discover_structure_reuse", 
                                        labels={"source": "memory"}
                                    )
                    except Exception as e:
                        logger.warning("Failed to search memory: %s", e)
            
            if reused_structure:
                return {
                    **initial_state,
                    "reasoning_structure": reused_structure,
                    "adapted_modules": reused_structure.get("modules", []),
                    "agent_state": CoreAgentState.THINKING,
                    "start_time": start_time,
                    "reused_structure": True
                }
            
            return {
                **initial_state,
                "agent_state": CoreAgentState.THINKING,
                "start_time": start_time,
                "reused_structure": False
            }
        except Exception as e:
            logger.error("Initialization error: %s", e)
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _select_modules(self, state: SelfDiscoverState) -> dict:
        """
        选择推理模块
        
        执行流程：
        1. 如果已存在推理结构（reused_structure），直接跳过选择阶段
        2. 获取任务输入和可用模块库
        3. 构建选择提示词（Select Prompt）
        4. 调用 Selector 智能体进行模块选择
        5. 解析选择结果（JSON 数组）
        6. 验证选择的模块是否有效，并截断至最大限制
        7. 记录监控指标和日志
        """
        # 如果已有结构，跳过
        if state.get("reasoning_structure") or state.get("reused_structure"):
            logger.info("Skipping module selection (structure reused)")
            return {}
        
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        modules = state.get("available_modules", {})
        if not modules:
            modules = self.reasoning_modules
        
        logger.info("Selecting modules for task")
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_select")
        
        # 动态构建可用模块描述
        modules_desc = "\n".join([
            f"- {k}: {v.get('name', k)} - {v.get('description', '')}"
            for k, v in modules.items()
        ])
        
        select_input = f"""任务: {task}

可用的推理模块:
{modules_desc}

请分析这个任务，从上述列表中选择最合适的推理模块（最多{self.max_modules}个）。
请严格按照系统提示词要求的 JSON 数组格式返回选择的模块 ID。"""
        
        try:
            result = await asyncio.wait_for(
                self._selector.run(select_input),
                timeout=self.node_timeout
            )
            output = result.get("output", "")
            selected = self._parse_selected_modules(output)
            
            # 验证选择的模块存在
            valid_modules = [m for m in selected if m in modules]
            
            # 截断至最大数量
            if len(valid_modules) > self.max_modules:
                valid_modules = valid_modules[:self.max_modules]
            
            # 如果没有选择任何有效模块，使用默认策略
            if not valid_modules:
                logger.warning("No valid modules selected, using defaults")
                valid_modules = ["step_by_step", "critical_thinking"]
            
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "self_discover_modules_selected",
                    len(valid_modules)
                )
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_select_duration",
                    time.time() - start_time
                )
            
            logger.info("Selected %d modules: %s", len(valid_modules), valid_modules)
            return {"selected_modules": valid_modules}
            
        except asyncio.TimeoutError:
            logger.error("Module selection timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_select_timeout")
            return {"selected_modules": ["step_by_step", "critical_thinking"]} # 超时降级
        except Exception as e:
            logger.error("Module selection error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_select_error")
            return {"selected_modules": ["step_by_step", "critical_thinking"]} # 错误降级
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _adapt_modules(self, state: SelfDiscoverState) -> dict:
        """
        适配推理模块
        
        执行流程：
        1. 检查是否已有结构，若有则跳过
        2. 获取任务输入和已选择的模块
        3. 构建适配提示词（Adapt Prompt），要求将通用模块转化为特定任务指令
        4. 调用 Adapter 智能体进行适配
        5. 解析适配结果（JSON 数组）
        6. 记录监控指标和日志
        """
        # 如果已有结构，跳过
        if state.get("reasoning_structure") or state.get("reused_structure"):
            return {}
        
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        selected = state.get("selected_modules", [])
        if not selected:
            logger.warning("No modules selected for adaptation")
            return {"adapted_modules": []}
            
        modules = state.get("available_modules", {})
        if not modules:
            modules = self.reasoning_modules
        
        logger.info("Adapting %d modules for task", len(selected))
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_adapt")
            span.add_tag("module_count", str(len(selected)))
        
        modules_desc = "\n".join([
            f"- {m}: {modules.get(m, {}).get('name', m)} - {modules.get(m, {}).get('description', '')}"
            for m in selected
        ])
        
        adapt_input = f"""任务: {task}

选中的模块:
{modules_desc}

请将这些模块“翻译”并“定制”为针对当前特定任务的具体可执行指令。
请严格按照系统提示词要求的 JSON 数组格式返回适配结果。"""
        
        try:
            result = await asyncio.wait_for(
                self._adapter.run(adapt_input),
                timeout=self.node_timeout
            )
            output = result.get("output", "")
            adapted = self._parse_adapted_modules(output, selected, modules)
            
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_adapt_duration",
                    time.time() - start_time
                )
            
            logger.info("Adapted %d modules successfully", len(adapted))
            return {"adapted_modules": adapted}
            
        except asyncio.TimeoutError:
            logger.error("Module adaptation timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_adapt_timeout")
            # 超时降级：使用默认 prompt
            return {
                "adapted_modules": [
                    {
                        "module_id": m,
                        "adapted_prompt": modules.get(m, {}).get("prompt", f"Apply {m} to this task"),
                        "relevance_score": 0.5
                    }
                    for m in selected
                ]
            }
        except Exception as e:
            logger.error("Module adaptation error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_adapt_error")
            # 错误降级：使用默认 prompt
            return {
                "adapted_modules": [
                    {
                        "module_id": m,
                        "adapted_prompt": modules.get(m, {}).get("prompt", f"Apply {m} to this task"),
                        "relevance_score": 0.5
                    }
                    for m in selected
                ]
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _implement_structure(self, state: SelfDiscoverState) -> dict:
        """
        实现推理结构
        
        执行流程：
        1. 检查是否已有结构或复用结构，若有则跳过
        2. 获取任务输入和已适配的模块
        3. 构建结构实现提示词（Implement Prompt），指导设计推理结构
        4. 调用 Implementer 智能体生成结构
        5. 解析并验证结构（JSON 对象）
        6. 记录监控指标和日志
        7. 缓存成功的结构以便复用
        """
        # 如果已有结构或复用结构，跳过
        if state.get("reasoning_structure"):
            return {}
        if state.get("reused_structure"):
            logger.info("Using reused structure, skip implement")
            return {"reasoning_structure": state["reused_structure"]}
        
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
        
        adapted = state.get("adapted_modules", [])
        if not adapted:
            logger.warning("No adapted modules for structure implementation")
            return {
                "reasoning_structure": {
                    "name": "空结构",
                    "description": "无可用模块",
                    "execution_order": [],
                    "composition_rules": []
                }
            }
        
        logger.info("Implementing reasoning structure with %d modules", len(adapted))
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_implement")
            span.add_tag("module_count", str(len(adapted)))
        
        # 构建模块描述，包含更详细的信息
        modules_desc = "\n".join([
            f"- **{m.get('module_id', '')}**:\n  适配指令: {m.get('adapted_prompt', '')}\n  相关度: {m.get('relevance_score', 0.5)}"
            for m in adapted
        ])
        
        impl_input = f"""任务: {task}

已适配的推理模块:
{modules_desc}

请基于以上模块设计一个完整的推理结构来解决此任务。

设计要求：
1. **逻辑流**：确定模块之间的执行顺序和依赖关系
2. **数据流**：明确每个步骤的输入输出如何传递
3. **完整性**：确保结构能够覆盖任务的所有方面
4. **可执行性**：每个步骤应清晰、具体、可操作

请严格按照系统提示词要求的 JSON 格式返回结构定义，包含：
- name: 结构名称
- description: 结构描述
- execution_order: 执行顺序列表
- composition_rules: 组合规则列表
- data_flow: 数据流定义（可选）
- checkpoints: 检查点定义（可选）"""
        
        try:
            result = await asyncio.wait_for(
                self._implementer.run(impl_input),
                timeout=self.node_timeout
            )
            output = result.get("output", "")
            structure = self._parse_structure(output, adapted)
            
            # 验证结构有效性
            if not structure.get("execution_order"):
                logger.warning("Empty execution_order, using default")
                structure["execution_order"] = [m.get("module_id", "") for m in adapted]
            
            if not structure.get("name"):
                structure["name"] = "自动生成结构"
            
            if not structure.get("description"):
                structure["description"] = f"基于 {len(adapted)} 个模块的推理结构"
            
            if not structure.get("composition_rules"):
                structure["composition_rules"] = ["顺序执行", "中间结果传递", "最终综合"]
            
            # 记录监控指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_implement_duration",
                    time.time() - start_time
                )
                await self._monitoring.metrics.counter_inc("self_discover_implement_success")
            
            # 缓存成功的结构
            task_key = self._extract_keywords(task)
            if task_key and hasattr(self, '_learned_structures'):
                self._learned_structures[task_key] = {
                    "structure": structure,
                    "adapted_modules": adapted,
                    "confidence": 0.8,
                    "created_at": time.time()
                }
                logger.debug("Cached structure for task key: %s", task_key)
            
            logger.info("Implemented structure '%s' with %d steps", 
                       structure.get("name", ""), len(structure.get("execution_order", [])))
            return {"reasoning_structure": structure}
            
        except asyncio.TimeoutError:
            logger.error("Structure implementation timeout after %.1fs", self.node_timeout)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_implement_timeout")
            # 超时降级：构建智能默认结构
            return {
                "reasoning_structure": self._build_fallback_structure(adapted, "timeout")
            }
        except Exception as e:
            logger.error("Structure implementation error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_implement_error")
            # 错误降级：构建智能默认结构
            return {
                "reasoning_structure": self._build_fallback_structure(adapted, "error")
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _build_fallback_structure(self, adapted: List[dict], reason: str) -> dict:
        """
        构建降级结构
        
        Args:
            adapted: 已适配的模块列表
            reason: 降级原因（timeout/error）
        
        Returns:
            降级推理结构
        """
        module_ids = [m.get("module_id", "") for m in adapted if m.get("module_id")]
        
        # 根据模块数量选择不同的组合策略
        if len(module_ids) <= 2:
            composition_rules = ["顺序执行", "直接综合"]
        elif len(module_ids) <= 5:
            composition_rules = ["顺序执行", "中间结果传递", "最终综合"]
        else:
            # 多模块时分组执行
            composition_rules = [
                "分组执行：前半部分并行",
                "分组执行：后半部分并行",
                "汇总各组结果",
                "最终综合"
            ]
        
        return {
            "name": f"降级结构（{reason}）",
            "description": f"由于{reason}自动生成的降级结构，按顺序执行所有模块",
            "execution_order": module_ids,
            "composition_rules": composition_rules,
            "fallback": True,
            "reason": reason
        }
    
    async def _execute_structure(self, state: SelfDiscoverState) -> dict:
        """
        执行推理结构
        
        执行流程：
        1. 获取任务输入、推理结构和已适配模块
        2. 验证结构有效性
        3. 构建执行提示词，包含详细的执行指导
        4. 调用 Executor 智能体执行结构
        5. 解析执行输出，提取各模块的推理结果
        6. 记录详细的执行轨迹和监控指标
        """
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
        
        structure = state.get("reasoning_structure", {})
        adapted = state.get("adapted_modules", [])
        
        # 验证结构有效性
        if not structure:
            logger.error("No reasoning structure available for execution")
            return {
                "error": "No reasoning structure available",
                "agent_state": CoreAgentState.ERROR
            }
        
        structure_name = structure.get("name", "未命名结构")
        execution_order = structure.get("execution_order", [])
        composition_rules = structure.get("composition_rules", [])
        is_fallback = structure.get("fallback", False)
        
        logger.info("Executing structure '%s' with %d modules (fallback=%s)", 
                   structure_name, len(execution_order), is_fallback)
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_execute")
            span.add_tag("structure_name", structure_name)
            span.add_tag("module_count", str(len(execution_order)))
            span.add_tag("is_fallback", str(is_fallback))
        
        # 构建模块 ID 到适配提示的映射
        module_prompts = {
            m.get("module_id", ""): m.get("adapted_prompt", "")
            for m in adapted
        }
        
        # 构建详细的执行指导
        modules_str_parts = []
        for idx, mid in enumerate(execution_order, 1):
            prompt = module_prompts.get(mid, f"按 {mid} 模块的方式思考")
            modules_str_parts.append(
                f"### 步骤 {idx}: {mid}\n"
                f"**指令**: {prompt}\n"
                f"**要求**: 明确标注此步骤的输入、推理过程和输出"
            )
        modules_str = "\n\n".join(modules_str_parts)
        
        rules_str = "\n".join([f"- {r}" for r in composition_rules]) if composition_rules else "- 顺序执行并综合"
        
        # 构建增强的执行提示
        exec_input = f"""# 任务
{task}

# 推理结构
**结构名称**: {structure_name}
**结构描述**: {structure.get('description', '按顺序执行推理模块')}

# 执行步骤
请严格按照以下步骤顺序执行，每个步骤都要：
1. 明确标注步骤编号和模块名称
2. 展示该步骤的推理过程
3. 给出该步骤的中间结论

{modules_str}

# 组合规则
{rules_str}

# 输出要求
1. 按照步骤顺序逐一执行，使用 Markdown 格式
2. 每个步骤的输出应该成为下一步骤的输入（如适用）
3. 最后提供一个综合所有步骤的**最终答案**部分
4. 在最终答案中，清晰总结解决方案"""
        
        try:
            # 执行阶段给更多时间
            execution_timeout = self.node_timeout * 2
            result = await asyncio.wait_for(
                self._executor.run(exec_input),
                timeout=execution_timeout
            )
            output = result.get("output", "")
            
            # 解析执行输出，提取各模块的推理结果
            module_results = self._extract_module_results(output, execution_order)
            
            # 提取最终答案
            final_answer = self._extract_final_answer(output)
            
            # 构建详细的执行轨迹
            execution_duration = time.time() - start_time
            trace = {
                "structure_name": structure_name,
                "structure_description": structure.get("description", ""),
                "modules_executed": execution_order,
                "module_results": module_results,
                "composition_rules": composition_rules,
                "is_fallback": is_fallback,
                "execution_duration": execution_duration,
                "output_length": len(output),
                "final_answer_length": len(final_answer) if final_answer else 0,
                "timestamp": time.time()
            }
            
            # 记录监控指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_execute_duration",
                    execution_duration
                )
                await self._monitoring.metrics.counter_inc(
                    "self_discover_execution_total",
                    labels={"status": "success", "fallback": str(is_fallback)}
                )
            
            logger.info("Execution completed in %.2fs, output length: %d", 
                       execution_duration, len(output))
            
            return {
                "output": output,
                "final_answer": final_answer,
                "execution_trace": [trace],
                "agent_state": CoreAgentState.FINISHED
            }
            
        except asyncio.TimeoutError:
            execution_duration = time.time() - start_time
            logger.error("Structure execution timeout after %.1fs", execution_duration)
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_execute_duration",
                    execution_duration
                )
                await self._monitoring.metrics.counter_inc(
                    "self_discover_execution_total",
                    labels={"status": "timeout", "fallback": str(is_fallback)}
                )
            return {
                "error": f"Execution timed out after {execution_duration:.1f}s",
                "execution_trace": [{
                    "structure_name": structure_name,
                    "status": "timeout",
                    "duration": execution_duration,
                    "timestamp": time.time()
                }],
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            execution_duration = time.time() - start_time
            logger.error("Structure execution error after %.1fs: %s", execution_duration, e)
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_execute_duration",
                    execution_duration
                )
                await self._monitoring.metrics.counter_inc(
                    "self_discover_execution_total",
                    labels={"status": "error", "fallback": str(is_fallback)}
                )
            return {
                "error": str(e),
                "execution_trace": [{
                    "structure_name": structure_name,
                    "status": "error",
                    "error_message": str(e),
                    "duration": execution_duration,
                    "timestamp": time.time()
                }],
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _extract_module_results(self, output: str, execution_order: List[str]) -> dict:
        """
        从执行输出中提取各模块的推理结果
        
        提取策略（按优先级）：
        1. 正则匹配标准 Markdown 步骤标题
        2. 正则匹配模块名称作为标题
        3. 正则匹配编号列表格式
        4. 按段落启发式分割
        
        Args:
            output: 完整的执行输出
            execution_order: 模块执行顺序
        
        Returns:
            模块 ID 到推理结果的映射，每个结果包含：
            - step: 步骤编号
            - content: 推理内容（截断至 max_content_length）
            - length: 原始内容长度
            - reasoning: 提取的推理过程（如有）
            - conclusion: 提取的结论（如有）
            - confidence: 提取置信度 (0-1)
        """
        results = {}
        max_content_length = 2000
        
        if not output or not execution_order:
            logger.debug("Empty output or execution_order, returning empty results")
            return results
        
        logger.debug("Extracting results for %d modules from %d chars output",
                    len(execution_order), len(output))
        
        # 预处理：标准化换行符
        output = output.replace('\r\n', '\n').replace('\r', '\n')
        
        # 策略1：尝试按步骤标题分割（高置信度）
        for idx, mid in enumerate(execution_order, 1):
            if mid in results:
                continue
            
            # 转义模块名中的正则特殊字符
            escaped_mid = re.escape(mid)
            
            # 多种标题格式模式
            patterns = [
                # ### 步骤 1: module_name 或 ### 步骤1：module_name
                (rf"###\s*步骤\s*{idx}\s*[:\：]?\s*{escaped_mid}(.*?)(?=###\s*步骤|###\s*最终|##?\s*最终|$)", 0.95),
                # ### module_name
                (rf"###\s*{escaped_mid}\s*\n(.*?)(?=###|##?\s*最终|$)", 0.9),
                # ## 步骤 1: module_name
                (rf"##\s*步骤\s*{idx}\s*[:\：]?\s*{escaped_mid}(.*?)(?=##\s*步骤|##?\s*最终|$)", 0.9),
                # **步骤 1: module_name**
                (rf"\*\*步骤\s*{idx}\s*[:\：]?\s*{escaped_mid}\*\*(.*?)(?=\*\*步骤|\*\*最终|$)", 0.85),
                # **module_name**
                (rf"\*\*{escaped_mid}\*\*\s*\n(.*?)(?=\*\*[A-Za-z_]+\*\*|\*\*最终|$)", 0.8),
                # Step 1: module_name 或 Step1: module_name
                (rf"Step\s*{idx}\s*[:\：]?\s*{escaped_mid}(.*?)(?=Step\s*\d|Final|$)", 0.85),
                # 1. module_name 或 1) module_name
                (rf"(?:^|\n){idx}\s*[\.\)]\s*{escaped_mid}(.*?)(?=\n\d+\s*[\.\)]|最终|Final|$)", 0.75),
            ]
            
            for pattern, confidence in patterns:
                try:
                    match = re.search(pattern, output, re.DOTALL | re.IGNORECASE)
                    if match:
                        content = match.group(1).strip()
                        if content and len(content) > 10:  # 确保内容有效
                            result = self._build_module_result(
                                idx, content, max_content_length, confidence
                            )
                            results[mid] = result
                            logger.debug("Extracted module '%s' with pattern (confidence=%.2f)",
                                        mid, confidence)
                            break
                except re.error as e:
                    logger.warning("Regex error for module '%s': %s", mid, e)
                    continue
        
        # 策略2：对未匹配的模块，尝试仅按模块名匹配
        for idx, mid in enumerate(execution_order, 1):
            if mid in results:
                continue
            
            escaped_mid = re.escape(mid)
            # 模块名出现在任意位置作为标记
            fallback_patterns = [
                (rf"(?:^|\n).*?{escaped_mid}.*?\n(.*?)(?=\n.*?(?:步骤|Step|模块)\s*\d|最终|Final|$)", 0.6),
                (rf"{escaped_mid}[:\：]?\s*\n(.*?)(?=\n[A-Za-z_]+[:\：]|\n\d+[\.\)]|$)", 0.5),
            ]
            
            for pattern, confidence in fallback_patterns:
                try:
                    match = re.search(pattern, output, re.DOTALL | re.IGNORECASE)
                    if match:
                        content = match.group(1).strip()
                        if content and len(content) > 20:
                            result = self._build_module_result(
                                idx, content, max_content_length, confidence
                            )
                            results[mid] = result
                            logger.debug("Extracted module '%s' with fallback pattern (confidence=%.2f)",
                                        mid, confidence)
                            break
                except re.error:
                    continue
        
        # 策略3：如果大部分模块未匹配，尝试按段落启发式分割
        if len(results) < len(execution_order) / 2:
            logger.debug("Less than half modules matched, trying paragraph splitting")
            paragraphs = self._split_into_paragraphs(output)
            
            # 排除最终答案段落
            paragraphs = [p for p in paragraphs if not self._is_final_answer_paragraph(p)]
            
            if len(paragraphs) >= len(execution_order):
                for idx, mid in enumerate(execution_order, 1):
                    if mid in results:
                        continue
                    if idx - 1 < len(paragraphs):
                        content = paragraphs[idx - 1]
                        if content and len(content) > 10:
                            result = self._build_module_result(
                                idx, content, max_content_length, 0.4
                            )
                            results[mid] = result
                            logger.debug("Assigned paragraph %d to module '%s' (confidence=0.4)",
                                        idx, mid)
        
        # 记录提取统计
        extracted_count = len(results)
        total_count = len(execution_order)
        avg_confidence = (
            sum(r.get("confidence", 0) for r in results.values()) / extracted_count
            if extracted_count > 0 else 0
        )
        
        logger.info("Extracted %d/%d module results (avg_confidence=%.2f)",
                   extracted_count, total_count, avg_confidence)
        
        return results
    
    def _build_module_result(
        self, 
        step: int, 
        content: str, 
        max_length: int, 
        confidence: float
    ) -> dict:
        """
        构建模块结果字典
        
        Args:
            step: 步骤编号
            content: 原始内容
            max_length: 最大内容长度
            confidence: 提取置信度
        
        Returns:
            结构化的模块结果
        """
        # 提取推理过程
        reasoning = self._extract_reasoning_from_content(content)
        
        # 提取结论
        conclusion = self._extract_conclusion_from_content(content)
        
        # 截断内容
        truncated = len(content) > max_length
        display_content = content[:max_length] if truncated else content
        
        return {
            "step": step,
            "content": display_content,
            "length": len(content),
            "truncated": truncated,
            "reasoning": reasoning,
            "conclusion": conclusion,
            "confidence": confidence
        }
    
    def _extract_reasoning_from_content(self, content: str) -> Optional[str]:
        """
        从内容中提取推理过程
        
        Args:
            content: 模块执行内容
        
        Returns:
            推理过程文本，如果未找到则返回 None
        """
        patterns = [
            r"(?:推理过程|推理|分析|思考)[:\：]\s*(.*?)(?=结论|结果|答案|$)",
            r"(?:Reasoning|Analysis|Thinking)[:\：]?\s*(.*?)(?=Conclusion|Result|Answer|$)",
            r"\*\*推理\*\*[:\：]?\s*(.*?)(?=\*\*结论|$)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                reasoning = match.group(1).strip()
                if reasoning and len(reasoning) > 10:
                    return reasoning[:500]  # 限制长度
        
        return None
    
    def _extract_conclusion_from_content(self, content: str) -> Optional[str]:
        """
        从内容中提取结论
        
        Args:
            content: 模块执行内容
        
        Returns:
            结论文本，如果未找到则返回 None
        """
        patterns = [
            r"(?:结论|结果|输出|答案)[:\：]\s*(.*?)$",
            r"(?:Conclusion|Result|Output|Answer)[:\：]?\s*(.*?)$",
            r"\*\*结论\*\*[:\：]?\s*(.*?)$",
            r"(?:因此|所以|综上)[,，]?\s*(.*?)$",
            r"(?:Therefore|Thus|Hence)[,]?\s*(.*?)$",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                conclusion = match.group(1).strip()
                if conclusion and len(conclusion) > 5:
                    return conclusion[:300]  # 限制长度
        
        # 如果没有明确标记，取最后一行
        lines = [l.strip() for l in content.split('\n') if l.strip()]
        if lines:
            last_line = lines[-1]
            if len(last_line) > 10 and len(last_line) < 500:
                return last_line
        
        return None
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        将文本分割为段落
        
        Args:
            text: 输入文本
        
        Returns:
            段落列表
        """
        # 按双换行分割
        paragraphs = re.split(r'\n\s*\n', text)
        
        # 过滤空段落和过短段落
        paragraphs = [p.strip() for p in paragraphs if p.strip() and len(p.strip()) > 20]
        
        return paragraphs
    
    def _is_final_answer_paragraph(self, paragraph: str) -> bool:
        """
        判断段落是否为最终答案
        
        Args:
            paragraph: 段落文本
        
        Returns:
            是否为最终答案段落
        """
        # 检查是否包含最终答案标记
        final_markers = [
            r"最终答案", r"最终结论", r"综合结论", r"总结",
            r"Final\s*Answer", r"Conclusion", r"Summary"
        ]
        
        for marker in final_markers:
            if re.search(marker, paragraph, re.IGNORECASE):
                return True
        
        return False
    
    def _extract_final_answer(self, output: str) -> Optional[str]:
        """
        从执行输出中提取最终答案
        
        提取策略（按优先级）：
        1. 正则匹配明确的"最终答案"标题
        2. 正则匹配"结论"/"总结"等标题
        3. 正则匹配英文标题 (Final Answer, Conclusion)
        4. 启发式：查找"因此"/"综上"等总结性词语后的内容
        5. 降级：返回最后一个有效段落
        
        Args:
            output: 完整的执行输出
        
        Returns:
            最终答案文本，如果未找到则返回 None
        """
        if not output:
            logger.debug("Empty output, cannot extract final answer")
            return None
        
        max_answer_length = 3000
        min_answer_length = 20
        
        # 预处理：标准化换行符
        output = output.replace('\r\n', '\n').replace('\r', '\n')
        
        logger.debug("Extracting final answer from %d chars output", len(output))
        
        # ========== 策略1：明确的"最终答案"标题（高优先级） ==========
        primary_patterns = [
            # Markdown 标题格式
            (r"#+\s*最终答案\s*\n(.*?)$", "markdown_final_answer"),
            (r"#+\s*Final\s*Answer\s*\n(.*?)$", "markdown_final_answer_en"),
            # 加粗格式
            (r"\*\*最终答案\*\*[:\：]?\s*\n?(.*?)$", "bold_final_answer"),
            (r"\*\*Final\s*Answer\*\*[:\：]?\s*\n?(.*?)$", "bold_final_answer_en"),
            # 冒号格式
            (r"最终答案[:\：]\s*(.*?)$", "colon_final_answer"),
            (r"Final\s*Answer[:\：]?\s*(.*?)$", "colon_final_answer_en"),
        ]
        
        for pattern, source in primary_patterns:
            try:
                match = re.search(pattern, output, re.DOTALL | re.IGNORECASE)
                if match:
                    answer = match.group(1).strip()
                    if answer and len(answer) >= min_answer_length:
                        answer = self._clean_answer(answer, max_answer_length)
                        logger.debug("Extracted final answer via %s (%d chars)", 
                                    source, len(answer))
                        return answer
            except re.error as e:
                logger.warning("Regex error in primary pattern: %s", e)
        
        # ========== 策略2："结论"/"总结"等标题 ==========
        secondary_patterns = [
            (r"#+\s*(?:综合)?结论\s*\n(.*?)$", "markdown_conclusion"),
            (r"#+\s*总结\s*\n(.*?)$", "markdown_summary"),
            (r"#+\s*Conclusion\s*\n(.*?)$", "markdown_conclusion_en"),
            (r"#+\s*Summary\s*\n(.*?)$", "markdown_summary_en"),
            (r"\*\*(?:综合)?结论\*\*[:\：]?\s*\n?(.*?)$", "bold_conclusion"),
            (r"\*\*总结\*\*[:\：]?\s*\n?(.*?)$", "bold_summary"),
            (r"(?:综合)?结论[:\：]\s*(.*?)$", "colon_conclusion"),
            (r"总结[:\：]\s*(.*?)$", "colon_summary"),
        ]
        
        for pattern, source in secondary_patterns:
            try:
                match = re.search(pattern, output, re.DOTALL | re.IGNORECASE)
                if match:
                    answer = match.group(1).strip()
                    if answer and len(answer) >= min_answer_length:
                        answer = self._clean_answer(answer, max_answer_length)
                        logger.debug("Extracted final answer via %s (%d chars)", 
                                    source, len(answer))
                        return answer
            except re.error as e:
                logger.warning("Regex error in secondary pattern: %s", e)
        
        # ========== 策略3：启发式 - 总结性词语 ==========
        heuristic_patterns = [
            # 中文总结性词语
            (r"(?:因此|所以|综上所述|综上|总之|总而言之)[,，]?\s*(.*?)$", "heuristic_chinese"),
            # 英文总结性词语
            (r"(?:Therefore|Thus|Hence|In\s*conclusion|To\s*summarize|In\s*summary)[,]?\s*(.*?)$", "heuristic_english"),
            # 答案标记
            (r"(?:答案是|答案为|The\s*answer\s*is)[:\：]?\s*(.*?)$", "heuristic_answer"),
        ]
        
        for pattern, source in heuristic_patterns:
            try:
                # 从后向前搜索，找最后一个匹配
                matches = list(re.finditer(pattern, output, re.DOTALL | re.IGNORECASE))
                if matches:
                    match = matches[-1]  # 取最后一个匹配
                    answer = match.group(1).strip()
                    if answer and len(answer) >= min_answer_length:
                        answer = self._clean_answer(answer, max_answer_length)
                        logger.debug("Extracted final answer via %s (%d chars)", 
                                    source, len(answer))
                        return answer
            except re.error as e:
                logger.warning("Regex error in heuristic pattern: %s", e)
        
        # ========== 策略4：降级 - 最后一个有效段落 ==========
        logger.debug("No explicit final answer marker found, trying last paragraph")
        
        paragraphs = self._split_into_paragraphs(output)
        
        # 从后向前遍历段落，找到第一个有效的非标题段落
        for para in reversed(paragraphs):
            # 跳过步骤标题段落
            if re.match(r'^#+\s*步骤|^\*\*步骤|^Step\s*\d', para, re.IGNORECASE):
                continue
            # 跳过过短的段落
            if len(para) < min_answer_length:
                continue
            # 跳过以步骤编号开头的段落
            if re.match(r'^\d+[\.\)]\s*', para):
                continue
            
            answer = self._clean_answer(para, max_answer_length)
            logger.debug("Using last valid paragraph as final answer (%d chars)", len(answer))
            return answer
        
        # ========== 策略5：最终降级 - 返回整个输出的最后部分 ==========
        if len(output) > min_answer_length:
            # 取最后 max_answer_length 个字符
            answer = output[-max_answer_length:].strip()
            # 尝试从句子边界开始
            sentence_start = answer.find('。')
            if sentence_start > 0 and sentence_start < len(answer) - min_answer_length:
                answer = answer[sentence_start + 1:].strip()
            elif '.' in answer:
                sentence_start = answer.find('.')
                if sentence_start > 0 and sentence_start < len(answer) - min_answer_length:
                    answer = answer[sentence_start + 1:].strip()
            
            if answer and len(answer) >= min_answer_length:
                logger.debug("Using output tail as final answer (%d chars)", len(answer))
                return answer
        
        logger.warning("Could not extract final answer from output")
        return None
    
    def _clean_answer(self, answer: str, max_length: int) -> str:
        """
        清理和截断答案文本
        
        Args:
            answer: 原始答案文本
            max_length: 最大长度
        
        Returns:
            清理后的答案
        """
        if not answer:
            return ""
        
        # 移除开头的冒号和空白
        answer = re.sub(r'^[:\：\s]+', '', answer)
        
        # 移除结尾的无效字符
        answer = answer.rstrip('。.,:：，')
        answer = answer.strip()
        
        # 如果答案以 Markdown 代码块开头，尝试提取内容
        code_block_match = re.match(r'^```(?:\w+)?\n(.*?)```', answer, re.DOTALL)
        if code_block_match:
            inner_content = code_block_match.group(1).strip()
            if inner_content:
                answer = inner_content
        
        # 截断过长的答案
        if len(answer) > max_length:
            # 尝试在句子边界截断
            truncated = answer[:max_length]
            
            # 找最后一个句子结束符
            last_period = max(
                truncated.rfind('。'),
                truncated.rfind('.'),
                truncated.rfind('！'),
                truncated.rfind('!'),
                truncated.rfind('？'),
                truncated.rfind('?')
            )
            
            if last_period > max_length * 0.7:  # 确保至少保留 70% 的内容
                answer = truncated[:last_period + 1]
            else:
                answer = truncated + "..."
        
        return answer
    
    async def _finalize(self, state: SelfDiscoverState) -> dict:
        """
        最终化 - 保存学习到的结构并生成执行摘要
        
        执行流程：
        1. 计算执行时间和状态
        2. 提取执行结果摘要（输出、最终答案、模块结果）
        3. 计算执行质量指标
        4. 保存学习到的结构到缓存和记忆系统
        5. 记录监控指标和审计日志
        6. 生成结构化的最终返回值
        """
        start_time = state.get("start_time", time.time())
        execution_time = time.time() - start_time
        reused = state.get("reused_structure") is not None
        is_fallback = state.get("reasoning_structure", {}).get("fallback", False)
        has_error = bool(state.get("error"))
        memory_id = None
        
        # 获取任务输入（兼容 input 和 content）
        task = state.get("input", "")
        if not task:
            task = state.get("content", "")
        
        # 获取执行结果
        output = state.get("output", "")
        final_answer = state.get("final_answer", "")
        structure = state.get("reasoning_structure", {})
        adapted = state.get("adapted_modules", [])
        selected = state.get("selected_modules", [])
        
        # 开启追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("self_discover_finalize")
            span.add_tag("has_error", str(has_error))
            span.add_tag("reused", str(reused))
        
        try:
            # ========== 计算执行质量指标 ==========
            quality_metrics = self._calculate_quality_metrics(state)
            
            # ========== 生成执行摘要 ==========
            execution_summary = self._generate_execution_summary(state, execution_time)
            
            # ========== 元学习：保存学习到的结构 ==========
            if self.enable_meta_learning and not has_error and not reused and structure:
                memory_id = await self._save_learned_structure(
                    task=task,
                    structure=structure,
                    adapted=adapted,
                    execution_time=execution_time,
                    quality_metrics=quality_metrics
                )
            
            # ========== 记录监控指标 ==========
            if self._monitoring:
                # 执行时长直方图
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_total_duration",
                    execution_time,
                    labels={
                        "reused": str(reused),
                        "fallback": str(is_fallback),
                        "success": str(not has_error)
                    }
                )
                
                # 成功/失败计数
                status = "success" if not has_error else "error"
                await self._monitoring.metrics.counter_inc(
                    "self_discover_completions_total",
                    labels={"status": status, "reused": str(reused)}
                )
                
                # 质量分数直方图
                if quality_metrics.get("overall_score", 0) > 0:
                    await self._monitoring.metrics.histogram_observe(
                        "self_discover_quality_score",
                        quality_metrics["overall_score"]
                    )
                
                # 模块数量
                await self._monitoring.metrics.histogram_observe(
                    "self_discover_modules_count",
                    len(adapted)
                )
                
                # 审计日志
                if AuditAction:
                    await self._monitoring.audit.log(
                        action=AuditAction.AGENT_EXECUTE,
                        resource_type="self_discover",
                        resource_id=structure.get("name", "unknown"),
                        success=not has_error,
                        details={
                            "task_preview": task[:100] if task else "",
                            "execution_time": execution_time,
                            "structure_name": structure.get("name", ""),
                            "modules_count": len(adapted),
                            "reused": reused,
                            "is_fallback": is_fallback,
                            "has_error": has_error,
                            "quality_score": quality_metrics.get("overall_score", 0),
                            "output_length": len(output),
                            "has_final_answer": bool(final_answer)
                        }
                    )
            
            # ========== 构建最终返回值 ==========
            logger.info(
                "Self-Discover completed: time=%.2fs, reused=%s, fallback=%s, error=%s, quality=%.2f",
                execution_time, reused, is_fallback, has_error,
                quality_metrics.get("overall_score", 0)
            )
            
            return {
                "execution_time": execution_time,
                "memory_id": memory_id,
                "final_answer": final_answer,
                "quality_metrics": quality_metrics,
                "execution_summary": execution_summary,
                "metadata": {
                    "reused_structure": reused,
                    "is_fallback": is_fallback,
                    "structure_name": structure.get("name", ""),
                    "structure_description": structure.get("description", ""),
                    "selected_modules": selected,
                    "adapted_modules_count": len(adapted),
                    "execution_order": structure.get("execution_order", []),
                    "composition_rules": structure.get("composition_rules", []),
                    "output_length": len(output),
                    "has_error": has_error,
                    "error_message": state.get("error", "") if has_error else None,
                    "completed_at": time.time()
                }
            }
            
        except Exception as e:
            logger.error("Finalize error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("self_discover_finalize_error")
            return {
                "execution_time": execution_time,
                "memory_id": None,
                "error": str(e),
                "metadata": {
                    "reused_structure": reused,
                    "structure_name": structure.get("name", "") if structure else "",
                    "has_error": True
                }
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _calculate_quality_metrics(self, state: SelfDiscoverState) -> dict:
        """
        计算执行质量指标
        
        Args:
            state: 当前状态
        
        Returns:
            质量指标字典，包含各维度分数和总分
        """
        metrics = {
            "structure_quality": 0.0,
            "module_coverage": 0.0,
            "output_quality": 0.0,
            "answer_clarity": 0.0,
            "overall_score": 0.0
        }
        
        try:
            structure = state.get("reasoning_structure", {})
            adapted = state.get("adapted_modules", [])
            selected = state.get("selected_modules", [])
            output = state.get("output", "")
            final_answer = state.get("final_answer", "")
            execution_trace = state.get("execution_trace", [])
            
            # 1. 结构质量（是否有完整的结构定义）
            if structure:
                score = 0.0
                if structure.get("name"):
                    score += 0.2
                if structure.get("description"):
                    score += 0.2
                if structure.get("execution_order"):
                    score += 0.3
                if structure.get("composition_rules"):
                    score += 0.2
                if not structure.get("fallback"):  # 非降级结构加分
                    score += 0.1
                metrics["structure_quality"] = min(score, 1.0)
            
            # 2. 模块覆盖率（适配模块数 / 选择模块数）
            if selected:
                metrics["module_coverage"] = len(adapted) / len(selected) if adapted else 0.0
            elif adapted:
                metrics["module_coverage"] = 1.0
            
            # 3. 输出质量（基于输出长度和结构）
            if output:
                # 基础分：有输出
                score = 0.3
                # 长度合理性
                if 100 < len(output) < 5000:
                    score += 0.3
                elif len(output) >= 5000:
                    score += 0.2  # 过长扣分
                # 有执行轨迹
                if execution_trace:
                    trace = execution_trace[0] if execution_trace else {}
                    if trace.get("module_results"):
                        score += 0.4
                    elif trace.get("modules_executed"):
                        score += 0.2
                metrics["output_quality"] = min(score, 1.0)
            
            # 4. 答案清晰度（是否有明确的最终答案）
            if final_answer:
                score = 0.5  # 有最终答案
                if len(final_answer) > 50:
                    score += 0.3  # 答案有足够内容
                if len(final_answer) < 2000:
                    score += 0.2  # 答案不过长
                metrics["answer_clarity"] = min(score, 1.0)
            
            # 5. 计算总分（加权平均）
            weights = {
                "structure_quality": 0.25,
                "module_coverage": 0.20,
                "output_quality": 0.30,
                "answer_clarity": 0.25
            }
            metrics["overall_score"] = sum(
                metrics[k] * weights.get(k, 0)
                for k in weights.keys()
            )
            
        except Exception as e:
            logger.warning("Error calculating quality metrics: %s", e)
        
        return metrics
    
    def _generate_execution_summary(
        self, 
        state: SelfDiscoverState, 
        execution_time: float
    ) -> dict:
        """
        生成执行摘要
        
        Args:
            state: 当前状态
            execution_time: 执行时间
        
        Returns:
            执行摘要字典
        """
        structure = state.get("reasoning_structure", {})
        adapted = state.get("adapted_modules", [])
        execution_trace = state.get("execution_trace", [])
        output = state.get("output", "")
        final_answer = state.get("final_answer", "")
        
        # 提取模块执行结果摘要
        module_summaries = []
        if execution_trace:
            trace = execution_trace[0] if execution_trace else {}
            module_results = trace.get("module_results", {})
            for m in adapted:
                mid = m.get("module_id", "")
                result = module_results.get(mid, {})
                module_summaries.append({
                    "module_id": mid,
                    "executed": mid in module_results,
                    "conclusion": result.get("conclusion", "")[:200] if result.get("conclusion") else None,
                    "confidence": result.get("confidence", 0)
                })
        
        return {
            "structure_name": structure.get("name", ""),
            "structure_description": structure.get("description", ""),
            "execution_time_seconds": round(execution_time, 2),
            "modules_executed": len([m for m in module_summaries if m.get("executed")]),
            "modules_total": len(adapted),
            "module_summaries": module_summaries,
            "output_preview": output[:500] + "..." if len(output) > 500 else output,
            "final_answer_preview": final_answer[:300] + "..." if len(final_answer) > 300 else final_answer,
            "is_fallback": structure.get("fallback", False),
            "has_error": bool(state.get("error"))
        }
    
    async def _save_learned_structure(
        self,
        task: str,
        structure: dict,
        adapted: List[dict],
        execution_time: float,
        quality_metrics: dict
    ) -> Optional[str]:
        """
        保存学习到的结构
        
        Args:
            task: 原始任务
            structure: 推理结构
            adapted: 已适配的模块
            execution_time: 执行时间
            quality_metrics: 质量指标
        
        Returns:
            记忆系统中的 ID，如果保存失败则返回 None
        """
        memory_id = None
        
        # 提取任务类型
        task_type = self._extract_task_type(task)
        task_keywords = self._extract_keywords(task)
        
        # 构建学习到的结构
        learned = ReasoningStructure(
            name=structure.get("name", ""),
            description=structure.get("description", ""),
            modules=[
                DiscoveredCapability(
                    module_id=m.get("module_id", ""),
                    name=self.reasoning_modules.get(m.get("module_id", ""), {}).get("name", ""),
                    description=self.reasoning_modules.get(m.get("module_id", ""), {}).get("description", ""),
                    adapted_prompt=m.get("adapted_prompt", ""),
                    relevance_score=m.get("relevance_score", 0.0)
                )
                for m in adapted
            ],
            execution_order=structure.get("execution_order", []),
            composition_rules=structure.get("composition_rules", [])
        )
        
        # 保存到内存缓存
        cache_key = task_keywords if task_keywords else task_type
        self._learned_structures[cache_key] = {
            "structure": learned,
            "confidence": quality_metrics.get("overall_score", 0.7),
            "created_at": time.time(),
            "execution_time": execution_time
        }
        logger.info("Learned structure saved to cache: %s", cache_key)
        
        # 保存到记忆系统
        if self._memory:
            try:
                # 构建记忆内容
                memory_content = {
                    "task_type": task_type,
                    "task_keywords": task_keywords,
                    "task_preview": task[:200],
                    "reasoning_structure": learned.to_dict(),
                    "execution_time": execution_time,
                    "quality_score": quality_metrics.get("overall_score", 0),
                    "quality_details": quality_metrics
                }
                
                # 根据质量分数确定重要性
                importance = min(0.5 + quality_metrics.get("overall_score", 0) * 0.5, 1.0)
                
                memory_id = await self._memory.semantic.add(
                    content=memory_content,
                    metadata={
                        "type": "self_discover_structure",
                        "task_type": task_type,
                        "task_keywords": task_keywords,
                        "structure_name": structure.get("name", ""),
                        "modules_count": len(adapted),
                        "quality_score": quality_metrics.get("overall_score", 0),
                        "execution_time": execution_time,
                        "created_at": time.time()
                    },
                    importance=importance
                )
                logger.info("Learned structure saved to memory: %s (importance=%.2f)", 
                           memory_id, importance)
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_memory_store_success"
                    )
                    
            except Exception as e:
                logger.warning("Failed to save to memory: %s", e)
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_memory_store_error"
                    )
        
        return memory_id
    
    def _parse_selected_modules(self, text: str) -> list[str]:
        """
        解析选择的模块
        
        解析策略（按优先级）：
        1. JSON 数组格式：["module1", "module2"]
        2. Markdown 列表格式：- module1\n- module2
        3. 编号列表格式：1. module1\n2. module2
        4. 逗号分隔格式：module1, module2
        5. 文本匹配：在文本中查找模块 ID
        
        Args:
            text: LLM 输出的文本
        
        Returns:
            选择的模块 ID 列表（去重、验证后）
        """
        if not text:
            logger.warning("Empty text for module selection parsing")
            return []
        
        selected = []
        parse_method = "unknown"
        
        # ========== 策略1：JSON 数组格式 ==========
        json_patterns = [
            r'\[\s*"[^"]+"\s*(?:,\s*"[^"]+"\s*)*\]',  # ["a", "b"]
            r'\[\s*\'[^\']+\'\s*(?:,\s*\'[^\']+\'\s*)*\]',  # ['a', 'b']
        ]
        
        for pattern in json_patterns:
            json_match = re.search(pattern, text)
            if json_match:
                try:
                    # 将单引号转换为双引号以便 JSON 解析
                    json_str = json_match.group().replace("'", '"')
                    parsed = json.loads(json_str)
                    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
                        selected = [self._normalize_module_id(m) for m in parsed]
                        parse_method = "json_array"
                        logger.debug("Parsed %d modules via JSON array", len(selected))
                        break
                except (json.JSONDecodeError, ValueError):
                    continue
        
        # ========== 策略2：Markdown 列表格式 ==========
        if not selected:
            # - module_name 或 * module_name
            md_list_pattern = r'(?:^|\n)\s*[-*]\s+([a-z_]+(?:_[a-z]+)*)'
            md_matches = re.findall(md_list_pattern, text, re.IGNORECASE)
            if md_matches:
                selected = [self._normalize_module_id(m) for m in md_matches]
                parse_method = "markdown_list"
                logger.debug("Parsed %d modules via Markdown list", len(selected))
        
        # ========== 策略3：编号列表格式 ==========
        if not selected:
            # 1. module_name 或 1) module_name
            numbered_pattern = r'(?:^|\n)\s*\d+[\.\)]\s+([a-z_]+(?:_[a-z]+)*)'
            num_matches = re.findall(numbered_pattern, text, re.IGNORECASE)
            if num_matches:
                selected = [self._normalize_module_id(m) for m in num_matches]
                parse_method = "numbered_list"
                logger.debug("Parsed %d modules via numbered list", len(selected))
        
        # ========== 策略4：逗号分隔格式 ==========
        if not selected:
            # 查找 "选择的模块：xxx, yyy, zzz" 或 "modules: xxx, yyy"
            comma_patterns = [
                r'(?:选择|选中|selected|modules?)[:\：]\s*([a-z_,\s]+)',
                r'(?:建议使用|推荐)[:\：]?\s*([a-z_,\s]+)',
            ]
            for pattern in comma_patterns:
                comma_match = re.search(pattern, text, re.IGNORECASE)
                if comma_match:
                    items = [s.strip() for s in comma_match.group(1).split(',')]
                    items = [self._normalize_module_id(m) for m in items if m.strip()]
                    if items:
                        selected = items
                        parse_method = "comma_separated"
                        logger.debug("Parsed %d modules via comma separated", len(selected))
                        break
        
        # ========== 策略5：文本匹配（降级） ==========
        if not selected:
            text_lower = text.lower()
            # 按模块在文本中出现的顺序排序
            module_positions = []
            for module_id in self.reasoning_modules.keys():
                pos = text_lower.find(module_id.lower())
                if pos >= 0:
                    module_positions.append((pos, module_id))
            
            # 按出现位置排序
            module_positions.sort(key=lambda x: x[0])
            selected = [m[1] for m in module_positions]
            parse_method = "text_match"
            logger.debug("Parsed %d modules via text matching", len(selected))
        
        # ========== 验证和去重 ==========
        validated = []
        seen = set()
        for module_id in selected:
            # 规范化模块 ID
            normalized = self._normalize_module_id(module_id)
            
            # 跳过重复
            if normalized in seen:
                continue
            
            # 验证模块存在
            if normalized in self.reasoning_modules:
                validated.append(normalized)
                seen.add(normalized)
            else:
                # 尝试模糊匹配
                fuzzy_match = self._fuzzy_match_module(normalized)
                if fuzzy_match and fuzzy_match not in seen:
                    validated.append(fuzzy_match)
                    seen.add(fuzzy_match)
                    logger.debug("Fuzzy matched '%s' to '%s'", module_id, fuzzy_match)
        
        logger.info("Selected %d modules via %s: %s", 
                   len(validated), parse_method, validated)
        
        return validated
    
    def _normalize_module_id(self, module_id: str) -> str:
        """
        规范化模块 ID
        
        Args:
            module_id: 原始模块 ID
        
        Returns:
            规范化后的模块 ID（小写、下划线连接）
        """
        if not module_id:
            return ""
        
        # 去除首尾空白
        module_id = module_id.strip()
        
        # 转换为小写
        module_id = module_id.lower()
        
        # 替换空格和连字符为下划线
        module_id = re.sub(r'[\s\-]+', '_', module_id)
        
        # 移除非字母数字下划线字符
        module_id = re.sub(r'[^a-z0-9_]', '', module_id)
        
        # 移除重复的下划线
        module_id = re.sub(r'_+', '_', module_id)
        
        # 移除首尾下划线
        module_id = module_id.strip('_')
        
        return module_id
    
    def _fuzzy_match_module(self, query: str) -> Optional[str]:
        """
        模糊匹配模块 ID
        
        Args:
            query: 查询字符串
        
        Returns:
            匹配到的模块 ID，如果没有匹配则返回 None
        """
        if not query:
            return None
        
        query_lower = query.lower()
        best_match = None
        best_score = 0
        
        for module_id in self.reasoning_modules.keys():
            module_lower = module_id.lower()
            
            # 完全匹配
            if query_lower == module_lower:
                return module_id
            
            # 前缀匹配
            if module_lower.startswith(query_lower) or query_lower.startswith(module_lower):
                score = len(query_lower) / max(len(module_lower), len(query_lower))
                if score > best_score:
                    best_score = score
                    best_match = module_id
            
            # 包含匹配
            elif query_lower in module_lower or module_lower in query_lower:
                score = min(len(query_lower), len(module_lower)) / max(len(query_lower), len(module_lower)) * 0.8
                if score > best_score:
                    best_score = score
                    best_match = module_id
            
            # 分词匹配
            else:
                query_parts = set(query_lower.split('_'))
                module_parts = set(module_lower.split('_'))
                common = query_parts & module_parts
                if common:
                    score = len(common) / max(len(query_parts), len(module_parts)) * 0.6
                    if score > best_score:
                        best_score = score
                        best_match = module_id
        
        # 只有当匹配度足够高时才返回
        if best_score >= 0.5:
            return best_match
        
        return None
    
    def _parse_adapted_modules(
        self,
        text: str,
        selected: list[str],
        modules: dict
    ) -> list[dict]:
        """
        解析适配后的模块
        
        解析策略（按优先级）：
        1. JSON 数组格式：[{"module_id": "xxx", "adapted_prompt": "yyy"}, ...]
        2. Markdown 代码块中的 JSON
        3. 键值对格式：module_id: xxx\nadapted_prompt: yyy
        4. 降级：使用原始模块提示词
        
        Args:
            text: LLM 输出的文本
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
        
        Returns:
            适配后的模块列表，每个模块包含：
            - module_id: 模块 ID
            - adapted_prompt: 适配后的提示词
            - relevance_score: 相关度分数 (0-1)
            - original_prompt: 原始提示词（可选）
            - adaptation_quality: 适配质量评估（可选）
        """
        if not text:
            logger.warning("Empty text for adapted modules parsing")
            return self._build_fallback_adapted_modules(selected, modules, "empty_input")
        
        if not selected:
            logger.warning("No selected modules for adaptation")
            return []
        
        adapted = []
        parse_method = "unknown"
        
        # ========== 策略1：标准 JSON 数组 ==========
        json_match = re.search(r'\[\s*\{[\s\S]*?\}\s*(?:,\s*\{[\s\S]*?\}\s*)*\]', text)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, list):
                    adapted = self._validate_and_normalize_adapted(parsed, selected, modules)
                    if adapted:
                        parse_method = "json_array"
                        logger.debug("Parsed %d adapted modules via JSON array", len(adapted))
            except json.JSONDecodeError as e:
                logger.debug("JSON parse error: %s", e)
        
        # ========== 策略2：Markdown 代码块中的 JSON ==========
        if not adapted:
            md_json_patterns = [
                r'```json\s*([\s\S]*?)```',
                r'```\s*([\s\S]*?)```',
            ]
            for pattern in md_json_patterns:
                md_match = re.search(pattern, text, re.IGNORECASE)
                if md_match:
                    try:
                        json_content = md_match.group(1).strip()
                        parsed = json.loads(json_content)
                        if isinstance(parsed, list):
                            adapted = self._validate_and_normalize_adapted(parsed, selected, modules)
                            if adapted:
                                parse_method = "markdown_json"
                                logger.debug("Parsed %d adapted modules via Markdown JSON", len(adapted))
                                break
                    except json.JSONDecodeError:
                        continue
        
        # ========== 策略3：分段解析（每个模块一段） ==========
        if not adapted:
            adapted = self._parse_adapted_from_sections(text, selected, modules)
            if adapted:
                parse_method = "sections"
                logger.debug("Parsed %d adapted modules via sections", len(adapted))
        
        # ========== 策略4：正则匹配键值对 ==========
        if not adapted:
            adapted = self._parse_adapted_from_key_value(text, selected, modules)
            if adapted:
                parse_method = "key_value"
                logger.debug("Parsed %d adapted modules via key-value", len(adapted))
        
        # ========== 降级处理 ==========
        if not adapted:
            logger.warning("All parsing strategies failed, using fallback")
            adapted = self._build_fallback_adapted_modules(selected, modules, "parse_failed")
            parse_method = "fallback"
        
        # 确保所有选中的模块都有适配结果
        adapted = self._ensure_all_modules_adapted(adapted, selected, modules)
        
        # 计算适配质量
        for item in adapted:
            item["adaptation_quality"] = self._assess_adaptation_quality(item, modules)
        
        logger.info("Parsed %d adapted modules via %s", len(adapted), parse_method)
        
        return adapted
    
    def _validate_and_normalize_adapted(
        self,
        parsed: list,
        selected: list[str],
        modules: dict
    ) -> list[dict]:
        """
        验证和规范化已解析的适配模块
        
        Args:
            parsed: 已解析的列表
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
        
        Returns:
            验证和规范化后的模块列表
        """
        validated = []
        selected_set = set(selected)
        
        for item in parsed:
            if not isinstance(item, dict):
                continue
            
            # 提取模块 ID
            module_id = item.get("module_id", "")
            if not module_id:
                # 尝试其他字段名
                module_id = item.get("id", "") or item.get("name", "") or item.get("module", "")
            
            # 规范化模块 ID
            module_id = self._normalize_module_id(module_id)
            
            # 验证模块 ID
            if not module_id:
                continue
            
            # 模糊匹配模块 ID
            if module_id not in modules:
                matched = self._fuzzy_match_module(module_id)
                if matched:
                    module_id = matched
                else:
                    logger.debug("Unknown module_id: %s", module_id)
                    continue
            
            # 提取适配提示词
            adapted_prompt = item.get("adapted_prompt", "")
            if not adapted_prompt:
                # 尝试其他字段名
                adapted_prompt = (
                    item.get("prompt", "") or 
                    item.get("instruction", "") or 
                    item.get("adapted_instruction", "") or
                    item.get("description", "")
                )
            
            # 如果没有适配提示词，使用原始提示词
            if not adapted_prompt:
                adapted_prompt = modules.get(module_id, {}).get("prompt", "")
            
            # 提取相关度分数
            relevance_score = item.get("relevance_score", 0.7)
            if isinstance(relevance_score, str):
                try:
                    relevance_score = float(relevance_score)
                except ValueError:
                    relevance_score = 0.7
            
            # 限制分数范围
            relevance_score = max(0.0, min(1.0, relevance_score))
            
            validated.append({
                "module_id": module_id,
                "adapted_prompt": adapted_prompt,
                "relevance_score": relevance_score,
                "original_prompt": modules.get(module_id, {}).get("prompt", ""),
                "in_selected": module_id in selected_set
            })
        
        return validated
    
    def _parse_adapted_from_sections(
        self,
        text: str,
        selected: list[str],
        modules: dict
    ) -> list[dict]:
        """
        从分段文本中解析适配模块
        
        Args:
            text: LLM 输出文本
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
        
        Returns:
            解析出的适配模块列表
        """
        adapted = []
        
        # 尝试按模块 ID 分割文本
        for module_id in selected:
            # 查找模块相关段落
            patterns = [
                rf'(?:^|\n)#+\s*{re.escape(module_id)}[:\s]*(.*?)(?=\n#+\s*[a-z_]+|\Z)',
                rf'(?:^|\n)\*\*{re.escape(module_id)}\*\*[:\s]*(.*?)(?=\n\*\*[a-z_]+|\Z)',
                rf'(?:^|\n){re.escape(module_id)}[:\：]\s*(.*?)(?=\n[a-z_]+[:\：]|\Z)',
            ]
            
            for pattern in patterns:
                match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
                if match:
                    content = match.group(1).strip()
                    if content and len(content) > 10:
                        adapted.append({
                            "module_id": module_id,
                            "adapted_prompt": content[:1000],  # 限制长度
                            "relevance_score": 0.7,
                            "original_prompt": modules.get(module_id, {}).get("prompt", "")
                        })
                        break
        
        return adapted
    
    def _parse_adapted_from_key_value(
        self,
        text: str,
        selected: list[str],
        modules: dict
    ) -> list[dict]:
        """
        从键值对格式中解析适配模块
        
        Args:
            text: LLM 输出文本
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
        
        Returns:
            解析出的适配模块列表
        """
        adapted = []
        selected_set = set(selected)
        
        # 查找 module_id 和 adapted_prompt 的配对
        module_pattern = r'module_id[:\s]+["\']?([a-z_]+)["\']?'
        prompt_pattern = r'(?:adapted_prompt|instruction|prompt)[:\s]+["\']?(.*?)["\']?(?=\n|$)'
        
        # 分割成块
        blocks = re.split(r'\n\s*\n|\n[-=]+\n', text)
        
        for block in blocks:
            module_match = re.search(module_pattern, block, re.IGNORECASE)
            prompt_match = re.search(prompt_pattern, block, re.IGNORECASE | re.DOTALL)
            
            if module_match:
                module_id = self._normalize_module_id(module_match.group(1))
                
                # 验证模块 ID
                if module_id not in modules:
                    matched = self._fuzzy_match_module(module_id)
                    if matched:
                        module_id = matched
                    else:
                        continue
                
                prompt = prompt_match.group(1).strip() if prompt_match else ""
                if not prompt:
                    prompt = modules.get(module_id, {}).get("prompt", "")
                
                # 优先处理已选择的模块
                relevance = 0.7 if module_id in selected_set else 0.5
                
                adapted.append({
                    "module_id": module_id,
                    "adapted_prompt": prompt[:1000],
                    "relevance_score": relevance,
                    "original_prompt": modules.get(module_id, {}).get("prompt", ""),
                    "in_selected": module_id in selected_set
                })
        
        return adapted
    
    def _build_fallback_adapted_modules(
        self,
        selected: list[str],
        modules: dict,
        reason: str
    ) -> list[dict]:
        """
        构建降级适配模块
        
        Args:
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
            reason: 降级原因
        
        Returns:
            降级适配模块列表
        """
        return [
            {
                "module_id": m,
                "adapted_prompt": modules.get(m, {}).get("prompt", f"应用 {m} 模块分析此任务"),
                "relevance_score": 0.5,
                "original_prompt": modules.get(m, {}).get("prompt", ""),
                "fallback": True,
                "fallback_reason": reason
            }
            for m in selected
            if m in modules
        ]
    
    def _ensure_all_modules_adapted(
        self,
        adapted: list[dict],
        selected: list[str],
        modules: dict
    ) -> list[dict]:
        """
        确保所有选中的模块都有适配结果
        
        Args:
            adapted: 已适配的模块列表
            selected: 已选择的模块 ID 列表
            modules: 可用模块字典
        
        Returns:
            补充完整的适配模块列表
        """
        adapted_ids = {m["module_id"] for m in adapted}
        
        for module_id in selected:
            if module_id not in adapted_ids and module_id in modules:
                adapted.append({
                    "module_id": module_id,
                    "adapted_prompt": modules.get(module_id, {}).get("prompt", f"应用 {module_id} 模块"),
                    "relevance_score": 0.5,
                    "original_prompt": modules.get(module_id, {}).get("prompt", ""),
                    "fallback": True,
                    "fallback_reason": "missing_in_output"
                })
        
        return adapted
    
    def _assess_adaptation_quality(self, adapted_item: dict, modules: dict) -> dict:
        """
        评估适配质量
        
        Args:
            adapted_item: 适配后的模块项
            modules: 可用模块字典
        
        Returns:
            质量评估结果
        """
        quality = {
            "score": 0.0,
            "has_prompt": False,
            "prompt_length": 0,
            "is_customized": False,
            "is_fallback": False,
            "module_exists": False
        }
        
        module_id = adapted_item.get("module_id", "")
        adapted_prompt = adapted_item.get("adapted_prompt", "")
        original_prompt = adapted_item.get("original_prompt", "")
        
        # 检查模块是否存在于模块库
        if module_id and module_id in modules:
            quality["module_exists"] = True
            quality["score"] += 0.1
        
        # 检查是否有提示词
        if adapted_prompt:
            quality["has_prompt"] = True
            quality["prompt_length"] = len(adapted_prompt)
            quality["score"] += 0.3
        
        # 检查是否已定制（与原始提示词不同）
        if adapted_prompt and original_prompt:
            if adapted_prompt != original_prompt:
                quality["is_customized"] = True
                quality["score"] += 0.4
            else:
                quality["score"] += 0.1  # 使用原始提示词也有一定分数
        
        # 检查提示词长度合理性
        if 20 < len(adapted_prompt) < 500:
            quality["score"] += 0.2
        elif len(adapted_prompt) >= 500:
            quality["score"] += 0.1  # 过长扣分
        
        # 检查是否为降级
        if adapted_item.get("fallback"):
            quality["is_fallback"] = True
            quality["score"] *= 0.5  # 降级模块分数减半
        
        # 相关度分数影响
        relevance = adapted_item.get("relevance_score", 0.5)
        quality["score"] = quality["score"] * (0.5 + relevance * 0.5)
        
        quality["score"] = min(1.0, quality["score"])
        
        return quality
    
    def _parse_structure(self, text: str, adapted: list[dict]) -> dict:
        """
        解析推理结构
        
        解析策略（按优先级）：
        1. 标准 JSON 对象格式
        2. Markdown 代码块中的 JSON
        3. 键值对格式
        4. 从文本中提取结构信息
        5. 降级：基于适配模块构建默认结构
        
        Args:
            text: LLM 输出的文本
            adapted: 已适配的模块列表
        
        Returns:
            推理结构字典，包含：
            - name: 结构名称
            - description: 结构描述
            - execution_order: 执行顺序列表
            - composition_rules: 组合规则列表
            - data_flow: 数据流定义（可选）
            - checkpoints: 检查点（可选）
            - quality_score: 结构质量分数
        """
        if not text:
            logger.warning("Empty text for structure parsing")
            return self._build_default_structure(adapted, "empty_input")
        
        structure = None
        parse_method = "unknown"
        
        # 获取已适配模块的 ID 集合
        adapted_ids = {m.get("module_id", "") for m in adapted if m.get("module_id")}
        
        # ========== 策略1：标准 JSON 对象 ==========
        # 查找最外层的 JSON 对象
        json_patterns = [
            r'\{[^{}]*"(?:name|execution_order|structure)"[^{}]*\}',  # 简单对象
            r'\{(?:[^{}]|\{[^{}]*\})*\}',  # 嵌套对象
        ]
        
        for pattern in json_patterns:
            json_matches = re.findall(pattern, text, re.DOTALL)
            for json_str in json_matches:
                try:
                    parsed = json.loads(json_str)
                    if self._is_valid_structure(parsed, adapted_ids):
                        structure = self._normalize_structure(parsed, adapted_ids)
                        parse_method = "json_object"
                        logger.debug("Parsed structure via JSON object: %s", structure.get("name", ""))
                        break
                except json.JSONDecodeError:
                    continue
            if structure:
                break
        
        # ========== 策略2：Markdown 代码块中的 JSON ==========
        if not structure:
            md_patterns = [
                r'```json\s*([\s\S]*?)```',
                r'```\s*([\s\S]*?)```',
            ]
            for pattern in md_patterns:
                md_match = re.search(pattern, text, re.IGNORECASE)
                if md_match:
                    try:
                        json_content = md_match.group(1).strip()
                        parsed = json.loads(json_content)
                        if self._is_valid_structure(parsed, adapted_ids):
                            structure = self._normalize_structure(parsed, adapted_ids)
                            parse_method = "markdown_json"
                            logger.debug("Parsed structure via Markdown JSON: %s", structure.get("name", ""))
                            break
                    except json.JSONDecodeError:
                        continue
        
        # ========== 策略3：键值对格式 ==========
        if not structure:
            structure = self._parse_structure_from_key_value(text, adapted_ids)
            if structure:
                parse_method = "key_value"
                logger.debug("Parsed structure via key-value: %s", structure.get("name", ""))
        
        # ========== 策略4：从文本提取结构信息 ==========
        if not structure:
            structure = self._extract_structure_from_text(text, adapted_ids, adapted)
            if structure:
                parse_method = "text_extraction"
                logger.debug("Extracted structure from text: %s", structure.get("name", ""))
        
        # ========== 策略5：降级处理 ==========
        if not structure:
            logger.warning("All structure parsing strategies failed, using default")
            structure = self._build_default_structure(adapted, "parse_failed")
            parse_method = "fallback"
        
        # 计算结构质量分数
        structure["quality_score"] = self._assess_structure_quality(structure, adapted_ids)
        structure["parse_method"] = parse_method
        
        logger.info("Parsed structure '%s' via %s (quality=%.2f)", 
                   structure.get("name", ""), parse_method, structure.get("quality_score", 0))
        
        return structure
    
    def _is_valid_structure(self, parsed: dict, adapted_ids: set) -> bool:
        """
        检查解析结果是否为有效的推理结构
        
        Args:
            parsed: 解析的字典
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            是否为有效结构
        """
        if not isinstance(parsed, dict):
            return False
        
        # 必须有 execution_order 或 name 或 steps
        has_order = "execution_order" in parsed and isinstance(parsed["execution_order"], list)
        has_name = "name" in parsed and parsed["name"]
        has_steps = "steps" in parsed and isinstance(parsed["steps"], list)
        
        if not (has_order or has_name or has_steps):
            return False
        
        # 如果有 execution_order，检查是否包含有效模块
        if has_order and adapted_ids:
            order = parsed["execution_order"]
            # 至少有一个模块在 adapted_ids 中或可以匹配
            valid_count = sum(1 for m in order if m in adapted_ids or self._fuzzy_match_module(m))
            if valid_count == 0 and len(order) > 0:
                return False
        
        return True
    
    def _normalize_structure(self, parsed: dict, adapted_ids: set) -> dict:
        """
        规范化推理结构
        
        Args:
            parsed: 原始解析结果
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            规范化后的结构
        """
        structure = {}
        
        # 提取名称
        structure["name"] = parsed.get("name", "") or parsed.get("structure_name", "") or "自动发现结构"
        
        # 提取描述
        structure["description"] = (
            parsed.get("description", "") or 
            parsed.get("desc", "") or 
            parsed.get("summary", "") or
            f"基于 {len(adapted_ids)} 个模块的推理结构"
        )
        
        # 提取执行顺序
        raw_order = parsed.get("execution_order", []) or parsed.get("steps", []) or parsed.get("order", [])
        structure["execution_order"] = self._normalize_execution_order(raw_order, adapted_ids)
        
        # 提取组合规则
        raw_rules = parsed.get("composition_rules", []) or parsed.get("rules", []) or parsed.get("combination", [])
        if isinstance(raw_rules, str):
            raw_rules = [raw_rules]
        structure["composition_rules"] = raw_rules if raw_rules else ["顺序执行", "中间结果传递", "最终综合"]
        
        # 提取数据流（可选）
        if "data_flow" in parsed:
            structure["data_flow"] = parsed["data_flow"]
        
        # 提取检查点（可选）
        if "checkpoints" in parsed:
            structure["checkpoints"] = parsed["checkpoints"]
        
        # 提取其他元数据
        for key in ["priority", "timeout", "parallel", "dependencies"]:
            if key in parsed:
                structure[key] = parsed[key]
        
        return structure
    
    def _normalize_execution_order(self, raw_order: list, adapted_ids: set) -> list[str]:
        """
        规范化执行顺序
        
        Args:
            raw_order: 原始执行顺序
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            规范化后的执行顺序列表
        """
        normalized = []
        seen = set()
        
        for item in raw_order:
            # 提取模块 ID
            if isinstance(item, dict):
                module_id = item.get("module_id", "") or item.get("id", "") or item.get("name", "")
            elif isinstance(item, str):
                module_id = item
            else:
                continue
            
            # 规范化
            module_id = self._normalize_module_id(module_id)
            
            if not module_id or module_id in seen:
                continue
            
            # 验证模块存在
            if module_id in adapted_ids:
                normalized.append(module_id)
                seen.add(module_id)
            else:
                # 尝试模糊匹配
                matched = self._fuzzy_match_module(module_id)
                if matched and matched not in seen:
                    normalized.append(matched)
                    seen.add(matched)
                    logger.debug("Fuzzy matched '%s' to '%s' in execution_order", module_id, matched)
        
        return normalized
    
    def _parse_structure_from_key_value(self, text: str, adapted_ids: set) -> Optional[dict]:
        """
        从键值对格式中解析结构
        
        Args:
            text: LLM 输出文本
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            解析出的结构，如果解析失败则返回 None
        """
        structure = {}
        
        # 提取名称
        name_patterns = [
            r'(?:结构名称|名称|name)[:\：]\s*["\']?(.+?)["\']?\s*(?:\n|$)',
            r'(?:结构|structure)[:\：]\s*["\']?(.+?)["\']?\s*(?:\n|$)',
        ]
        for pattern in name_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                structure["name"] = match.group(1).strip()
                break
        
        # 提取描述
        desc_patterns = [
            r'(?:描述|说明|description|desc)[:\：]\s*["\']?(.+?)["\']?\s*(?:\n|$)',
        ]
        for pattern in desc_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                structure["description"] = match.group(1).strip()
                break
        
        # 提取执行顺序
        order_patterns = [
            r'(?:执行顺序|顺序|execution_order|order)[:\：]\s*\[([^\]]+)\]',
            r'(?:执行顺序|顺序|execution_order|order)[:\：]\s*(.+?)(?:\n\n|\n(?=[a-zA-Z\u4e00-\u9fa5]+[:\：])|\Z)',
        ]
        for pattern in order_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                order_text = match.group(1).strip()
                # 尝试解析为列表
                modules = self._extract_modules_from_text(order_text, adapted_ids)
                if modules:
                    structure["execution_order"] = modules
                    break
        
        # 提取组合规则
        rules_patterns = [
            r'(?:组合规则|规则|composition_rules|rules)[:\：]\s*\[([^\]]+)\]',
            r'(?:组合规则|规则|composition_rules|rules)[:\：]\s*(.+?)(?:\n\n|\Z)',
        ]
        for pattern in rules_patterns:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                rules_text = match.group(1).strip()
                # 分割规则
                rules = re.split(r'[,，\n]', rules_text)
                rules = [r.strip().strip('"\'') for r in rules if r.strip()]
                if rules:
                    structure["composition_rules"] = rules
                    break
        
        # 验证结构有效性
        if structure.get("execution_order") or structure.get("name"):
            if not structure.get("name"):
                structure["name"] = "键值对解析结构"
            if not structure.get("description"):
                structure["description"] = "从键值对格式解析的结构"
            if not structure.get("execution_order"):
                structure["execution_order"] = list(adapted_ids)
            if not structure.get("composition_rules"):
                structure["composition_rules"] = ["顺序执行", "综合输出"]
            return structure
        
        return None
    
    def _extract_modules_from_text(self, text: str, adapted_ids: set) -> list[str]:
        """
        从文本中提取模块列表
        
        Args:
            text: 包含模块的文本
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            提取出的模块 ID 列表
        """
        modules = []
        seen = set()
        
        # 尝试 JSON 数组格式
        if text.strip().startswith('['):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, str):
                            module_id = self._normalize_module_id(item)
                            if module_id and module_id not in seen:
                                if module_id in adapted_ids:
                                    modules.append(module_id)
                                    seen.add(module_id)
                    if modules:
                        return modules
            except json.JSONDecodeError:
                pass
        
        # 尝试逗号分隔
        items = re.split(r'[,，\n\-\*]', text)
        for item in items:
            item = item.strip().strip('"\'').strip()
            module_id = self._normalize_module_id(item)
            if module_id and module_id not in seen:
                if module_id in adapted_ids:
                    modules.append(module_id)
                    seen.add(module_id)
                else:
                    matched = self._fuzzy_match_module(module_id)
                    if matched and matched not in seen:
                        modules.append(matched)
                        seen.add(matched)
        
        return modules
    
    def _extract_structure_from_text(
        self, 
        text: str, 
        adapted_ids: set,
        adapted: list[dict]
    ) -> Optional[dict]:
        """
        从自由格式文本中提取结构信息
        
        Args:
            text: LLM 输出文本
            adapted_ids: 已适配模块 ID 集合
            adapted: 已适配模块列表
        
        Returns:
            提取出的结构，如果提取失败则返回 None
        """
        structure = {}
        
        # 尝试提取结构名称（从标题或第一行）
        title_patterns = [
            r'^#+\s*(.+?)(?:\n|$)',  # Markdown 标题
            r'^\*\*(.+?)\*\*',  # 加粗
            r'^(?:结构|方案|设计)[:\：]?\s*(.+?)(?:\n|$)',
        ]
        for pattern in title_patterns:
            match = re.search(pattern, text, re.MULTILINE)
            if match:
                name = match.group(1).strip()
                if len(name) < 50:  # 名称不要太长
                    structure["name"] = name
                    break
        
        # 尝试按出现顺序提取模块
        execution_order = []
        for module_id in adapted_ids:
            pos = text.lower().find(module_id.lower())
            if pos >= 0:
                execution_order.append((pos, module_id))
        
        # 按出现位置排序
        execution_order.sort(key=lambda x: x[0])
        
        if execution_order:
            structure["execution_order"] = [m[1] for m in execution_order]
        
        # 尝试提取规则（查找包含关键词的句子）
        rules = []
        rule_keywords = ["首先", "然后", "接着", "最后", "综合", "汇总", "结合"]
        sentences = re.split(r'[。！？.!?]', text)
        for sentence in sentences:
            sentence = sentence.strip()
            if any(kw in sentence for kw in rule_keywords) and 10 < len(sentence) < 100:
                rules.append(sentence)
        
        if rules:
            structure["composition_rules"] = rules[:5]  # 最多保留 5 条规则
        
        # 验证结构有效性
        if structure.get("execution_order"):
            if not structure.get("name"):
                structure["name"] = "文本提取结构"
            if not structure.get("description"):
                # 使用 adapted 模块信息构建描述
                module_names = [m.get("module_id", "") for m in adapted if m.get("module_id")]
                if module_names:
                    structure["description"] = f"从文本中提取的结构，包含模块: {', '.join(module_names[:3])}..."
                else:
                    structure["description"] = "从自由格式文本中提取的结构"
            if not structure.get("composition_rules"):
                structure["composition_rules"] = ["顺序执行", "综合输出"]
            return structure
        
        return None
    
    def _build_default_structure(self, adapted: list[dict], reason: str) -> dict:
        """
        构建默认推理结构
        
        Args:
            adapted: 已适配模块列表
            reason: 降级原因
        
        Returns:
            默认结构
        """
        module_ids = [m.get("module_id", "") for m in adapted if m.get("module_id")]
        
        # 根据模块数量选择不同的结构名称和规则
        if len(module_ids) <= 2:
            name = "简单顺序结构"
            rules = ["顺序执行所有模块", "直接综合输出"]
        elif len(module_ids) <= 5:
            name = "标准推理结构"
            rules = ["按顺序执行各模块", "传递中间结果", "最终综合所有输出"]
        else:
            name = "复杂推理结构"
            rules = [
                "分组执行：相关模块并行处理",
                "阶段汇总：每组完成后汇总",
                "最终综合：综合所有阶段结果"
            ]
        
        return {
            "name": name,
            "description": f"由于 {reason} 自动生成的默认结构",
            "execution_order": module_ids,
            "composition_rules": rules,
            "fallback": True,
            "fallback_reason": reason
        }
    
    def _assess_structure_quality(self, structure: dict, adapted_ids: set) -> float:
        """
        评估结构质量
        
        Args:
            structure: 推理结构
            adapted_ids: 已适配模块 ID 集合
        
        Returns:
            质量分数 (0-1)
        """
        score = 0.0
        
        # 1. 名称质量 (0.15)
        name = structure.get("name", "")
        if name:
            score += 0.1
            if len(name) > 5 and not name.startswith("默认"):
                score += 0.05
        
        # 2. 描述质量 (0.15)
        desc = structure.get("description", "")
        if desc:
            score += 0.1
            if len(desc) > 20:
                score += 0.05
        
        # 3. 执行顺序质量 (0.4)
        order = structure.get("execution_order", [])
        if order:
            score += 0.2
            # 检查覆盖率
            if adapted_ids:
                coverage = len(set(order) & adapted_ids) / len(adapted_ids)
                score += 0.2 * coverage
        
        # 4. 组合规则质量 (0.2)
        rules = structure.get("composition_rules", [])
        if rules:
            score += 0.1
            if len(rules) >= 2:
                score += 0.05
            if len(rules) >= 3:
                score += 0.05
        
        # 5. 非降级加分 (0.1)
        if not structure.get("fallback"):
            score += 0.1
        
        return min(1.0, score)
    
    def _is_similar_task(
        self, 
        task: str, 
        task_type: str,
        threshold: float = 0.5
    ) -> bool:
        """
        判断任务是否相似 - 使用多种匹配策略
        
        匹配策略（按优先级）：
        1. 完全匹配或包含匹配
        2. 关键词 Jaccard 相似度
        3. 任务类别匹配
        4. 结构模式匹配
        5. N-gram 相似度
        6. 编辑距离相似度（短文本）
        
        Args:
            task: 当前任务描述
            task_type: 任务类型标识
            threshold: 相似度阈值 (0-1)，默认 0.5
        
        Returns:
            是否相似（相似度 >= threshold）
        """
        similarity_score = self._calculate_task_similarity(task, task_type)
        is_similar = similarity_score >= threshold
        
        logger.debug(
            "Task similarity: task='%s...' type='%s' score=%.3f threshold=%.2f result=%s",
            task[:30], task_type[:20], similarity_score, threshold, is_similar
        )
        
        return is_similar
    
    def _calculate_task_similarity(self, task: str, task_type: str) -> float:
        """
        计算任务相似度分数
        
        Args:
            task: 当前任务描述
            task_type: 任务类型标识
        
        Returns:
            相似度分数 (0-1)
        """
        if not task or not task_type:
            return 0.0
        
        task_lower = task.lower().strip()
        task_type_lower = task_type.lower().strip()
        
        # 完全相等
        if task_lower == task_type_lower:
            return 1.0
        
        # 收集各策略的分数
        scores = []
        
        # ========== 策略1：包含匹配 ==========
        containment_score = self._calculate_containment_score(task_lower, task_type_lower)
        if containment_score > 0:
            scores.append(("containment", containment_score, 1.2))  # 权重 1.2
        
        # ========== 策略2：关键词 Jaccard 相似度 ==========
        task_keywords = set(self._extract_keywords(task_lower))
        type_keywords = set(self._extract_keywords(task_type_lower))
        
        if task_keywords and type_keywords:
            jaccard_score = self._calculate_jaccard_similarity(task_keywords, type_keywords)
            scores.append(("jaccard", jaccard_score, 1.0))
        
        # ========== 策略3：任务类别匹配 ==========
        task_category = self._categorize_task(task_lower)
        type_category = self._categorize_task(task_type_lower)
        
        if task_category and type_category:
            category_score = 1.0 if task_category == type_category else 0.0
            scores.append(("category", category_score, 0.8))
        
        # ========== 策略4：结构模式匹配 ==========
        task_pattern = self._extract_task_pattern(task_lower)
        type_pattern = self._extract_task_pattern(task_type_lower)
        
        if task_pattern and type_pattern:
            pattern_score = 1.0 if task_pattern == type_pattern else 0.3 if task_pattern[0] == type_pattern[0] else 0.0
            scores.append(("pattern", pattern_score, 0.7))
        
        # ========== 策略5：N-gram 相似度 ==========
        ngram_score = self._calculate_ngram_similarity(task_lower, task_type_lower, n=2)
        if ngram_score > 0:
            scores.append(("ngram", ngram_score, 0.6))
        
        # ========== 策略6：编辑距离相似度（适用于短文本） ==========
        if len(task_type_lower) < 50:
            edit_score = self._calculate_edit_similarity(task_lower[:100], task_type_lower)
            scores.append(("edit", edit_score, 0.5))
        
        # ========== 策略7：动词-对象匹配 ==========
        vo_score = self._calculate_verb_object_similarity(task_lower, task_type_lower)
        if vo_score > 0:
            scores.append(("verb_object", vo_score, 0.9))
        
        # 计算加权平均分数
        if not scores:
            return 0.0
        
        total_weight = sum(s[2] for s in scores)
        weighted_sum = sum(s[1] * s[2] for s in scores)
        
        final_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        
        # 如果有任何高分策略，提升最终分数
        max_score = max(s[1] for s in scores) if scores else 0.0
        if max_score > 0.8:
            final_score = max(final_score, max_score * 0.9)
        
        return min(1.0, final_score)
    
    def _calculate_containment_score(self, text1: str, text2: str) -> float:
        """
        计算包含匹配分数
        
        Args:
            text1: 文本1（通常是较长的任务描述）
            text2: 文本2（通常是较短的任务类型）
        
        Returns:
            包含匹配分数 (0-1)
        """
        # 完全包含
        if text2 in text1:
            return 1.0
        if text1 in text2:
            return 0.9
        
        # 检查关键部分包含
        # 分割为词组
        text1_parts = set(text1.split())
        text2_parts = set(text2.split())
        
        if text2_parts:
            overlap = len(text1_parts & text2_parts)
            containment = overlap / len(text2_parts)
            if containment > 0.7:
                return containment * 0.8
        
        return 0.0
    
    def _calculate_jaccard_similarity(self, set1: set, set2: set) -> float:
        """
        计算 Jaccard 相似度
        
        Args:
            set1: 集合1
            set2: 集合2
        
        Returns:
            Jaccard 相似度 (0-1)
        """
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_ngram_similarity(self, text1: str, text2: str, n: int = 2) -> float:
        """
        计算 N-gram 相似度
        
        Args:
            text1: 文本1
            text2: 文本2
            n: N-gram 的 N 值
        
        Returns:
            N-gram 相似度 (0-1)
        """
        def get_ngrams(text: str, n: int) -> set:
            # 移除空格后生成字符级 n-gram
            text = text.replace(" ", "")
            if len(text) < n:
                return {text}
            return {text[i:i+n] for i in range(len(text) - n + 1)}
        
        ngrams1 = get_ngrams(text1, n)
        ngrams2 = get_ngrams(text2, n)
        
        return self._calculate_jaccard_similarity(ngrams1, ngrams2)
    
    def _calculate_edit_similarity(self, text1: str, text2: str) -> float:
        """
        计算基于编辑距离的相似度
        
        Args:
            text1: 文本1
            text2: 文本2
        
        Returns:
            编辑距离相似度 (0-1)
        """
        # 使用简化的编辑距离计算（避免 O(n*m) 的完整计算）
        len1, len2 = len(text1), len(text2)
        max_len = max(len1, len2)
        
        if max_len == 0:
            return 1.0
        
        # 对于过长的文本，只比较前缀
        if max_len > 100:
            text1 = text1[:100]
            text2 = text2[:100]
            len1, len2 = 100, min(100, len2)
            max_len = 100
        
        # 简化的编辑距离：使用动态规划但限制空间
        # 这里使用空间优化的版本
        if len1 < len2:
            text1, text2 = text2, text1
            len1, len2 = len2, len1
        
        # 只保留两行
        prev_row = list(range(len2 + 1))
        curr_row = [0] * (len2 + 1)
        
        for i in range(1, len1 + 1):
            curr_row[0] = i
            for j in range(1, len2 + 1):
                if text1[i-1] == text2[j-1]:
                    curr_row[j] = prev_row[j-1]
                else:
                    curr_row[j] = 1 + min(prev_row[j], curr_row[j-1], prev_row[j-1])
            prev_row, curr_row = curr_row, prev_row
        
        edit_distance = prev_row[len2]
        similarity = 1.0 - (edit_distance / max_len)
        
        return max(0.0, similarity)
    
    def _extract_task_pattern(self, task: str) -> Optional[tuple]:
        """
        提取任务结构模式
        
        Args:
            task: 任务描述
        
        Returns:
            任务模式元组 (动词类型, 对象类型)，如果无法提取则返回 None
        """
        # 动词分类
        verb_categories = {
            "create": ["创建", "生成", "制作", "写", "编写", "create", "generate", "write", "make", "build"],
            "analyze": ["分析", "研究", "评估", "检查", "analyze", "study", "evaluate", "examine", "review"],
            "solve": ["解决", "修复", "处理", "fix", "solve", "handle", "resolve", "debug"],
            "explain": ["解释", "说明", "描述", "阐述", "explain", "describe", "clarify", "illustrate"],
            "compare": ["比较", "对比", "区分", "compare", "contrast", "differentiate"],
            "summarize": ["总结", "概括", "归纳", "summarize", "conclude", "overview"],
            "plan": ["计划", "规划", "安排", "设计", "plan", "design", "schedule", "organize"],
            "transform": ["转换", "转化", "改写", "transform", "convert", "translate", "rewrite"],
        }
        
        # 对象分类
        object_categories = {
            "code": ["代码", "程序", "函数", "类", "code", "program", "function", "class", "script"],
            "text": ["文本", "文章", "内容", "文档", "text", "article", "content", "document", "essay"],
            "data": ["数据", "信息", "记录", "data", "information", "record", "dataset"],
            "problem": ["问题", "错误", "bug", "issue", "problem", "error", "bug", "defect"],
            "system": ["系统", "架构", "设计", "system", "architecture", "design", "structure"],
            "process": ["流程", "过程", "步骤", "process", "procedure", "workflow", "steps"],
        }
        
        verb_type = None
        object_type = None
        
        # 提取动词类型
        for v_type, keywords in verb_categories.items():
            for keyword in keywords:
                if keyword in task:
                    verb_type = v_type
                    break
            if verb_type:
                break
        
        # 提取对象类型
        for o_type, keywords in object_categories.items():
            for keyword in keywords:
                if keyword in task:
                    object_type = o_type
                    break
            if object_type:
                break
        
        if verb_type or object_type:
            return (verb_type, object_type)
        
        return None
    
    def _calculate_verb_object_similarity(self, task1: str, task2: str) -> float:
        """
        计算动词-对象结构相似度
        
        Args:
            task1: 任务1
            task2: 任务2
        
        Returns:
            相似度分数 (0-1)
        """
        pattern1 = self._extract_task_pattern(task1)
        pattern2 = self._extract_task_pattern(task2)
        
        if not pattern1 or not pattern2:
            return 0.0
        
        verb1, obj1 = pattern1
        verb2, obj2 = pattern2
        
        score = 0.0
        
        # 动词匹配
        if verb1 and verb2:
            if verb1 == verb2:
                score += 0.6
            elif self._are_similar_verbs(verb1, verb2):
                score += 0.3
        
        # 对象匹配
        if obj1 and obj2:
            if obj1 == obj2:
                score += 0.4
            elif self._are_similar_objects(obj1, obj2):
                score += 0.2
        
        return score
    
    def _are_similar_verbs(self, verb1: str, verb2: str) -> bool:
        """
        判断两个动词类型是否相似
        """
        similar_groups = [
            {"create", "generate", "make", "build"},
            {"analyze", "study", "evaluate", "examine"},
            {"solve", "fix", "handle", "resolve"},
            {"explain", "describe", "clarify"},
            {"summarize", "conclude", "overview"},
        ]
        
        for group in similar_groups:
            if verb1 in group and verb2 in group:
                return True
        
        return False
    
    def _are_similar_objects(self, obj1: str, obj2: str) -> bool:
        """
        判断两个对象类型是否相似
        """
        similar_groups = [
            {"code", "program", "script"},
            {"text", "document", "article"},
            {"data", "information", "record"},
            {"system", "architecture", "design"},
        ]
        
        for group in similar_groups:
            if obj1 in group and obj2 in group:
                return True
        
        return False
    
    def get_task_similarity_details(self, task: str, task_type: str) -> dict:
        """
        获取任务相似度详细信息（用于调试和分析）
        
        Args:
            task: 当前任务描述
            task_type: 任务类型标识
        
        Returns:
            详细的相似度分析结果
        """
        task_lower = task.lower().strip()
        task_type_lower = task_type.lower().strip()
        
        task_keywords = set(self._extract_keywords(task_lower))
        type_keywords = set(self._extract_keywords(task_type_lower))
        
        return {
            "task_preview": task[:100],
            "task_type": task_type,
            "overall_similarity": self._calculate_task_similarity(task, task_type),
            "is_similar": self._is_similar_task(task, task_type),
            "details": {
                "containment_score": self._calculate_containment_score(task_lower, task_type_lower),
                "jaccard_score": self._calculate_jaccard_similarity(task_keywords, type_keywords) if task_keywords and type_keywords else 0.0,
                "ngram_score": self._calculate_ngram_similarity(task_lower, task_type_lower, n=2),
                "edit_score": self._calculate_edit_similarity(task_lower[:100], task_type_lower) if len(task_type_lower) < 50 else None,
                "task_category": self._categorize_task(task_lower),
                "type_category": self._categorize_task(task_type_lower),
                "task_pattern": self._extract_task_pattern(task_lower),
                "type_pattern": self._extract_task_pattern(task_type_lower),
                "verb_object_score": self._calculate_verb_object_similarity(task_lower, task_type_lower),
            },
            "keywords": {
                "task_keywords": list(task_keywords)[:10],
                "type_keywords": list(type_keywords)[:10],
                "common_keywords": list(task_keywords & type_keywords)[:10] if task_keywords and type_keywords else []
            }
        }
    
    # 停用词集合（类级别缓存）
    _STOPWORDS_ZH = {
        # 常见虚词
        '的', '是', '在', '和', '了', '有', '我', '你', '他', '她', '它',
        '这', '那', '为', '就', '都', '也', '又', '与', '及', '或',
        '但', '因', '如', '若', '等', '把', '被', '让', '给', '从',
        '到', '向', '对', '于', '以', '而', '且', '之', '其', '此',
        # 代词
        '什么', '怎么', '哪里', '哪个', '谁', '多少', '几', '这个', '那个',
        '自己', '我们', '你们', '他们', '大家', '每个', '所有', '一些',
        # 副词
        '很', '非常', '特别', '比较', '更', '最', '已', '正', '将', '可',
        '能', '会', '要', '应', '该', '必须', '可能', '应该', '需要',
        # 连词
        '因为', '所以', '如果', '那么', '虽然', '但是', '而且', '或者',
        # 其他
        '一个', '一下', '一种', '一样', '这样', '那样', '这些', '那些',
    }
    
    _STOPWORDS_EN = {
        # 冠词
        'a', 'an', 'the',
        # 代词
        'i', 'me', 'my', 'we', 'us', 'our', 'you', 'your', 'he', 'him', 'his',
        'she', 'her', 'it', 'its', 'they', 'them', 'their', 'this', 'that',
        'these', 'those', 'what', 'which', 'who', 'whom', 'whose',
        # 介词
        'in', 'on', 'at', 'by', 'for', 'with', 'about', 'from', 'to', 'of',
        'into', 'through', 'during', 'before', 'after', 'above', 'below',
        'between', 'under', 'over', 'without', 'within', 'along', 'across',
        # 连词
        'and', 'or', 'but', 'if', 'then', 'else', 'when', 'while', 'as',
        'because', 'although', 'though', 'unless', 'until', 'since', 'so',
        # 助动词
        'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',
        'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
        'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can', 'could',
        # 副词
        'very', 'really', 'just', 'also', 'only', 'now', 'here', 'there',
        'more', 'most', 'some', 'any', 'no', 'not', 'all', 'each', 'every',
        # 其他
        'how', 'why', 'where', 'much', 'many', 'few', 'little',
        'such', 'same', 'other', 'another', 'both', 'either', 'neither',
    }
    
    # 高价值关键词（优先保留）
    _HIGH_VALUE_KEYWORDS = {
        # 技术领域
        'api', 'code', 'data', 'database', 'algorithm', 'function', 'class',
        'system', 'network', 'security', 'performance', 'architecture',
        'design', 'pattern', 'model', 'framework', 'library', 'module',
        'interface', 'protocol', 'server', 'client', 'cache', 'queue',
        # 动作词（英文）
        'analyze', 'create', 'generate', 'solve', 'optimize',
        'implement', 'test', 'deploy', 'monitor', 'debug', 'refactor',
        # 动作词（中文）
        '分析', '创建', '生成', '解决', '优化', '设计', '实现', '测试',
        '部署', '监控', '调试', '重构', '迁移', '集成', '配置',
        # 对象词（中文）
        '代码', '数据', '系统', '接口', '模块', '服务', '文档',
        '性能', '安全', '错误', '日志', '报告', '结果', '方案',
    }
    
    def _extract_keywords(
        self, 
        text: str,
        max_keywords: int = 20,
        include_bigrams: bool = True,
        weight_by_position: bool = True
    ) -> list[str]:
        """
        提取关键词 - 生产级增强版
        
        特性：
        1. 多语言支持（中英文）
        2. 高价值关键词优先
        3. 位置权重（开头的词更重要）
        4. 支持二元词组（bigrams）
        5. 词频统计和去重
        
        Args:
            text: 输入文本
            max_keywords: 最大返回关键词数量
            include_bigrams: 是否包含二元词组
            weight_by_position: 是否根据位置加权
        
        Returns:
            关键词列表（按重要性排序）
        """
        if not text:
            return []
        
        text = text.lower().strip()
        
        # 提取单词
        words = self._tokenize_text(text)
        
        # 过滤停用词
        filtered_words = self._filter_stopwords(words)
        
        # 计算词频和权重
        word_scores = self._calculate_word_scores(
            filtered_words, 
            weight_by_position=weight_by_position
        )
        
        # 提取二元词组
        if include_bigrams:
            bigrams = self._extract_bigrams(filtered_words)
            for bigram, count in bigrams.items():
                # 二元词组得分稍低
                word_scores[bigram] = word_scores.get(bigram, 0) + count * 0.8
        
        # 高价值关键词加权
        for word in word_scores:
            if word in self._HIGH_VALUE_KEYWORDS or any(hv in word for hv in self._HIGH_VALUE_KEYWORDS):
                word_scores[word] *= 1.5
        
        # 按分数排序
        sorted_keywords = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
        
        # 去除重复和子串
        unique_keywords = self._deduplicate_keywords([kw[0] for kw in sorted_keywords])
        
        return unique_keywords[:max_keywords]
    
    def _tokenize_text(self, text: str) -> list[str]:
        """
        文本分词
        
        Args:
            text: 输入文本
        
        Returns:
            分词结果列表
        """
        words = []
        
        # 中文分词（按连续中文字符）
        chinese_words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
        words.extend(chinese_words)
        
        # 英文分词（按单词边界，保留下划线连接的词）
        english_words = re.findall(r'[a-zA-Z][a-zA-Z_]*[a-zA-Z]|[a-zA-Z]{2,}', text)
        words.extend([w.lower() for w in english_words])
        
        # 提取数字+字母组合（如版本号、标识符）
        alphanumeric = re.findall(r'[a-zA-Z]+\d+[a-zA-Z]*|\d+[a-zA-Z]+', text)
        words.extend([w.lower() for w in alphanumeric])
        
        return words
    
    def _filter_stopwords(self, words: list[str]) -> list[str]:
        """
        过滤停用词
        
        Args:
            words: 原始词列表
        
        Returns:
            过滤后的词列表
        """
        filtered = []
        
        for word in words:
            # 跳过过短的词
            if len(word) < 2:
                continue
            
            # 跳过停用词
            if word in self._STOPWORDS_ZH or word in self._STOPWORDS_EN:
                continue
            
            # 跳过纯数字
            if word.isdigit():
                continue
            
            # 跳过单个字母重复（如 'aaa'）
            if len(set(word)) == 1 and word.isalpha():
                continue
            
            filtered.append(word)
        
        return filtered
    
    def _calculate_word_scores(
        self, 
        words: list[str],
        weight_by_position: bool = True
    ) -> dict:
        """
        计算词分数
        
        Args:
            words: 词列表
            weight_by_position: 是否根据位置加权
        
        Returns:
            词到分数的映射
        """
        scores = {}
        total_words = len(words)
        
        for i, word in enumerate(words):
            # 基础分数（词频）
            base_score = 1.0
            
            # 位置权重（开头的词更重要）
            if weight_by_position and total_words > 0:
                position_weight = 1.0 + 0.5 * (1.0 - i / total_words)
            else:
                position_weight = 1.0
            
            # 长度权重（适中长度的词更有意义）
            if 2 <= len(word) <= 4:
                length_weight = 1.0
            elif 5 <= len(word) <= 10:
                length_weight = 1.2
            else:
                length_weight = 0.8

            score = base_score * position_weight * length_weight
            scores[word] = scores.get(word, 0) + score
        
        return scores
    
    def _extract_bigrams(self, words: list[str]) -> dict:
        """
        提取二元词组
        
        Args:
            words: 词列表
        
        Returns:
            二元词组到出现次数的映射
        """
        bigrams = {}
        
        for i in range(len(words) - 1):
            # 只组合相邻的有意义词
            w1, w2 = words[i], words[i + 1]
            
            # 跳过过短的词组合
            if len(w1) < 2 or len(w2) < 2:
                continue
            
            # 中文词组
            if self._is_chinese(w1) and self._is_chinese(w2):
                bigram = w1 + w2
                if len(bigram) <= 6:  # 限制长度
                    bigrams[bigram] = bigrams.get(bigram, 0) + 1
            
            # 英文词组（用下划线连接）
            elif self._is_english(w1) and self._is_english(w2):
                bigram = f"{w1}_{w2}"
                if len(bigram) <= 20:
                    bigrams[bigram] = bigrams.get(bigram, 0) + 1
        
        return bigrams
    
    def _is_chinese(self, text: str) -> bool:
        """判断是否为中文文本"""
        return bool(re.match(r'^[\u4e00-\u9fa5]+$', text))
    
    def _is_english(self, text: str) -> bool:
        """判断是否为英文文本"""
        return bool(re.match(r'^[a-zA-Z_]+$', text))
    
    def _deduplicate_keywords(self, keywords: list[str]) -> list[str]:
        """
        去重关键词（移除子串）
        
        Args:
            keywords: 关键词列表
        
        Returns:
            去重后的关键词列表
        """
        unique = []
        seen = set()
        
        for kw in keywords:
            # 精确去重
            if kw in seen:
                continue
            
            # 检查是否是已有关键词的子串
            is_substring = False
            for existing in unique:
                if kw in existing and kw != existing:
                    is_substring = True
                    break
            
            if not is_substring:
                unique.append(kw)
                seen.add(kw)
        
        return unique
    
    def extract_keywords_with_scores(self, text: str, max_keywords: int = 20) -> list[tuple]:
        """
        提取关键词及其分数（用于调试和分析）
        
        Args:
            text: 输入文本
            max_keywords: 最大返回数量
        
        Returns:
            关键词和分数的元组列表
        """
        if not text:
            return []
        
        text = text.lower().strip()
        words = self._tokenize_text(text)
        filtered_words = self._filter_stopwords(words)
        word_scores = self._calculate_word_scores(filtered_words, weight_by_position=True)
        
        # 高价值关键词加权
        for word in word_scores:
            if word in self._HIGH_VALUE_KEYWORDS:
                word_scores[word] *= 1.5
        
        sorted_keywords = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_keywords[:max_keywords]
    
    # 任务类别定义（类级别）
    _TASK_CATEGORIES = {
        # 分析类
        "analysis": {
            "keywords": ["分析", "评估", "研究", "调查", "检查", "审查", "诊断", "检测",
                        "analyze", "evaluate", "research", "investigate", "examine", 
                        "review", "diagnose", "inspect", "assess", "audit"],
            "patterns": [r"分析.{0,10}", r"评估.{0,10}", r"analyze\s+\w+", r"evaluate\s+\w+"],
            "weight": 1.0,
            "subcategories": ["data_analysis", "code_analysis", "performance_analysis", "security_analysis"]
        },
        # 创建类
        "creation": {
            "keywords": ["创建", "生成", "写", "编写", "设计", "开发", "构建", "制作", "实现",
                        "create", "generate", "write", "design", "develop", "build", 
                        "make", "implement", "produce", "compose"],
            "patterns": [r"创建.{0,10}", r"生成.{0,10}", r"create\s+\w+", r"generate\s+\w+"],
            "weight": 1.0,
            "subcategories": ["code_creation", "document_creation", "design_creation", "content_creation"]
        },
        # 问题解决类
        "problem_solving": {
            "keywords": ["解决", "修复", "处理", "调试", "排查", "修正", "纠正", "消除",
                        "fix", "solve", "handle", "debug", "troubleshoot", "resolve",
                        "repair", "correct", "eliminate", "address"],
            "patterns": [r"解决.{0,10}问题", r"修复.{0,10}", r"fix\s+\w+", r"debug\s+\w+"],
            "weight": 1.1,  # 问题解决类权重稍高
            "subcategories": ["bug_fix", "error_handling", "optimization", "troubleshooting"]
        },
        # 规划类
        "planning": {
            "keywords": ["计划", "规划", "安排", "设计", "架构", "组织", "策划", "制定",
                        "plan", "schedule", "organize", "architect", "structure",
                        "arrange", "layout", "formulate", "devise"],
            "patterns": [r"计划.{0,10}", r"规划.{0,10}", r"plan\s+\w+", r"design\s+\w+\s+architecture"],
            "weight": 1.0,
            "subcategories": ["project_planning", "system_design", "workflow_design", "resource_planning"]
        },
        # 解释类
        "explanation": {
            "keywords": ["解释", "说明", "描述", "阐述", "讲解", "介绍", "注释",
                        "explain", "describe", "clarify", "illustrate", "elaborate",
                        "interpret", "demonstrate", "define", "document"],
            "patterns": [r"解释.{0,10}", r"说明.{0,10}", r"explain\s+\w+", r"describe\s+\w+"],
            "weight": 0.9,
            "subcategories": ["code_explanation", "concept_explanation", "process_explanation"]
        },
        # 比较类
        "comparison": {
            "keywords": ["比较", "对比", "区别", "差异", "异同", "权衡",
                        "compare", "contrast", "difference", "distinguish",
                        "differentiate", "versus", "pros and cons", "trade-off"],
            "patterns": [r"比较.{0,10}", r"对比.{0,10}", r"compare\s+\w+", r"\w+\s+vs\s+\w+"],
            "weight": 0.9,
            "subcategories": ["feature_comparison", "performance_comparison", "approach_comparison"]
        },
        # 总结类
        "summarization": {
            "keywords": ["总结", "概括", "摘要", "归纳", "提炼", "汇总", "综述",
                        "summarize", "summary", "overview", "conclude", "recap",
                        "digest", "abstract", "synthesize", "consolidate"],
            "patterns": [r"总结.{0,10}", r"概括.{0,10}", r"summarize\s+\w+", r"summary\s+of\s+\w+"],
            "weight": 0.9,
            "subcategories": ["document_summary", "meeting_summary", "code_summary"]
        },
        # 转换类
        "transformation": {
            "keywords": ["转换", "转化", "改写", "重构", "迁移", "翻译", "格式化",
                        "convert", "transform", "translate", "refactor", "migrate",
                        "reformat", "restructure", "transpose", "adapt"],
            "patterns": [r"转换.{0,10}", r"重构.{0,10}", r"convert\s+\w+", r"refactor\s+\w+"],
            "weight": 1.0,
            "subcategories": ["code_refactoring", "format_conversion", "data_migration", "language_translation"]
        },
        # 验证类
        "validation": {
            "keywords": ["验证", "测试", "校验", "检验", "核实", "确认", "审核",
                        "validate", "test", "verify", "check", "confirm",
                        "audit", "certify", "authenticate", "examine"],
            "patterns": [r"验证.{0,10}", r"测试.{0,10}", r"validate\s+\w+", r"test\s+\w+"],
            "weight": 1.0,
            "subcategories": ["unit_testing", "integration_testing", "data_validation", "security_validation"]
        },
        # 优化类
        "optimization": {
            "keywords": ["优化", "改进", "提升", "增强", "加速", "精简", "改善",
                        "optimize", "improve", "enhance", "accelerate", "streamline",
                        "boost", "tune", "refine", "upgrade"],
            "patterns": [r"优化.{0,10}", r"改进.{0,10}", r"optimize\s+\w+", r"improve\s+\w+"],
            "weight": 1.1,
            "subcategories": ["performance_optimization", "code_optimization", "resource_optimization"]
        },
        # 查询类
        "query": {
            "keywords": ["查询", "搜索", "查找", "检索", "获取", "提取", "筛选",
                        "query", "search", "find", "retrieve", "fetch",
                        "extract", "filter", "select", "lookup"],
            "patterns": [r"查询.{0,10}", r"搜索.{0,10}", r"query\s+\w+", r"search\s+for\s+\w+"],
            "weight": 0.8,
            "subcategories": ["data_query", "log_search", "code_search"]
        },
        # 配置类
        "configuration": {
            "keywords": ["配置", "设置", "初始化", "安装", "部署", "启动",
                        "configure", "setup", "initialize", "install", "deploy",
                        "launch", "bootstrap", "provision"],
            "patterns": [r"配置.{0,10}", r"设置.{0,10}", r"configure\s+\w+", r"setup\s+\w+"],
            "weight": 0.9,
            "subcategories": ["system_configuration", "environment_setup", "deployment"]
        },
    }
    
    # 领域分类
    _DOMAIN_CATEGORIES = {
        "code": ["代码", "程序", "函数", "类", "模块", "code", "program", "function", "class", "module"],
        "data": ["数据", "数据库", "表", "记录", "data", "database", "table", "record", "dataset"],
        "system": ["系统", "服务", "架构", "平台", "system", "service", "architecture", "platform"],
        "document": ["文档", "文章", "报告", "说明", "document", "article", "report", "documentation"],
        "api": ["接口", "API", "端点", "请求", "api", "endpoint", "request", "response"],
        "security": ["安全", "权限", "认证", "加密", "security", "permission", "auth", "encryption"],
        "performance": ["性能", "速度", "效率", "延迟", "performance", "speed", "efficiency", "latency"],
    }
    
    def _categorize_task(
        self, 
        task: str,
        return_all: bool = False,
        include_confidence: bool = False,
        include_domain: bool = True
    ) -> Optional[str]:
        """
        任务分类 - 生产级增强版
        
        特性：
        1. 多类别支持
        2. 置信度评分
        3. 领域分类
        4. 子类别支持
        5. 模式匹配
        
        Args:
            task: 任务描述
            return_all: 是否返回所有匹配的类别（返回最高置信度的类别）
            include_confidence: 是否包含置信度信息
            include_domain: 是否包含领域信息
        
        Returns:
            如果 return_all=False: 返回最高置信度的类别名称或 None
            如果 return_all=True: 返回类别信息字典
        """
        if not task:
            return None if not return_all else {"categories": [], "domain": None}
        
        task_lower = task.lower().strip()
        
        # 收集所有匹配的类别及其分数
        category_scores = {}
        category_details = {}
        
        for category, config in self._TASK_CATEGORIES.items():
            score, details = self._calculate_category_score(task_lower, config)
            if score > 0:
                category_scores[category] = score * config.get("weight", 1.0)
                category_details[category] = details
        
        # 如果没有匹配，尝试使用关键词提取进行推断
        if not category_scores:
            inferred_category = self._infer_category_from_keywords(task_lower)
            if inferred_category:
                category_scores[inferred_category] = 0.3
                category_details[inferred_category] = {"method": "keyword_inference", "confidence": 0.3}
        
        # 确定主类别
        if not category_scores:
            if return_all:
                return {"categories": [], "domain": self._detect_domain(task_lower) if include_domain else None}
            return None
        
        # 按分数排序
        sorted_categories = sorted(category_scores.items(), key=lambda x: x[1], reverse=True)
        primary_category = sorted_categories[0][0]
        primary_score = sorted_categories[0][1]
        
        # 检测领域
        domain = self._detect_domain(task_lower) if include_domain else None
        
        # 检测子类别
        subcategory = self._detect_subcategory(task_lower, primary_category)
        
        logger.debug(
            "Task categorized: category=%s, score=%.2f, domain=%s, subcategory=%s",
            primary_category, primary_score, domain, subcategory
        )
        
        if return_all:
            return {
                "primary_category": primary_category,
                "primary_score": primary_score,
                "categories": [
                    {
                        "name": cat,
                        "score": score,
                        "details": category_details.get(cat, {})
                    }
                    for cat, score in sorted_categories if score > 0.2
                ],
                "domain": domain,
                "subcategory": subcategory
            }
        
        if include_confidence:
            return f"{primary_category}:{primary_score:.2f}"
        
        return primary_category
    
    def _calculate_category_score(self, task: str, config: dict) -> tuple:
        """
        计算类别匹配分数
        
        Args:
            task: 任务描述（小写）
            config: 类别配置
        
        Returns:
            (分数, 详情字典)
        """
        score = 0.0
        details = {"matched_keywords": [], "matched_patterns": []}
        
        # 关键词匹配
        keywords = config.get("keywords", [])
        for keyword in keywords:
            if keyword in task:
                score += 1.0
                details["matched_keywords"].append(keyword)
        
        # 模式匹配（权重更高）
        patterns = config.get("patterns", [])
        for pattern in patterns:
            try:
                if re.search(pattern, task, re.IGNORECASE):
                    score += 1.5
                    details["matched_patterns"].append(pattern)
            except re.error:
                continue
        
        # 归一化分数
        max_possible = len(keywords) + len(patterns) * 1.5
        if max_possible > 0:
            normalized_score = min(1.0, score / (max_possible * 0.3))  # 匹配30%即可得高分
        else:
            normalized_score = 0.0
        
        details["raw_score"] = score
        details["normalized_score"] = normalized_score
        
        return normalized_score, details
    
    def _detect_domain(self, task: str) -> Optional[str]:
        """
        检测任务所属领域
        
        Args:
            task: 任务描述（小写）
        
        Returns:
            领域名称或 None
        """
        domain_scores = {}
        
        for domain, keywords in self._DOMAIN_CATEGORIES.items():
            score = sum(1 for kw in keywords if kw in task)
            if score > 0:
                domain_scores[domain] = score
        
        if not domain_scores:
            return None
        
        # 返回最高分的领域
        return max(domain_scores.items(), key=lambda x: x[1])[0]
    
    def _detect_subcategory(self, task: str, primary_category: str) -> Optional[str]:
        """
        检测子类别
        
        Args:
            task: 任务描述（小写）
            primary_category: 主类别
        
        Returns:
            子类别名称或 None
        """
        config = self._TASK_CATEGORIES.get(primary_category, {})
        subcategories = config.get("subcategories", [])
        
        if not subcategories:
            return None
        
        # 子类别关键词映射
        subcategory_keywords = {
            "code_analysis": ["代码", "程序", "函数", "code", "function", "program"],
            "data_analysis": ["数据", "统计", "data", "statistics", "metrics"],
            "performance_analysis": ["性能", "效率", "performance", "efficiency", "speed"],
            "security_analysis": ["安全", "漏洞", "security", "vulnerability"],
            "code_creation": ["代码", "程序", "函数", "code", "function", "program"],
            "document_creation": ["文档", "报告", "document", "report"],
            "design_creation": ["设计", "架构", "design", "architecture"],
            "content_creation": ["内容", "文章", "content", "article"],
            "bug_fix": ["bug", "错误", "error", "异常", "exception"],
            "error_handling": ["错误处理", "异常", "error handling", "exception"],
            "optimization": ["优化", "性能", "optimize", "performance"],
            "troubleshooting": ["排查", "故障", "troubleshoot", "diagnose"],
            "code_refactoring": ["重构", "代码", "refactor", "code"],
            "format_conversion": ["格式", "转换", "format", "convert"],
            "data_migration": ["迁移", "数据", "migrate", "data"],
            "unit_testing": ["单元测试", "unit test"],
            "integration_testing": ["集成测试", "integration test"],
        }
        
        for subcat in subcategories:
            keywords = subcategory_keywords.get(subcat, [])
            if any(kw in task for kw in keywords):
                return subcat
        
        return None
    
    def _infer_category_from_keywords(self, task: str) -> Optional[str]:
        """
        从关键词推断类别
        
        Args:
            task: 任务描述（小写）
        
        Returns:
            推断的类别或 None
        """
        # 提取关键词
        keywords = self._extract_keywords(task, max_keywords=10)
        
        if not keywords:
            return None
        
        # 检查关键词与类别的关联
        category_matches = {}
        
        for category, config in self._TASK_CATEGORIES.items():
            cat_keywords = set(kw.lower() for kw in config.get("keywords", []))
            overlap = sum(1 for kw in keywords if kw in cat_keywords)
            if overlap > 0:
                category_matches[category] = overlap
        
        if category_matches:
            return max(category_matches.items(), key=lambda x: x[1])[0]
        
        return None
    
    def get_task_category_details(self, task: str) -> dict:
        """
        获取任务分类详细信息（用于调试和分析）
        
        Args:
            task: 任务描述
        
        Returns:
            详细的分类信息
        """
        result = self._categorize_task(task, return_all=True, include_domain=True)
        
        if isinstance(result, dict):
            result["task_preview"] = task[:100]
            result["keywords"] = self._extract_keywords(task, max_keywords=10)
            return result
        
        return {
            "task_preview": task[:100],
            "primary_category": result,
            "categories": [],
            "domain": None,
            "keywords": self._extract_keywords(task, max_keywords=10)
        }
    
    def get_all_categories(self) -> list[str]:
        """
        获取所有支持的类别
        
        Returns:
            类别名称列表
        """
        return list(self._TASK_CATEGORIES.keys())
    
    def get_category_info(self, category: str) -> Optional[dict]:
        """
        获取类别详细信息
        
        Args:
            category: 类别名称
        
        Returns:
            类别配置信息或 None
        """
        return self._TASK_CATEGORIES.get(category)
    
    # 动词模式定义（类级别）
    _VERB_PATTERNS_ZH = [
        # 分析类动词
        (r'(分析|评估|研究|调查|检查|审查|诊断|检测|审计)', "analyze"),
        # 创建类动词
        (r'(创建|生成|编写|设计|开发|构建|制作|实现|产出)', "create"),
        # 问题解决类动词
        (r'(解决|修复|处理|调试|排查|修正|纠正|消除)', "solve"),
        # 规划类动词
        (r'(计划|规划|安排|架构|组织|策划|制定)', "plan"),
        # 解释类动词
        (r'(解释|说明|描述|阐述|讲解|介绍|注释)', "explain"),
        # 比较类动词
        (r'(比较|对比|区别|权衡|评比)', "compare"),
        # 总结类动词
        (r'(总结|概括|摘要|归纳|提炼|汇总)', "summarize"),
        # 转换类动词
        (r'(转换|转化|改写|重构|迁移|翻译|格式化)', "transform"),
        # 验证类动词
        (r'(验证|测试|校验|检验|核实|确认)', "validate"),
        # 优化类动词
        (r'(优化|改进|提升|增强|加速|精简)', "optimize"),
        # 查询类动词
        (r'(查询|搜索|查找|检索|获取|提取)', "query"),
        # 配置类动词
        (r'(配置|设置|初始化|安装|部署|启动)', "configure"),
    ]
    
    _VERB_PATTERNS_EN = [
        (r'\b(analyze|evaluate|assess|examine|investigate|audit|diagnose)\b', "analyze"),
        (r'\b(create|generate|write|design|develop|build|implement|produce)\b', "create"),
        (r'\b(fix|solve|handle|debug|troubleshoot|resolve|repair|correct)\b', "solve"),
        (r'\b(plan|schedule|organize|architect|structure|arrange)\b', "plan"),
        (r'\b(explain|describe|clarify|illustrate|elaborate|document)\b', "explain"),
        (r'\b(compare|contrast|differentiate|distinguish)\b', "compare"),
        (r'\b(summarize|conclude|overview|recap|digest)\b', "summarize"),
        (r'\b(convert|transform|translate|refactor|migrate|reformat)\b', "transform"),
        (r'\b(validate|test|verify|check|confirm|certify)\b', "validate"),
        (r'\b(optimize|improve|enhance|accelerate|boost|tune)\b', "optimize"),
        (r'\b(query|search|find|retrieve|fetch|extract|filter)\b', "query"),
        (r'\b(configure|setup|initialize|install|deploy|launch)\b', "configure"),
    ]
    
    # 对象模式定义
    _OBJECT_PATTERNS_ZH = [
        (r'(代码|程序|函数|类|模块|脚本)', "code"),
        (r'(数据|数据库|表|记录|数据集)', "data"),
        (r'(系统|服务|架构|平台|应用)', "system"),
        (r'(文档|文章|报告|说明书|手册)', "document"),
        (r'(接口|API|端点|请求|响应)', "api"),
        (r'(配置|设置|参数|选项)', "config"),
        (r'(性能|效率|速度|延迟)', "performance"),
        (r'(安全|权限|认证|加密)', "security"),
        (r'(错误|异常|问题|bug)', "error"),
        (r'(日志|记录|监控|指标)', "log"),
        (r'(流程|工作流|步骤|过程)', "workflow"),
        (r'(模型|算法|逻辑)', "algorithm"),
    ]
    
    _OBJECT_PATTERNS_EN = [
        (r'\b(code|program|function|class|module|script)\b', "code"),
        (r'\b(data|database|table|record|dataset)\b', "data"),
        (r'\b(system|service|architecture|platform|application)\b', "system"),
        (r'\b(document|article|report|documentation|manual)\b', "document"),
        (r'\b(api|interface|endpoint|request|response)\b', "api"),
        (r'\b(config|configuration|settings|parameters|options)\b', "config"),
        (r'\b(performance|efficiency|speed|latency)\b', "performance"),
        (r'\b(security|permission|authentication|encryption)\b', "security"),
        (r'\b(error|exception|bug|issue|problem)\b', "error"),
        (r'\b(log|logging|monitoring|metrics)\b', "log"),
        (r'\b(workflow|process|procedure|pipeline)\b', "workflow"),
        (r'\b(model|algorithm|logic)\b', "algorithm"),
    ]
    
    def _extract_task_type(
        self, 
        task: str,
        include_details: bool = False,
        max_length: int = 50
    ) -> str:
        """
        提取任务类型 - 生产级增强版
        
        提取策略（按优先级）：
        1. 动词-对象结构提取
        2. 类别+领域组合
        3. 关键词组合
        4. 哈希标识符
        
        Args:
            task: 任务描述
            include_details: 是否返回详细信息（返回字典而非字符串）
            max_length: 最大返回长度
        
        Returns:
            任务类型字符串或详细信息字典
        """
        if not task:
            return "" if not include_details else {"type": "", "method": "empty"}
        
        task_lower = task.lower().strip()
        
        # 提取结构化信息
        verb_info = self._extract_verb(task_lower)
        object_info = self._extract_object(task_lower)
        category = self._categorize_task(task_lower)
        domain = self._detect_domain(task_lower)
        keywords = self._extract_keywords(task_lower, max_keywords=5)
        
        # 构建任务类型
        task_type = None
        method = "unknown"
        
        # 策略1：动词-对象结构
        if verb_info and object_info:
            task_type = f"{verb_info['normalized']}_{object_info['normalized']}"
            method = "verb_object"
            logger.debug("Extracted task type via verb-object: %s", task_type)
        
        # 策略2：动词+领域
        elif verb_info and domain:
            task_type = f"{verb_info['normalized']}_{domain}"
            method = "verb_domain"
            logger.debug("Extracted task type via verb-domain: %s", task_type)
        
        # 策略3：类别+对象
        elif category and object_info:
            task_type = f"{category}_{object_info['normalized']}"
            method = "category_object"
            logger.debug("Extracted task type via category-object: %s", task_type)
        
        # 策略4：类别+领域
        elif category and domain:
            task_type = f"{category}_{domain}"
            method = "category_domain"
            logger.debug("Extracted task type via category-domain: %s", task_type)
        
        # 策略5：仅类别
        elif category:
            task_type = category
            method = "category_only"
            logger.debug("Extracted task type via category: %s", task_type)
        
        # 策略6：关键词组合
        elif keywords:
            task_type = "_".join(keywords[:3])
            method = "keywords"
            logger.debug("Extracted task type via keywords: %s", task_type)
        
        # 策略7：哈希降级
        else:
            task_type = self._generate_task_hash(task_lower)
            method = "hash"
            logger.debug("Extracted task type via hash: %s", task_type)
        
        # 规范化
        task_type = self._normalize_task_type(task_type, max_length)
        
        if include_details:
            return {
                "type": task_type,
                "method": method,
                "verb": verb_info,
                "object": object_info,
                "category": category,
                "domain": domain,
                "keywords": keywords,
                "hash": self._generate_task_hash(task_lower)
            }
        
        return task_type
    
    def _extract_verb(self, task: str) -> Optional[dict]:
        """
        从任务中提取动词
        
        Args:
            task: 任务描述（小写）
        
        Returns:
            动词信息字典或 None
        """
        # 先尝试中文模式
        for pattern, normalized in self._VERB_PATTERNS_ZH:
            match = re.search(pattern, task)
            if match:
                return {
                    "original": match.group(1),
                    "normalized": normalized,
                    "position": match.start(),
                    "language": "zh"
                }
        
        # 再尝试英文模式
        for pattern, normalized in self._VERB_PATTERNS_EN:
            match = re.search(pattern, task, re.IGNORECASE)
            if match:
                return {
                    "original": match.group(1),
                    "normalized": normalized,
                    "position": match.start(),
                    "language": "en"
                }
        
        return None
    
    def _extract_object(self, task: str) -> Optional[dict]:
        """
        从任务中提取对象
        
        Args:
            task: 任务描述（小写）
        
        Returns:
            对象信息字典或 None
        """
        # 先尝试中文模式
        for pattern, normalized in self._OBJECT_PATTERNS_ZH:
            match = re.search(pattern, task)
            if match:
                return {
                    "original": match.group(1),
                    "normalized": normalized,
                    "position": match.start(),
                    "language": "zh"
                }
        
        # 再尝试英文模式
        for pattern, normalized in self._OBJECT_PATTERNS_EN:
            match = re.search(pattern, task, re.IGNORECASE)
            if match:
                return {
                    "original": match.group(1),
                    "normalized": normalized,
                    "position": match.start(),
                    "language": "en"
                }
        
        return None
    
    def _normalize_task_type(self, task_type: str, max_length: int = 50) -> str:
        """
        规范化任务类型
        
        Args:
            task_type: 原始任务类型
            max_length: 最大长度
        
        Returns:
            规范化后的任务类型
        """
        if not task_type:
            return ""
        
        # 转换为小写
        task_type = task_type.lower()
        
        # 替换空格和连字符为下划线
        task_type = re.sub(r'[\s\-]+', '_', task_type)
        
        # 移除非字母数字下划线字符
        task_type = re.sub(r'[^a-z0-9_\u4e00-\u9fa5]', '', task_type)
        
        # 移除重复的下划线
        task_type = re.sub(r'_+', '_', task_type)
        
        # 移除首尾下划线
        task_type = task_type.strip('_')
        
        # 限制长度
        if len(task_type) > max_length:
            # 尝试在下划线处截断
            parts = task_type.split('_')
            result = parts[0]
            for part in parts[1:]:
                if len(result) + len(part) + 1 <= max_length:
                    result = f"{result}_{part}"
                else:
                    break
            task_type = result
        
        return task_type
    
    def _generate_task_hash(self, task: str, length: int = 8) -> str:
        """
        生成任务哈希标识符
        
        Args:
            task: 任务描述
            length: 哈希长度
        
        Returns:
            哈希字符串
        """
        import hashlib
        
        # 提取关键词用于哈希
        keywords = self._extract_keywords(task, max_keywords=5)
        key_string = "_".join(keywords) if keywords else task[:100]
        
        # 生成 MD5 哈希
        hash_obj = hashlib.md5(key_string.encode('utf-8'))
        return f"task_{hash_obj.hexdigest()[:length]}"
    
    def get_task_type_details(self, task: str) -> dict:
        """
        获取任务类型详细信息（用于调试和分析）
        
        Args:
            task: 任务描述
        
        Returns:
            详细的任务类型信息
        """
        return self._extract_task_type(task, include_details=True)
    
    def compare_task_types(self, task1: str, task2: str) -> dict:
        """
        比较两个任务的类型相似度
        
        Args:
            task1: 任务1
            task2: 任务2
        
        Returns:
            比较结果字典
        """
        type1 = self._extract_task_type(task1, include_details=True)
        type2 = self._extract_task_type(task2, include_details=True)
        
        # 计算各维度匹配
        matches = {
            "type_match": type1["type"] == type2["type"],
            "verb_match": (
                type1.get("verb", {}).get("normalized") == type2.get("verb", {}).get("normalized")
                if type1.get("verb") and type2.get("verb") else False
            ),
            "object_match": (
                type1.get("object", {}).get("normalized") == type2.get("object", {}).get("normalized")
                if type1.get("object") and type2.get("object") else False
            ),
            "category_match": type1.get("category") == type2.get("category"),
            "domain_match": type1.get("domain") == type2.get("domain"),
        }
        
        # 计算关键词重叠
        keywords1 = set(type1.get("keywords", []))
        keywords2 = set(type2.get("keywords", []))
        keyword_overlap = len(keywords1 & keywords2) / max(len(keywords1 | keywords2), 1)
        
        # 计算综合相似度
        similarity = (
            (1.0 if matches["type_match"] else 0.0) * 0.3 +
            (1.0 if matches["verb_match"] else 0.0) * 0.2 +
            (1.0 if matches["object_match"] else 0.0) * 0.2 +
            (1.0 if matches["category_match"] else 0.0) * 0.15 +
            (1.0 if matches["domain_match"] else 0.0) * 0.1 +
            keyword_overlap * 0.05
        )
        
        return {
            "task1_type": type1,
            "task2_type": type2,
            "matches": matches,
            "keyword_overlap": keyword_overlap,
            "similarity": similarity,
            "is_similar": similarity >= 0.5
        }
    
    def get_learned_structures(
        self,
        filter_category: Optional[str] = None,
        filter_domain: Optional[str] = None,
        search_query: Optional[str] = None,
        sort_by: str = "created_at",
        sort_order: str = "desc",
        limit: Optional[int] = None,
        offset: int = 0,
        include_stats: bool = False,
        include_metadata: bool = True
    ) -> dict:
        """
        获取学到的结构 - 生产级增强版
        
        特性：
        1. 支持按类别、领域过滤
        2. 支持搜索
        3. 支持排序
        4. 支持分页
        5. 支持统计信息
        
        Args:
            filter_category: 按任务类别过滤
            filter_domain: 按领域过滤
            search_query: 搜索查询（匹配结构名称、描述或任务类型）
            sort_by: 排序字段（created_at, confidence, name, module_count）
            sort_order: 排序顺序（asc, desc）
            limit: 最大返回数量
            offset: 偏移量（用于分页）
            include_stats: 是否包含统计信息
            include_metadata: 是否包含元数据
        
        Returns:
            包含结构列表和元数据的字典
        """
        # 收集所有结构
        all_structures = []
        
        for task_type, value in self._learned_structures.items():
            # 处理不同的存储格式
            if isinstance(value, dict):
                structure = value.get("structure")
                if structure and hasattr(structure, "to_dict"):
                    structure_dict = structure.to_dict()
                elif isinstance(structure, dict):
                    structure_dict = structure
                else:
                    structure_dict = value
                
                metadata = {
                    "confidence": value.get("confidence", 0.5),
                    "created_at": value.get("created_at", 0),
                    "execution_time": value.get("execution_time", 0),
                    "usage_count": value.get("usage_count", 0),
                }
            elif hasattr(value, "to_dict"):
                structure_dict = value.to_dict()
                metadata = {
                    "confidence": 0.5,
                    "created_at": 0,
                    "execution_time": 0,
                    "usage_count": 0,
                }
            else:
                continue
            
            # 提取任务类型信息
            task_category = self._categorize_task(task_type)
            task_domain = self._detect_domain(task_type)
            
            item = {
                "task_type": task_type,
                "structure": structure_dict,
                "category": task_category,
                "domain": task_domain,
                "module_count": len(structure_dict.get("execution_order", [])),
            }
            
            if include_metadata:
                item["metadata"] = metadata
            
            all_structures.append(item)
        
        # 应用过滤
        filtered = all_structures
        
        # 按类别过滤
        if filter_category:
            filtered = [s for s in filtered if s.get("category") == filter_category]
        
        # 按领域过滤
        if filter_domain:
            filtered = [s for s in filtered if s.get("domain") == filter_domain]
        
        # 搜索过滤
        if search_query:
            search_lower = search_query.lower()
            filtered = [
                s for s in filtered
                if (
                    search_lower in s.get("task_type", "").lower() or
                    search_lower in s.get("structure", {}).get("name", "").lower() or
                    search_lower in s.get("structure", {}).get("description", "").lower()
                )
            ]
        
        # 排序
        sort_key_map = {
            "created_at": lambda x: x.get("metadata", {}).get("created_at", 0),
            "confidence": lambda x: x.get("metadata", {}).get("confidence", 0),
            "name": lambda x: x.get("structure", {}).get("name", ""),
            "module_count": lambda x: x.get("module_count", 0),
            "task_type": lambda x: x.get("task_type", ""),
            "usage_count": lambda x: x.get("metadata", {}).get("usage_count", 0),
        }
        
        sort_key = sort_key_map.get(sort_by, sort_key_map["created_at"])
        reverse = sort_order.lower() == "desc"
        
        try:
            filtered.sort(key=sort_key, reverse=reverse)
        except Exception as e:
            logger.warning("Sort error: %s, using default order", e)
        
        # 分页
        total_count = len(filtered)
        
        if offset > 0:
            filtered = filtered[offset:]
        
        if limit is not None and limit > 0:
            filtered = filtered[:limit]
        
        # 构建结果
        result = {
            "structures": filtered,
            "total_count": total_count,
            "returned_count": len(filtered),
            "offset": offset,
            "limit": limit,
            "has_more": total_count > offset + len(filtered),
        }
        
        # 添加统计信息
        if include_stats:
            result["stats"] = self._calculate_structure_stats(all_structures)
        
        logger.debug(
            "Retrieved %d/%d structures (filter_category=%s, filter_domain=%s, search=%s)",
            len(filtered), total_count, filter_category, filter_domain, search_query
        )
        
        return result
    
    def _calculate_structure_stats(self, structures: list) -> dict:
        """
        计算结构统计信息
        
        Args:
            structures: 结构列表
        
        Returns:
            统计信息字典
        """
        if not structures:
            return {
                "total_count": 0,
                "by_category": {},
                "by_domain": {},
                "avg_confidence": 0,
                "avg_module_count": 0,
                "total_modules": 0,
            }
        
        # 按类别统计
        by_category = {}
        for s in structures:
            cat = s.get("category") or "unknown"
            by_category[cat] = by_category.get(cat, 0) + 1
        
        # 按领域统计
        by_domain = {}
        for s in structures:
            domain = s.get("domain") or "unknown"
            by_domain[domain] = by_domain.get(domain, 0) + 1
        
        # 计算平均值
        confidences = [
            s.get("metadata", {}).get("confidence", 0.5) 
            for s in structures 
            if s.get("metadata")
        ]
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        
        module_counts = [s.get("module_count", 0) for s in structures]
        avg_module_count = sum(module_counts) / len(module_counts) if module_counts else 0
        total_modules = sum(module_counts)
        
        # 按创建时间分布
        now = time.time()
        time_distribution = {
            "last_hour": 0,
            "last_day": 0,
            "last_week": 0,
            "older": 0,
        }
        
        for s in structures:
            created_at = s.get("metadata", {}).get("created_at", 0)
            if created_at > 0:
                age = now - created_at
                if age < 3600:
                    time_distribution["last_hour"] += 1
                elif age < 86400:
                    time_distribution["last_day"] += 1
                elif age < 604800:
                    time_distribution["last_week"] += 1
                else:
                    time_distribution["older"] += 1
        
        return {
            "total_count": len(structures),
            "by_category": by_category,
            "by_domain": by_domain,
            "avg_confidence": round(avg_confidence, 3),
            "avg_module_count": round(avg_module_count, 2),
            "total_modules": total_modules,
            "time_distribution": time_distribution,
        }
    
    def get_structure_by_task_type(self, task_type: str) -> Optional[dict]:
        """
        根据任务类型获取单个结构
        
        Args:
            task_type: 任务类型
        
        Returns:
            结构字典或 None
        """
        if not task_type:
            return None
        
        value = self._learned_structures.get(task_type)
        if not value:
            # 尝试模糊匹配
            for key in self._learned_structures.keys():
                if task_type.lower() in key.lower() or key.lower() in task_type.lower():
                    value = self._learned_structures[key]
                    logger.debug("Fuzzy matched task_type '%s' to '%s'", task_type, key)
                    break
        
        if not value:
            return None
        
        # 处理不同的存储格式
        if isinstance(value, dict):
            structure = value.get("structure")
            if structure and hasattr(structure, "to_dict"):
                structure_dict = structure.to_dict()
            elif isinstance(structure, dict):
                structure_dict = structure
            else:
                structure_dict = value
            
            return {
                "task_type": task_type,
                "structure": structure_dict,
                "metadata": {
                    "confidence": value.get("confidence", 0.5),
                    "created_at": value.get("created_at", 0),
                    "execution_time": value.get("execution_time", 0),
                    "usage_count": value.get("usage_count", 0),
                }
            }
        elif hasattr(value, "to_dict"):
            return {
                "task_type": task_type,
                "structure": value.to_dict(),
                "metadata": {}
            }
        
        return None
    
    def search_structures(
        self, 
        query: str, 
        max_results: int = 10,
        similarity_threshold: float = 0.3
    ) -> list[dict]:
        """
        搜索相似的结构
        
        Args:
            query: 搜索查询（可以是任务描述）
            max_results: 最大结果数量
            similarity_threshold: 相似度阈值
        
        Returns:
            匹配的结构列表（按相似度排序）
        """
        if not query:
            return []
        
        results = []
        query_lower = query.lower()
        query_keywords = set(self._extract_keywords(query_lower, max_keywords=10))
        query_category = self._categorize_task(query_lower)
        query_domain = self._detect_domain(query_lower)
        
        for task_type in self._learned_structures.keys():
            # 计算相似度
            similarity = 0.0
            
            # 1. 任务类型文本相似度
            if query_lower in task_type.lower() or task_type.lower() in query_lower:
                similarity += 0.4
            
            # 2. 关键词重叠
            type_keywords = set(self._extract_keywords(task_type.lower(), max_keywords=10))
            if query_keywords and type_keywords:
                keyword_overlap = len(query_keywords & type_keywords) / max(len(query_keywords | type_keywords), 1)
                similarity += keyword_overlap * 0.3
            
            # 3. 类别匹配
            type_category = self._categorize_task(task_type.lower())
            if query_category and type_category and query_category == type_category:
                similarity += 0.2
            
            # 4. 领域匹配
            type_domain = self._detect_domain(task_type.lower())
            if query_domain and type_domain and query_domain == type_domain:
                similarity += 0.1
            
            if similarity >= similarity_threshold:
                # 获取结构
                structure_info = self.get_structure_by_task_type(task_type)
                if structure_info:
                    structure_info["similarity"] = round(similarity, 3)
                    results.append(structure_info)
        
        # 按相似度排序
        results.sort(key=lambda x: x.get("similarity", 0), reverse=True)
        
        logger.debug("Found %d structures matching query '%s'", len(results), query[:30])
        
        return results[:max_results]
    
    def export_structures(
        self, 
        export_format: str = "dict",
        include_metadata: bool = True
    ) -> Any:
        """
        导出所有结构
        
        Args:
            export_format: 导出格式（dict, json, list）
            include_metadata: 是否包含元数据
        
        Returns:
            导出的数据
        """
        result = self.get_learned_structures(
            include_metadata=include_metadata,
            include_stats=True
        )
        
        if export_format == "json":
            return json.dumps(result, ensure_ascii=False, indent=2, default=str)
        elif export_format == "list":
            return result.get("structures", [])
        else:
            return result
    
    def get_structure_summary(self) -> dict:
        """
        获取结构摘要
        
        Returns:
            摘要信息字典
        """
        result = self.get_learned_structures(include_stats=True)
        stats = result.get("stats", {})
        
        # 获取最近使用的结构
        recent_structures = self.get_learned_structures(
            sort_by="created_at",
            sort_order="desc",
            limit=5,
            include_metadata=True
        ).get("structures", [])
        
        # 获取高置信度结构
        high_confidence = self.get_learned_structures(
            sort_by="confidence",
            sort_order="desc",
            limit=5,
            include_metadata=True
        ).get("structures", [])
        
        return {
            "total_structures": stats.get("total_count", 0),
            "total_modules": stats.get("total_modules", 0),
            "avg_confidence": stats.get("avg_confidence", 0),
            "avg_module_count": stats.get("avg_module_count", 0),
            "by_category": stats.get("by_category", {}),
            "by_domain": stats.get("by_domain", {}),
            "time_distribution": stats.get("time_distribution", {}),
            "recent_structures": [
                {
                    "task_type": s.get("task_type", ""),
                    "name": s.get("structure", {}).get("name", ""),
                    "confidence": s.get("metadata", {}).get("confidence", 0),
                }
                for s in recent_structures
            ],
            "high_confidence_structures": [
                {
                    "task_type": s.get("task_type", ""),
                    "name": s.get("structure", {}).get("name", ""),
                    "confidence": s.get("metadata", {}).get("confidence", 0),
                }
                for s in high_confidence
            ],
        }
    
    def clear_learned_structures(
        self,
        filter_category: Optional[str] = None,
        filter_domain: Optional[str] = None,
        older_than: Optional[float] = None,
        confirm: bool = False
    ) -> int:
        """
        清除学到的结构 - 生产级增强版
        
        支持条件删除和全部清除
        
        Args:
            filter_category: 只删除指定类别的结构
            filter_domain: 只删除指定领域的结构
            older_than: 只删除早于此时间戳的结构
            confirm: 是否确认删除（删除全部时需要确认）
        
        Returns:
            删除的结构数量
        """
        # 如果没有任何过滤条件，需要确认
        no_filter = not filter_category and not filter_domain and older_than is None
        
        if no_filter:
            if not confirm:
                logger.warning("Clear all structures requires confirm=True")
                return 0
            
            count = len(self._learned_structures)
            self._learned_structures.clear()
            logger.info("Cleared all %d learned structures", count)
            return count
        
        # 条件删除
        keys_to_delete = []
        
        for task_type, value in self._learned_structures.items():
            should_delete = False
            
            # 检查类别过滤
            if filter_category:
                type_category = self._categorize_task(task_type)
                if type_category == filter_category:
                    should_delete = True
                else:
                    continue  # 不匹配类别，跳过
            
            # 检查领域过滤
            if filter_domain:
                type_domain = self._detect_domain(task_type)
                if type_domain == filter_domain:
                    should_delete = True
                else:
                    continue  # 不匹配领域，跳过
            
            # 检查时间过滤
            if older_than is not None:
                created_at = 0
                if isinstance(value, dict):
                    created_at = value.get("created_at", 0)
                
                if created_at > 0 and created_at < older_than:
                    should_delete = True
                elif created_at == 0:
                    # 没有创建时间，假设很旧
                    should_delete = True
                else:
                    continue  # 不够旧，跳过
            
            # 如果有过滤条件但没有设置 should_delete，说明通过了所有过滤
            if filter_category or filter_domain or older_than is not None:
                if not should_delete:
                    should_delete = True
            
            if should_delete:
                keys_to_delete.append(task_type)
        
        # 执行删除
        for key in keys_to_delete:
            del self._learned_structures[key]
        
        logger.info(
            "Cleared %d learned structures (category=%s, domain=%s, older_than=%s)",
            len(keys_to_delete), filter_category, filter_domain, older_than
        )
        
        return len(keys_to_delete)
    
    async def load_structures_from_memory(
        self, 
        limit: int = 20,
        filter_category: Optional[str] = None,
        filter_domain: Optional[str] = None,
        min_confidence: float = 0.0,
        max_age_days: Optional[int] = None,
        validate: bool = True,
        overwrite_existing: bool = False,
        include_stats: bool = False
    ) -> dict:
        """
        从记忆系统加载已有结构 - 生产级增强版
        
        特性：
        1. 支持按类别、领域、置信度过滤
        2. 支持时间过滤
        3. 支持验证加载的结构
        4. 支持覆盖已有结构
        5. 监控和统计
        
        Args:
            limit: 最大加载数量
            filter_category: 只加载指定类别的结构
            filter_domain: 只加载指定领域的结构
            min_confidence: 最小置信度阈值
            max_age_days: 最大结构年龄（天）
            validate: 是否验证加载的结构
            overwrite_existing: 是否覆盖已有结构
            include_stats: 是否返回详细统计
        
        Returns:
            加载结果字典，包含加载数量和统计信息
        """
        start_time = time.time()
        
        result = {
            "loaded": 0,
            "skipped": 0,
            "invalid": 0,
            "errors": 0,
            "total_retrieved": 0,
            "duration_ms": 0,
        }
        
        if not self._memory:
            logger.warning("Memory system not available")
            result["error"] = "Memory system not available"
            return result
        
        # 开始监控
        span = None
        if self._monitoring:
            try:
                span = self._monitoring.tracer.start_span(
                    parent_span=None,
                    operation_name="self_discover.load_from_memory"
                )
            except Exception:
                pass
        
        try:
            # 计算时间过滤阈值
            max_age_timestamp = None
            if max_age_days is not None:
                max_age_timestamp = time.time() - (max_age_days * 86400)
            
            # 构建查询过滤器
            filters = {"type": "self_discover_structure"}
            
            # 从语义记忆中检索结构
            results = await self._memory.semantic.search(
                query="self_discover_structure reasoning",
                k=limit * 2,  # 获取更多以便过滤
                filters=filters
            )
            
            result["total_retrieved"] = len(results)
            
            # 统计信息
            stats: dict = {}
            if include_stats:
                stats = {
                    "by_category": {},
                    "by_domain": {},
                    "confidence_distribution": {"low": 0, "medium": 0, "high": 0},
                    "validation_issues": [],
                }
            
            loaded_count = 0
            
            for item in results:
                if loaded_count >= limit:
                    break
                
                try:
                    # 解析内容
                    content = item.content
                    if not isinstance(content, dict):
                        result["invalid"] += 1
                        continue
                    
                    task_type = content.get("task_type")
                    if not task_type:
                        result["invalid"] += 1
                        continue
                    
                    structure_data = content.get("reasoning_structure", {})
                    if not structure_data:
                        result["invalid"] += 1
                        continue
                    
                    # 提取元数据
                    metadata = content.get("metadata", {})
                    confidence = metadata.get("confidence", content.get("confidence", 0.5))
                    created_at = metadata.get("created_at", content.get("created_at", 0))
                    
                    # 置信度过滤
                    if confidence < min_confidence:
                        result["skipped"] += 1
                        if include_stats:
                            stats["confidence_distribution"]["low"] += 1
                        continue
                    
                    # 时间过滤
                    if max_age_timestamp and created_at > 0 and created_at < max_age_timestamp:
                        result["skipped"] += 1
                        continue
                    
                    # 类别过滤
                    task_category = self._categorize_task(task_type)
                    if filter_category and task_category != filter_category:
                        result["skipped"] += 1
                        continue
                    
                    # 领域过滤
                    task_domain = self._detect_domain(task_type)
                    if filter_domain and task_domain != filter_domain:
                        result["skipped"] += 1
                        continue
                    
                    # 检查是否已存在
                    if task_type in self._learned_structures and not overwrite_existing:
                        result["skipped"] += 1
                        continue
                    
                    # 验证结构
                    if validate:
                        validation_result = self.validate_structure(structure_data)
                        if not validation_result.get("is_valid", False):
                            result["invalid"] += 1
                            issues = validation_result.get("errors", []) + validation_result.get("warnings", [])
                            if include_stats:
                                stats["validation_issues"].extend(issues[:3])
                            logger.debug("Invalid structure for %s: %s", task_type, issues)
                            continue
                    
                    # 重建 ReasoningStructure 对象
                    modules = self._rebuild_modules(structure_data.get("modules", []))
                    
                    learned = ReasoningStructure(
                        name=structure_data.get("name", f"Structure for {task_type}"),
                        description=structure_data.get("description", ""),
                        modules=modules,
                        execution_order=structure_data.get("execution_order", []),
                        composition_rules=structure_data.get("composition_rules", [])
                    )
                    
                    # 存储到本地缓存（带元数据）
                    self._learned_structures[task_type] = {
                        "structure": learned,
                        "confidence": confidence,
                        "created_at": created_at,
                        "loaded_at": time.time(),
                        "source": "memory",
                        "execution_time": metadata.get("execution_time", 0),
                        "usage_count": 0,
                    }
                    
                    loaded_count += 1
                    result["loaded"] += 1
                    
                    # 更新统计
                    if include_stats:
                        cat = task_category or "unknown"
                        stats["by_category"][cat] = stats["by_category"].get(cat, 0) + 1
                        
                        dom = task_domain or "unknown"
                        stats["by_domain"][dom] = stats["by_domain"].get(dom, 0) + 1
                        
                        if confidence >= 0.8:
                            stats["confidence_distribution"]["high"] += 1
                        elif confidence >= 0.5:
                            stats["confidence_distribution"]["medium"] += 1
                        else:
                            stats["confidence_distribution"]["low"] += 1
                    
                    logger.debug("Loaded structure for task type: %s (confidence=%.2f)", task_type, confidence)
                    
                except Exception as e:
                    result["errors"] += 1
                    logger.warning("Error loading structure: %s", e)
            
            # 计算耗时
            result["duration_ms"] = int((time.time() - start_time) * 1000)
            
            # 添加统计
            if include_stats and stats:
                result["stats"] = stats
            
            # 监控记录
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_memory_load_total",
                        labels={"status": "success"}
                    )
                    await self._monitoring.metrics.histogram_observe(
                        "self_discover_memory_load_duration",
                        result["duration_ms"] / 1000
                    )
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_memory_load_structures",
                        value=result["loaded"]
                    )
                except Exception:
                    pass
            
            logger.info(
                "Loaded %d structures from memory (retrieved=%d, skipped=%d, invalid=%d, errors=%d) in %dms",
                result["loaded"], result["total_retrieved"], result["skipped"], 
                result["invalid"], result["errors"], result["duration_ms"]
            )
            
        except Exception as e:
            result["error"] = str(e)
            result["errors"] += 1
            logger.warning("Failed to load structures from memory: %s", e)
            
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_memory_load_total",
                        labels={"status": "error"}
                    )
                except Exception:
                    pass
        
        finally:
            if span:
                try:
                    span.finish()
                except Exception:
                    pass
        
        return result
    
    def _rebuild_modules(self, modules_data: list) -> list:
        """
        从数据重建模块列表
        
        Args:
            modules_data: 模块数据列表
        
        Returns:
            DiscoveredCapability 对象列表
        """
        modules = []
        for m in modules_data:
            if not isinstance(m, dict):
                continue
            
            try:
                module = DiscoveredCapability(
                    module_id=m.get("module_id", m.get("id", "")),
                    name=m.get("name", ""),
                    description=m.get("description", ""),
                    adapted_prompt=m.get("adapted_prompt", m.get("prompt", "")),
                    relevance_score=float(m.get("relevance_score", m.get("score", 0.0)))
                )
                modules.append(module)
            except Exception as e:
                logger.debug("Error rebuilding module: %s", e)
        
        return modules
    
    async def sync_structures_to_memory(
        self,
        min_confidence: float = 0.6,
        overwrite: bool = False
    ) -> dict:
        """
        将本地学习的结构同步到记忆系统
        
        Args:
            min_confidence: 只同步置信度高于此阈值的结构
            overwrite: 是否覆盖已有结构
        
        Returns:
            同步结果字典
        """
        result = {
            "synced": 0,
            "skipped": 0,
            "errors": 0,
        }
        
        if not self._memory:
            result["error"] = "Memory system not available"
            return result
        
        for task_type, value in self._learned_structures.items():
            try:
                # 获取结构和元数据
                if isinstance(value, dict):
                    structure = value.get("structure")
                    confidence = value.get("confidence", 0.5)
                    source = value.get("source", "local")
                else:
                    structure = value
                    confidence = 0.5
                    source = "local"
                
                # 跳过从记忆加载的结构（除非要覆盖）
                if source == "memory" and not overwrite:
                    result["skipped"] += 1
                    continue
                
                # 置信度过滤
                if confidence < min_confidence:
                    result["skipped"] += 1
                    continue
                
                # 转换为字典
                if hasattr(structure, "to_dict"):
                    structure_dict = structure.to_dict()
                elif isinstance(structure, dict):
                    structure_dict = structure
                else:
                    result["skipped"] += 1
                    continue
                
                # 存储到记忆系统
                memory_content = {
                    "type": "self_discover_structure",
                    "task_type": task_type,
                    "reasoning_structure": structure_dict,
                    "metadata": {
                        "confidence": confidence,
                        "created_at": value.get("created_at", time.time()) if isinstance(value, dict) else time.time(),
                        "execution_time": value.get("execution_time", 0) if isinstance(value, dict) else 0,
                    }
                }
                
                await self._memory.semantic.store(
                    content=memory_content,
                    metadata={
                        "type": "self_discover_structure",
                        "task_type": task_type,
                    },
                    importance=confidence
                )
                
                result["synced"] += 1
                logger.debug("Synced structure for %s to memory", task_type)
                
            except Exception as e:
                result["errors"] += 1
                logger.warning("Error syncing structure %s: %s", task_type, e)
        
        logger.info("Synced %d structures to memory (skipped=%d, errors=%d)", 
                   result["synced"], result["skipped"], result["errors"])
        
        return result
    
    async def refresh_structures(
        self,
        max_age_hours: int = 24
    ) -> dict:
        """
        刷新结构缓存
        
        1. 清除过期的本地缓存
        2. 从记忆系统加载新结构
        
        Args:
            max_age_hours: 最大缓存年龄（小时）
        
        Returns:
            刷新结果字典
        """
        result = {
            "cleared": 0,
            "loaded": 0,
        }
        
        # 清除过期缓存
        cutoff = time.time() - (max_age_hours * 3600)
        keys_to_remove = []
        
        for task_type, value in self._learned_structures.items():
            if isinstance(value, dict):
                loaded_at = value.get("loaded_at", 0)
                if loaded_at > 0 and loaded_at < cutoff:
                    keys_to_remove.append(task_type)
        
        for key in keys_to_remove:
            del self._learned_structures[key]
        
        result["cleared"] = len(keys_to_remove)
        
        # 重新加载
        load_result = await self.load_structures_from_memory(
            limit=50,
            min_confidence=0.5,
            validate=True
        )
        
        result["loaded"] = load_result.get("loaded", 0)
        
        logger.info("Refreshed structures: cleared=%d, loaded=%d", 
                   result["cleared"], result["loaded"])
        
        return result
    
    def validate_structure(
        self, 
        structure: dict,
        strict: bool = False,
        include_suggestions: bool = False,
        include_score: bool = False
    ) -> dict:
        """
        验证推理结构的完整性 - 生产级增强版
        
        验证维度：
        1. 必需字段完整性
        2. 字段类型和格式
        3. 模块存在性和有效性
        4. 执行顺序合理性
        5. 组合规则有效性
        6. 依赖关系检查
        7. 数据流验证
        
        Args:
            structure: 推理结构字典
            strict: 严格模式（警告也算失败）
            include_suggestions: 是否包含改进建议
            include_score: 是否计算质量评分
        
        Returns:
            验证结果字典，包含：
            - is_valid: 是否有效
            - errors: 错误列表（严重问题）
            - warnings: 警告列表（非严重问题）
            - suggestions: 改进建议（可选）
            - score: 质量评分（可选）
        """
        errors: list[str] = []
        warnings: list[str] = []
        suggestions: list[str] = []
        
        # 空结构检查
        if not structure:
            return {
                "is_valid": False,
                "errors": ["Structure is empty or None"],
                "warnings": [],
                "suggestions": ["Provide a valid structure dictionary"],
                "score": 0.0
            }
        
        if not isinstance(structure, dict):
            return {
                "is_valid": False,
                "errors": [f"Structure must be a dict, got {type(structure).__name__}"],
                "warnings": [],
                "suggestions": ["Provide a valid structure dictionary"],
                "score": 0.0
            }
        
        # 1. 必需字段检查
        required_fields = {
            "name": str,
            "execution_order": list,
        }
        
        optional_fields = {
            "description": str,
            "modules": list,
            "composition_rules": list,
            "data_flow": dict,
            "checkpoints": list,
        }
        
        for field_name, expected_type in required_fields.items():
            if field_name not in structure:
                errors.append(f"Missing required field: '{field_name}'")
            elif not isinstance(structure[field_name], expected_type):
                errors.append(
                    f"Field '{field_name}' must be {expected_type.__name__}, "
                    f"got {type(structure[field_name]).__name__}"
                )
        
        # 2. 可选字段类型检查
        for field_name, expected_type in optional_fields.items():
            if field_name in structure:
                if not isinstance(structure[field_name], expected_type):
                    warnings.append(
                        f"Field '{field_name}' should be {expected_type.__name__}, "
                        f"got {type(structure[field_name]).__name__}"
                    )
        
        # 3. 名称验证
        name = structure.get("name", "")
        if name:
            if len(name) < 2:
                warnings.append("Structure name is too short (< 2 characters)")
            elif len(name) > 100:
                warnings.append("Structure name is too long (> 100 characters)")
            
            # 检查名称格式
            if not re.match(r'^[\w\s\u4e00-\u9fa5\-_]+$', name):
                warnings.append("Structure name contains invalid characters")
        
        # 4. 描述验证
        description = structure.get("description", "")
        if not description:
            warnings.append("Structure has no description")
            if include_suggestions:
                suggestions.append("Add a meaningful description for better documentation")
        elif len(description) < 10:
            warnings.append("Structure description is too brief")
        
        # 5. 执行顺序验证
        execution_order = structure.get("execution_order", [])
        if not execution_order:
            errors.append("Execution order is empty")
        else:
            # 检查是否为列表
            if not isinstance(execution_order, list):
                errors.append("Execution order must be a list")
            else:
                # 检查是否有重复
                if len(execution_order) != len(set(execution_order)):
                    duplicates = [x for x in execution_order if execution_order.count(x) > 1]
                    warnings.append(f"Duplicate modules in execution order: {set(duplicates)}")
                
                # 检查模块是否存在
                unknown_modules = []
                valid_modules = []
                for module_id in execution_order:
                    if not isinstance(module_id, str):
                        errors.append(f"Module ID must be string, got {type(module_id).__name__}")
                        continue
                    
                    if module_id not in self.reasoning_modules:
                        unknown_modules.append(module_id)
                    else:
                        valid_modules.append(module_id)
                
                if unknown_modules:
                    # 尝试模糊匹配
                    for unknown in unknown_modules:
                        matched = self._fuzzy_match_module(unknown)
                        if matched:
                            warnings.append(
                                f"Unknown module '{unknown}', did you mean '{matched}'?"
                            )
                        else:
                            errors.append(f"Unknown module in execution order: '{unknown}'")
                
                # 检查执行顺序长度
                if len(execution_order) > 10:
                    warnings.append(
                        f"Execution order has many steps ({len(execution_order)}), "
                        "consider simplifying"
                    )
                
                # 检查模块覆盖率
                if valid_modules and include_suggestions:
                    all_categories = set()
                    for module_id in valid_modules:
                        module = self.reasoning_modules.get(module_id, {})
                        if isinstance(module, dict):
                            cat = module.get("category", "")
                            if cat:
                                all_categories.add(cat)
                    
                    if len(all_categories) < 2:
                        suggestions.append(
                            "Consider using modules from different categories for better coverage"
                        )
        
        # 6. 模块数据验证
        modules = structure.get("modules", [])
        if modules:
            module_errors, module_warnings = self._validate_modules_data(modules)
            errors.extend(module_errors)
            warnings.extend(module_warnings)
        
        # 7. 组合规则验证
        rules = structure.get("composition_rules", [])
        if not rules:
            warnings.append("No composition rules defined")
            if include_suggestions:
                suggestions.append("Add composition rules to guide module interactions")
        else:
            rule_errors, rule_warnings = self._validate_composition_rules(rules)
            errors.extend(rule_errors)
            warnings.extend(rule_warnings)
        
        # 8. 数据流验证
        data_flow = structure.get("data_flow", {})
        if data_flow:
            flow_errors, flow_warnings = self._validate_data_flow(data_flow, execution_order)
            errors.extend(flow_errors)
            warnings.extend(flow_warnings)
        
        # 9. 检查点验证
        checkpoints = structure.get("checkpoints", [])
        if checkpoints:
            for i, cp in enumerate(checkpoints):
                if not isinstance(cp, dict):
                    warnings.append(f"Checkpoint {i} should be a dict")
                elif "name" not in cp:
                    warnings.append(f"Checkpoint {i} missing 'name' field")
        
        # 计算质量评分
        score = 0.0
        if include_score:
            score = self._calculate_structure_quality_score(
                structure, errors, warnings
            )
        
        # 生成建议
        if include_suggestions:
            suggestions.extend(self._generate_structure_suggestions(structure, errors, warnings))
        
        # 确定最终有效性
        is_valid = len(errors) == 0
        if strict:
            is_valid = is_valid and len(warnings) == 0
        
        result = {
            "is_valid": is_valid,
            "errors": errors,
            "warnings": warnings,
        }
        
        if include_suggestions:
            result["suggestions"] = suggestions
        
        if include_score:
            result["score"] = score
        
        # 日志记录
        if errors:
            logger.debug("Structure validation failed with %d errors: %s", len(errors), errors[:3])
        elif warnings:
            logger.debug("Structure validation passed with %d warnings", len(warnings))
        
        return result
    
    def _validate_modules_data(self, modules: list) -> tuple[list[str], list[str]]:
        """
        验证模块数据
        
        Args:
            modules: 模块列表
        
        Returns:
            (错误列表, 警告列表)
        """
        errors = []
        warnings = []
        
        if not isinstance(modules, list):
            errors.append("Modules must be a list")
            return errors, warnings
        
        module_ids = set()
        
        for i, module in enumerate(modules):
            prefix = f"Module[{i}]"
            
            if not isinstance(module, dict):
                errors.append(f"{prefix}: must be a dict")
                continue
            
            # 检查必需字段
            module_id = module.get("module_id") or module.get("id", "")
            if not module_id:
                errors.append(f"{prefix}: missing module_id")
            elif module_id in module_ids:
                warnings.append(f"{prefix}: duplicate module_id '{module_id}'")
            else:
                module_ids.add(module_id)
            
            # 检查名称
            name = module.get("name", "")
            if not name:
                warnings.append(f"{prefix}: missing name")
            
            # 检查适配提示
            adapted_prompt = module.get("adapted_prompt") or module.get("prompt", "")
            if not adapted_prompt:
                warnings.append(f"{prefix}: missing adapted_prompt")
            elif len(adapted_prompt) < 10:
                warnings.append(f"{prefix}: adapted_prompt is too short")
            
            # 检查相关性分数
            relevance_score = module.get("relevance_score") or module.get("score", 0)
            try:
                relevance_score = float(relevance_score)
                if not 0.0 <= relevance_score <= 1.0:
                    warnings.append(f"{prefix}: relevance_score should be 0.0-1.0")
            except (ValueError, TypeError):
                warnings.append(f"{prefix}: invalid relevance_score format")
        
        return errors, warnings
    
    def _validate_composition_rules(self, rules: list) -> tuple[list[str], list[str]]:
        """
        验证组合规则
        
        Args:
            rules: 规则列表
        
        Returns:
            (错误列表, 警告列表)
        """
        errors = []
        warnings = []
        
        if not isinstance(rules, list):
            errors.append("Composition rules must be a list")
            return errors, warnings
        
        for i, rule in enumerate(rules):
            prefix = f"Rule[{i}]"
            
            if isinstance(rule, str):
                # 字符串规则
                if len(rule) < 5:
                    warnings.append(f"{prefix}: rule text is too short")
                elif len(rule) > 500:
                    warnings.append(f"{prefix}: rule text is too long")
            elif isinstance(rule, dict):
                # 字典规则
                if "condition" not in rule and "action" not in rule and "rule" not in rule:
                    warnings.append(f"{prefix}: dict rule should have 'condition', 'action', or 'rule'")
            else:
                warnings.append(f"{prefix}: invalid rule type {type(rule).__name__}")
        
        # 检查规则数量
        if len(rules) > 20:
            warnings.append(f"Too many composition rules ({len(rules)}), consider simplifying")
        
        return errors, warnings
    
    def _validate_data_flow(
        self, 
        data_flow: dict, 
        execution_order: list
    ) -> tuple[list[str], list[str]]:
        """
        验证数据流定义
        
        Args:
            data_flow: 数据流字典
            execution_order: 执行顺序
        
        Returns:
            (错误列表, 警告列表)
        """
        errors = []
        warnings = []
        
        if not isinstance(data_flow, dict):
            errors.append("Data flow must be a dict")
            return errors, warnings
        
        execution_set = set(execution_order) if execution_order else set()
        
        for source, targets in data_flow.items():
            # 检查源模块
            if source not in execution_set and source != "input":
                warnings.append(f"Data flow source '{source}' not in execution order")
            
            # 检查目标模块
            if isinstance(targets, list):
                for target in targets:
                    if target not in execution_set and target != "output":
                        warnings.append(f"Data flow target '{target}' not in execution order")
            elif isinstance(targets, str):
                if targets not in execution_set and targets != "output":
                    warnings.append(f"Data flow target '{targets}' not in execution order")
            else:
                warnings.append(f"Data flow targets for '{source}' should be list or string")
        
        # 检查是否有循环依赖
        if self._has_circular_dependency(data_flow, execution_order):
            errors.append("Circular dependency detected in data flow")
        
        return errors, warnings
    
    def _has_circular_dependency(self, data_flow: dict, execution_order: list) -> bool:
        """
        检查是否存在循环依赖
        
        Args:
            data_flow: 数据流字典
            execution_order: 执行顺序
        
        Returns:
            是否存在循环依赖
        """
        if not data_flow or not execution_order:
            return False
        
        # 构建依赖图
        graph: dict[str, set] = {module: set() for module in execution_order}
        
        for source, targets in data_flow.items():
            if source not in graph:
                continue
            
            if isinstance(targets, list):
                for target in targets:
                    if target in graph:
                        graph[target].add(source)  # target 依赖 source
            elif isinstance(targets, str) and targets in graph:
                graph[targets].add(source)
        
        # DFS 检测环
        visited = set()
        rec_stack = set()
        
        def dfs(node: str) -> bool:
            visited.add(node)
            rec_stack.add(node)
            
            for neighbor in graph.get(node, set()):
                if neighbor not in visited:
                    if dfs(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True
            
            rec_stack.remove(node)
            return False
        
        for node in execution_order:
            if node not in visited:
                if dfs(node):
                    return True
        
        return False
    
    def _calculate_structure_quality_score(
        self, 
        structure: dict, 
        errors: list, 
        warnings: list
    ) -> float:
        """
        计算结构质量评分
        
        Args:
            structure: 结构字典
            errors: 错误列表
            warnings: 警告列表
        
        Returns:
            质量评分 (0.0-1.0)
        """
        score = 1.0
        
        # 错误扣分（每个错误扣0.2）
        score -= len(errors) * 0.2
        
        # 警告扣分（每个警告扣0.05）
        score -= len(warnings) * 0.05
        
        # 完整性加分
        if structure.get("name"):
            score += 0.05
        if structure.get("description"):
            score += 0.05
        if structure.get("modules"):
            score += 0.05
        if structure.get("composition_rules"):
            score += 0.05
        if structure.get("data_flow"):
            score += 0.03
        if structure.get("checkpoints"):
            score += 0.02
        
        # 执行顺序质量
        execution_order = structure.get("execution_order", [])
        if execution_order:
            # 有效模块比例
            valid_count = sum(1 for m in execution_order if m in self.reasoning_modules)
            if len(execution_order) > 0:
                valid_ratio = valid_count / len(execution_order)
                score += valid_ratio * 0.1
            
            # 模块数量合理性
            if 2 <= len(execution_order) <= 7:
                score += 0.05  # 适中的长度
        
        # 组合规则质量
        rules = structure.get("composition_rules", [])
        if rules:
            # 规则数量合理性
            if 1 <= len(rules) <= 10:
                score += 0.03
        
        # 确保评分在 0-1 范围内
        return max(0.0, min(1.0, score))
    
    def _generate_structure_suggestions(
        self, 
        structure: dict, 
        errors: list, 
        warnings: list
    ) -> list[str]:
        """
        生成改进建议
        
        Args:
            structure: 结构字典
            errors: 错误列表
            warnings: 警告列表
        
        Returns:
            建议列表
        """
        suggestions = []
        
        # 基于错误生成建议
        for error in errors:
            if "Missing required field" in error:
                field = error.split("'")[1] if "'" in error else ""
                suggestions.append(f"Add the required field '{field}' to the structure")
            elif "Unknown module" in error:
                suggestions.append("Check module IDs against available reasoning modules")
            elif "Circular dependency" in error:
                suggestions.append("Reorganize data flow to remove circular dependencies")
        
        # 基于警告生成建议
        for warning in warnings:
            if "no description" in warning.lower():
                suggestions.append("Add a clear description explaining the structure's purpose")
            elif "too short" in warning.lower():
                suggestions.append("Provide more detailed content for better clarity")
            elif "too many" in warning.lower():
                suggestions.append("Consider simplifying by removing less important elements")
        
        # 基于结构分析生成建议
        execution_order = structure.get("execution_order", [])
        if execution_order:
            # 建议添加特定类型的模块
            has_analysis = any("分析" in (self.reasoning_modules.get(m, {}).get("name", "") if isinstance(self.reasoning_modules.get(m), dict) else str(m)) for m in execution_order)
            has_summary = any("总结" in (self.reasoning_modules.get(m, {}).get("name", "") if isinstance(self.reasoning_modules.get(m), dict) else str(m)) for m in execution_order)
            
            if not has_analysis and len(execution_order) > 1:
                suggestions.append("Consider adding an analysis module for deeper understanding")
            if not has_summary and len(execution_order) > 2:
                suggestions.append("Consider adding a summary module to synthesize results")
        
        # 去重
        return list(dict.fromkeys(suggestions))
    
    def validate_structure_quick(self, structure: dict) -> tuple[bool, list[str]]:
        """
        快速验证结构（兼容旧接口）
        
        Args:
            structure: 推理结构字典
        
        Returns:
            (是否有效, 问题列表)
        """
        result = self.validate_structure(structure, strict=False)
        all_issues = result.get("errors", []) + result.get("warnings", [])
        return result.get("is_valid", False), all_issues
    
    def validate_structure_strict(self, structure: dict) -> dict:
        """
        严格验证结构
        
        Args:
            structure: 推理结构字典
        
        Returns:
            完整验证结果
        """
        return self.validate_structure(
            structure, 
            strict=True, 
            include_suggestions=True, 
            include_score=True
        )
    
    async def evaluate_structure_effectiveness(
        self,
        structure: dict,
        task: str,
        output: str,
        expected_output: Optional[str] = None,
        evaluation_criteria: Optional[list[str]] = None,
        include_metrics: bool = True,
        include_llm_eval: bool = True,
        use_cache: bool = True,
        timeout: Optional[float] = None
    ) -> dict:
        """
        评估结构的有效性 - 生产级增强版
        
        评估维度：
        1. 任务完成度（是否解决了问题）
        2. 输出质量（清晰度、完整性、准确性）
        3. 结构效率（模块利用率、执行效率）
        4. 推理质量（逻辑性、连贯性）
        
        Args:
            structure: 推理结构
            task: 原始任务
            output: 执行输出
            expected_output: 预期输出（可选，用于对比评估）
            evaluation_criteria: 自定义评估标准
            include_metrics: 是否包含自动计算的指标
            include_llm_eval: 是否使用LLM评估
            use_cache: 是否使用缓存
            timeout: 超时时间
        
        Returns:
            评估结果字典
        """
        start_time = time.time()
        eval_timeout = timeout or self.node_timeout
        
        # 初始化结果
        result = {
            "overall_score": 0.0,
            "dimensions": {},
            "metrics": {},
            "feedback": "",
            "strengths": [],
            "weaknesses": [],
            "suggestions": [],
            "confidence": 0.0,
            "evaluation_method": [],
            "duration_ms": 0,
        }
        
        # 输入验证
        if not structure:
            result["feedback"] = "Structure is empty"
            result["evaluation_method"].append("validation_failed")
            return result
        
        if not task:
            result["feedback"] = "Task is empty"
            result["evaluation_method"].append("validation_failed")
            return result
        
        if not output:
            result["feedback"] = "Output is empty"
            result["overall_score"] = 0.1
            result["evaluation_method"].append("empty_output")
            return result
        
        # 开始监控
        span = None
        if self._monitoring:
            try:
                span = self._monitoring.tracer.start_span(
                    parent_span=None,
                    operation_name="self_discover.evaluate_effectiveness"
                )
            except Exception:
                pass
        
        try:
            # 检查缓存
            cache_key = self._generate_eval_cache_key(structure, task, output)
            if use_cache and cache_key in self._eval_cache:
                cached = self._eval_cache[cache_key]
                cached["from_cache"] = True
                logger.debug("Evaluation result from cache")
                return cached
            
            # 1. 计算自动指标
            if include_metrics:
                metrics = self._calculate_evaluation_metrics(structure, task, output)
                result["metrics"] = metrics
                result["evaluation_method"].append("automated_metrics")
            
            # 2. 结构验证评分
            structure_validation = self.validate_structure(structure, include_score=True)
            structure_score = structure_validation.get("score", 0.5)
            result["dimensions"]["structure_quality"] = {
                "score": structure_score,
                "is_valid": structure_validation.get("is_valid", False),
                "issues_count": len(structure_validation.get("errors", [])) + len(structure_validation.get("warnings", []))
            }
            
            # 3. 输出质量评估
            output_quality = self._evaluate_output_quality(output, task, expected_output)
            result["dimensions"]["output_quality"] = output_quality
            
            # 4. 模块利用率评估
            module_utilization = self._evaluate_module_utilization(structure, output)
            result["dimensions"]["module_utilization"] = module_utilization
            
            # 5. LLM 深度评估
            llm_eval_result = None
            if include_llm_eval and self._llm_client:
                llm_eval_result = await self._llm_evaluate_structure(
                    structure, task, output, expected_output, 
                    evaluation_criteria, eval_timeout
                )
                if llm_eval_result:
                    result["dimensions"]["llm_evaluation"] = llm_eval_result
                    result["evaluation_method"].append("llm_evaluation")
                    
                    # 合并 LLM 评估的优缺点和建议
                    result["strengths"].extend(llm_eval_result.get("strengths", []))
                    result["weaknesses"].extend(llm_eval_result.get("weaknesses", []))
                    result["suggestions"].extend(llm_eval_result.get("suggestions", []))
            
            # 6. 计算综合评分
            result["overall_score"] = self._calculate_overall_score(result["dimensions"])
            
            # 7. 计算置信度
            result["confidence"] = self._calculate_evaluation_confidence(result)
            
            # 8. 生成综合反馈
            result["feedback"] = self._generate_evaluation_feedback(result)
            
            # 9. 基于预期输出的对比评估
            if expected_output:
                comparison = self._compare_with_expected(output, expected_output)
                result["dimensions"]["expected_comparison"] = comparison
                result["evaluation_method"].append("expected_comparison")
            
            # 去重
            result["strengths"] = list(dict.fromkeys(result["strengths"]))
            result["weaknesses"] = list(dict.fromkeys(result["weaknesses"]))
            result["suggestions"] = list(dict.fromkeys(result["suggestions"]))
            
            # 缓存结果
            if use_cache:
                self._eval_cache[cache_key] = result.copy()
            
            # 监控记录
            if self._monitoring:
                try:
                    await self._monitoring.metrics.histogram_observe(
                        "self_discover_evaluation_score",
                        result["overall_score"]
                    )
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_evaluations_total",
                        labels={"status": "success"}
                    )
                except Exception:
                    pass
            
            logger.debug(
                "Structure evaluation completed: score=%.2f, confidence=%.2f",
                result["overall_score"], result["confidence"]
            )
            
        except asyncio.TimeoutError:
            result["feedback"] = "Evaluation timed out"
            result["overall_score"] = 0.5
            result["evaluation_method"].append("timeout")
            logger.warning("Structure evaluation timed out")
            
        except Exception as e:
            result["feedback"] = f"Evaluation failed: {str(e)}"
            result["overall_score"] = 0.5
            result["evaluation_method"].append("error")
            logger.warning("Structure evaluation failed: %s", e)
            
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "self_discover_evaluations_total",
                        labels={"status": "error"}
                    )
                except Exception:
                    pass
        
        finally:
            result["duration_ms"] = int((time.time() - start_time) * 1000)
            if span:
                try:
                    span.finish()
                except Exception:
                    pass
        
        return result
    
    def _generate_eval_cache_key(self, structure: dict, task: str, output: str) -> str:
        """生成评估缓存键"""
        import hashlib
        
        key_parts = [
            structure.get("name", ""),
            str(structure.get("execution_order", [])),
            task[:200],
            output[:500]
        ]
        key_string = "|".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _calculate_evaluation_metrics(
        self, 
        structure: dict, 
        task: str, 
        output: str
    ) -> dict:
        """
        计算自动评估指标
        
        Args:
            structure: 推理结构
            task: 原始任务
            output: 执行输出
        
        Returns:
            指标字典
        """
        metrics = {}
        
        # 输出长度指标
        output_length = len(output)
        task_length = len(task)
        metrics["output_length"] = output_length
        metrics["task_length"] = task_length
        metrics["output_task_ratio"] = round(output_length / max(task_length, 1), 2)
        
        # 结构复杂度
        execution_order = structure.get("execution_order", [])
        metrics["module_count"] = len(execution_order)
        metrics["rule_count"] = len(structure.get("composition_rules", []))
        
        # 输出结构化程度
        metrics["has_sections"] = bool(re.search(r'#{1,3}\s+\w+', output))
        metrics["has_lists"] = bool(re.search(r'^\s*[-*\d]+[.)]\s+', output, re.MULTILINE))
        metrics["has_code_blocks"] = bool(re.search(r'```[\s\S]*?```', output))
        
        # 关键词覆盖
        task_keywords = set(self._extract_keywords(task, max_keywords=10))
        output_keywords = set(self._extract_keywords(output, max_keywords=20))
        if task_keywords:
            keyword_coverage = len(task_keywords & output_keywords) / len(task_keywords)
            metrics["keyword_coverage"] = round(keyword_coverage, 2)
        else:
            metrics["keyword_coverage"] = 0.5
        
        # 模块提及率
        module_mentions = 0
        for module_id in execution_order:
            module = self.reasoning_modules.get(module_id, {})
            if isinstance(module, dict):
                module_name = module.get("name", module_id)
            else:
                module_name = module_id
            
            if module_name.lower() in output.lower() or module_id.lower() in output.lower():
                module_mentions += 1
        
        if execution_order:
            metrics["module_mention_rate"] = round(module_mentions / len(execution_order), 2)
        else:
            metrics["module_mention_rate"] = 0.0
        
        # 段落和句子统计
        paragraphs = [p.strip() for p in output.split('\n\n') if p.strip()]
        metrics["paragraph_count"] = len(paragraphs)
        
        sentences = re.split(r'[.!?。！？]', output)
        metrics["sentence_count"] = len([s for s in sentences if s.strip()])
        
        return metrics
    
    def _evaluate_output_quality(
        self, 
        output: str, 
        task: str,
        expected_output: Optional[str] = None
    ) -> dict:
        """
        评估输出质量
        
        Args:
            output: 执行输出
            task: 原始任务
            expected_output: 预期输出
        
        Returns:
            质量评估结果
        """
        quality = {
            "score": 0.5,
            "completeness": 0.5,
            "clarity": 0.5,
            "relevance": 0.5,
        }
        
        output_len = len(output)
        
        # 完整性评估（考虑任务长度）
        task_len = len(task)
        expected_min_len = max(50, task_len // 2)  # 至少是任务长度的一半
        
        if output_len < expected_min_len // 2:
            quality["completeness"] = 0.2
        elif output_len < 200:
            quality["completeness"] = 0.5
        elif output_len < 1000:
            quality["completeness"] = 0.7
        else:
            quality["completeness"] = 0.9
        
        # 清晰度评估（基于结构化程度）
        clarity_score = 0.5
        if re.search(r'#{1,3}\s+', output):  # 有标题
            clarity_score += 0.1
        if re.search(r'^\s*[-*\d]+[.)]\s+', output, re.MULTILINE):  # 有列表
            clarity_score += 0.1
        if re.search(r'\n\n', output):  # 有段落分隔
            clarity_score += 0.1
        if len(output) / max(output.count('\n') + 1, 1) < 200:  # 行不太长
            clarity_score += 0.1
        
        quality["clarity"] = min(clarity_score, 1.0)
        
        # 相关性评估（基于关键词覆盖）
        task_keywords = set(self._extract_keywords(task, max_keywords=10))
        output_keywords = set(self._extract_keywords(output, max_keywords=20))
        
        if task_keywords:
            overlap = len(task_keywords & output_keywords)
            quality["relevance"] = min(overlap / len(task_keywords), 1.0)
        
        # 如果有预期输出，也考虑与预期输出的相似度
        if expected_output:
            expected_keywords = set(self._extract_keywords(expected_output, max_keywords=15))
            if expected_keywords:
                expected_overlap = len(output_keywords & expected_keywords)
                expected_relevance = expected_overlap / len(expected_keywords)
                # 加权平均
                quality["relevance"] = quality["relevance"] * 0.6 + expected_relevance * 0.4
                quality["expected_match"] = round(expected_relevance, 2)
        
        # 综合评分
        quality["score"] = round(
            quality["completeness"] * 0.3 +
            quality["clarity"] * 0.3 +
            quality["relevance"] * 0.4,
            2
        )
        
        return quality
    
    def _evaluate_module_utilization(self, structure: dict, output: str) -> dict:
        """
        评估模块利用率
        
        Args:
            structure: 推理结构
            output: 执行输出
        
        Returns:
            利用率评估结果
        """
        utilization = {
            "score": 0.5,
            "utilized_modules": [],
            "unused_modules": [],
            "utilization_rate": 0.0,
        }
        
        execution_order = structure.get("execution_order", [])
        if not execution_order:
            return utilization
        
        output_lower = output.lower()
        utilized = []
        unused = []
        
        for module_id in execution_order:
            module = self.reasoning_modules.get(module_id, {})
            if isinstance(module, dict):
                module_name = module.get("name", module_id)
                keywords = module.get("keywords", [])
            else:
                module_name = module_id
                keywords = []
            
            # 检查模块是否被使用（通过名称或关键词）
            is_utilized = (
                module_name.lower() in output_lower or
                module_id.lower() in output_lower or
                any(kw.lower() in output_lower for kw in keywords if kw)
            )
            
            if is_utilized:
                utilized.append(module_id)
            else:
                unused.append(module_id)
        
        utilization["utilized_modules"] = utilized
        utilization["unused_modules"] = unused
        
        if execution_order:
            utilization["utilization_rate"] = round(len(utilized) / len(execution_order), 2)
        
        # 计算评分
        utilization["score"] = utilization["utilization_rate"]
        
        return utilization
    
    async def _llm_evaluate_structure(
        self,
        structure: dict,
        task: str,
        output: str,
        expected_output: Optional[str],
        evaluation_criteria: Optional[list[str]],
        timeout: float
    ) -> Optional[dict]:
        """
        使用 LLM 进行深度评估
        
        Args:
            structure: 推理结构
            task: 原始任务
            output: 执行输出
            expected_output: 预期输出
            evaluation_criteria: 评估标准
            timeout: 超时时间
        
        Returns:
            LLM 评估结果
        """
        # 构建评估标准
        criteria_text = ""
        if evaluation_criteria:
            criteria_text = "\n## 评估标准\n" + "\n".join(f"- {c}" for c in evaluation_criteria)
        
        expected_text = ""
        if expected_output:
            expected_text = f"\n## 预期输出参考\n{expected_output[:500]}"
        
        # 构建模块信息
        modules_info = []
        for module_id in structure.get("execution_order", []):
            module = self.reasoning_modules.get(module_id, {})
            if isinstance(module, dict):
                modules_info.append(f"- {module_id}: {module.get('name', module_id)}")
            else:
                modules_info.append(f"- {module_id}")
        modules_text = "\n".join(modules_info) if modules_info else "无"
        
        eval_prompt = f"""你是一个专业的推理结构评估专家。请对以下推理结构的执行效果进行全面评估。

## 原始任务
{task[:800]}

## 推理结构
- 名称: {structure.get('name', '未命名')}
- 描述: {structure.get('description', '无描述')[:200]}
- 使用的模块:
{modules_text}
- 组合规则: {len(structure.get('composition_rules', []))} 条

## 执行输出
{output[:2000]}
{expected_text}
{criteria_text}

请从以下维度进行评估，并以严格的 JSON 格式返回结果：

1. **任务完成度** (task_completion): 输出是否完整解决了任务？
2. **推理质量** (reasoning_quality): 推理过程是否清晰、有逻辑？
3. **结构适配性** (structure_fit): 所选推理结构是否适合该任务？
4. **输出实用性** (output_usefulness): 输出结果是否实用、可操作？

返回格式：
```json
{{
    "task_completion": 0.0-1.0,
    "reasoning_quality": 0.0-1.0,
    "structure_fit": 0.0-1.0,
    "output_usefulness": 0.0-1.0,
    "overall_assessment": "综合评价（1-2句话）",
    "strengths": ["优点1", "优点2"],
    "weaknesses": ["不足1", "不足2"],
    "suggestions": ["改进建议1", "改进建议2"]
}}
```

请确保返回有效的 JSON 格式。"""

        try:
            # 创建评估器
            evaluator = AgentCore(
                config=AgentConfig(
                    name="structure_evaluator",
                    system_prompt="你是一个严谨的推理结构评估专家，擅长从多维度分析推理过程的质量。请客观评估并给出具体的分数和建议。"
                ),
                llm_client=self._llm_client
            )
            
            result = await asyncio.wait_for(
                evaluator.run(eval_prompt),
                timeout=timeout
            )
            
            # 解析评估结果
            output_text = result.get("output", "")
            
            # 尝试提取 JSON
            json_match = re.search(r'```json\s*([\s\S]*?)\s*```', output_text)
            if json_match:
                json_text = json_match.group(1)
            else:
                json_match = re.search(r'\{[\s\S]*\}', output_text)
                if json_match:
                    json_text = json_match.group()
                else:
                    logger.warning("No JSON found in LLM evaluation response")
                    return None
            
            eval_result = json.loads(json_text)
            
            # 验证和规范化结果
            normalized = self._normalize_llm_eval_result(eval_result)
            return normalized
            
        except asyncio.TimeoutError:
            logger.warning("LLM evaluation timed out")
            return None
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse LLM evaluation result: %s", e)
            return None
        except Exception as e:
            logger.warning("LLM evaluation failed: %s", e)
            return None
    
    def _normalize_llm_eval_result(self, eval_result: dict) -> dict:
        """
        规范化 LLM 评估结果
        
        Args:
            eval_result: 原始评估结果
        
        Returns:
            规范化后的结果
        """
        normalized = {
            "task_completion": 0.5,
            "reasoning_quality": 0.5,
            "structure_fit": 0.5,
            "output_usefulness": 0.5,
            "overall_assessment": "",
            "strengths": [],
            "weaknesses": [],
            "suggestions": [],
            "score": 0.5,
        }
        
        # 提取评分
        for key in ["task_completion", "reasoning_quality", "structure_fit", "output_usefulness"]:
            if key in eval_result:
                try:
                    value = float(eval_result[key])
                    normalized[key] = max(0.0, min(1.0, value))
                except (ValueError, TypeError):
                    pass
        
        # 计算综合评分
        normalized["score"] = round(
            normalized["task_completion"] * 0.3 +
            normalized["reasoning_quality"] * 0.25 +
            normalized["structure_fit"] * 0.2 +
            normalized["output_usefulness"] * 0.25,
            2
        )
        
        # 提取文本字段
        normalized["overall_assessment"] = str(eval_result.get("overall_assessment", ""))[:500]
        
        # 提取列表字段
        for key in ["strengths", "weaknesses", "suggestions"]:
            if key in eval_result and isinstance(eval_result[key], list):
                normalized[key] = [str(item)[:200] for item in eval_result[key][:5]]
        
        return normalized
    
    def _calculate_overall_score(self, dimensions: dict) -> float:
        """
        计算综合评分
        
        Args:
            dimensions: 各维度评分
        
        Returns:
            综合评分
        """
        weights = {
            "structure_quality": 0.15,
            "output_quality": 0.25,
            "module_utilization": 0.2,
            "llm_evaluation": 0.3,
            "expected_comparison": 0.1,
        }
        
        total_weight = 0.0
        weighted_sum = 0.0
        
        for dim_name, dim_data in dimensions.items():
            if isinstance(dim_data, dict) and "score" in dim_data:
                weight = weights.get(dim_name, 0.1)
                weighted_sum += dim_data["score"] * weight
                total_weight += weight
        
        if total_weight > 0:
            return round(weighted_sum / total_weight, 2)
        
        return 0.5
    
    def _calculate_evaluation_confidence(self, result: dict) -> float:
        """
        计算评估置信度
        
        Args:
            result: 评估结果
        
        Returns:
            置信度 (0.0-1.0)
        """
        confidence = 0.5
        
        # 基于评估方法数量
        methods = result.get("evaluation_method", [])
        if len(methods) >= 3:
            confidence += 0.2
        elif len(methods) >= 2:
            confidence += 0.1
        
        # 基于维度完整性
        dimensions = result.get("dimensions", {})
        if len(dimensions) >= 4:
            confidence += 0.15
        elif len(dimensions) >= 2:
            confidence += 0.08
        
        # 基于 LLM 评估是否成功
        if "llm_evaluation" in dimensions:
            confidence += 0.15
        
        # 基于预期对比是否存在
        if "expected_comparison" in dimensions:
            confidence += 0.1
        
        return min(confidence, 1.0)
    
    def _generate_evaluation_feedback(self, result: dict) -> str:
        """
        生成综合反馈
        
        Args:
            result: 评估结果
        
        Returns:
            反馈文本
        """
        score = result.get("overall_score", 0.5)
        dimensions = result.get("dimensions", {})
        
        # 评分等级
        if score >= 0.8:
            level = "优秀"
        elif score >= 0.6:
            level = "良好"
        elif score >= 0.4:
            level = "一般"
        else:
            level = "需要改进"
        
        feedback_parts = [f"结构执行效果{level}（评分: {score:.2f}）。"]
        
        # 添加各维度反馈
        if "output_quality" in dimensions:
            oq = dimensions["output_quality"]
            if oq.get("score", 0) < 0.5:
                feedback_parts.append("输出质量有待提高。")
        
        if "module_utilization" in dimensions:
            mu = dimensions["module_utilization"]
            unused = mu.get("unused_modules", [])
            if unused:
                feedback_parts.append(f"部分模块未被充分利用: {', '.join(unused[:3])}。")
        
        if "llm_evaluation" in dimensions:
            llm = dimensions["llm_evaluation"]
            if llm.get("overall_assessment"):
                feedback_parts.append(llm["overall_assessment"])
        
        return " ".join(feedback_parts)
    
    def _compare_with_expected(self, output: str, expected_output: str) -> dict:
        """
        与预期输出进行对比
        
        Args:
            output: 实际输出
            expected_output: 预期输出
        
        Returns:
            对比结果
        """
        comparison = {
            "score": 0.5,
            "similarity": 0.0,
            "keyword_match": 0.0,
            "length_ratio": 0.0,
        }
        
        # 长度比例
        output_len = len(output)
        expected_len = len(expected_output)
        if expected_len > 0:
            length_ratio = min(output_len / expected_len, expected_len / output_len)
            comparison["length_ratio"] = round(length_ratio, 2)
        
        # 关键词匹配
        output_keywords = set(self._extract_keywords(output, max_keywords=20))
        expected_keywords = set(self._extract_keywords(expected_output, max_keywords=20))
        
        if expected_keywords:
            keyword_match = len(output_keywords & expected_keywords) / len(expected_keywords)
            comparison["keyword_match"] = round(keyword_match, 2)
        
        # 简单文本相似度（Jaccard）
        output_words = set(output.lower().split())
        expected_words = set(expected_output.lower().split())
        if output_words or expected_words:
            jaccard = len(output_words & expected_words) / len(output_words | expected_words)
            comparison["similarity"] = round(jaccard, 2)
        
        # 综合评分
        comparison["score"] = round(
            comparison["length_ratio"] * 0.2 +
            comparison["keyword_match"] * 0.4 +
            comparison["similarity"] * 0.4,
            2
        )
        
        return comparison
    
    def clear_evaluation_cache(self) -> int:
        """
        清除评估缓存
        
        Returns:
            清除的缓存条目数
        """
        count = len(self._eval_cache)
        self._eval_cache.clear()
        logger.info("Cleared %d evaluation cache entries", count)
        return count
    
    async def batch_evaluate_structures(
        self,
        evaluations: list[dict],
        max_concurrent: int = 3
    ) -> list[dict]:
        """
        批量评估多个结构
        
        Args:
            evaluations: 评估任务列表，每个包含 structure, task, output
            max_concurrent: 最大并发数
        
        Returns:
            评估结果列表
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def evaluate_one(eval_item: dict) -> dict:
            async with semaphore:
                return await self.evaluate_structure_effectiveness(
                    structure=eval_item.get("structure", {}),
                    task=eval_item.get("task", ""),
                    output=eval_item.get("output", ""),
                    expected_output=eval_item.get("expected_output"),
                    include_llm_eval=eval_item.get("include_llm_eval", True)
                )
        
        tasks = [evaluate_one(item) for item in evaluations]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常
        processed = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed.append({
                    "overall_score": 0.0,
                    "error": str(result),
                    "index": i
                })
            else:
                result["index"] = i
                processed.append(result)
        
        return processed
    
    def add_custom_module(
        self,
        module_id: str,
        name: str,
        description: str,
        prompt: str,
        category: Optional[str] = None,
        keywords: Optional[list[str]] = None,
        examples: Optional[list[str]] = None,
        version: str = "1.0.0",
        author: Optional[str] = None,
        overwrite: bool = False,
        persist: bool = False,
        validate: bool = True
    ) -> dict:
        """
        添加自定义推理模块 - 生产级增强版
        
        特性：
        1. 完整的模块验证
        2. 支持分类和关键词
        3. 支持版本管理
        4. 支持持久化到记忆系统
        5. 监控集成
        
        Args:
            module_id: 模块ID（唯一标识符）
            name: 模块名称（显示名）
            description: 模块描述
            prompt: 模块提示词模板
            category: 模块类别（如 analysis, creation, problem_solving 等）
            keywords: 关键词列表（用于模块匹配）
            examples: 使用示例列表
            version: 版本号
            author: 作者
            overwrite: 如果模块已存在，是否覆盖
            persist: 是否持久化到记忆系统
            validate: 是否验证模块
        
        Returns:
            操作结果字典
        """
        result = {
            "success": False,
            "module_id": module_id,
            "action": "add",
            "message": "",
            "warnings": [],
        }
        
        # 1. 验证模块ID
        validation_result = self._validate_module_id(module_id)
        if not validation_result["valid"]:
            result["message"] = validation_result["error"]
            return result
        
        # 2. 检查是否已存在
        if module_id in self.reasoning_modules:
            if not overwrite:
                result["message"] = f"Module '{module_id}' already exists. Set overwrite=True to replace."
                result["action"] = "skipped"
                return result
            else:
                result["action"] = "overwrite"
                result["warnings"].append(f"Overwriting existing module '{module_id}'")
        
        # 3. 验证模块内容
        if validate:
            content_validation = self._validate_module_content(
                name=name,
                description=description,
                prompt=prompt,
                category=category,
                keywords=keywords
            )
            
            if content_validation["errors"]:
                result["message"] = f"Validation failed: {', '.join(content_validation['errors'])}"
                return result
            
            result["warnings"].extend(content_validation["warnings"])
        
        # 4. 规范化模块数据
        normalized_module = self._normalize_module_data(
            module_id=module_id,
            name=name,
            description=description,
            prompt=prompt,
            category=category,
            keywords=keywords,
            examples=examples,
            version=version,
            author=author
        )
        
        # 5. 添加到模块集合
        self.reasoning_modules[module_id] = normalized_module
        
        # 6. 持久化到记忆系统
        if persist and self._memory:
            try:
                persist_result = self._persist_module(module_id, normalized_module)
                if persist_result["success"]:
                    result["persisted"] = True
                else:
                    result["warnings"].append(f"Persistence failed: {persist_result.get('error', 'Unknown error')}")
            except Exception as e:
                result["warnings"].append(f"Persistence error: {str(e)}")
        
        # 7. 监控记录
        if self._monitoring:
            try:
                self._monitoring.metrics.counter_inc(
                    "self_discover_modules_added_total",
                    labels={"category": category or "uncategorized"}
                )
            except Exception:
                pass
        
        result["success"] = True
        result["message"] = f"Module '{module_id}' added successfully"
        result["module"] = normalized_module
        
        logger.info(
            "Added custom module: %s (category=%s, version=%s)",
            module_id, category, version
        )
        
        return result
    
    def _validate_module_id(self, module_id: str) -> dict:
        """
        验证模块ID
        
        Args:
            module_id: 模块ID
        
        Returns:
            验证结果
        """
        result = {"valid": True, "error": None}
        
        if not module_id:
            result["valid"] = False
            result["error"] = "Module ID cannot be empty"
            return result
        
        if not isinstance(module_id, str):
            result["valid"] = False
            result["error"] = f"Module ID must be string, got {type(module_id).__name__}"
            return result
        
        if len(module_id) < 2:
            result["valid"] = False
            result["error"] = "Module ID must be at least 2 characters"
            return result
        
        if len(module_id) > 64:
            result["valid"] = False
            result["error"] = "Module ID must be at most 64 characters"
            return result
        
        # 检查格式：允许字母、数字、下划线、连字符
        if not re.match(r'^[a-zA-Z][a-zA-Z0-9_\-]*$', module_id):
            result["valid"] = False
            result["error"] = "Module ID must start with letter and contain only letters, numbers, underscores, hyphens"
            return result
        
        return result
    
    def _validate_module_content(
        self,
        name: str,
        description: str,
        prompt: str,
        category: Optional[str],
        keywords: Optional[list[str]]
    ) -> dict:
        """
        验证模块内容
        
        Args:
            name: 模块名称
            description: 描述
            prompt: 提示词
            category: 类别
            keywords: 关键词
        
        Returns:
            验证结果
        """
        result = {"errors": [], "warnings": []}
        
        # 验证名称
        if not name:
            result["errors"].append("Module name cannot be empty")
        elif len(name) < 2:
            result["warnings"].append("Module name is very short")
        elif len(name) > 100:
            result["errors"].append("Module name exceeds 100 characters")
        
        # 验证描述
        if not description:
            result["warnings"].append("Module has no description")
        elif len(description) < 10:
            result["warnings"].append("Module description is very brief")
        elif len(description) > 1000:
            result["warnings"].append("Module description is very long")
        
        # 验证提示词
        if not prompt:
            result["errors"].append("Module prompt cannot be empty")
        elif len(prompt) < 20:
            result["warnings"].append("Module prompt is very short")
        elif len(prompt) > 5000:
            result["warnings"].append("Module prompt is very long")
        
        # 验证类别
        valid_categories = [
            "analysis", "creation", "problem_solving", "planning",
            "evaluation", "explanation", "comparison", "summary",
            "transformation", "validation", "optimization", "query",
            "reasoning", "decision", "custom"
        ]
        if category and category not in valid_categories:
            result["warnings"].append(f"Unknown category '{category}', consider using one of: {', '.join(valid_categories[:5])}...")
        
        # 验证关键词
        if keywords:
            if not isinstance(keywords, list):
                result["errors"].append("Keywords must be a list")
            elif len(keywords) > 20:
                result["warnings"].append("Too many keywords (>20)")
        
        return result
    
    def _normalize_module_data(
        self,
        module_id: str,
        name: str,
        description: str,
        prompt: str,
        category: Optional[str],
        keywords: Optional[list[str]],
        examples: Optional[list[str]],
        version: str,
        author: Optional[str]
    ) -> dict:
        """
        规范化模块数据
        
        Args:
            各模块字段
        
        Returns:
            规范化后的模块字典
        """
        # 自动提取关键词（如果未提供）
        if not keywords:
            keywords = self._extract_keywords(
                f"{name} {description}", 
                max_keywords=5
            )
        
        # 推断类别（如果未提供）
        if not category:
            category = self._infer_module_category(name, description, prompt)
        
        return {
            "id": module_id,
            "name": name.strip(),
            "description": description.strip(),
            "prompt": prompt.strip(),
            "category": category or "custom",
            "keywords": keywords or [],
            "examples": examples or [],
            "version": version,
            "author": author,
            "created_at": time.time(),
            "updated_at": time.time(),
            "is_custom": True,
            "usage_count": 0,
        }
    
    def _infer_module_category(self, name: str, description: str, prompt: str) -> str:
        """
        推断模块类别
        
        Args:
            name: 名称
            description: 描述
            prompt: 提示词
        
        Returns:
            推断的类别
        """
        text = f"{name} {description} {prompt}".lower()
        
        category_patterns = {
            "analysis": ["分析", "analyze", "assess", "examine", "研究", "调查"],
            "creation": ["创建", "生成", "create", "generate", "produce", "编写"],
            "problem_solving": ["解决", "solve", "fix", "处理", "修复", "解答"],
            "planning": ["计划", "规划", "plan", "organize", "安排", "策划"],
            "evaluation": ["评估", "evaluate", "assess", "审核", "判断"],
            "explanation": ["解释", "说明", "explain", "describe", "阐述"],
            "comparison": ["比较", "对比", "compare", "contrast", "区别"],
            "summary": ["总结", "概括", "summarize", "conclude", "摘要"],
            "transformation": ["转换", "transform", "convert", "改写"],
            "validation": ["验证", "validate", "check", "核实", "校验"],
            "optimization": ["优化", "improve", "enhance", "提升"],
            "reasoning": ["推理", "reason", "deduce", "infer", "逻辑"],
        }
        
        for category, patterns in category_patterns.items():
            if any(pattern in text for pattern in patterns):
                return category
        
        return "custom"
    
    def _persist_module(self, module_id: str, module_data: dict) -> dict:
        """
        持久化模块到记忆系统
        
        Args:
            module_id: 模块ID
            module_data: 模块数据
        
        Returns:
            持久化结果
        """
        if not self._memory:
            return {"success": False, "error": "Memory system not available"}
        
        try:
            # 异步存储需要在事件循环中执行
            # 这里使用同步方式记录，实际持久化在后台执行
            content = {
                "type": "self_discover_custom_module",
                "module_id": module_id,
                "module_data": module_data,
            }
            
            # 记录待持久化
            self._pending_module_persists.append(content)
            
            return {"success": True, "pending": True}
            
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def remove_module(
        self, 
        module_id: str,
        force: bool = False,
        cleanup_structures: bool = True
    ) -> dict:
        """
        移除推理模块 - 生产级增强版
        
        Args:
            module_id: 模块ID
            force: 强制删除（即使模块正在被使用）
            cleanup_structures: 是否清理使用该模块的结构
        
        Returns:
            操作结果字典
        """
        result = {
            "success": False,
            "module_id": module_id,
            "action": "remove",
            "message": "",
            "warnings": [],
            "affected_structures": [],
        }
        
        # 检查模块是否存在
        if module_id not in self.reasoning_modules:
            result["message"] = f"Module '{module_id}' not found"
            return result
        
        # 检查模块是否被使用
        using_structures = self._find_structures_using_module(module_id)
        
        if using_structures and not force:
            result["message"] = f"Module '{module_id}' is used by {len(using_structures)} structures. Set force=True to remove anyway."
            result["affected_structures"] = using_structures
            return result
        
        # 保存模块信息（用于返回）
        removed_module = self.reasoning_modules[module_id].copy()
        
        # 删除模块
        del self.reasoning_modules[module_id]
        
        # 清理使用该模块的结构
        if cleanup_structures and using_structures:
            for task_type in using_structures:
                self._remove_module_from_structure(task_type, module_id)
            result["cleaned_structures"] = len(using_structures)
            result["warnings"].append(f"Removed module from {len(using_structures)} structures")
        
        # 监控记录
        if self._monitoring:
            try:
                self._monitoring.metrics.counter_inc(
                    "self_discover_modules_removed_total"
                )
            except Exception:
                pass
        
        result["success"] = True
        result["message"] = f"Module '{module_id}' removed successfully"
        result["removed_module"] = removed_module
        
        logger.info("Removed module: %s (force=%s)", module_id, force)
        
        return result
    
    def _find_structures_using_module(self, module_id: str) -> list[str]:
        """
        查找使用指定模块的结构
        
        Args:
            module_id: 模块ID
        
        Returns:
            使用该模块的结构任务类型列表
        """
        using_structures = []
        
        for task_type, value in self._learned_structures.items():
            if isinstance(value, dict):
                structure = value.get("structure")
                if structure and hasattr(structure, "to_dict"):
                    structure_dict = structure.to_dict()
                elif isinstance(structure, dict):
                    structure_dict = structure
                else:
                    structure_dict = value
            elif hasattr(value, "to_dict"):
                structure_dict = value.to_dict()
            else:
                continue
            
            execution_order = structure_dict.get("execution_order", [])
            if module_id in execution_order:
                using_structures.append(task_type)
        
        return using_structures
    
    def _remove_module_from_structure(self, task_type: str, module_id: str):
        """
        从结构中移除指定模块
        
        Args:
            task_type: 任务类型
            module_id: 模块ID
        """
        value = self._learned_structures.get(task_type)
        if not value:
            return
        
        if isinstance(value, dict):
            structure = value.get("structure")
            if hasattr(structure, "execution_order"):
                if module_id in structure.execution_order:
                    structure.execution_order.remove(module_id)
            elif isinstance(structure, dict):
                if module_id in structure.get("execution_order", []):
                    structure["execution_order"].remove(module_id)
        elif hasattr(value, "execution_order"):
            if module_id in value.execution_order:
                value.execution_order.remove(module_id)
    
    def update_module(
        self,
        module_id: str,
        name: Optional[str] = None,
        description: Optional[str] = None,
        prompt: Optional[str] = None,
        category: Optional[str] = None,
        keywords: Optional[list[str]] = None,
        examples: Optional[list[str]] = None,
        version: Optional[str] = None
    ) -> dict:
        """
        更新模块
        
        Args:
            module_id: 模块ID
            其他参数: 要更新的字段（None 表示不更新）
        
        Returns:
            操作结果字典
        """
        result = {
            "success": False,
            "module_id": module_id,
            "action": "update",
            "message": "",
            "updated_fields": [],
        }
        
        if module_id not in self.reasoning_modules:
            result["message"] = f"Module '{module_id}' not found"
            return result
        
        module = self.reasoning_modules[module_id]
        
        # 更新各字段
        if name is not None:
            module["name"] = name.strip()
            result["updated_fields"].append("name")
        
        if description is not None:
            module["description"] = description.strip()
            result["updated_fields"].append("description")
        
        if prompt is not None:
            module["prompt"] = prompt.strip()
            result["updated_fields"].append("prompt")
        
        if category is not None:
            module["category"] = category
            result["updated_fields"].append("category")
        
        if keywords is not None:
            module["keywords"] = keywords
            result["updated_fields"].append("keywords")
        
        if examples is not None:
            module["examples"] = examples
            result["updated_fields"].append("examples")
        
        if version is not None:
            module["version"] = version
            result["updated_fields"].append("version")
        
        # 更新时间戳
        module["updated_at"] = time.time()
        
        result["success"] = True
        result["message"] = f"Module '{module_id}' updated: {', '.join(result['updated_fields'])}"
        result["module"] = module
        
        logger.info("Updated module: %s (fields: %s)", module_id, result["updated_fields"])
        
        return result
    
    def get_module(self, module_id: str) -> Optional[dict]:
        """
        获取模块详情
        
        Args:
            module_id: 模块ID
        
        Returns:
            模块字典或 None
        """
        module = self.reasoning_modules.get(module_id)
        if module:
            return module.copy() if isinstance(module, dict) else {"prompt": module}
        return None
    
    def list_modules(
        self,
        category: Optional[str] = None,
        search: Optional[str] = None,
        custom_only: bool = False,
        include_stats: bool = False
    ) -> dict:
        """
        列出模块
        
        Args:
            category: 按类别筛选
            search: 搜索关键词
            custom_only: 只显示自定义模块
            include_stats: 包含使用统计
        
        Returns:
            模块列表和统计
        """
        result = {
            "modules": [],
            "total_count": 0,
            "filtered_count": 0,
        }
        
        for module_id, module_data in self.reasoning_modules.items():
            # 处理不同格式的模块数据
            if isinstance(module_data, dict):
                module = module_data.copy()
            else:
                module = {"prompt": module_data}
            
            module["id"] = module_id
            
            # 类别筛选
            if category and module.get("category") != category:
                continue
            
            # 自定义模块筛选
            if custom_only and not module.get("is_custom"):
                continue
            
            # 搜索筛选
            if search:
                search_lower = search.lower()
                searchable = f"{module_id} {module.get('name', '')} {module.get('description', '')}".lower()
                if search_lower not in searchable:
                    continue
            
            # 添加使用统计
            if include_stats:
                using_structures = self._find_structures_using_module(module_id)
                module["stats"] = {
                    "usage_count": module.get("usage_count", 0),
                    "structures_using": len(using_structures),
                }
            
            result["modules"].append(module)
        
        result["filtered_count"] = len(result["modules"])
        result["total_count"] = len(self.reasoning_modules)
        
        return result
    
    def batch_add_modules(self, modules: list[dict], overwrite: bool = False) -> dict:
        """
        批量添加模块
        
        Args:
            modules: 模块列表，每个包含 module_id, name, description, prompt 等
            overwrite: 是否覆盖已存在的模块
        
        Returns:
            批量操作结果
        """
        result = {
            "success_count": 0,
            "failed_count": 0,
            "skipped_count": 0,
            "results": [],
        }
        
        for module_def in modules:
            add_result = self.add_custom_module(
                module_id=module_def.get("module_id", module_def.get("id", "")),
                name=module_def.get("name", ""),
                description=module_def.get("description", ""),
                prompt=module_def.get("prompt", ""),
                category=module_def.get("category"),
                keywords=module_def.get("keywords"),
                examples=module_def.get("examples"),
                version=module_def.get("version", "1.0.0"),
                author=module_def.get("author"),
                overwrite=overwrite,
                validate=True
            )
            
            result["results"].append(add_result)
            
            if add_result["success"]:
                result["success_count"] += 1
            elif add_result.get("action") == "skipped":
                result["skipped_count"] += 1
            else:
                result["failed_count"] += 1
        
        logger.info(
            "Batch add modules: success=%d, failed=%d, skipped=%d",
            result["success_count"], result["failed_count"], result["skipped_count"]
        )
        
        return result
    
    def export_modules(
        self, 
        module_ids: Optional[list[str]] = None,
        custom_only: bool = False,
        export_format: str = "dict"
    ) -> Any:
        """
        导出模块
        
        Args:
            module_ids: 要导出的模块ID列表（None 表示全部）
            custom_only: 只导出自定义模块
            export_format: 导出格式（dict, json, list）
        
        Returns:
            导出的模块数据
        """
        modules_to_export = []
        
        for module_id, module_data in self.reasoning_modules.items():
            # 筛选
            if module_ids and module_id not in module_ids:
                continue
            
            if custom_only:
                if isinstance(module_data, dict) and not module_data.get("is_custom"):
                    continue
            
            # 准备导出数据
            if isinstance(module_data, dict):
                export_data = module_data.copy()
            else:
                export_data = {"prompt": module_data}
            
            export_data["module_id"] = module_id
            modules_to_export.append(export_data)
        
        if export_format == "json":
            return json.dumps(modules_to_export, ensure_ascii=False, indent=2, default=str)
        elif export_format == "list":
            return modules_to_export
        else:
            return {"modules": modules_to_export, "count": len(modules_to_export)}
    
    def import_modules(
        self, 
        data: Any,
        overwrite: bool = False
    ) -> dict:
        """
        导入模块
        
        Args:
            data: 模块数据（JSON字符串、列表或字典）
            overwrite: 是否覆盖已存在的模块
        
        Returns:
            导入结果
        """
        # 解析数据
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as e:
                return {"success": False, "error": f"Invalid JSON: {e}"}
        
        # 提取模块列表
        if isinstance(data, dict):
            modules = data.get("modules", [data])
        elif isinstance(data, list):
            modules = data
        else:
            return {"success": False, "error": "Invalid data format"}
        
        # 批量添加
        return self.batch_add_modules(modules, overwrite=overwrite)
    
    def get_statistics(self) -> dict:
        """
        获取统计信息 - 增强版
        
        Returns:
            详细统计信息
        """
        # 基本统计
        stats = {
            "available_modules": len(self.reasoning_modules),
            "learned_structures": len(self._learned_structures),
            "module_ids": list(self.reasoning_modules.keys()),
            "learned_task_types": list(self._learned_structures.keys()),
        }
        
        # 模块分类统计
        category_stats = {}
        custom_count = 0
        builtin_count = 0
        
        for module_data in self.reasoning_modules.values():
            if isinstance(module_data, dict):
                category = module_data.get("category", "uncategorized")
                is_custom = module_data.get("is_custom", False)
            else:
                category = "uncategorized"
                is_custom = False
            
            category_stats[category] = category_stats.get(category, 0) + 1
            
            if is_custom:
                custom_count += 1
            else:
                builtin_count += 1
        
        stats["by_category"] = category_stats
        stats["custom_modules"] = custom_count
        stats["builtin_modules"] = builtin_count
        
        # 结构统计
        if self._learned_structures:
            confidences = []
            for value in self._learned_structures.values():
                if isinstance(value, dict):
                    conf = value.get("confidence", 0.5)
                    confidences.append(conf)
            
            if confidences:
                stats["avg_structure_confidence"] = round(sum(confidences) / len(confidences), 2)
        
        # 缓存统计
        stats["eval_cache_size"] = len(getattr(self, "_eval_cache", {}))
        
        return stats
