"""
语言智能体树搜索 (Language Agent Tree Search - LATS)

使用反思和奖励驱动的蒙特卡洛树搜索 (MCTS)。

核心思想:
1. 选择 (Selection): 使用 UCB1 选择最有前景的节点
2. 扩展 (Expansion): 生成新的动作
3. 模拟 (Simulation): 执行动作并获取反馈
4. 反向传播 (Backpropagation): 更新路径上的节点值

参考论文: Language Agent Tree Search Unifies Reasoning Acting and Planning in Language Models
"""

import logging
import math
import random
import json
import re
import uuid
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Dict, Union

from langgraph.graph import StateGraph, END

from agent.langgraph.state import (
    LATSState,
    create_lats_state
)

from agent.core import AgentCore, AgentConfig, AgentState as CoreAgentState

from common.monitoring import get_monitoring

logger = logging.getLogger(__name__)


# ========== 数据结构 ==========

@dataclass
class LATSNode:
    """
    LATS 节点
    
    包含 MCTS 需要的统计信息
    """
    node_id: str
    state: str                      # 状态描述
    action: Optional[Union[str, Dict]] = None    # 到达此节点的动作 (支持字符串或字典)
    
    # MCTS 统计
    visits: int = 0                 # 访问次数
    value: float = 0.0              # 累计价值
    reward: float = 0.0             # 即时奖励
    
    # 结构
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    depth: int = 0
    
    # 反思
    reflection: Optional[str] = None
    is_terminal: bool = False
    is_success: bool = False
    
    @property
    def ucb1(self) -> float:
        """计算 UCB1 值"""
        if self.visits == 0:
            return float('inf')
        
        exploitation = self.value / self.visits
        exploration = math.sqrt(2 * math.log(self.visits + 1) / self.visits)
        
        return exploitation + exploration
    
    @property
    def average_value(self) -> float:
        """平均价值"""
        if self.visits == 0:
            return 0.0
        return self.value / self.visits


# ========== LATS 模式 ==========

class LATSPattern:
    """
    语言智能体树搜索模式
    
    结合 MCTS 和语言模型的推理能力:
    1. 选择: 使用 UCB1 选择下一个扩展节点
    2. 扩展: 使用 LLM 生成可能的动作
    3. 模拟: 执行动作，获取环境反馈
    4. 评估: 使用 LLM 评估结果并生成反思
    5. 反向传播: 将奖励传播到路径上的所有节点
    """
    
    def __init__(
        self,
        max_iterations: int = 10,
        exploration_weight: float = 1.414,
        simulation_depth: int = 5,
        num_actions: int = 3,
        llm_client: Optional[Any] = None,
        tool_executor: Optional[Any] = None
    ):
        """
        初始化 LATS 模式
        
        Args:
            max_iterations: MCTS 最大迭代次数
            exploration_weight: UCB1 探索权重
            simulation_depth: 模拟深度
            num_actions: 每次扩展生成的动作数
            llm_client: LLM客户端
            tool_executor: 工具执行器
        """
        self.max_iterations = max_iterations
        self.exploration_weight = exploration_weight
        self.simulation_depth = simulation_depth
        self.num_actions = num_actions
        self._llm_client = llm_client
        self._tool_executor = tool_executor
        
        self._node_counter = 0
        
        # 获取监控管理器
        self._monitoring = get_monitoring()
        
        # 创建智能体
        self._actor_config = AgentConfig(
            name="lats_actor",
            system_prompt=self._actor_system_prompt()
        )
        self._actor = AgentCore(
            config=self._actor_config,
            llm_client=llm_client,
            tool_executor=tool_executor
        )
        
        self._critic_config = AgentConfig(
            name="lats_critic",
            system_prompt=self._critic_system_prompt()
        )
        self._critic = AgentCore(
            config=self._critic_config,
            llm_client=llm_client
        )
        
        self._reflector_config = AgentConfig(
            name="lats_reflector",
            system_prompt=self._reflector_system_prompt()
        )
        self._reflector = AgentCore(
            config=self._reflector_config,
            llm_client=llm_client
        )
    
    def _actor_system_prompt(self) -> str:
        """行动者提示词"""
        return f"""你是一个策略性的问题解决专家，正在参与一个基于树搜索（LATS）的推理过程。
你的目标是基于当前状态，探索可能的解决方案路径。

任务要求：
1. 分析当前状态和历史轨迹。
2. 提出 {self.num_actions} 个不同的下一步行动方案。
3. 行动应当具有多样性，覆盖不同的解决思路。
4. 优先考虑获取信息、验证假设或推进任务的关键步骤。

输出格式：
请严格返回一个 JSON 数组，包含 {self.num_actions} 个对象。每个对象必须包含以下字段：
- "type": 必须是 "thought" (纯思考) 或 "call_tool" (调用工具)
- "thought": 详细的思考过程，解释为什么采取这个行动
- "tool_name": 如果 type 是 "call_tool"，填写工具名称；否则为 null
- "tool_params": 如果 type 是 "call_tool"，填写参数字典；否则为 null
- "reason": 简短的理由，用于评估该行动的价值

示例：
[
  {{
    "type": "thought",
    "thought": "当前信息不足，我需要先分析问题的核心约束...",
    "tool_name": null,
    "tool_params": null,
    "reason": "深入分析"
  }},
  {{
    "type": "call_tool",
    "thought": "尝试搜索相关文档以获取更多上下文...",
    "tool_name": "search_tool",
    "tool_params": {{"query": "相关关键词"}},
    "reason": "获取信息"
  }}
]

注意：
- 确保 JSON 格式合法。
- 如果需要调用工具，请确保参数格式正确。
- 思考过程应逻辑严密，避免跳跃。"""
    
    def _critic_system_prompt(self) -> str:
        """评估者提示词"""
        return """你是一个精确的结果评估专家，负责评估智能体在解决问题过程中的表现。
你的任务是基于给定的任务描述和当前的执行轨迹，对最近一步的行动结果进行多维度的评估。

评估维度：
1. 任务完成度 (0.0-1.0): 任务是否已经达成？
2. 进展程度 (0.0-1.0): 这一步行动是否推动了问题的解决？
3. 行动质量 (0.0-1.0): 行动是否合理、高效且无错误？
4. 奖励评分 (-1.0 到 1.0): 综合评分。成功=1.0，失败/错误=-1.0，中间状态根据进展给分。

输出格式：
请严格返回一个 JSON 对象，包含以下字段：
- "is_terminal": boolean, 是否应该结束搜索（成功或不可挽回的失败）
- "is_success": boolean, 任务是否已成功完成
- "task_completion": float, 0.0-1.0
- "progress": float, 0.0-1.0
- "action_quality": float, 0.0-1.0
- "reward": float, -1.0 到 1.0
- "reasoning": string, 简短的评估理由，解释为什么给出这个分数

示例：
{
    "is_terminal": false,
    "is_success": false,
    "task_completion": 0.3,
    "progress": 0.5,
    "action_quality": 0.9,
    "reward": 0.2,
    "reasoning": "成功获取了相关文档，但尚未提取关键信息。"
}

注意：
- 评分应客观公正。
- 如果发现死循环或重复无效操作，请给予负向奖励并标记为非终态（除非已达到限制）。
- 如果任务成功，reward 必须为 1.0。"""
    
    def _reflector_system_prompt(self) -> str:
        """反思者提示词"""
        return """你是一个深度反思专家，负责分析智能体的执行轨迹并提取有价值的经验教训。
你的目标是找出导致当前结果（无论是成功还是失败）的关键因素，并提出改进建议，以指导未来的搜索。

分析要求：
1. 深入分析轨迹中的关键决策点。
2. 识别导致错误的具体操作或逻辑漏洞。
3. 总结成功的模式或策略。
4. 提出具体的、可操作的改进建议，例如"尝试使用不同的搜索关键词"或"先验证假设再行动"。

输出格式：
请直接输出一段清晰、深刻的反思文本。
- 如果是失败的轨迹，重点分析失败原因和替代方案。
- 如果是成功的轨迹，总结成功的关键步骤。
- 避免泛泛而谈，尽量具体到当前的任务上下文。

示例：
"之前的尝试失败是因为直接假设了文件存在。下一步应该先检查目录内容，确认文件名后再进行读取操作。此外，搜索关键词过于宽泛，导致返回信息过多，建议缩小搜索范围。"

请提供简洁且有洞察的反思："""
    
    def build(
        self,
        checkpointer: Optional[Any] = None,
        interrupt_before: Optional[list[str]] = None,
        interrupt_after: Optional[list[str]] = None
    ) -> Any:
        """
        构建 LATS 图
        
        Args:
            checkpointer: 状态检查点存储器
            interrupt_before: 在这些节点之前中断（用于人机交互或调试）
            interrupt_after: 在这些节点之后中断
        
        Returns:
            编译后的 LangGraph
        """
        graph = StateGraph(LATSState)
        
        # 添加节点
        graph.add_node("init", self._initialize)
        graph.add_node("select", self._select_node)
        graph.add_node("expand", self._expand_node)
        graph.add_node("simulate", self._simulate)
        graph.add_node("evaluate", self._evaluate)
        graph.add_node("reflect", self._reflect)
        graph.add_node("backpropagate", self._backpropagate)
        graph.add_node("extract", self._extract_solution)
        
        # 设置入口
        graph.set_entry_point("init")
        
        # 添加边
        graph.add_edge("init", "select")
        graph.add_edge("select", "expand")
        graph.add_edge("expand", "simulate")
        graph.add_edge("simulate", "evaluate")
        graph.add_edge("evaluate", "reflect")
        graph.add_edge("reflect", "backpropagate")
        
        # 条件路由
        graph.add_conditional_edges(
            "backpropagate",
            self._should_continue,
            {
                "continue": "select",
                "extract": "extract"
            }
        )
        
        graph.add_edge("extract", END)
        
        # 编译图，支持中断配置
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after
        )
    
    def _generate_node_id(self) -> str:
        """
        生成节点ID
        
        使用 UUID 确保在分布式环境和持久化恢复场景下的唯一性。
        """
        # 使用 short UUID (12 chars) 保持可读性同时保证足够的熵
        return f"lats_{uuid.uuid4().hex[:12]}"
    
    async def _initialize(self, state: LATSState) -> dict:
        """
        初始化 LATS 搜索树
        
        Args:
            state: 初始状态，包含输入任务
            
        Returns:
            初始化的图状态
        """
        try:
            task = state.get("input", "")
            if not task:
                logger.warning("Initializing LATS with empty task")
            
            logger.info("Initializing LATS for task: %s", task[:50])
            
            # 使用工厂创建初始状态
            initial_state = create_lats_state(
                task_id=state.get("task_id"),
                input_text=task,
                max_simulations=self.max_iterations,
                max_depth=self.simulation_depth,
                exploration_constant=self.exploration_weight
            )
            
            root_id = self._generate_node_id()
            root_data = {
                "node_id": root_id,
                "state": f"初始状态: {task}",
                "action": None,
                "visits": 1,
                "value": 0.0,
                "reward": 0.0,
                "parent_id": None,
                "children_ids": [],
                "depth": 0,
                "reflection": None,
                "is_terminal": False,
                "is_success": False,
                "created_at": time.time()  # 添加时间戳
            }
            
            if self._monitoring:
                self._monitoring.metrics.gauge_set("lats_iterations", 0)
                await self._monitoring.metrics.counter_inc(
                    "lats_initializations_total",
                    labels={"status": "success"}
                )
            
            return {
                **initial_state,
                "root_id": root_id,
                "nodes": {root_id: root_data},
                "current_node_id": root_id,
                "best_trajectory": [root_id],
                "agent_state": CoreAgentState.THINKING
            }
            
        except Exception as e:
            logger.error("Failed to initialize LATS: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "lats_initializations_total",
                    labels={"status": "error"}
                )
            # 返回错误状态以避免流程卡死
            return {
                **state,
                "error": f"Initialization failed: {str(e)}",
                "agent_state": CoreAgentState.ERROR
            }
    
    async def _select_node(self, state: LATSState) -> dict:
        """
        选择要扩展的节点 (UCB1)
        
        策略：
        1. 优先选择未完全探索的节点
        2. 使用 UCB1 算法平衡探索与利用
        3. 避免选择终止节点
        4. 支持回溯：如果遇到死胡同（全为终态），回退并尝试兄弟节点
        """
        nodes = state.get("nodes", {})
        root_id = state.get("root_id", "")
        
        if not root_id or root_id not in nodes:
            logger.error("Invalid root_id or empty nodes map")
            return {"error": "Invalid graph state"}
        
        logger.debug("Selecting node using UCB1")
        
        # 从根开始，选择 UCB1 最高的路径
        current_id = root_id
        depth = 0
        max_depth = 50 # 防止死循环
        excluded_ids = set() # 记录在当前路径搜索中应排除的节点（死胡同）
        
        while depth < max_depth:
            node = nodes.get(current_id, {})
            children_ids = node.get("children_ids", [])
            
            # 如果没有子节点，当前节点就是叶子节点，选择它
            if not children_ids:
                break
            
            # 策略1: 优先选择未完全探索的子节点（访问次数为0）
            # 注意：排除已被标记为死胡同的节点
            unexplored = [
                cid for cid in children_ids
                if nodes.get(cid, {}).get("visits", 0) == 0 and cid not in excluded_ids
            ]
            
            if unexplored:
                current_id = random.choice(unexplored)
                break
            
            # 策略2: 计算 UCB1 选择最佳子节点
            best_id = None
            best_ucb = float('-inf')
            
            parent_visits = node.get("visits", 1)
            # 避免 log(0)
            log_parent = math.log(parent_visits) if parent_visits > 0 else 0
            
            c = state.get("exploration_weight", self.exploration_weight)
            
            for child_id in children_ids:
                # 跳过被排除的节点
                if child_id in excluded_ids:
                    continue
                
                child = nodes.get(child_id, {})
                
                # 跳过终态节点
                if child.get("is_terminal"):
                    continue
                
                visits = child.get("visits", 0)
                value = child.get("value", 0.0)
                
                if visits == 0:
                    ucb = float('inf')
                else:
                    exploitation = value / visits
                    exploration = c * math.sqrt(2 * log_parent / visits)
                    ucb = exploitation + exploration
                
                if ucb > best_ucb:
                    best_ucb = ucb
                    best_id = child_id
            
            # 如果没有找到最佳节点（所有子节点都是终态或被排除）
            if best_id is None:
                # 如果是根节点，说明所有分支都已探索或终止，只能尝试再次扩展根节点
                if current_id == root_id:
                    logger.info("Root node exhausted (all children terminal), re-expanding")
                    break
                
                # 否则，回溯：标记当前节点为"排除"，并回退到父节点
                logger.debug("Backtracking from fully explored node %s", current_id)
                excluded_ids.add(current_id)
                current_id = node.get("parent_id")
                depth -= 1
                
                # 继续下一次循环，父节点将重新选择（这次会排除当前节点）
                continue
            
            current_id = best_id
            depth += 1
        
        if depth >= max_depth:
            logger.warning("Max selection depth reached")
        
        return {"current_node_id": current_id}
    
    async def _expand_node(self, state: LATSState) -> dict:
        """
        扩展当前节点
        
        策略：
        1. 使用 LLM 生成多个候选动作
        2. 为每个动作创建新的子节点
        3. 选择其中一个子节点进行下一步模拟（通常是第一个）
        """
        nodes = dict(state.get("nodes", {}))
        current_id = state.get("current_node_id", "")
        
        if not current_id or current_id not in nodes:
            logger.error("Invalid current_node_id: %s", current_id)
            return {"error": "Invalid node state"}
            
        current_node = nodes.get(current_id, {})
        task = state.get("input", "")
        
        # 检查是否已经是终态节点
        if current_node.get("is_terminal"):
            logger.info("Node %s is terminal, skipping expansion", current_id)
            return {"current_node_id": current_id}
            
        # 检查是否已经扩展过
        if current_node.get("children_ids"):
            logger.info("Node %s already expanded, selecting existing child", current_id)
            # 如果已经扩展过，选择一个未访问的子节点，或者返回当前节点（由 select_node 处理）
            return {"current_node_id": current_id}
        
        logger.debug("Expanding node: %s", current_id)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"lats_expand_{current_id}")
        
        try:
            # 获取当前状态和轨迹
            current_state = current_node.get("state", "")
            trajectory = self._get_trajectory(nodes, current_id)
            
            # 生成可能的动作
            expand_input = f"""任务: {task}

当前轨迹:
{self._format_trajectory(trajectory)}

当前状态: {current_state}

请提出 {self.num_actions} 个可能的下一步行动，确保返回合法的 JSON 数组。"""
            
            result = await self._actor.run(expand_input)
            actions = self._parse_actions(result.get("output", ""))
            
            # 如果没有生成有效动作，标记为扩展失败
            if not actions:
                logger.warning("No actions generated for node %s", current_id)
                # 可以考虑标记为终态（失败）
                current_node["is_terminal"] = True
                return {"nodes": nodes, "current_node_id": current_id}
            
            # 为每个动作创建子节点
            new_ids = []
            for action in actions:
                child_id = self._generate_node_id()
                
                # 格式化动作描述
                if isinstance(action, dict):
                    action_desc = action.get("thought", "")
                    if action.get("type") == "call_tool":
                        action_desc += f"\n调用: {action.get('tool_name')}"
                else:
                    action_desc = str(action)
                
                child_data = {
                    "node_id": child_id,
                    "state": f"准备执行: {action_desc}",
                    "action": action,
                    "visits": 0,
                    "value": 0.0,
                    "reward": 0.0,
                    "parent_id": current_id,
                    "children_ids": [],
                    "depth": current_node.get("depth", 0) + 1,
                    "reflection": None,
                    "is_terminal": False,
                    "is_success": False,
                    "created_at": time.time()
                }
                nodes[child_id] = child_data
                new_ids.append(child_id)
            
            # 更新父节点
            current_node["children_ids"] = current_node.get("children_ids", []) + new_ids
            
            # 选择一个子节点进行模拟
            # 策略：优先选择第一个，因为 LLM 通常把最可能的动作放在前面
            selected_id = new_ids[0] if new_ids else current_id
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "lats_nodes_expanded_total",
                    labels={"depth": str(current_node.get("depth", 0))}
                )
            
            return {
                "nodes": nodes,
                "current_node_id": selected_id
            }
            
        except Exception as e:
            logger.error("Expansion error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _simulate(self, state: LATSState) -> dict:
        """
        模拟执行
        
        策略：
        1. 对于 "call_tool" 类型的动作，优先尝试真实执行
        2. 对于 "thought" 类型或无法真实执行的动作，使用 LLM 模拟结果
        3. 记录执行耗时和结果状态
        """
        nodes = dict(state.get("nodes", {}))
        current_id = state.get("current_node_id", "")
        
        if not current_id or current_id not in nodes:
            logger.error("Invalid current_node_id: %s", current_id)
            return {"error": "Invalid node state"}
            
        current_node = nodes.get(current_id, {})
        task = state.get("input", "")
        action = current_node.get("action")
        
        logger.debug("Simulating action at node: %s", current_id)
        
        span = None
        start_time = time.time()
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"lats_simulate_{current_id}")
            
        try:
            simulation_result = ""
            executed_type = "unknown"
            
            # 1. 尝试真实执行工具
            executed = False
            if isinstance(action, dict) and action.get("type") == "call_tool":
                tool_name = action.get("tool_name")
                tool_params = action.get("tool_params", {})
                executed_type = "tool"
                
                if tool_name:
                    if self._tool_executor:
                        try:
                            logger.info("Executing tool: %s", tool_name)
                            if self._monitoring:
                                span.add_tag("tool_name", tool_name)
                                
                            result = await self._tool_executor(tool_name, tool_params)
                            
                            # 截断过长的工具输出，防止上下文溢出
                            result_str = str(result)
                            if len(result_str) > 2000:
                                result_str = result_str[:2000] + "...(truncated)"
                                
                            simulation_result = f"工具执行结果: {result_str}"
                            executed = True
                        except Exception as e:
                            logger.warning("Tool execution failed: %s", e)
                            simulation_result = f"工具执行失败: {str(e)}"
                            # 失败也算执行了，只是结果是错误信息
                            executed = True
                    else:
                        simulation_result = "警告: 未配置工具执行器，将使用模拟执行。"
            
            # 2. 如果没有真实执行（纯思考、未配置执行器或非工具调用），使用 LLM 模拟
            if not executed:
                executed_type = "simulation"
                # 将结构化动作转为字符串描述
                action_str = json.dumps(action, ensure_ascii=False) if isinstance(action, dict) else str(action)
                
                sim_input = f"""任务: {task}

执行动作: {action_str}

请模拟这个动作的执行结果。
你需要基于常识和逻辑推演，预测该动作可能产生的输出。
如果动作是查询类，请说明"假设查询到了..."。
如果动作是操作类，请说明"操作成功/失败..."。

请描述:
1. 执行过程
2. 产生的结果
3. 更新后的状态"""
                
                result = await self._actor.run(sim_input)
                simulation_result = result.get("output", "")
            
            # 更新节点状态
            if isinstance(action, dict):
                desc = action.get("thought", str(action))
            else:
                desc = str(action)
                 
            # 记录完整状态，包含行动和结果
            current_node["state"] = f"{desc}\n>>> 结果: {simulation_result[:1000]}"
            
            # 记录执行指标
            duration = time.time() - start_time
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "lats_simulation_duration_seconds",
                    duration,
                    labels={"type": executed_type}
                )
            
            return {
                "nodes": nodes,
                "metadata": {
                    "simulation_result": simulation_result,
                    "execution_type": executed_type,
                    "duration": duration
                }
            }
            
        except Exception as e:
            logger.error("Simulation error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _evaluate(self, state: LATSState) -> dict:
        """
        评估模拟结果
        
        策略：
        1. 使用 Critic 智能体评估当前状态和轨迹
        2. 解析评估结果，获取奖励值和终止状态
        3. 记录评估详情和耗时
        """
        nodes = dict(state.get("nodes", {}))
        current_id = state.get("current_node_id", "")
        
        if not current_id or current_id not in nodes:
            logger.error("Invalid current_node_id: %s", current_id)
            return {"error": "Invalid node state"}
            
        current_node = nodes.get(current_id, {})
        task = state.get("input", "")
        
        logger.debug("Evaluating node: %s", current_id)
        
        span = None
        start_time = time.time()
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"lats_evaluate_{current_id}")
        
        try:
            # 获取轨迹
            trajectory = self._get_trajectory(nodes, current_id)
            
            # 构建评估输入
            # 注意：传入完整的轨迹有助于 Critic 判断整体进展
            eval_input = f"""任务: {task}

执行轨迹:
{self._format_trajectory(trajectory)}

请评估这个轨迹的结果。
重点关注:
1. 是否达成了任务目标？
2. 当前步骤是否有效？
3. 是否存在错误或死循环？"""
            
            result = await self._critic.run(eval_input)
            evaluation = self._parse_evaluation(result.get("output", ""))
            
            # 提取关键指标
            reward = evaluation.get("reward", 0.0)
            is_terminal = evaluation.get("is_terminal", False)
            is_success = evaluation.get("is_success", False)
            
            # 更新节点
            current_node["reward"] = reward
            current_node["is_terminal"] = is_terminal
            current_node["is_success"] = is_success
            
            # 记录评估指标
            duration = time.time() - start_time
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "lats_evaluation_duration_seconds",
                    duration
                )
                await self._monitoring.metrics.histogram_observe(
                    "lats_node_reward",
                    reward
                )
                if is_success:
                    await self._monitoring.metrics.counter_inc("lats_success_evaluations_total")
            
            return {
                "nodes": nodes,
                "metadata": {
                    "evaluation": evaluation,
                    "duration": duration
                }
            }
            
        except Exception as e:
            logger.error("Evaluation error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _reflect(self, state: LATSState) -> dict:
        """
        生成反思
        
        策略：
        1. 仅对终止节点（成功或失败）生成反思
        2. 分析轨迹中的关键决策点、错误原因或成功因素
        3. 将反思存储在节点和全局状态中，供后续搜索参考
        """
        nodes = dict(state.get("nodes", {}))
        current_id = state.get("current_node_id", "")
        
        if not current_id or current_id not in nodes:
            return {}
            
        current_node = nodes.get(current_id, {})
        task = state.get("input", "")
        reflections = list(state.get("reflections", []))
        
        # 只对终止节点进行反思
        if not current_node.get("is_terminal"):
            return {}
        
        logger.debug("Generating reflection for node: %s", current_id)
        
        span = None
        start_time = time.time()
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"lats_reflect_{current_id}")
            
        try:
            trajectory = self._get_trajectory(nodes, current_id)
            is_success = current_node.get("is_success", False)
            
            # 构建反思输入，引导 LLM 进行深度分析
            reflect_input = f"""任务: {task}

执行轨迹:
{self._format_trajectory(trajectory)}

结果: {"成功" if is_success else "失败"}

请提供反思分析。
如果失败，请分析:
1. 哪个步骤出了问题？
2. 错误的原因是什么（逻辑错误、工具使用错误、死循环等）？
3. 下次尝试应如何避免？

如果成功，请分析:
1. 关键的成功步骤是什么？
2. 有无优化的空间？

请输出简明扼要的反思建议。"""
            
            result = await self._reflector.run(reflect_input)
            reflection = result.get("output", "")
            
            # 更新节点
            current_node["reflection"] = reflection
            
            # 更新全局反思列表
            reflections.append({
                "node_id": current_id,
                "trajectory": trajectory,
                "is_success": is_success,
                "reflection": reflection,
                "created_at": time.time()
            })
            
            # 记录监控指标
            duration = time.time() - start_time
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "lats_reflection_duration_seconds",
                    duration
                )
                await self._monitoring.metrics.counter_inc("lats_reflections_total")
            
            return {
                "nodes": nodes,
                "reflections": reflections,
                "metadata": {
                    "reflection": reflection,
                    "duration": duration
                }
            }
            
        except Exception as e:
            logger.error("Reflection error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            # 反思失败不应阻断流程
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _backpropagate(self, state: LATSState) -> dict:
        """
        反向传播奖励
        
        策略：
        1. 从当前节点回溯到根节点，更新访问次数和累积价值
        2. 更新全局最佳奖励、最佳轨迹和最佳解决方案
        3. 记录迭代指标
        """
        nodes = dict(state.get("nodes", {}))
        current_id = state.get("current_node_id", "")
        
        if not current_id or current_id not in nodes:
            return {}
            
        current_node = nodes.get(current_id, {})
        reward = current_node.get("reward", 0.0)
        
        logger.debug("Backpropagating reward %.3f from node %s", reward, current_id)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"lats_backpropagate_{current_id}")
            
        try:
            # 1. 沿路径向上传播
            node_id = current_id
            while node_id:
                node = nodes.get(node_id)
                if node:
                    node["visits"] = node.get("visits", 0) + 1
                    node["value"] = node.get("value", 0.0) + reward
                    node_id = node.get("parent_id")
                else:
                    break
            
            # 2. 更新最佳轨迹
            best_reward = state.get("best_reward", 0.0)
            best_solution = state.get("best_solution")
            best_trajectory = state.get("best_trajectory", [])
            
            # 如果当前奖励更高，或者奖励相同但路径更短（更高效），则更新最佳解
            current_trajectory = self._get_node_path(nodes, current_id)
            current_len = len(current_trajectory)
            best_len = len(best_trajectory) if best_trajectory else float("inf")
            
            is_better = False
            if reward > best_reward:
                is_better = True
            elif reward == best_reward and current_len < best_len and best_trajectory:
                # 相同奖励下，偏好更短的路径
                is_better = True
                
            if is_better:
                logger.info("New best solution found! Reward: %.3f (prev: %.3f), Length: %d", reward, best_reward, current_len)
                best_reward = reward
                best_trajectory = current_trajectory
                
                if current_node.get("is_success"):
                    best_solution = self._extract_trajectory_solution(nodes, current_id)
            
            # 3. 记录迭代次数
            iteration = state.get("iteration", 0) + 1
            
            if self._monitoring:
                await self._monitoring.metrics.gauge_set("lats_iterations", iteration)
                await self._monitoring.metrics.histogram_observe("lats_reward", reward)
                if is_better:
                    await self._monitoring.metrics.counter_inc("lats_new_best_solution_total")
            
            return {
                "nodes": nodes,
                "iteration": iteration,
                "best_reward": best_reward,
                "best_trajectory": best_trajectory,
                "best_solution": best_solution
            }
            
        except Exception as e:
            logger.error("Backpropagation error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _extract_solution(self, state: LATSState) -> dict:
        """
        提取最佳解决方案
        
        策略：
        1. 优先返回已标记为成功的最佳解决方案
        2. 如果没有成功方案，返回评分最高的轨迹作为次优解
        3. 汇总执行统计信息（迭代次数、耗时、奖励）
        4. 整合反思总结，提供改进建议
        """
        best_solution = state.get("best_solution")
        best_trajectory = state.get("best_trajectory", [])
        best_reward = state.get("best_reward", 0.0)
        nodes = state.get("nodes", {})
        iteration = state.get("iteration", 0)
        
        logger.info("Extracting solution from LATS search (iterations: %d, best_reward: %.3f)", iteration, best_reward)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("lats_extract_solution")
            
        try:
            output = ""
            status = "success"
            
            if best_solution:
                output = best_solution
            elif best_trajectory:
                # 如果没有完全成功的方案，尝试从最佳轨迹中提取
                logger.warning("No complete solution found, extracting from best trajectory")
                output = self._extract_trajectory_solution(nodes, best_trajectory[-1])
                output = f"注意：未能找到完全成功的解决方案。以下是最佳尝试结果（评分: {best_reward:.2f}）：\n\n{output}"
                status = "partial_success"
            else:
                output = "未能找到有效的解决方案或轨迹。"
                status = "failure"
            
            # 添加统计信息
            stats_summary = f"\n\n---\n**执行统计**:\n- 迭代次数: {iteration}\n- 最佳评分: {best_reward:.2f}"
            output += stats_summary
            
            # 添加反思总结
            reflections = state.get("reflections", [])
            if reflections:
                output += "\n\n**反思总结**:"
                
                # 成功经验
                successful = [r for r in reflections if r.get("is_success")]
                if successful:
                    output += f"\n- 成功经验: {successful[-1].get('reflection', '')}"
                
                # 失败教训（取最近的一次失败反思）
                failed = [r for r in reflections if not r.get("is_success")]
                if failed:
                    output += f"\n- 改进建议: {failed[-1].get('reflection', '')}"
            
            # 记录监控指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(f"lats_solution_{status}_total")
            
            return {
                "output": output,
                "agent_state": CoreAgentState.FINISHED,
                "metadata": {
                    "status": status,
                    "iteration": iteration,
                    "best_reward": best_reward,
                    "has_solution": bool(best_solution),
                    "trajectory_length": len(best_trajectory)
                }
            }
            
        except Exception as e:
            logger.error("Solution extraction error: %s", e)
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
                span = None
            return {
                "output": f"提取解决方案时发生错误: {str(e)}",
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _should_continue(self, state: LATSState) -> str:
        """
        判断是否继续搜索
        
        策略：
        1. 如果已找到满足要求的最佳解决方案，停止搜索
        2. 如果达到最大迭代次数，停止搜索
        3. 如果遇到不可恢复的错误，停止搜索
        4. 否则继续搜索
        """
        iteration = state.get("iteration", 0)
        # 优先使用 state 中的 max_iterations，否则使用实例默认值
        max_iterations = state.get("max_iterations") or self.max_iterations
        best_solution = state.get("best_solution")
        error = state.get("error")
        
        stop_reason = None
        
        # 1. 找到成功解决方案
        if best_solution:
            stop_reason = "success"
            logger.info("Stopping search: Found best solution at iteration %d", iteration)
        
        # 2. 达到最大迭代次数
        elif iteration >= max_iterations:
            stop_reason = "max_iterations"
            logger.info("Stopping search: Max iterations reached (%d)", max_iterations)
        
        # 3. 发生错误
        elif error:
            stop_reason = "error"
            logger.error("Stopping search: Error encountered - %s", error)
            
        if stop_reason:
            return "extract"
            
        # 4. 继续搜索
        logger.debug("Continuing search: Iteration %d/%d", iteration, max_iterations)
        return "continue"
    
    def _get_trajectory(self, nodes: dict, node_id: str) -> list[dict]:
        """
        获取从根节点到指定节点的完整轨迹
        
        Args:
            nodes: 所有节点的字典
            node_id: 目标节点ID
            
        Returns:
            轨迹列表，每个元素包含节点的状态、动作、奖励等信息
        """
        trajectory = []
        current_id = node_id
        
        # 防止死循环的安全计数
        safety_count = 0
        max_steps = 1000
        
        while current_id and safety_count < max_steps:
            node = nodes.get(current_id)
            if not node:
                logger.warning("Node %s not found in nodes dict during trajectory retrieval", current_id)
                break
                
            trajectory.append({
                "node_id": current_id,
                "state": node.get("state", ""),
                "action": node.get("action"),
                "reward": node.get("reward", 0.0),
                "reflection": node.get("reflection"),
                "is_terminal": node.get("is_terminal", False),
                "is_success": node.get("is_success", False),
                "depth": node.get("depth", 0)
            })
            
            current_id = node.get("parent_id")
            safety_count += 1
            
        if safety_count >= max_steps:
            logger.error("Trajectory retrieval hit max steps limit (potential cycle): %s", node_id)
            
        return list(reversed(trajectory))
    
    def _get_node_path(self, nodes: dict, node_id: str) -> list[str]:
        """
        获取从根节点到指定节点的路径ID列表
        
        Args:
            nodes: 所有节点的字典
            node_id: 目标节点ID
            
        Returns:
            节点ID列表 (root -> ... -> node_id)
        """
        path = []
        current_id = node_id
        
        # 防止死循环的安全计数
        safety_count = 0
        max_steps = 1000
        
        while current_id and safety_count < max_steps:
            node = nodes.get(current_id)
            if not node:
                logger.warning("Node %s not found in nodes dict during path retrieval", current_id)
                break
                
            path.append(current_id)
            current_id = node.get("parent_id")
            safety_count += 1
            
        if safety_count >= max_steps:
            logger.error("Path retrieval hit max steps limit (potential cycle): %s", node_id)
        
        return list(reversed(path))
    
    def _format_trajectory(self, trajectory: list[dict]) -> str:
        """
        格式化轨迹为易读的字符串
        
        Args:
            trajectory: 轨迹列表
            
        Returns:
            格式化后的轨迹字符串
        """
        if not trajectory:
            return "（空轨迹）"
        
        lines = []
        for i, step in enumerate(trajectory):
            action = step.get("action")
            reward = step.get("reward", 0.0)
            reflection = step.get("reflection")
            state = step.get("state", "")
            
            # 格式化动作
            if isinstance(action, dict):
                thought = action.get("thought", "")
                action_type = action.get("type", "unknown")
                
                if action_type == "call_tool":
                    tool_name = action.get("tool_name")
                    tool_params = json.dumps(action.get("tool_params", {}), ensure_ascii=False)
                    action_str = f"思考: {thought}\n   执行: 工具[{tool_name}] 参数({tool_params})"
                else:
                    action_str = f"思考: {thought}"
            else:
                action_str = str(action) if action else "（初始状态）"
            
            # 格式化状态（截断过长内容）
            state_preview = state[:500] + "..." if len(state) > 500 else state
            state_preview = state_preview.replace("\n", "\n   ") # 缩进处理
            
            step_str = f"步骤 {i+1}:\n   {action_str}\n   状态: {state_preview}"
            
            if reward != 0:
                step_str += f"\n   奖励: {reward:.3f}"
                
            if reflection:
                step_str += f"\n   反思: {reflection}"
                
            lines.append(step_str)
        
        return "\n\n".join(lines)
    
    def _parse_actions(self, text: str) -> list[Union[str, dict]]:
        """
        解析 LLM 生成的动作
        
        支持多种格式：
        1. 标准 JSON 数组 (优先)
        2. Markdown 代码块中的 JSON
        3. 纯文本列表 (降级)
        
        Args:
            text: LLM 输出文本
            
        Returns:
            动作列表 (字符串或字典)
        """
        actions = []
        
        # 预处理：移除 Markdown 代码块标记
        clean_text = text.strip()
        if "```json" in clean_text:
            try:
                # 提取 ```json 和 ``` 之间的内容
                pattern = r"```json\s*([\s\S]*?)\s*```"
                match = re.search(pattern, clean_text)
                if match:
                    clean_text = match.group(1)
            except Exception:
                pass
        elif "```" in clean_text:
            try:
                pattern = r"```\s*([\s\S]*?)\s*```"
                match = re.search(pattern, clean_text)
                if match:
                    clean_text = match.group(1)
            except Exception:
                pass

        # 1. 尝试解析 JSON 数组
        try:
            # 查找最外层的 [ ]
            json_match = re.search(r'\[\s*\{.*\}\s*\]', clean_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                parsed = json.loads(json_str)
                if isinstance(parsed, list):
                    actions.extend(parsed)
        except json.JSONDecodeError as e:
            logger.debug("JSON parse failed: %s", e)
        except Exception as e:
            logger.warning("Action parsing unexpected error: %s", e)
            
        if actions:
            # 验证结构化动作
            valid_actions = []
            for action in actions:
                if isinstance(action, dict):
                    # 确保包含必要字段
                    if "type" in action and "thought" in action:
                        valid_actions.append(action)
                    else:
                         # 尝试修复，如果有 thought 但没 type，默认为 thought
                        if "thought" in action:
                            action["type"] = "thought"
                            valid_actions.append(action)
                elif isinstance(action, str):
                    valid_actions.append(action)
            
            if valid_actions:
                return valid_actions[:self.num_actions]
            
        # 2. 尝试解析列表格式 (e.g. "1. 动作...")
        lines = clean_text.split('\n')
        list_pattern = r'^\d+\.\s*(.*)'
        
        for line in lines:
            match = re.match(list_pattern, line.strip())
            if match:
                action_text = match.group(1).strip()
                if action_text:
                    actions.append({"type": "thought", "thought": action_text})
        
        if actions:
            return actions[:self.num_actions]

        # 3. 降级处理: 按段落分割
        paragraphs = clean_text.split('\n\n')
        for p in paragraphs:
            p = p.strip()
            if p and not p.startswith("```"):
                actions.append({"type": "thought", "thought": p})
        
        # 如果还是没有，直接把全文当做一个动作
        if not actions and clean_text:
            actions.append({"type": "thought", "thought": clean_text[:200]})
        
        return actions[:self.num_actions]
    
    def _parse_evaluation(self, text: str) -> dict:
        """
        解析评估结果
        
        Args:
            text: LLM 输出的评估文本
            
        Returns:
            评估结果字典，包含 is_terminal, is_success, reward, reasoning
        """
        result = {
            "is_terminal": False,
            "is_success": False,
            "reward": 0.0,
            "reasoning": ""
        }
        
        # 预处理：移除 Markdown 代码块标记
        clean_text = text.strip()
        if "```json" in clean_text:
            try:
                pattern = r"```json\s*([\s\S]*?)\s*```"
                match = re.search(pattern, clean_text)
                if match:
                    clean_text = match.group(1)
            except Exception:
                pass
        elif "```" in clean_text:
            try:
                pattern = r"```\s*([\s\S]*?)\s*```"
                match = re.search(pattern, clean_text)
                if match:
                    clean_text = match.group(1)
            except Exception:
                pass

        # 1. 尝试提取 JSON
        json_match = re.search(r'\{[\s\S]*\}', clean_text)
        if json_match:
            try:
                parsed = json.loads(json_match.group())
                
                # 规范化字段
                if isinstance(parsed, dict):
                    result["is_terminal"] = bool(parsed.get("is_terminal", False))
                    result["is_success"] = bool(parsed.get("is_success", False))
                    
                    # 处理奖励值
                    reward = parsed.get("reward", 0.0)
                    if isinstance(reward, (int, float)):
                        result["reward"] = float(reward)
                    
                    # 提取理由
                    if "reasoning" in parsed:
                        result["reasoning"] = str(parsed["reasoning"])
                    elif "reason" in parsed:
                        result["reasoning"] = str(parsed["reason"])
                        
                    return result
            except json.JSONDecodeError:
                logger.debug("JSON parse failed for evaluation: %s", clean_text[:100])
        
        # 2. 降级处理：基于关键词的启发式规则
        lower_text = clean_text.lower()
        
        # 判断是否成功
        if "success" in lower_text or "成功" in clean_text:
            result["is_success"] = True
            result["is_terminal"] = True
            result["reward"] = 1.0
        # 判断是否失败
        elif "fail" in lower_text or "失败" in clean_text or "error" in lower_text or "错误" in clean_text:
            result["is_terminal"] = True
            result["reward"] = -0.5 # 给予一定惩罚
        # 判断是否结束
        elif "terminal" in lower_text or "finish" in lower_text or "完成" in clean_text:
            result["is_terminal"] = True
            result["reward"] = 0.5 # 中性结束
            
        # 提取理由（取前200字符）
        result["reasoning"] = clean_text[:200]
        
        return result
    
    def _extract_trajectory_solution(self, nodes: dict, node_id: str) -> str:
        """
        从轨迹提取解决方案
        
        Args:
            nodes: 所有节点的字典
            node_id: 目标节点ID (通常是叶子节点)
            
        Returns:
            格式化的解决方案字符串
        """
        trajectory = self._get_trajectory(nodes, node_id)
        
        if not trajectory:
            return "未找到解决方案轨迹"
        
        # 移除初始状态 (通常没有动作)
        if trajectory and not trajectory[0].get("action"):
            trajectory = trajectory[1:]
            
        if not trajectory:
            return "轨迹中没有有效动作"
        
        lines = ["## 解决方案路径"]
        
        for i, step in enumerate(trajectory):
            action = step.get("action")
            if not action:
                continue
                
            step_num = i + 1
            
            if isinstance(action, dict):
                thought = action.get("thought", "")
                action_type = action.get("type", "unknown")
                
                lines.append(f"\n### 步骤 {step_num}")
                if thought:
                    lines.append(f"**思考**: {thought}")
                
                if action_type == "call_tool":
                    tool_name = action.get("tool_name")
                    tool_params = action.get("tool_params")
                    # 尝试格式化参数
                    try:
                        if isinstance(tool_params, dict):
                            params_str = json.dumps(tool_params, ensure_ascii=False)
                        else:
                            params_str = str(tool_params)
                    except Exception:
                        params_str = str(tool_params)
                        
                    lines.append(f"**执行**: `{tool_name}`")
                    lines.append(f"**参数**: `{params_str}`")
            else:
                lines.append(f"\n### 步骤 {step_num}")
                lines.append(f"**行动**: {str(action)}")
                
        # 添加最终结果摘要 (如果有)
        last_step = trajectory[-1]
        if last_step.get("is_success"):
            lines.append("\n## 最终状态")
            state = last_step.get("state", "")
            # 提取结果部分 (假设状态中包含 ">>> 结果:")
            if ">>> 结果:" in state:
                result_part = state.split(">>> 结果:")[-1].strip()
                lines.append(result_part)
            else:
                lines.append("任务标记为成功完成。")
                
        return "\n".join(lines)
