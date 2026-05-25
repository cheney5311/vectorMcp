"""
思维树模式 (Tree of Thought)

使用评分树搜索问题的候选解决方案。

核心思想:
1. 从问题出发，生成多个可能的思维分支
2. 对每个分支进行评估
3. 选择最有前景的分支继续扩展
4. 使用 Beam Search 保持最优路径

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 记忆系统集成（持久化搜索历史）
- 超时控制
- 工具执行支持
- 结构化输出解析

基于现有 Planner 模块的树搜索能力扩展。
"""

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

from langgraph.graph import StateGraph, END

from agent.core import AgentCore, AgentConfig, AgentState as CoreAgentState
from agent.planner import Planner, PlanningStrategy
from agent.langgraph.state import (
    TreeOfThoughtState,
    create_tree_of_thought_state
)

# 监控模块（可选）
from common.monitoring import get_monitoring

# 记忆系统（可选）
from agent.memory import MemorySystem

logger = logging.getLogger(__name__)


# ========== 数据结构 ==========

@dataclass
class ThoughtNode:
    """
    思维节点
    
    表示思维树中的一个节点
    """
    node_id: str
    thought: str
    score: float = 0.0
    depth: int = 0
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    
    # 评估详情
    evaluation: Optional[dict] = None
    is_terminal: bool = False
    is_solution: bool = False
    
    def __hash__(self):
        return hash(self.node_id)


# ========== 思维树模式 ==========

class TreeOfThoughtPattern:
    """
    思维树模式
    
    实现多路径探索:
    1. 初始化: 从问题创建根节点
    2. 扩展: 为当前束中的节点生成子思维
    3. 评估: 对新节点进行评分
    4. 选择: 使用 Beam Search 选择最佳节点
    5. 终止: 找到解决方案或达到深度限制
    
    基于现有 Planner 模块扩展
    """
    
    def __init__(
        self,
        branching_factor: int = 3,
        max_depth: int = 4,
        beam_width: int = 2,
        llm_client: Optional[Any] = None,
        evaluation_strategy: str = "llm",
        node_timeout: float = 30.0,
        tool_executor: Optional[Callable] = None,
        memory_system: Optional[Any] = None
    ):
        """
        初始化思维树模式
        
        Args:
            branching_factor: 分支因子（每个节点生成的子节点数）
            max_depth: 最大深度
            beam_width: 束宽度（保留的最佳节点数）
            llm_client: LLM客户端
            evaluation_strategy: 评估策略 ("llm", "heuristic", "hybrid")
            node_timeout: 节点超时时间（秒）
            tool_executor: 工具执行器
            memory_system: 记忆系统实例
        """
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.beam_width = beam_width
        self._llm_client = llm_client
        self.evaluation_strategy = evaluation_strategy
        self.node_timeout = node_timeout
        self._tool_executor = tool_executor
        
        # 节点计数器
        self._node_counter = 0
        
        # 监控
        self._monitoring = get_monitoring()
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        else:
            self._memory = MemorySystem()
        
        # 搜索历史缓存
        self._search_history: list[dict] = []
        
        # 创建规划器和智能体
        self._planner = Planner(
            llm_client=llm_client,
            skill_registry=PlanningStrategy.TREE_OF_THOUGHT
        )
        
        self._generator_config = AgentConfig(
            name="thought_generator",
            system_prompt=self._generator_system_prompt()
        )
        self._generator = AgentCore(
            config=self._generator_config,
            llm_client=llm_client
        )
        
        self._evaluator_config = AgentConfig(
            name="thought_evaluator",
            system_prompt=self._evaluator_system_prompt()
        )
        self._evaluator = AgentCore(
            config=self._evaluator_config,
            llm_client=llm_client
        )
        
        # 图元数据（在 build 时填充）
        self._graph_metadata: dict = {}
        
        # 节点 ID 生成记录
        self._node_id_records: dict = {
            "total_generated": 0,
            "by_type": {},
            "by_depth": {},
            "recent_ids": []
        }
    
    # 思维生成策略配置
    _THINKING_STRATEGIES = {
        "divergent": {
            "name": "发散思维",
            "description": "从不同角度探索多种可能性",
            "guidelines": [
                "尝试完全不同的解决路径",
                "挑战现有假设",
                "考虑非常规方法"
            ]
        },
        "convergent": {
            "name": "收敛思维", 
            "description": "聚焦于最有前景的方向深入",
            "guidelines": [
                "基于现有进展继续深化",
                "验证和细化当前思路",
                "解决具体细节问题"
            ]
        },
        "analytical": {
            "name": "分析思维",
            "description": "系统分解问题并逐一解决",
            "guidelines": [
                "将问题分解为子问题",
                "识别关键因素和依赖",
                "建立逻辑推理链"
            ]
        },
        "creative": {
            "name": "创造思维",
            "description": "寻找创新和突破性解决方案",
            "guidelines": [
                "联想相关领域的解决方案",
                "尝试组合不同概念",
                "思考颠覆性方法"
            ]
        },
        "critical": {
            "name": "批判思维",
            "description": "评估现有思路的优缺点",
            "guidelines": [
                "识别潜在问题和风险",
                "验证假设的合理性",
                "考虑边界情况"
            ]
        }
    }
    
    # 问题领域配置
    _PROBLEM_DOMAINS = {
        "technical": {
            "name": "技术问题",
            "focus": ["实现细节", "性能优化", "架构设计", "代码质量"],
            "keywords": ["代码", "系统", "架构", "API", "性能", "bug", "实现"]
        },
        "analytical": {
            "name": "分析问题",
            "focus": ["数据分析", "趋势识别", "因果推断", "预测建模"],
            "keywords": ["分析", "数据", "趋势", "原因", "影响", "统计"]
        },
        "design": {
            "name": "设计问题",
            "focus": ["用户体验", "可用性", "美学", "功能性"],
            "keywords": ["设计", "界面", "用户", "交互", "布局", "体验"]
        },
        "business": {
            "name": "商业问题",
            "focus": ["战略规划", "市场分析", "成本效益", "风险管理"],
            "keywords": ["业务", "市场", "策略", "成本", "收益", "风险"]
        },
        "general": {
            "name": "通用问题",
            "focus": ["逻辑推理", "问题分解", "方案评估"],
            "keywords": []
        }
    }
    
    def _generator_system_prompt(
        self,
        thinking_strategy: Optional[str] = None,
        problem_domain: Optional[str] = None,
        current_depth: int = 0,
        previous_thoughts: Optional[list[str]] = None,
        constraints: Optional[list[str]] = None,
        quality_requirements: Optional[dict] = None
    ) -> str:
        """
        思维生成器提示词
        
        特性：
        1. 支持多种思维策略
        2. 支持不同问题领域
        3. 深度感知（根据当前深度调整策略）
        4. 避免重复（参考已有思维）
        5. 质量要求（可配置的输出标准）
        
        Args:
            thinking_strategy: 思维策略（divergent, convergent, analytical, creative, critical）
            problem_domain: 问题领域（technical, analytical, design, business, general）
            current_depth: 当前深度
            previous_thoughts: 已有的思维列表（用于避免重复）
            constraints: 约束条件列表
            quality_requirements: 质量要求配置
        
        Returns:
            生成的系统提示词
        """
        # 选择思维策略
        strategy = self._select_thinking_strategy(thinking_strategy, current_depth)
        strategy_config = self._THINKING_STRATEGIES.get(strategy, self._THINKING_STRATEGIES["divergent"])
        
        # 确定问题领域
        domain = problem_domain or "general"
        domain_config = self._PROBLEM_DOMAINS.get(domain, self._PROBLEM_DOMAINS["general"])
        
        # 构建策略指导
        strategy_guidelines = "\n".join(f"   - {g}" for g in strategy_config["guidelines"])
        
        # 构建领域关注点
        domain_focus = ", ".join(domain_config["focus"]) if domain_config["focus"] else "综合分析"
        
        # 构建约束条件
        constraints_text = ""
        if constraints:
            constraints_list = "\n".join(f"   - {c}" for c in constraints)
            constraints_text = f"""
## 约束条件
请确保生成的思维满足以下约束：
{constraints_list}
"""
        
        # 构建避免重复的指导
        avoid_repetition_text = ""
        if previous_thoughts:
            thoughts_summary = "\n".join(f"   - {t[:100]}..." if len(t) > 100 else f"   - {t}" 
                                         for t in previous_thoughts[-5:])  # 只展示最近5个
            avoid_repetition_text = f"""
## 避免重复
以下思维方向已经探索过，请生成不同的思维：
{thoughts_summary}
"""
        
        # 深度感知策略调整
        depth_guidance = self._get_depth_guidance(current_depth)
        
        # 质量要求
        quality_text = self._build_quality_requirements(quality_requirements)
        
        # 构建完整提示词
        prompt = f"""你是一个专业的{strategy_config["name"]}专家，擅长从多个角度分析和解决问题。

## 角色定位
- 思维策略：{strategy_config["name"]} - {strategy_config["description"]}
- 问题领域：{domain_config["name"]}
- 关注重点：{domain_focus}

## 核心任务
基于当前的思维状态，生成 **{self.branching_factor}** 个高质量、多样化的后续思维方向。

## 思维生成原则
1. **多样性**：每个思维应探索不同的方向或角度
2. **渐进性**：逐步深入，向问题解决方案推进
3. **可行性**：思维应该是可以进一步发展的
4. **创新性**：鼓励创新思路，但需保持逻辑合理

## 策略指导
{strategy_guidelines}

{depth_guidance}
{constraints_text}
{avoid_repetition_text}
{quality_text}

## 输出格式
请严格按照以下格式输出，每个思维需要包含：
- 思维内容：清晰描述这个思维方向
- 思维类型：分析/方案/假设/验证/总结
- 预期收益：这个思维方向可能带来什么价值

```
## 思维 1
**类型**: [思维类型]
**内容**: [详细的思维内容，50-200字]
**预期收益**: [这个方向可能带来的价值]

## 思维 2
**类型**: [思维类型]
**内容**: [详细的思维内容，50-200字]
**预期收益**: [这个方向可能带来的价值]

## 思维 3
**类型**: [思维类型]
**内容**: [详细的思维内容，50-200字]
**预期收益**: [这个方向可能带来的价值]
```

## 特殊标记
- 如果某个思维已经是**完整的解决方案**，请在内容开头标记 `【解决方案】`
- 如果某个思维需要**工具调用**或**外部信息**，请在内容开头标记 `【需要验证】`
- 如果某个思维是**关键突破点**，请在内容开头标记 `【关键洞察】`

请确保每个思维都是独特的、有价值的，并且能够推动问题的解决。"""

        return prompt
    
    def _select_thinking_strategy(self, strategy: Optional[str], current_depth: int) -> str:
        """
        选择思维策略
        
        根据指定策略或当前深度自动选择
        
        Args:
            strategy: 指定的策略
            current_depth: 当前深度
        
        Returns:
            策略名称
        """
        if strategy and strategy in self._THINKING_STRATEGIES:
            return strategy
        
        # 根据深度自动选择策略
        if current_depth == 0:
            return "divergent"  # 初始阶段发散
        elif current_depth == 1:
            return "analytical"  # 第一层分析
        elif current_depth >= self.max_depth - 1:
            return "convergent"  # 接近结束时收敛
        else:
            # 中间层次交替使用
            return "creative" if current_depth % 2 == 0 else "critical"
    
    def _get_depth_guidance(self, current_depth: int) -> str:
        """
        获取深度相关的指导
        
        Args:
            current_depth: 当前深度
        
        Returns:
            深度指导文本
        """
        if current_depth == 0:
            return """
## 当前阶段：问题理解（第1层）
这是思维树的起始阶段，重点是：
- 全面理解问题
- 识别关键要素
- 探索多种可能的解决方向
"""
        elif current_depth == 1:
            return """
## 当前阶段：方向探索（第2层）
已经对问题有了初步理解，现在需要：
- 深入分析每个方向的可行性
- 开始形成具体的解决思路
- 识别潜在的障碍和挑战
"""
        elif current_depth >= self.max_depth - 1:
            return f"""
## 当前阶段：方案收敛（第{current_depth + 1}层，接近最大深度{self.max_depth}）
已接近搜索深度限制，需要：
- 聚焦于最有前景的方向
- 尽可能形成完整的解决方案
- 总结和整合之前的思维成果
"""
        else:
            return f"""
## 当前阶段：深入探索（第{current_depth + 1}层）
处于思维树的中间层次，需要：
- 在有价值的方向上继续深入
- 验证和完善现有思路
- 保持适度的探索多样性
"""
    
    def _build_quality_requirements(self, requirements: Optional[dict]) -> str:
        """
        构建质量要求文本
        
        Args:
            requirements: 质量要求配置
        
        Returns:
            质量要求文本
        """
        if not requirements:
            return """
## 质量要求
- **清晰度**：思维表达应清晰易懂
- **深度**：避免表面化，需要有实质内容
- **逻辑性**：思维之间应有合理的逻辑关联
- **实用性**：思维应该是可操作、可验证的
"""
        
        req_lines = []
        if requirements.get("min_length"):
            req_lines.append(f"- 每个思维至少 {requirements['min_length']} 字")
        if requirements.get("max_length"):
            req_lines.append(f"- 每个思维最多 {requirements['max_length']} 字")
        if requirements.get("must_include"):
            req_lines.append(f"- 必须包含：{', '.join(requirements['must_include'])}")
        if requirements.get("must_avoid"):
            req_lines.append(f"- 必须避免：{', '.join(requirements['must_avoid'])}")
        if requirements.get("focus_areas"):
            req_lines.append(f"- 重点关注：{', '.join(requirements['focus_areas'])}")
        
        if req_lines:
            return "## 质量要求\n" + "\n".join(req_lines)
        
        return ""
    
    def get_thinking_strategies(self) -> dict:
        """
        获取所有可用的思维策略
        
        Returns:
            策略配置字典
        """
        return self._THINKING_STRATEGIES.copy()
    
    def get_problem_domains(self) -> dict:
        """
        获取所有支持的问题领域
        
        Returns:
            领域配置字典
        """
        return self._PROBLEM_DOMAINS.copy()
    
    def detect_problem_domain(self, task: str) -> str:
        """
        自动检测问题领域
        
        Args:
            task: 任务描述
        
        Returns:
            检测到的领域
        """
        task_lower = task.lower()
        
        best_domain = "general"
        best_score = 0
        
        for domain_id, config in self._PROBLEM_DOMAINS.items():
            if domain_id == "general":
                continue
            
            keywords = config.get("keywords", [])
            score = sum(1 for kw in keywords if kw in task_lower)
            
            if score > best_score:
                best_score = score
                best_domain = domain_id
        
        logger.debug("Detected problem domain: %s (score=%d)", best_domain, best_score)
        return best_domain
    
    def create_generator_with_context(
        self,
        thinking_strategy: Optional[str] = None,
        problem_domain: Optional[str] = None,
        constraints: Optional[list[str]] = None
    ) -> AgentCore:
        """
        创建带上下文的思维生成器
        
        Args:
            thinking_strategy: 思维策略
            problem_domain: 问题领域
            constraints: 约束条件
        
        Returns:
            配置好的 AgentCore 实例
        """
        system_prompt = self._generator_system_prompt(
            thinking_strategy=thinking_strategy,
            problem_domain=problem_domain,
            constraints=constraints
        )
        
        config = AgentConfig(
            name="thought_generator_contextual",
            system_prompt=system_prompt
        )
        
        return AgentCore(
            config=config,
            llm_client=self._llm_client
        )
    
    # 评估维度配置
    _EVALUATION_DIMENSIONS = {
        "progress": {
            "name": "进展性",
            "name_en": "Progress",
            "description": "思维是否朝着解决问题的方向前进",
            "description_en": "Whether the thought is moving towards solving the problem",
            "weight": 0.25,
            "criteria": {
                "10": "直接解决了核心问题",
                "8-9": "显著推进了问题解决",
                "6-7": "有一定的推进作用",
                "4-5": "推进不明显",
                "1-3": "偏离方向或倒退"
            },
            "criteria_en": {
                "10": "Directly solved the core problem",
                "8-9": "Significantly advanced problem solving",
                "6-7": "Some progress made",
                "4-5": "Little progress",
                "1-3": "Off track or regression"
            }
        },
        "feasibility": {
            "name": "可行性",
            "name_en": "Feasibility",
            "description": "思维方向是否可以实际执行",
            "description_en": "Whether the thought direction is actionable",
            "weight": 0.25,
            "criteria": {
                "10": "完全可行，有明确的执行路径",
                "8-9": "高度可行，少量细节需要完善",
                "6-7": "基本可行，需要额外工作",
                "4-5": "可行性存疑，有较大障碍",
                "1-3": "不可行或需要重大调整"
            },
            "criteria_en": {
                "10": "Fully feasible with clear execution path",
                "8-9": "Highly feasible, minor details needed",
                "6-7": "Basically feasible, extra work required",
                "4-5": "Questionable feasibility, major obstacles",
                "1-3": "Infeasible or needs major adjustments"
            }
        },
        "creativity": {
            "name": "创造性",
            "name_en": "Creativity",
            "description": "思维是否有新颖的见解或独特的角度",
            "description_en": "Whether the thought has novel insights or unique angles",
            "weight": 0.2,
            "criteria": {
                "10": "突破性创新，开辟新思路",
                "8-9": "很有创意，提供独特视角",
                "6-7": "有一定新意",
                "4-5": "较为常规",
                "1-3": "完全常规或重复已有思路"
            },
            "criteria_en": {
                "10": "Breakthrough innovation, opens new paths",
                "8-9": "Very creative, unique perspective",
                "6-7": "Some novelty",
                "4-5": "Conventional",
                "1-3": "Routine or repetitive"
            }
        },
        "completeness": {
            "name": "完整性",
            "name_en": "Completeness",
            "description": "思维是否接近完整的解决方案",
            "description_en": "Whether the thought is close to a complete solution",
            "weight": 0.2,
            "criteria": {
                "10": "完整的解决方案",
                "8-9": "接近完整，只需少量补充",
                "6-7": "涵盖主要方面，有些遗漏",
                "4-5": "部分完整",
                "1-3": "非常不完整"
            },
            "criteria_en": {
                "10": "Complete solution",
                "8-9": "Near complete, minor additions needed",
                "6-7": "Covers main aspects, some omissions",
                "4-5": "Partially complete",
                "1-3": "Very incomplete"
            }
        },
        "coherence": {
            "name": "连贯性",
            "name_en": "Coherence",
            "description": "思维与之前路径的逻辑一致性",
            "description_en": "Logical consistency with previous path",
            "weight": 0.1,
            "criteria": {
                "10": "完美衔接，逻辑清晰",
                "8-9": "良好衔接",
                "6-7": "基本连贯",
                "4-5": "有些跳跃",
                "1-3": "逻辑断裂"
            },
            "criteria_en": {
                "10": "Perfectly connected, clear logic",
                "8-9": "Well connected",
                "6-7": "Basically coherent",
                "4-5": "Some jumps",
                "1-3": "Logical break"
            }
        }
    }
    
    # 评估策略配置
    _EVALUATION_STRATEGIES = {
        "balanced": {
            "name": "均衡评估",
            "name_en": "Balanced Evaluation",
            "description": "各维度均衡考虑",
            "description_en": "Consider all dimensions in balance",
            "weight_adjustments": {}
        },
        "progress_focused": {
            "name": "进展优先",
            "name_en": "Progress Focused",
            "description": "重点关注是否推进问题解决",
            "description_en": "Focus on progress towards solving the problem",
            "weight_adjustments": {"progress": 0.4, "creativity": 0.1}
        },
        "feasibility_focused": {
            "name": "可行性优先",
            "name_en": "Feasibility Focused",
            "description": "重点关注方案的可执行性",
            "description_en": "Focus on the executability of the plan",
            "weight_adjustments": {"feasibility": 0.4, "creativity": 0.1}
        },
        "creative_focused": {
            "name": "创意优先",
            "name_en": "Creativity Focused",
            "description": "鼓励创新和突破性思维",
            "description_en": "Encourage innovation and breakthrough thinking",
            "weight_adjustments": {"creativity": 0.35, "feasibility": 0.15}
        },
        "solution_focused": {
            "name": "解决方案优先",
            "name_en": "Solution Focused",
            "description": "重点关注完整性和可行性",
            "description_en": "Focus on completeness and feasibility",
            "weight_adjustments": {"completeness": 0.35, "feasibility": 0.3, "creativity": 0.1}
        }
    }
    
    def _evaluator_system_prompt(
        self,
        evaluation_strategy: Optional[str] = None,
        problem_domain: Optional[str] = None,
        current_depth: int = 0,
        evaluation_focus: Optional[list[str]] = None,
        comparison_enabled: bool = True,
        solution_criteria: Optional[dict] = None
    ) -> str:
        """
        思维评估器提示词 - 生产级增强版
        
        特性：
        1. 多维度评估框架
        2. 可配置的评估策略
        3. 问题领域感知
        4. 深度感知评估
        5. 解决方案识别标准
        
        Args:
            evaluation_strategy: 评估策略（balanced, progress_focused, feasibility_focused, creative_focused, solution_focused）
            problem_domain: 问题领域
            current_depth: 当前深度
            evaluation_focus: 重点评估的维度列表
            comparison_enabled: 是否启用比较评估
            solution_criteria: 解决方案判定标准
        
        Returns:
            生成的评估器系统提示词
        """
        # 选择评估策略（传递问题领域以获得更智能的策略选择）
        strategy = evaluation_strategy or self._select_evaluation_strategy(
            current_depth=current_depth,
            problem_domain=problem_domain
        )
        strategy_config = self._EVALUATION_STRATEGIES.get(strategy, self._EVALUATION_STRATEGIES["balanced"])
        
        # 调整维度权重（传递领域和深度以获得更智能的权重调整）
        adjusted_dimensions = self._adjust_dimension_weights(
            strategy_config=strategy_config,
            problem_domain=problem_domain,
            current_depth=current_depth
        )
        
        # 构建评估维度说明（传递上下文以获得更丰富的内容）
        dimensions_text = self._build_dimensions_text(
            dimensions=adjusted_dimensions,
            focus_dimensions=evaluation_focus,
            include_examples=True,
            include_tips=True,
            show_weight_visualization=True,
            context={
                "current_depth": current_depth,
                "max_depth": self.max_depth,
                "problem_domain": problem_domain
            }
        )
        
        # 构建领域特定指导（传递深度以获得上下文感知的内容）
        domain_guidance = self._build_domain_evaluation_guidance(
            problem_domain=problem_domain,
            current_depth=current_depth,
            include_examples=True,
            include_warnings=True
        )
        
        # 构建深度感知指导（传递领域和最大深度以获得上下文感知的内容）
        depth_guidance = self._build_depth_evaluation_guidance(
            current_depth=current_depth,
            max_depth=self.max_depth,
            problem_domain=problem_domain,
            include_tips=True,
            include_warnings=True,
            include_progress=True,
            include_transition=True
        )
        
        # 构建解决方案识别标准（传递领域和深度以获得上下文感知的内容）
        solution_text = self._build_solution_criteria_text(
            criteria=solution_criteria,
            problem_domain=problem_domain,
            current_depth=current_depth,
            max_depth=self.max_depth,
            include_examples=True,
            include_anti_patterns=True,
            include_partial_solution=True,
            include_confidence_guide=True
        )
        
        # 构建比较评估指导
        comparison_text = ""
        if comparison_enabled:
            comparison_text = """
## 比较评估
当评估多个候选思维时：
1. 相对排名：考虑思维之间的相对优劣
2. 多样性价值：适度奖励探索不同方向的思维
3. 互补性：考虑思维组合的整体价值
"""
        
        # 构建完整提示词
        prompt = f"""你是一个专业的思维评估专家，擅长从多维度评估推理过程的质量。

## 角色定位
- 评估策略：{strategy_config["name"]} - {strategy_config["description"]}
- 评估风格：客观、严谨、建设性

## 核心任务
对给定的思维进行全面、客观的质量评估，并判断是否已达到解决方案。

{dimensions_text}

{depth_guidance}

{domain_guidance}

{solution_text}

{comparison_text}

## 评估原则
1. **客观性**：基于事实和逻辑，避免主观偏见
2. **一致性**：相同质量的思维应获得相似评分
3. **建设性**：评估应指出改进方向
4. **区分度**：评分应能有效区分不同质量的思维

## 评分标准
- 10分：卓越，几乎完美
- 8-9分：优秀，有少量可改进之处
- 6-7分：良好，达到基本要求
- 4-5分：一般，有明显不足
- 1-3分：较差，需要重大改进

## 输出格式
请严格按照以下 JSON 格式输出评估结果：

```json
{{
    "scores": {{
        "progress": <1-10>,
        "feasibility": <1-10>,
        "creativity": <1-10>,
        "completeness": <1-10>,
        "coherence": <1-10>
    }},
    "weighted_score": <0.0-10.0>,
    "overall_score": <0.0-10.0>,
    "is_solution": <true/false>,
    "solution_confidence": <0.0-1.0>,
    "strengths": ["优点1", "优点2"],
    "weaknesses": ["不足1", "不足2"],
    "improvement_suggestions": ["建议1", "建议2"],
    "reasoning": "详细的评估理由",
    "next_direction_hint": "如果不是解决方案，建议的下一步方向"
}}
```

## 重要提醒
1. 所有评分必须是 1-10 的整数
2. `overall_score` 是基于权重计算的综合得分
3. `is_solution` 需要谨慎判断，只有真正解决问题才标记为 true
4. `solution_confidence` 表示对"是否为解决方案"判断的置信度
5. 确保返回有效的 JSON 格式"""

        return prompt
    
    # 策略选择规则配置
    _STRATEGY_SELECTION_RULES = {
        # 基于深度的规则
        "depth_rules": {
            "initial": {
                "depth_range": (0, 0),
                "strategy": "creative_focused",
                "reason": "初始阶段鼓励发散思维和创意探索"
            },
            "early": {
                "depth_range": (1, 1),
                "strategy": "progress_focused",
                "reason": "早期阶段关注问题推进和方向验证"
            },
            "middle": {
                "depth_range": (2, -2),  # -2 表示 max_depth - 2
                "strategy": "balanced",
                "reason": "中间阶段均衡考虑各维度"
            },
            "late": {
                "depth_range": (-1, -1),  # -1 表示 max_depth - 1
                "strategy": "solution_focused",
                "reason": "后期阶段重点关注解决方案形成"
            }
        },
        # 基于领域的策略调整
        "domain_adjustments": {
            "technical": {
                "preferred_strategy": "feasibility_focused",
                "adjustment_weight": 0.3,
                "reason": "技术问题重点关注可行性"
            },
            "analytical": {
                "preferred_strategy": "progress_focused",
                "adjustment_weight": 0.2,
                "reason": "分析问题重点关注推进"
            },
            "design": {
                "preferred_strategy": "creative_focused",
                "adjustment_weight": 0.3,
                "reason": "设计问题重点关注创意"
            },
            "business": {
                "preferred_strategy": "balanced",
                "adjustment_weight": 0.2,
                "reason": "商业问题需要均衡考虑"
            }
        },
        # 基于搜索状态的策略调整
        "state_triggers": {
            "no_progress": {
                "condition": "avg_score_decline",
                "strategy": "creative_focused",
                "reason": "得分下降时尝试更多创意"
            },
            "near_solution": {
                "condition": "high_completeness",
                "strategy": "solution_focused",
                "reason": "接近解决方案时聚焦完成"
            },
            "low_feasibility": {
                "condition": "low_feasibility_scores",
                "strategy": "feasibility_focused",
                "reason": "可行性低时重点关注可行性"
            },
            "stuck": {
                "condition": "repeated_themes",
                "strategy": "creative_focused",
                "reason": "陷入重复时鼓励创新"
            }
        }
    }
    
    def _select_evaluation_strategy(
        self,
        current_depth: int,
        problem_domain: Optional[str] = None,
        beam_state: Optional[dict] = None,
        task_characteristics: Optional[dict] = None,
        override_strategy: Optional[str] = None,
        selection_history: Optional[list] = None
    ) -> str:
        """
        智能选择评估策略 - 生产级增强版
        
        综合考虑多种因素选择最合适的评估策略：
        1. 当前深度（搜索进度）
        2. 问题领域特点
        3. 当前束的状态（分数分布、解决方案接近度）
        4. 任务特征（复杂度、类型）
        5. 历史选择效果
        
        Args:
            current_depth: 当前深度
            problem_domain: 问题领域
            beam_state: 当前束状态信息
            task_characteristics: 任务特征信息
            override_strategy: 强制使用的策略（优先级最高）
            selection_history: 历史策略选择记录
        
        Returns:
            选择的策略名称
        """
        # 如果指定了强制策略，直接使用
        if override_strategy and override_strategy in self._EVALUATION_STRATEGIES:
            logger.debug("Using override strategy: %s", override_strategy)
            return override_strategy
        
        # 初始化选择结果
        strategy_scores = {
            strategy: 0.0 for strategy in self._EVALUATION_STRATEGIES
        }
        selection_reasons = []
        
        # 1. 基于深度的基础策略选择
        base_strategy, depth_reason = self._select_strategy_by_depth(current_depth)
        strategy_scores[base_strategy] += 1.0
        selection_reasons.append(f"深度规则: {depth_reason}")
        
        # 2. 基于问题领域的策略调整
        if problem_domain:
            domain_adjustment = self._get_domain_strategy_adjustment(problem_domain)
            if domain_adjustment:
                preferred = domain_adjustment["preferred_strategy"]
                weight = domain_adjustment["adjustment_weight"]
                strategy_scores[preferred] += weight
                selection_reasons.append(f"领域调整: {domain_adjustment['reason']}")
        
        # 3. 基于当前束状态的策略调整
        if beam_state:
            state_adjustments = self._analyze_beam_state_for_strategy(beam_state)
            for adjustment in state_adjustments:
                strategy_scores[adjustment["strategy"]] += adjustment["weight"]
                selection_reasons.append(f"状态调整: {adjustment['reason']}")
        
        # 4. 基于任务特征的策略调整
        if task_characteristics:
            task_adjustments = self._analyze_task_for_strategy(task_characteristics)
            for adjustment in task_adjustments:
                strategy_scores[adjustment["strategy"]] += adjustment["weight"]
                selection_reasons.append(f"任务调整: {adjustment['reason']}")
        
        # 5. 基于历史效果的策略调整
        if selection_history:
            history_adjustments = self._analyze_history_for_strategy(selection_history)
            for adjustment in history_adjustments:
                strategy_scores[adjustment["strategy"]] += adjustment["weight"]
                selection_reasons.append(f"历史调整: {adjustment['reason']}")
        
        # 选择得分最高的策略
        selected_strategy = max(strategy_scores, key=strategy_scores.get)
        
        # 记录选择过程
        logger.debug(
            "Strategy selection at depth %d: %s (scores: %s, reasons: %s)",
            current_depth, selected_strategy, 
            {k: round(v, 2) for k, v in strategy_scores.items()},
            selection_reasons
        )
        
        # 监控记录
        if self._monitoring:
            try:
                asyncio.get_event_loop().create_task(
                    self._monitoring.metrics.counter_inc(
                        "tot_strategy_selection",
                        labels={"strategy": selected_strategy, "depth": str(current_depth)}
                    )
                )
            except RuntimeError:
                pass  # 没有事件循环时忽略
        
        return selected_strategy
    
    def _select_strategy_by_depth(self, current_depth: int) -> tuple[str, str]:
        """
        基于深度选择基础策略
        
        Args:
            current_depth: 当前深度
        
        Returns:
            (策略名称, 选择原因)
        """
        depth_rules = self._STRATEGY_SELECTION_RULES["depth_rules"]
        
        # 检查初始阶段
        if current_depth == 0:
            rule = depth_rules["initial"]
            return rule["strategy"], rule["reason"]
        
        # 检查早期阶段
        if current_depth == 1:
            rule = depth_rules["early"]
            return rule["strategy"], rule["reason"]
        
        # 检查后期阶段
        if current_depth >= self.max_depth - 1:
            rule = depth_rules["late"]
            return rule["strategy"], rule["reason"]
        
        # 中间阶段
        rule = depth_rules["middle"]
        return rule["strategy"], rule["reason"]
    
    def _get_domain_strategy_adjustment(self, problem_domain: str) -> Optional[dict]:
        """
        获取领域相关的策略调整
        
        Args:
            problem_domain: 问题领域
        
        Returns:
            调整配置或 None
        """
        domain_adjustments = self._STRATEGY_SELECTION_RULES.get("domain_adjustments", {})
        return domain_adjustments.get(problem_domain)
    
    def _analyze_beam_state_for_strategy(self, beam_state: dict) -> list[dict]:
        """
        分析当前束状态，返回策略调整建议
        
        Args:
            beam_state: 束状态信息
                - avg_score: 平均得分
                - max_score: 最高得分
                - min_score: 最低得分
                - score_trend: 得分趋势 ("up", "down", "stable")
                - completeness_avg: 平均完整性得分
                - feasibility_avg: 平均可行性得分
                - solutions_found: 已发现的解决方案数
                - diversity_score: 多样性得分
        
        Returns:
            调整建议列表
        """
        adjustments = []
        state_triggers = self._STRATEGY_SELECTION_RULES.get("state_triggers", {})
        
        # 检查得分趋势
        score_trend = beam_state.get("score_trend", "stable")
        if score_trend == "down":
            trigger = state_triggers.get("no_progress", {})
            if trigger:
                adjustments.append({
                    "strategy": trigger.get("strategy", "creative_focused"),
                    "weight": 0.4,
                    "reason": trigger.get("reason", "得分下降，尝试新方向")
                })
        
        # 检查完整性
        completeness_avg = beam_state.get("completeness_avg", 0)
        if completeness_avg >= 7:
            trigger = state_triggers.get("near_solution", {})
            if trigger:
                adjustments.append({
                    "strategy": trigger.get("strategy", "solution_focused"),
                    "weight": 0.5,
                    "reason": trigger.get("reason", "接近解决方案")
                })
        
        # 检查可行性
        feasibility_avg = beam_state.get("feasibility_avg", 5)
        if feasibility_avg < 5:
            trigger = state_triggers.get("low_feasibility", {})
            if trigger:
                adjustments.append({
                    "strategy": trigger.get("strategy", "feasibility_focused"),
                    "weight": 0.4,
                    "reason": trigger.get("reason", "可行性偏低")
                })
        
        # 检查多样性
        diversity_score = beam_state.get("diversity_score", 1.0)
        if diversity_score < 0.3:
            trigger = state_triggers.get("stuck", {})
            if trigger:
                adjustments.append({
                    "strategy": trigger.get("strategy", "creative_focused"),
                    "weight": 0.3,
                    "reason": trigger.get("reason", "思维多样性不足")
                })
        
        # 如果已有解决方案，关注解决方案优化
        solutions_found = beam_state.get("solutions_found", 0)
        if solutions_found > 0:
            adjustments.append({
                "strategy": "solution_focused",
                "weight": 0.6,
                "reason": f"已发现 {solutions_found} 个解决方案，聚焦优化"
            })
        
        return adjustments
    
    def _analyze_task_for_strategy(self, task_characteristics: dict) -> list[dict]:
        """
        分析任务特征，返回策略调整建议
        
        Args:
            task_characteristics: 任务特征信息
                - complexity: 复杂度 ("low", "medium", "high")
                - type: 任务类型 ("analysis", "creation", "optimization", "debugging")
                - requires_creativity: 是否需要创意
                - requires_precision: 是否需要精确性
                - time_sensitive: 是否时间敏感
                - exploration_preference: 探索偏好 (0-1)
        
        Returns:
            调整建议列表
        """
        adjustments = []
        
        # 基于复杂度调整
        complexity = task_characteristics.get("complexity", "medium")
        if complexity == "high":
            adjustments.append({
                "strategy": "balanced",
                "weight": 0.2,
                "reason": "高复杂度任务需要均衡考虑"
            })
        elif complexity == "low":
            adjustments.append({
                "strategy": "solution_focused",
                "weight": 0.2,
                "reason": "低复杂度任务可以快速聚焦解决方案"
            })
        
        # 基于任务类型调整
        task_type = task_characteristics.get("type", "")
        type_strategy_map = {
            "analysis": "progress_focused",
            "creation": "creative_focused",
            "optimization": "feasibility_focused",
            "debugging": "feasibility_focused"
        }
        if task_type in type_strategy_map:
            adjustments.append({
                "strategy": type_strategy_map[task_type],
                "weight": 0.3,
                "reason": f"任务类型 {task_type} 适合使用此策略"
            })
        
        # 基于创意需求调整
        if task_characteristics.get("requires_creativity"):
            adjustments.append({
                "strategy": "creative_focused",
                "weight": 0.3,
                "reason": "任务需要创意思维"
            })
        
        # 基于精确性需求调整
        if task_characteristics.get("requires_precision"):
            adjustments.append({
                "strategy": "feasibility_focused",
                "weight": 0.3,
                "reason": "任务需要精确性"
            })
        
        # 基于时间敏感性调整
        if task_characteristics.get("time_sensitive"):
            adjustments.append({
                "strategy": "solution_focused",
                "weight": 0.4,
                "reason": "时间敏感，优先形成解决方案"
            })
        
        # 基于探索偏好调整
        exploration_pref = task_characteristics.get("exploration_preference", 0.5)
        if exploration_pref > 0.7:
            adjustments.append({
                "strategy": "creative_focused",
                "weight": 0.2,
                "reason": "高探索偏好"
            })
        elif exploration_pref < 0.3:
            adjustments.append({
                "strategy": "solution_focused",
                "weight": 0.2,
                "reason": "低探索偏好，聚焦解决方案"
            })
        
        return adjustments
    
    def _analyze_history_for_strategy(self, selection_history: list) -> list[dict]:
        """
        分析历史选择效果，返回策略调整建议
        
        Args:
            selection_history: 历史选择记录列表
                每条记录包含:
                - strategy: 使用的策略
                - depth: 深度
                - avg_score_before: 使用前平均分
                - avg_score_after: 使用后平均分
                - solutions_found: 发现的解决方案数
        
        Returns:
            调整建议列表
        """
        adjustments = []
        
        if not selection_history or len(selection_history) < 2:
            return adjustments
        
        # 统计各策略的效果
        strategy_effects = {}
        for record in selection_history[-10:]:  # 只看最近10次
            strategy = record.get("strategy", "")
            if not strategy:
                continue
            
            if strategy not in strategy_effects:
                strategy_effects[strategy] = {
                    "count": 0,
                    "score_improvements": [],
                    "solutions": 0
                }
            
            strategy_effects[strategy]["count"] += 1
            
            score_before = record.get("avg_score_before", 0)
            score_after = record.get("avg_score_after", 0)
            if score_before > 0:
                improvement = (score_after - score_before) / score_before
                strategy_effects[strategy]["score_improvements"].append(improvement)
            
            strategy_effects[strategy]["solutions"] += record.get("solutions_found", 0)
        
        # 找出效果最好的策略
        best_strategy = None
        best_avg_improvement = -1.0
        
        for strategy, effects in strategy_effects.items():
            improvements = effects["score_improvements"]
            if improvements:
                avg_improvement = sum(improvements) / len(improvements)
                if avg_improvement > best_avg_improvement:
                    best_avg_improvement = avg_improvement
                    best_strategy = strategy
        
        # 如果有表现优秀的策略，给予加权
        if best_strategy and best_avg_improvement > 0:
            adjustments.append({
                "strategy": best_strategy,
                "weight": min(0.3, best_avg_improvement),
                "reason": f"历史表现优秀（平均提升 {best_avg_improvement:.1%}）"
            })
        
        # 避免连续使用同一策略（防止陷入局部最优）
        recent_strategies = [r.get("strategy") for r in selection_history[-3:]]
        if len(set(recent_strategies)) == 1 and recent_strategies[0]:
            repeated_strategy = recent_strategies[0]
            # 降低重复策略的权重
            for other_strategy in self._EVALUATION_STRATEGIES:
                if other_strategy != repeated_strategy:
                    adjustments.append({
                        "strategy": other_strategy,
                        "weight": 0.15,
                        "reason": "避免策略重复，增加探索"
                    })
        
        return adjustments
    
    def analyze_task_characteristics(self, task: str) -> dict:
        """
        分析任务特征
        
        Args:
            task: 任务描述
        
        Returns:
            任务特征字典
        """
        characteristics = {
            "complexity": "medium",
            "type": "general",
            "requires_creativity": False,
            "requires_precision": False,
            "time_sensitive": False,
            "exploration_preference": 0.5
        }
        
        task_lower = task.lower()
        
        # 判断复杂度
        complexity_indicators = {
            "high": ["复杂", "comprehensive", "complex", "详细", "全面", "多个", "系统"],
            "low": ["简单", "simple", "快速", "直接", "基本"]
        }
        
        for level, indicators in complexity_indicators.items():
            if any(ind in task_lower for ind in indicators):
                characteristics["complexity"] = level
                break
        
        # 判断任务类型
        type_indicators = {
            "analysis": ["分析", "analyze", "评估", "evaluate", "调查", "研究"],
            "creation": ["创建", "create", "设计", "design", "开发", "build", "实现"],
            "optimization": ["优化", "optimize", "改进", "improve", "提升", "增强"],
            "debugging": ["调试", "debug", "修复", "fix", "排查", "解决", "问题"]
        }
        
        for task_type, indicators in type_indicators.items():
            if any(ind in task_lower for ind in indicators):
                characteristics["type"] = task_type
                break
        
        # 判断是否需要创意
        creativity_indicators = ["创新", "creative", "新颖", "独特", "想象", "brainstorm"]
        characteristics["requires_creativity"] = any(
            ind in task_lower for ind in creativity_indicators
        )
        
        # 判断是否需要精确性
        precision_indicators = ["精确", "accurate", "准确", "具体", "详细", "数字", "数据"]
        characteristics["requires_precision"] = any(
            ind in task_lower for ind in precision_indicators
        )
        
        # 判断是否时间敏感
        time_indicators = ["紧急", "urgent", "快速", "立即", "马上", "尽快"]
        characteristics["time_sensitive"] = any(
            ind in task_lower for ind in time_indicators
        )
        
        # 计算探索偏好
        exploration_boost = 0
        if characteristics["requires_creativity"]:
            exploration_boost += 0.2
        if characteristics["type"] in ["creation", "analysis"]:
            exploration_boost += 0.1
        if characteristics["complexity"] == "high":
            exploration_boost += 0.1
        
        exploitation_boost = 0
        if characteristics["requires_precision"]:
            exploitation_boost += 0.2
        if characteristics["time_sensitive"]:
            exploitation_boost += 0.2
        if characteristics["type"] in ["debugging", "optimization"]:
            exploitation_boost += 0.1
        
        characteristics["exploration_preference"] = 0.5 + exploration_boost - exploitation_boost
        characteristics["exploration_preference"] = max(0.0, min(1.0, 
                                                                 characteristics["exploration_preference"]))
        
        logger.debug("Task characteristics: %s", characteristics)
        return characteristics
    
    def calculate_beam_state(self, nodes: dict, beam: list[str]) -> dict:
        """
        计算当前束的状态信息
        
        Args:
            nodes: 节点字典
            beam: 当前束中的节点ID列表
        
        Returns:
            束状态字典
        """
        state = {
            "avg_score": 0.0,
            "max_score": 0.0,
            "min_score": 10.0,
            "score_trend": "stable",
            "completeness_avg": 0.0,
            "feasibility_avg": 0.0,
            "solutions_found": 0,
            "diversity_score": 1.0
        }
        
        if not beam:
            return state
        
        scores = []
        completeness_scores = []
        feasibility_scores = []
        thoughts = []
        
        for node_id in beam:
            node = nodes.get(node_id, {})
            
            score = node.get("score", 0.0)
            scores.append(score)
            
            if node.get("is_solution"):
                state["solutions_found"] += 1
            
            evaluation = node.get("evaluation", {})
            if isinstance(evaluation, dict):
                eval_scores = evaluation.get("scores", {})
                if "completeness" in eval_scores:
                    completeness_scores.append(eval_scores["completeness"])
                if "feasibility" in eval_scores:
                    feasibility_scores.append(eval_scores["feasibility"])
            
            thought = node.get("thought", "")
            if thought:
                thoughts.append(thought)
        
        # 计算分数统计
        if scores:
            state["avg_score"] = sum(scores) / len(scores)
            state["max_score"] = max(scores)
            state["min_score"] = min(scores)
        
        # 计算维度平均分
        if completeness_scores:
            state["completeness_avg"] = sum(completeness_scores) / len(completeness_scores)
        if feasibility_scores:
            state["feasibility_avg"] = sum(feasibility_scores) / len(feasibility_scores)
        
        # 计算多样性（简化版：基于思维内容的去重率）
        if thoughts:
            unique_prefixes = set(t[:50] for t in thoughts)
            state["diversity_score"] = len(unique_prefixes) / len(thoughts)
        
        return state
    
    def update_strategy_history(
        self,
        history: list,
        strategy: str,
        depth: int,
        beam_state_before: dict,
        beam_state_after: dict
    ) -> list:
        """
        更新策略选择历史
        
        Args:
            history: 现有历史记录
            strategy: 使用的策略
            depth: 深度
            beam_state_before: 使用前的束状态
            beam_state_after: 使用后的束状态
        
        Returns:
            更新后的历史记录
        """
        record = {
            "strategy": strategy,
            "depth": depth,
            "avg_score_before": beam_state_before.get("avg_score", 0),
            "avg_score_after": beam_state_after.get("avg_score", 0),
            "solutions_found": (
                beam_state_after.get("solutions_found", 0) - 
                beam_state_before.get("solutions_found", 0)
            ),
            "timestamp": time.time()
        }
        
        history.append(record)
        
        # 保留最近50条记录
        if len(history) > 50:
            history = history[-50:]
        
        return history
    
    def get_strategy_selection_stats(self, history: list) -> dict:
        """
        获取策略选择统计信息
        
        Args:
            history: 历史记录列表
        
        Returns:
            统计信息字典
        """
        stats = {
            "total_selections": len(history),
            "strategy_counts": {},
            "strategy_avg_improvements": {},
            "best_performing_strategy": None,
            "worst_performing_strategy": None
        }
        
        if not history:
            return stats
        
        # 统计各策略使用次数和效果
        strategy_data = {}
        for record in history:
            strategy = record.get("strategy", "")
            if not strategy:
                continue
            
            if strategy not in strategy_data:
                strategy_data[strategy] = {
                    "count": 0,
                    "improvements": [],
                    "solutions": 0
                }
            
            strategy_data[strategy]["count"] += 1
            
            before = record.get("avg_score_before", 0)
            after = record.get("avg_score_after", 0)
            if before > 0:
                improvement = (after - before) / before
                strategy_data[strategy]["improvements"].append(improvement)
            
            strategy_data[strategy]["solutions"] += record.get("solutions_found", 0)
        
        # 计算统计结果
        best_improvement = -float("inf")
        worst_improvement = float("inf")
        
        for strategy, data in strategy_data.items():
            stats["strategy_counts"][strategy] = data["count"]
            
            if data["improvements"]:
                avg_improvement = sum(data["improvements"]) / len(data["improvements"])
                stats["strategy_avg_improvements"][strategy] = round(avg_improvement, 4)
                
                if avg_improvement > best_improvement:
                    best_improvement = avg_improvement
                    stats["best_performing_strategy"] = strategy
                if avg_improvement < worst_improvement:
                    worst_improvement = avg_improvement
                    stats["worst_performing_strategy"] = strategy
        
        return stats
    
    # 维度权重约束配置
    _WEIGHT_CONSTRAINTS = {
        "progress": {"min": 0.1, "max": 0.5},
        "feasibility": {"min": 0.1, "max": 0.5},
        "creativity": {"min": 0.05, "max": 0.4},
        "completeness": {"min": 0.1, "max": 0.5},
        "coherence": {"min": 0.05, "max": 0.3}
    }
    
    # 领域特定的权重调整
    _DOMAIN_WEIGHT_ADJUSTMENTS = {
        "technical": {
            "feasibility": 1.3,  # 增加30%
            "creativity": 0.8,   # 减少20%
            "completeness": 1.1  # 增加10%
        },
        "analytical": {
            "progress": 1.2,
            "coherence": 1.2,
            "creativity": 0.9
        },
        "design": {
            "creativity": 1.4,
            "feasibility": 0.9,
            "completeness": 0.9
        },
        "business": {
            "feasibility": 1.2,
            "progress": 1.1,
            "creativity": 0.95
        }
    }
    
    # 深度特定的权重调整
    _DEPTH_WEIGHT_ADJUSTMENTS = {
        "initial": {  # 深度 0
            "creativity": 1.3,
            "completeness": 0.7,
            "progress": 1.1
        },
        "early": {  # 深度 1
            "progress": 1.2,
            "feasibility": 1.1,
            "creativity": 1.0
        },
        "middle": {  # 中间深度
            "progress": 1.0,
            "feasibility": 1.0,
            "creativity": 1.0,
            "completeness": 1.0,
            "coherence": 1.0
        },
        "late": {  # 接近最大深度
            "completeness": 1.4,
            "feasibility": 1.2,
            "creativity": 0.7,
            "progress": 0.9
        }
    }
    
    def _adjust_dimension_weights(
        self,
        strategy_config: dict,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        beam_state: Optional[dict] = None,
        custom_adjustments: Optional[dict] = None,
        performance_history: Optional[list] = None,
        apply_constraints: bool = True,
        normalize: bool = True
    ) -> dict:
        """
        调整评估维度权重 - 生产级增强版
        
        综合考虑多种因素调整维度权重：
        1. 策略配置的基础调整
        2. 问题领域特定调整
        3. 搜索深度特定调整
        4. 当前束状态的动态调整
        5. 自定义权重覆盖
        6. 历史表现反馈调整
        
        Args:
            strategy_config: 策略配置（包含 weight_adjustments）
            problem_domain: 问题领域
            current_depth: 当前搜索深度
            beam_state: 当前束状态信息
            custom_adjustments: 自定义权重调整（乘数或绝对值）
            performance_history: 历史表现记录
            apply_constraints: 是否应用权重约束
            normalize: 是否归一化权重
        
        Returns:
            调整后的维度配置字典
        """
        # 初始化调整后的维度配置
        adjusted = {}
        adjustment_log = []  # 记录调整过程
        
        # 1. 从基础配置开始
        for dim_id, dim_config in self._EVALUATION_DIMENSIONS.items():
            adjusted[dim_id] = dim_config.copy()
            adjusted[dim_id]["original_weight"] = dim_config["weight"]
            adjusted[dim_id]["adjustments_applied"] = []
        
        # 2. 应用策略配置的权重调整
        strategy_adjustments = strategy_config.get("weight_adjustments", {})
        if strategy_adjustments:
            self._apply_weight_adjustments(
                adjusted, 
                strategy_adjustments, 
                "strategy", 
                adjustment_log,
                is_multiplier=False  # 策略调整是绝对值
            )
        
        # 3. 应用领域特定调整
        if problem_domain and problem_domain in self._DOMAIN_WEIGHT_ADJUSTMENTS:
            domain_adjustments = self._DOMAIN_WEIGHT_ADJUSTMENTS[problem_domain]
            self._apply_weight_adjustments(
                adjusted,
                domain_adjustments,
                f"domain:{problem_domain}",
                adjustment_log,
                is_multiplier=True  # 领域调整是乘数
            )
        
        # 4. 应用深度特定调整
        if current_depth is not None:
            depth_stage = self._get_depth_stage(current_depth)
            if depth_stage in self._DEPTH_WEIGHT_ADJUSTMENTS:
                depth_adjustments = self._DEPTH_WEIGHT_ADJUSTMENTS[depth_stage]
                self._apply_weight_adjustments(
                    adjusted,
                    depth_adjustments,
                    f"depth:{depth_stage}",
                    adjustment_log,
                    is_multiplier=True
                )
        
        # 5. 应用束状态动态调整
        if beam_state:
            state_adjustments = self._calculate_state_based_adjustments(beam_state)
            if state_adjustments:
                self._apply_weight_adjustments(
                    adjusted,
                    state_adjustments,
                    "beam_state",
                    adjustment_log,
                    is_multiplier=True
                )
        
        # 6. 应用历史表现反馈调整
        if performance_history:
            history_adjustments = self._calculate_performance_based_adjustments(
                performance_history
            )
            if history_adjustments:
                self._apply_weight_adjustments(
                    adjusted,
                    history_adjustments,
                    "performance_history",
                    adjustment_log,
                    is_multiplier=True
                )
        
        # 7. 应用自定义调整（优先级最高）
        if custom_adjustments:
            # 检查是乘数还是绝对值
            is_multiplier = custom_adjustments.get("_is_multiplier", True)
            adjustments = {k: v for k, v in custom_adjustments.items() 
                         if not k.startswith("_")}
            self._apply_weight_adjustments(
                adjusted,
                adjustments,
                "custom",
                adjustment_log,
                is_multiplier=is_multiplier
            )
        
        # 8. 应用权重约束
        if apply_constraints:
            self._apply_weight_constraints(adjusted, adjustment_log)
        
        # 9. 归一化权重
        if normalize:
            self._normalize_weights(adjusted)
        
        # 10. 记录调整日志
        logger.debug(
            "Dimension weight adjustments: %s",
            "; ".join(adjustment_log) if adjustment_log else "none"
        )
        
        return adjusted
    
    def _apply_weight_adjustments(
        self,
        dimensions: dict,
        adjustments: dict,
        source: str,
        log: list,
        is_multiplier: bool = True
    ) -> None:
        """
        应用权重调整
        
        Args:
            dimensions: 维度配置字典
            adjustments: 调整配置
            source: 调整来源标识
            log: 调整日志列表
            is_multiplier: 是否为乘数调整（否则为绝对值）
        """
        for dim_id, adjustment in adjustments.items():
            if dim_id not in dimensions:
                continue
            
            old_weight = dimensions[dim_id]["weight"]
            
            if is_multiplier:
                # 乘数调整
                new_weight = old_weight * adjustment
                log.append(f"{dim_id}:{old_weight:.3f}*{adjustment:.2f}={new_weight:.3f}({source})")
            else:
                # 绝对值调整
                new_weight = adjustment
                log.append(f"{dim_id}:{old_weight:.3f}->{new_weight:.3f}({source})")
            
            dimensions[dim_id]["weight"] = new_weight
            dimensions[dim_id]["adjustments_applied"].append({
                "source": source,
                "type": "multiplier" if is_multiplier else "absolute",
                "value": adjustment,
                "before": old_weight,
                "after": new_weight
            })
    
    def _apply_weight_constraints(self, dimensions: dict, log: list) -> None:
        """
        应用权重约束（最小值和最大值）
        
        Args:
            dimensions: 维度配置字典
            log: 调整日志列表
        """
        for dim_id, dim_config in dimensions.items():
            constraints = self._WEIGHT_CONSTRAINTS.get(dim_id, {})
            min_weight = constraints.get("min", 0.0)
            max_weight = constraints.get("max", 1.0)
            
            old_weight = dim_config["weight"]
            new_weight = max(min_weight, min(max_weight, old_weight))
            
            if new_weight != old_weight:
                dim_config["weight"] = new_weight
                dim_config["adjustments_applied"].append({
                    "source": "constraint",
                    "type": "clamp",
                    "before": old_weight,
                    "after": new_weight,
                    "min": min_weight,
                    "max": max_weight
                })
                log.append(f"{dim_id}:clamp({old_weight:.3f},[{min_weight},{max_weight}])={new_weight:.3f}")
    
    def _normalize_weights(self, dimensions: dict) -> None:
        """
        归一化权重使其总和为1
        
        Args:
            dimensions: 维度配置字典
        """
        total_weight = sum(d["weight"] for d in dimensions.values())
        
        if total_weight > 0 and abs(total_weight - 1.0) > 0.001:
            for dim_id in dimensions:
                old_weight = dimensions[dim_id]["weight"]
                new_weight = old_weight / total_weight
                dimensions[dim_id]["weight"] = new_weight
                dimensions[dim_id]["normalized"] = True
    
    def _get_depth_stage(self, current_depth: int) -> str:
        """
        获取当前深度所处的阶段
        
        Args:
            current_depth: 当前深度
        
        Returns:
            阶段名称
        """
        if current_depth == 0:
            return "initial"
        elif current_depth == 1:
            return "early"
        elif current_depth >= self.max_depth - 1:
            return "late"
        else:
            return "middle"
    
    def _calculate_state_based_adjustments(self, beam_state: dict) -> dict:
        """
        根据当前束状态计算权重调整
        
        Args:
            beam_state: 束状态信息
                - avg_score: 平均得分
                - max_score: 最高得分
                - score_trend: 得分趋势
                - completeness_avg: 平均完整性
                - feasibility_avg: 平均可行性
                - diversity_score: 多样性得分
                - solutions_found: 已发现解决方案数
        
        Returns:
            权重调整字典
        """
        adjustments = {}
        
        # 根据得分趋势调整
        score_trend = beam_state.get("score_trend", "stable")
        if score_trend == "down":
            # 得分下降，增加创造性权重
            adjustments["creativity"] = 1.2
            adjustments["progress"] = 1.1
        elif score_trend == "up":
            # 得分上升，保持当前方向
            adjustments["coherence"] = 1.1
        
        # 根据完整性水平调整
        completeness_avg = beam_state.get("completeness_avg", 5)
        if completeness_avg >= 7:
            # 完整性较高，增加完整性和可行性权重
            adjustments["completeness"] = 1.2
            adjustments["feasibility"] = 1.15
        elif completeness_avg < 4:
            # 完整性较低，降低完整性权重要求
            adjustments["completeness"] = 0.9
            adjustments["progress"] = 1.15
        
        # 根据可行性水平调整
        feasibility_avg = beam_state.get("feasibility_avg", 5)
        if feasibility_avg < 4:
            # 可行性较低，增加可行性权重
            adjustments["feasibility"] = 1.3
            adjustments["creativity"] = 0.85
        
        # 根据多样性调整
        diversity_score = beam_state.get("diversity_score", 1.0)
        if diversity_score < 0.3:
            # 多样性不足，增加创造性权重
            adjustments["creativity"] = adjustments.get("creativity", 1.0) * 1.2
        
        # 如果已找到解决方案
        solutions_found = beam_state.get("solutions_found", 0)
        if solutions_found > 0:
            # 聚焦于完善解决方案
            adjustments["completeness"] = adjustments.get("completeness", 1.0) * 1.2
            adjustments["feasibility"] = adjustments.get("feasibility", 1.0) * 1.15
            adjustments["creativity"] = adjustments.get("creativity", 1.0) * 0.8
        
        return adjustments
    
    def _calculate_performance_based_adjustments(
        self, 
        performance_history: list
    ) -> dict:
        """
        根据历史表现计算权重调整
        
        分析哪些维度的高分与最终成功相关性更高
        
        Args:
            performance_history: 历史表现记录列表
                每条记录包含:
                - dimension_scores: 各维度得分
                - overall_success: 最终是否成功
                - solution_quality: 解决方案质量
        
        Returns:
            权重调整字典
        """
        if not performance_history or len(performance_history) < 3:
            return {}
        
        adjustments = {}
        
        # 统计各维度与成功的相关性
        dimension_success_correlation = {}
        
        for dim_id in self._EVALUATION_DIMENSIONS:
            success_scores = []
            failure_scores = []
            
            for record in performance_history[-20:]:  # 只看最近20条
                dim_scores = record.get("dimension_scores", {})
                if dim_id not in dim_scores:
                    continue
                
                if record.get("overall_success", False):
                    success_scores.append(dim_scores[dim_id])
                else:
                    failure_scores.append(dim_scores[dim_id])
            
            if success_scores and failure_scores:
                # 计算成功案例与失败案例的平均分差异
                success_avg = sum(success_scores) / len(success_scores)
                failure_avg = sum(failure_scores) / len(failure_scores)
                correlation = (success_avg - failure_avg) / 10.0  # 归一化
                dimension_success_correlation[dim_id] = correlation
        
        # 根据相关性调整权重
        for dim_id, correlation in dimension_success_correlation.items():
            if correlation > 0.1:
                # 正相关，增加权重
                adjustments[dim_id] = 1.0 + min(0.3, correlation)
            elif correlation < -0.1:
                # 负相关，减少权重（但幅度较小）
                adjustments[dim_id] = 1.0 + max(-0.15, correlation / 2)
        
        return adjustments
    
    def get_weight_adjustment_summary(self, adjusted_dimensions: dict) -> dict:
        """
        获取权重调整摘要
        
        Args:
            adjusted_dimensions: 调整后的维度配置
        
        Returns:
            摘要字典
        """
        summary = {
            "dimensions": {},
            "total_adjustments": 0,
            "largest_change": None,
            "adjustment_sources": set()
        }
        
        largest_change_ratio = 0.0
        
        for dim_id, dim_config in adjusted_dimensions.items():
            original = dim_config.get("original_weight", dim_config["weight"])
            current = dim_config["weight"]
            adjustments = dim_config.get("adjustments_applied", [])
            
            change_ratio = abs(current - original) / original if original > 0 else 0
            
            summary["dimensions"][dim_id] = {
                "original_weight": round(original, 4),
                "final_weight": round(current, 4),
                "change_ratio": round(change_ratio, 4),
                "num_adjustments": len(adjustments),
                "sources": [a["source"] for a in adjustments]
            }
            
            summary["total_adjustments"] += len(adjustments)
            
            for adj in adjustments:
                summary["adjustment_sources"].add(adj["source"])
            
            if change_ratio > largest_change_ratio:
                largest_change_ratio = change_ratio
                summary["largest_change"] = {
                    "dimension": dim_id,
                    "change_ratio": round(change_ratio, 4),
                    "original": round(original, 4),
                    "final": round(current, 4)
                }
        
        summary["adjustment_sources"] = list(summary["adjustment_sources"])
        
        return summary
    
    def create_custom_weight_config(
        self,
        progress: Optional[float] = None,
        feasibility: Optional[float] = None,
        creativity: Optional[float] = None,
        completeness: Optional[float] = None,
        coherence: Optional[float] = None,
        is_multiplier: bool = True
    ) -> dict:
        """
        创建自定义权重配置
        
        Args:
            progress: 进展性权重
            feasibility: 可行性权重
            creativity: 创造性权重
            completeness: 完整性权重
            coherence: 连贯性权重
            is_multiplier: 是否为乘数（否则为绝对值）
        
        Returns:
            自定义调整配置字典
        """
        config = {"_is_multiplier": is_multiplier}
        
        if progress is not None:
            config["progress"] = progress
        if feasibility is not None:
            config["feasibility"] = feasibility
        if creativity is not None:
            config["creativity"] = creativity
        if completeness is not None:
            config["completeness"] = completeness
        if coherence is not None:
            config["coherence"] = coherence
        
        return config
    
    def get_recommended_weights(
        self,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        beam_state: Optional[dict] = None
    ) -> dict:
        """
        获取推荐的权重配置
        
        Args:
            problem_domain: 问题领域
            current_depth: 当前深度
            beam_state: 束状态
        
        Returns:
            推荐的权重字典
        """
        # 使用空策略配置获取调整后的权重
        adjusted = self._adjust_dimension_weights(
            strategy_config={},
            problem_domain=problem_domain,
            current_depth=current_depth,
            beam_state=beam_state,
            apply_constraints=True,
            normalize=True
        )
        
        return {
            dim_id: round(dim_config["weight"], 4)
            for dim_id, dim_config in adjusted.items()
        }
    
    def validate_weight_config(self, weights: dict) -> dict:
        """
        验证权重配置
        
        Args:
            weights: 权重配置字典
        
        Returns:
            验证结果字典
        """
        result = {
            "is_valid": True,
            "errors": [],
            "warnings": [],
            "normalized_weights": {}
        }
        
        total_weight = 0.0
        
        for dim_id in self._EVALUATION_DIMENSIONS:
            if dim_id not in weights:
                result["warnings"].append(f"Missing dimension: {dim_id}")
                continue
            
            weight = weights[dim_id]
            
            # 检查权重类型
            if not isinstance(weight, (int, float)):
                result["errors"].append(f"{dim_id}: weight must be a number")
                result["is_valid"] = False
                continue
            
            # 检查权重范围
            constraints = self._WEIGHT_CONSTRAINTS.get(dim_id, {})
            min_w = constraints.get("min", 0.0)
            max_w = constraints.get("max", 1.0)
            
            if weight < min_w:
                result["warnings"].append(
                    f"{dim_id}: weight {weight} below minimum {min_w}"
                )
            elif weight > max_w:
                result["warnings"].append(
                    f"{dim_id}: weight {weight} above maximum {max_w}"
                )
            
            total_weight += weight
        
        # 检查权重总和
        if abs(total_weight - 1.0) > 0.01:
            result["warnings"].append(
                f"Total weight {total_weight:.4f} != 1.0, will be normalized"
            )
        
        # 归一化权重
        if total_weight > 0:
            result["normalized_weights"] = {
                dim_id: round(w / total_weight, 4)
                for dim_id, w in weights.items()
                if dim_id in self._EVALUATION_DIMENSIONS
            }
        
        return result
    
    # 维度展示配置
    _DIMENSION_DISPLAY_CONFIG = {
        "progress": {
            "icon": "📈",
            "color": "blue",
            "examples": {
                "high": "提出了突破性的解决思路，直接推进了问题核心",
                "medium": "探索了一个有价值的方向，有一定推进作用",
                "low": "偏离了问题方向，或者重复已有思路"
            },
            "tips": [
                "关注思维是否向解决问题的方向前进",
                "考虑这个思维相比之前的步骤有多大进展"
            ],
            "warnings": [
                "注意区分'表面进展'和'实质进展'",
                "警惕看似推进但实际绕圈的思维"
            ]
        },
        "feasibility": {
            "icon": "🔧",
            "color": "green",
            "examples": {
                "high": "方案具体可行，有明确的执行步骤和资源规划",
                "medium": "基本可行，但需要进一步细化某些环节",
                "low": "存在明显障碍，执行难度很大"
            },
            "tips": [
                "评估思维的实际可操作性",
                "考虑执行所需的资源和条件"
            ],
            "warnings": [
                "理论上可行不等于实际可行",
                "注意隐藏的技术难点或资源限制"
            ]
        },
        "creativity": {
            "icon": "💡",
            "color": "yellow",
            "examples": {
                "high": "提出了独特的视角或创新的解决方案",
                "medium": "有一定新意，但基于常规思路",
                "low": "完全常规的思路，没有新的见解"
            },
            "tips": [
                "鼓励跳出常规思维框架",
                "重视独特视角和创新方法"
            ],
            "warnings": [
                "创意需要与可行性平衡",
                "不要为创新而创新"
            ]
        },
        "completeness": {
            "icon": "✅",
            "color": "purple",
            "examples": {
                "high": "完整的解决方案，涵盖所有关键方面",
                "medium": "覆盖主要方面，有些细节需要补充",
                "low": "非常不完整，只涉及部分问题"
            },
            "tips": [
                "检查是否涵盖问题的所有关键方面",
                "考虑边界情况和异常场景"
            ],
            "warnings": [
                "完整不等于冗长",
                "过早追求完整可能限制探索"
            ]
        },
        "coherence": {
            "icon": "🔗",
            "color": "orange",
            "examples": {
                "high": "与之前的思维路径完美衔接，逻辑清晰",
                "medium": "基本连贯，有些跳跃但可以理解",
                "low": "逻辑断裂，与之前思路脱节"
            },
            "tips": [
                "确保新思维与之前的推理链条一致",
                "检查逻辑跳跃是否有合理依据"
            ],
            "warnings": [
                "连贯不等于保守",
                "有时突破需要适度的逻辑跳跃"
            ]
        }
    }
    
    # 输出格式配置
    _OUTPUT_FORMATS = {
        "markdown": {
            "header_prefix": "## ",
            "subheader_prefix": "### ",
            "bold": "**",
            "list_prefix": "- ",
            "indent": "  "
        },
        "plain": {
            "header_prefix": "",
            "subheader_prefix": "",
            "bold": "",
            "list_prefix": "• ",
            "indent": "  "
        },
        "structured": {
            "header_prefix": "[H2] ",
            "subheader_prefix": "[H3] ",
            "bold": "[B]",
            "list_prefix": "[LI] ",
            "indent": "    "
        }
    }
    
    def _build_dimensions_text(
        self, 
        dimensions: dict, 
        focus_dimensions: Optional[list[str]] = None,
        output_format: str = "markdown",
        include_examples: bool = True,
        include_tips: bool = True,
        include_warnings: bool = False,
        show_weight_visualization: bool = True,
        show_adjustment_info: bool = False,
        sort_by: str = "weight",
        language: str = "zh",
        context: Optional[dict] = None
    ) -> str:
        """
        构建评估维度说明文本 - 生产级增强版
        
        特性：
        1. 多种输出格式（markdown, plain, structured）
        2. 可配置的展示内容（示例、提示、警告）
        3. 权重可视化
        4. 调整历史展示
        5. 多种排序方式
        6. 上下文感知的内容调整
        
        Args:
            dimensions: 维度配置字典
            focus_dimensions: 重点维度列表（将被特别标注）
            output_format: 输出格式（markdown, plain, structured）
            include_examples: 是否包含评分示例
            include_tips: 是否包含评估提示
            include_warnings: 是否包含警告信息
            show_weight_visualization: 是否显示权重可视化
            show_adjustment_info: 是否显示权重调整信息
            sort_by: 排序方式（weight, name, default）
            language: 语言（zh, en）
            context: 上下文信息（用于条件内容）
        
        Returns:
            构建的维度说明文本
        """
        # 获取输出格式配置
        fmt = self._OUTPUT_FORMATS.get(output_format, self._OUTPUT_FORMATS["markdown"])
        
        # 排序维度
        sorted_dims = self._sort_dimensions(dimensions, sort_by)
        
        # 构建文本
        lines = []
        
        # 添加标题
        lines.append(self._build_dimensions_header(fmt, language, context))
        
        # 添加维度概览
        if show_weight_visualization:
            overview = self._build_weight_overview(sorted_dims, fmt, focus_dimensions)
            if overview:
                lines.append(overview)
        
        # 添加每个维度的详细说明
        for dim_id, dim_config in sorted_dims:
            dim_text = self._build_single_dimension_text(
                dim_id=dim_id,
                dim_config=dim_config,
                fmt=fmt,
                is_focus=focus_dimensions and dim_id in focus_dimensions,
                include_examples=include_examples,
                include_tips=include_tips,
                include_warnings=include_warnings,
                show_adjustment_info=show_adjustment_info,
                language=language,
                context=context
            )
            lines.append(dim_text)
        
        # 添加综合评估指导
        if context:
            guidance = self._build_contextual_guidance(context, fmt, language)
            if guidance:
                lines.append(guidance)
        
        return "\n".join(lines)
    
    def _sort_dimensions(
        self, 
        dimensions: dict, 
        sort_by: str
    ) -> list[tuple[str, dict]]:
        """
        排序维度
        
        Args:
            dimensions: 维度配置字典
            sort_by: 排序方式
        
        Returns:
            排序后的 (dim_id, dim_config) 列表
        """
        items = list(dimensions.items())
        
        if sort_by == "weight":
            # 按权重降序
            items.sort(key=lambda x: x[1].get("weight", 0), reverse=True)
        elif sort_by == "name":
            # 按名称字母序
            items.sort(key=lambda x: x[1].get("name", x[0]))
        # "default" 保持原序
        
        return items
    
    def _build_dimensions_header(
        self, 
        fmt: dict, 
        language: str,
        context: Optional[dict] = None
    ) -> str:
        """
        构建维度说明标题
        
        Args:
            fmt: 格式配置
            language: 语言
            context: 上下文
        
        Returns:
            标题文本
        """
        if language == "en":
            title = "Evaluation Dimensions"
            subtitle = "Please evaluate each thought based on the following dimensions:"
        else:
            title = "评估维度"
            subtitle = "请根据以下维度对思维进行评估："
        
        lines = [f"{fmt['header_prefix']}{title}\n"]
        lines.append(subtitle)
        
        # 添加上下文相关的说明
        if context:
            depth = context.get("current_depth")
            if depth is not None:
                max_depth = context.get("max_depth", self.max_depth)
                progress = (depth / max_depth) * 100 if max_depth > 0 else 0
                
                if language == "en":
                    lines.append(f"\n*Current search progress: {progress:.0f}% (depth {depth}/{max_depth})*")
                else:
                    lines.append(f"\n*当前搜索进度: {progress:.0f}% (深度 {depth}/{max_depth})*")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_weight_overview(
        self, 
        sorted_dims: list[tuple[str, dict]], 
        fmt: dict,
        focus_dimensions: Optional[list[str]] = None
    ) -> str:
        """
        构建权重概览（可视化）
        
        Args:
            sorted_dims: 排序后的维度列表
            fmt: 格式配置
            focus_dimensions: 重点维度
        
        Returns:
            权重概览文本
        """
        lines = [f"{fmt['subheader_prefix']}权重分布概览\n"]
        
        # 计算最大权重（用于标准化条形）
        max_weight = max((d[1].get("weight", 0) for d in sorted_dims), default=0)
        bar_max_length = 20
        
        for dim_id, dim_config in sorted_dims:
            name = dim_config.get("name", dim_id)
            weight = dim_config.get("weight", 0)
            weight_pct = int(weight * 100)
            
            # 获取图标
            display_config = self._DIMENSION_DISPLAY_CONFIG.get(dim_id, {})
            icon = display_config.get("icon", "📊")
            
            # 计算条形长度
            bar_length = int((weight / max_weight) * bar_max_length) if max_weight > 0 else 0
            bar = "█" * bar_length + "░" * (bar_max_length - bar_length)
            
            # 重点标记
            focus_marker = " ⭐" if focus_dimensions and dim_id in focus_dimensions else ""
            
            lines.append(f"{icon} {name}: [{bar}] {weight_pct}%{focus_marker}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_single_dimension_text(
        self,
        dim_id: str,
        dim_config: dict,
        fmt: dict,
        is_focus: bool = False,
        include_examples: bool = True,
        include_tips: bool = True,
        include_warnings: bool = False,
        show_adjustment_info: bool = False,
        language: str = "zh",
        context: Optional[dict] = None
    ) -> str:
        """
        构建单个维度的详细说明
        
        Args:
            dim_id: 维度ID
            dim_config: 维度配置
            fmt: 格式配置
            is_focus: 是否为重点维度
            include_examples: 是否包含示例
            include_tips: 是否包含提示
            include_warnings: 是否包含警告
            show_adjustment_info: 是否显示调整信息
            language: 语言
            context: 上下文
        
        Returns:
            维度说明文本
        """
        lines = []
        
        # 获取展示配置
        display_config = self._DIMENSION_DISPLAY_CONFIG.get(dim_id, {})
        icon = display_config.get("icon", "📊")
        
        # 维度标题
        name = dim_config.get("name", dim_id)
        weight = dim_config.get("weight", 0)
        weight_pct = int(weight * 100)
        focus_marker = " ⭐ **[重点]**" if is_focus else ""
        
        lines.append(f"{fmt['subheader_prefix']}{icon} {name} (权重: {weight_pct}%){focus_marker}")
        
        # 定义
        description = dim_config.get("description", "")
        lines.append(f"{fmt['bold']}定义{fmt['bold']}: {description}")
        
        # 评分标准
        lines.append(f"\n{fmt['bold']}评分标准{fmt['bold']}:")
        criteria = dim_config.get("criteria", {})
        for score_range, score_desc in criteria.items():
            lines.append(f"{fmt['indent']}{fmt['list_prefix']}{score_range}分: {score_desc}")
        
        # 示例
        if include_examples:
            examples = display_config.get("examples", {})
            if examples:
                lines.append(f"\n{fmt['bold']}评分示例{fmt['bold']}:")
                example_labels = {
                    "high": ("高分 (8-10)", "🟢"),
                    "medium": ("中分 (5-7)", "🟡"),
                    "low": ("低分 (1-4)", "🔴")
                }
                for level, example in examples.items():
                    label, indicator = example_labels.get(level, (level, ""))
                    lines.append(f"{fmt['indent']}{fmt['list_prefix']}{indicator} {label}: {example}")
        
        # 评估提示
        if include_tips:
            tips = display_config.get("tips", [])
            if tips:
                lines.append(f"\n{fmt['bold']}评估提示{fmt['bold']}:")
                for tip in tips:
                    lines.append(f"{fmt['indent']}{fmt['list_prefix']}💡 {tip}")
        
        # 警告
        if include_warnings:
            warnings = display_config.get("warnings", [])
            if warnings:
                lines.append(f"\n{fmt['bold']}注意事项{fmt['bold']}:")
                for warning in warnings:
                    lines.append(f"{fmt['indent']}{fmt['list_prefix']}⚠️ {warning}")
        
        # 调整信息
        if show_adjustment_info:
            adjustments = dim_config.get("adjustments_applied", [])
            if adjustments:
                lines.append(f"\n{fmt['bold']}权重调整历史{fmt['bold']}:")
                original = dim_config.get("original_weight", weight)
                lines.append(f"{fmt['indent']}原始权重: {int(original * 100)}%")
                for adj in adjustments[-3:]:  # 只显示最近3次调整
                    source = adj.get("source", "unknown")
                    before = adj.get("before", 0)
                    after = adj.get("after", 0)
                    lines.append(
                        f"{fmt['indent']}{fmt['list_prefix']}"
                        f"{source}: {int(before * 100)}% → {int(after * 100)}%"
                    )
        
        # 上下文相关的特殊说明
        if context and is_focus:
            special_note = self._get_dimension_context_note(dim_id, context, language)
            if special_note:
                lines.append(f"\n{fmt['bold']}特别说明{fmt['bold']}: {special_note}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _get_dimension_context_note(
        self, 
        dim_id: str, 
        context: dict,
        language: str
    ) -> Optional[str]:
        """
        获取维度的上下文相关说明
        
        Args:
            dim_id: 维度ID
            context: 上下文信息
            language: 语言
        
        Returns:
            特殊说明文本或 None
        """
        depth = context.get("current_depth", 0)
        max_depth = context.get("max_depth", self.max_depth)
        domain = context.get("problem_domain")
        beam_state = context.get("beam_state", {})
        
        notes = []
        
        # 根据语言选择消息
        is_english = language == "en"
        
        # 深度相关说明
        if dim_id == "completeness":
            if depth >= max_depth - 1:
                notes.append(
                    "Late stage: strictly evaluate completeness" if is_english 
                    else "当前处于搜索末期，请严格评估完整性"
                )
            elif depth == 0:
                notes.append(
                    "Early stage: completeness requirements can be relaxed" if is_english
                    else "初期阶段，完整性要求可适度放宽"
                )
        
        elif dim_id == "creativity":
            if depth == 0:
                notes.append(
                    "Early stage: encourage creative exploration" if is_english
                    else "初期阶段鼓励创意探索"
                )
            elif beam_state.get("diversity_score", 1) < 0.3:
                notes.append(
                    "Low diversity: encourage more creativity" if is_english
                    else "当前思维多样性不足，请适度鼓励创意"
                )
        
        elif dim_id == "feasibility":
            if domain == "technical":
                notes.append(
                    "Technical problem: focus on implementation feasibility" if is_english
                    else "技术问题请重点关注实现可行性"
                )
            if beam_state.get("feasibility_avg", 5) < 4:
                notes.append(
                    "Overall feasibility is low: prioritize this dimension" if is_english
                    else "当前可行性普遍偏低，请重点评估"
                )
        
        elif dim_id == "progress":
            if beam_state.get("score_trend") == "down":
                notes.append(
                    "Scores declining: look for breakthrough ideas" if is_english
                    else "最近分数呈下降趋势，关注是否有突破性进展"
                )
        
        elif dim_id == "coherence":
            if depth > 2:
                notes.append(
                    "Deep in search: ensure logical coherence" if is_english
                    else "深度较深，请确保逻辑链条连贯"
                )
        
        separator = "; " if is_english else "；"
        return separator.join(notes) if notes else None
    
    def _build_contextual_guidance(
        self, 
        context: dict, 
        fmt: dict,
        language: str
    ) -> str:
        """
        构建上下文相关的综合评估指导
        
        Args:
            context: 上下文信息
            fmt: 格式配置
            language: 语言
        
        Returns:
            指导文本
        """
        lines = []
        is_english = language == "en"
        
        depth = context.get("current_depth", 0)
        max_depth = context.get("max_depth", self.max_depth)
        domain = context.get("problem_domain")
        beam_state = context.get("beam_state", {})
        solutions_found = beam_state.get("solutions_found", 0)
        
        guidance_items = []
        
        # 深度相关指导
        progress_pct = (depth / max_depth) * 100 if max_depth > 0 else 0
        if progress_pct < 25:
            guidance_items.append(
                "🌱 Early exploration: Encourage diverse exploration, relax completeness requirements"
                if is_english else
                "🌱 探索初期：鼓励多样化探索，对完整性要求可适度放宽"
            )
        elif progress_pct < 75:
            guidance_items.append(
                "🌿 Deep exploration: Balance exploration and focus, emphasize progress and feasibility"
                if is_english else
                "🌿 深入阶段：平衡探索与聚焦，关注进展和可行性"
            )
        else:
            guidance_items.append(
                "🎯 Convergence stage: Prioritize completeness and feasibility, focus on solution formation"
                if is_english else
                "🎯 收敛阶段：优先完整性和可行性，聚焦解决方案形成"
            )
        
        # 领域相关指导
        if is_english:
            domain_guidance = {
                "technical": "🔧 Technical problem: Focus on implementation details and technical feasibility",
                "analytical": "📊 Analytical problem: Emphasize logical rigor and reasoning completeness",
                "design": "🎨 Design problem: Encourage creativity while considering practicality",
                "business": "💼 Business problem: Balance innovation with risk"
            }
        else:
            domain_guidance = {
                "technical": "🔧 技术问题：重点关注实现细节和技术可行性",
                "analytical": "📊 分析问题：关注逻辑严密性和推理完整性",
                "design": "🎨 设计问题：鼓励创意同时考虑实用性",
                "business": "💼 商业问题：平衡创新与风险"
            }
        if domain and domain in domain_guidance:
            guidance_items.append(domain_guidance[domain])
        
        # 状态相关指导
        if solutions_found > 0:
            guidance_items.append(
                f"✅ Found {solutions_found} solution(s), focus on optimization and refinement"
                if is_english else
                f"✅ 已发现 {solutions_found} 个解决方案，可聚焦于优化和完善"
            )
        
        if beam_state.get("score_trend") == "down":
            guidance_items.append(
                "📉 Scores declining, consider breakthrough thinking"
                if is_english else
                "📉 分数呈下降趋势，建议关注突破性思维"
            )
        
        avg_score = beam_state.get("avg_score", 0)
        if avg_score >= 7:
            guidance_items.append(
                "📈 Overall quality is high, maintain current direction"
                if is_english else
                "📈 整体质量较高，保持当前方向"
            )
        elif avg_score < 4:
            guidance_items.append(
                "⚠️ Overall quality is low, may need to adjust approach"
                if is_english else
                "⚠️ 整体质量偏低，可能需要调整思路"
            )
        
        if guidance_items:
            header = "📋 Evaluation Guidance" if is_english else "📋 综合评估指导"
            lines.append(f"{fmt['subheader_prefix']}{header}\n")
            for item in guidance_items:
                lines.append(f"{fmt['list_prefix']}{item}")
            lines.append("")
        
        return "\n".join(lines)
    
    def get_dimension_display_config(self, dim_id: str) -> dict:
        """
        获取维度的展示配置
        
        Args:
            dim_id: 维度ID
        
        Returns:
            展示配置字典
        """
        return self._DIMENSION_DISPLAY_CONFIG.get(dim_id, {}).copy()
    
    def set_dimension_display_config(
        self, 
        dim_id: str, 
        config: dict
    ) -> None:
        """
        设置维度的展示配置
        
        Args:
            dim_id: 维度ID
            config: 展示配置
        """
        if dim_id not in self._DIMENSION_DISPLAY_CONFIG:
            self._DIMENSION_DISPLAY_CONFIG[dim_id] = {}
        self._DIMENSION_DISPLAY_CONFIG[dim_id].update(config)
    
    def build_compact_dimensions_text(
        self, 
        dimensions: dict,
        focus_dimensions: Optional[list[str]] = None
    ) -> str:
        """
        构建紧凑版的维度说明（用于简洁场景）
        
        Args:
            dimensions: 维度配置
            focus_dimensions: 重点维度
        
        Returns:
            紧凑版说明文本
        """
        lines = ["**评估维度快速参考**:\n"]
        
        sorted_dims = self._sort_dimensions(dimensions, "weight")
        
        for dim_id, dim_config in sorted_dims:
            display_config = self._DIMENSION_DISPLAY_CONFIG.get(dim_id, {})
            icon = display_config.get("icon", "📊")
            name = dim_config.get("name", dim_id)
            weight_pct = int(dim_config.get("weight", 0) * 100)
            focus = "⭐" if focus_dimensions and dim_id in focus_dimensions else ""
            
            lines.append(f"  {icon} {name} ({weight_pct}%) {focus}")
        
        return "\n".join(lines)
    
    def build_dimension_comparison_text(
        self, 
        dimensions_before: dict, 
        dimensions_after: dict
    ) -> str:
        """
        构建维度权重对比文本
        
        Args:
            dimensions_before: 调整前的维度配置
            dimensions_after: 调整后的维度配置
        
        Returns:
            对比文本
        """
        lines = ["**权重调整对比**:\n"]
        
        for dim_id in dimensions_after:
            if dim_id not in dimensions_before:
                continue
            
            display_config = self._DIMENSION_DISPLAY_CONFIG.get(dim_id, {})
            icon = display_config.get("icon", "📊")
            name = dimensions_after[dim_id].get("name", dim_id)
            
            before_weight = dimensions_before[dim_id].get("weight", 0)
            after_weight = dimensions_after[dim_id].get("weight", 0)
            
            before_pct = int(before_weight * 100)
            after_pct = int(after_weight * 100)
            
            if before_pct == after_pct:
                change = "="
            elif after_pct > before_pct:
                change = f"↑{after_pct - before_pct}%"
            else:
                change = f"↓{before_pct - after_pct}%"
            
            lines.append(f"  {icon} {name}: {before_pct}% → {after_pct}% ({change})")
        
        return "\n".join(lines)
    
    # 领域评估指导详细配置
    _DOMAIN_EVALUATION_GUIDANCE = {
        "technical": {
            "name": "技术问题",
            "name_en": "Technical Problem",
            "icon": "🔧",
            "description": "涉及代码实现、系统架构、技术选型等方面的问题",
            "description_en": "Problems involving code implementation, system architecture, technology choices, etc.",
            "key_points": [
                "关注技术可行性和实现细节",
                "考虑性能、可维护性、可扩展性",
                "检查是否有技术风险或依赖问题",
                "评估代码/架构质量"
            ],
            "key_points_en": [
                "Focus on technical feasibility and implementation details",
                "Consider performance, maintainability, and scalability",
                "Check for technical risks or dependency issues",
                "Evaluate code/architecture quality"
            ],
            "dimension_focus": {
                "feasibility": "high",
                "completeness": "high",
                "coherence": "medium",
                "creativity": "low",
                "progress": "medium"
            },
            "evaluation_criteria": [
                {"name": "技术可行性", "weight": 0.3, "description": "方案在技术上是否可以实现"},
                {"name": "代码质量", "weight": 0.2, "description": "代码是否清晰、可维护"},
                {"name": "性能考量", "weight": 0.2, "description": "是否考虑了性能影响"},
                {"name": "可扩展性", "weight": 0.15, "description": "方案是否支持未来扩展"},
                {"name": "安全性", "weight": 0.15, "description": "是否考虑了安全风险"}
            ],
            "good_examples": [
                "提出了具体的实现方案，包含技术细节和代码示例",
                "考虑了边界情况和异常处理",
                "给出了性能优化建议和测试方案"
            ],
            "bad_examples": [
                "只有概念性描述，缺乏实现细节",
                "忽略了关键的技术限制",
                "没有考虑错误处理和边界情况"
            ],
            "warnings": [
                "注意技术债务的积累",
                "警惕过度工程化",
                "考虑团队的技术栈熟悉度"
            ],
            "sub_domains": {
                "backend": "后端开发：关注API设计、数据库优化、并发处理",
                "frontend": "前端开发：关注用户体验、响应性能、浏览器兼容",
                "devops": "运维部署：关注自动化、监控、容错机制",
                "security": "安全领域：关注漏洞防护、数据加密、访问控制"
            }
        },
        "analytical": {
            "name": "分析问题",
            "name_en": "Analytical Problem",
            "icon": "📊",
            "description": "涉及数据分析、逻辑推理、因果关系等方面的问题",
            "description_en": "Problems involving data analysis, logical reasoning, causal relationships, etc.",
            "key_points": [
                "关注数据和逻辑的准确性",
                "考虑分析的全面性和深度",
                "检查假设是否合理",
                "评估结论的可靠性"
            ],
            "key_points_en": [
                "Focus on accuracy of data and logic",
                "Consider comprehensiveness and depth of analysis",
                "Check if assumptions are reasonable",
                "Evaluate reliability of conclusions"
            ],
            "dimension_focus": {
                "progress": "high",
                "coherence": "high",
                "completeness": "medium",
                "feasibility": "medium",
                "creativity": "medium"
            },
            "evaluation_criteria": [
                {"name": "逻辑严密性", "weight": 0.3, "description": "推理过程是否逻辑清晰"},
                {"name": "数据支撑", "weight": 0.25, "description": "结论是否有数据支持"},
                {"name": "假设合理性", "weight": 0.2, "description": "前提假设是否合理"},
                {"name": "结论可靠性", "weight": 0.15, "description": "结论是否可验证"},
                {"name": "分析深度", "weight": 0.1, "description": "分析是否足够深入"}
            ],
            "good_examples": [
                "基于数据得出结论，有明确的推理链条",
                "考虑了多种可能性并进行了比较",
                "明确说明了分析的局限性和假设"
            ],
            "bad_examples": [
                "结论缺乏数据支撑",
                "存在逻辑跳跃或循环论证",
                "忽略了重要的反面证据"
            ],
            "warnings": [
                "注意相关性不等于因果性",
                "警惕确认偏误",
                "考虑数据的代表性和时效性"
            ],
            "sub_domains": {
                "data_analysis": "数据分析：关注统计方法、数据质量、可视化",
                "research": "研究分析：关注文献综述、方法论、同行评审",
                "decision": "决策分析：关注多维度评估、风险收益、情景分析"
            }
        },
        "design": {
            "name": "设计问题",
            "name_en": "Design Problem",
            "icon": "🎨",
            "description": "涉及产品设计、用户体验、视觉呈现等方面的问题",
            "description_en": "Problems involving product design, user experience, visual presentation, etc.",
            "key_points": [
                "关注用户体验和可用性",
                "考虑美学和功能性平衡",
                "检查设计的一致性",
                "评估创新性和实用性"
            ],
            "key_points_en": [
                "Focus on user experience and usability",
                "Consider balance between aesthetics and functionality",
                "Check design consistency",
                "Evaluate innovation and practicality"
            ],
            "dimension_focus": {
                "creativity": "high",
                "feasibility": "medium",
                "completeness": "medium",
                "coherence": "medium",
                "progress": "medium"
            },
            "evaluation_criteria": [
                {"name": "用户体验", "weight": 0.3, "description": "设计是否易用、直观"},
                {"name": "创新性", "weight": 0.2, "description": "设计是否有新颖之处"},
                {"name": "美观性", "weight": 0.2, "description": "视觉呈现是否美观"},
                {"name": "一致性", "weight": 0.15, "description": "设计语言是否统一"},
                {"name": "可实现性", "weight": 0.15, "description": "设计是否能够落地"}
            ],
            "good_examples": [
                "以用户为中心的设计思路",
                "兼顾美观和实用性",
                "考虑了不同场景和用户群体"
            ],
            "bad_examples": [
                "只追求视觉效果忽略可用性",
                "设计缺乏一致性",
                "没有考虑实现成本"
            ],
            "warnings": [
                "避免过度设计",
                "注意可访问性要求",
                "考虑不同设备和屏幕尺寸"
            ],
            "sub_domains": {
                "ui_design": "界面设计：关注布局、配色、交互元素",
                "ux_design": "体验设计：关注用户旅程、痛点、满意度",
                "product_design": "产品设计：关注功能定义、价值主张、差异化"
            }
        },
        "business": {
            "name": "商业问题",
            "name_en": "Business Problem",
            "icon": "💼",
            "description": "涉及商业策略、市场分析、运营管理等方面的问题",
            "description_en": "Problems involving business strategy, market analysis, operations management, etc.",
            "key_points": [
                "关注商业可行性和投资回报",
                "考虑市场和竞争因素",
                "检查风险和合规性",
                "评估战略契合度"
            ],
            "key_points_en": [
                "Focus on business viability and ROI",
                "Consider market and competitive factors",
                "Check risks and compliance",
                "Evaluate strategic fit"
            ],
            "dimension_focus": {
                "feasibility": "high",
                "progress": "high",
                "completeness": "medium",
                "creativity": "medium",
                "coherence": "medium"
            },
            "evaluation_criteria": [
                {"name": "商业可行性", "weight": 0.3, "description": "方案是否具有商业价值"},
                {"name": "市场分析", "weight": 0.2, "description": "对市场的理解是否准确"},
                {"name": "风险评估", "weight": 0.2, "description": "是否识别并评估了风险"},
                {"name": "投资回报", "weight": 0.15, "description": "预期回报是否合理"},
                {"name": "执行可行性", "weight": 0.15, "description": "方案是否可执行"}
            ],
            "good_examples": [
                "有清晰的商业模式和盈利路径",
                "考虑了竞争格局和差异化策略",
                "有具体的执行计划和里程碑"
            ],
            "bad_examples": [
                "缺乏市场验证",
                "忽视竞争和风险",
                "财务预测不切实际"
            ],
            "warnings": [
                "警惕过度乐观的预测",
                "注意合规和法律风险",
                "考虑经济周期和外部环境"
            ],
            "sub_domains": {
                "strategy": "战略规划：关注愿景、定位、竞争优势",
                "marketing": "市场营销：关注客户获取、品牌建设、渠道策略",
                "operations": "运营管理：关注流程优化、成本控制、效率提升",
                "finance": "财务管理：关注资金规划、成本结构、盈利模型"
            }
        },
        "scientific": {
            "name": "科学问题",
            "name_en": "Scientific Problem",
            "icon": "🔬",
            "description": "涉及科学研究、实验设计、理论验证等方面的问题",
            "description_en": "Problems involving scientific research, experimental design, theory validation, etc.",
            "key_points": [
                "关注科学方法和可重复性",
                "考虑实验设计的严谨性",
                "检查假设和变量控制",
                "评估结论的普适性"
            ],
            "key_points_en": [
                "Focus on scientific method and reproducibility",
                "Consider rigor of experimental design",
                "Check hypotheses and variable control",
                "Evaluate generalizability of conclusions"
            ],
            "dimension_focus": {
                "coherence": "high",
                "completeness": "high",
                "feasibility": "medium",
                "progress": "medium",
                "creativity": "medium"
            },
            "evaluation_criteria": [
                {"name": "科学性", "weight": 0.3, "description": "方法是否符合科学规范"},
                {"name": "可重复性", "weight": 0.25, "description": "实验是否可以重复"},
                {"name": "严谨性", "weight": 0.2, "description": "推理过程是否严谨"},
                {"name": "创新性", "weight": 0.15, "description": "是否有新的发现或方法"},
                {"name": "影响力", "weight": 0.1, "description": "对领域的潜在影响"}
            ],
            "good_examples": [
                "有明确的研究假设和验证方法",
                "控制了关键变量",
                "结果具有统计显著性"
            ],
            "bad_examples": [
                "实验设计有明显漏洞",
                "结论超出数据支持范围",
                "忽略了对照组或控制变量"
            ],
            "warnings": [
                "注意样本偏差",
                "警惕p-hacking",
                "考虑伦理审查要求"
            ],
            "sub_domains": {
                "experimental": "实验科学：关注实验设计、数据收集、统计分析",
                "theoretical": "理论科学：关注模型构建、数学推导、预测验证",
                "applied": "应用科学：关注实际应用、技术转化、社会影响"
            }
        },
        "creative": {
            "name": "创意问题",
            "name_en": "Creative Problem",
            "icon": "✨",
            "description": "涉及创意生成、内容创作、艺术表达等方面的问题",
            "description_en": "Problems involving idea generation, content creation, artistic expression, etc.",
            "key_points": [
                "关注创意的原创性和独特性",
                "考虑受众和传播效果",
                "检查创意的可执行性",
                "评估创意的感染力"
            ],
            "key_points_en": [
                "Focus on originality and uniqueness",
                "Consider audience and impact",
                "Check executability of ideas",
                "Evaluate emotional impact"
            ],
            "dimension_focus": {
                "creativity": "high",
                "progress": "medium",
                "completeness": "medium",
                "feasibility": "low",
                "coherence": "low"
            },
            "evaluation_criteria": [
                {"name": "原创性", "weight": 0.35, "description": "创意是否新颖独特"},
                {"name": "感染力", "weight": 0.25, "description": "是否能引起共鸣"},
                {"name": "完整性", "weight": 0.2, "description": "创意是否完整表达"},
                {"name": "可行性", "weight": 0.1, "description": "创意是否可以实现"},
                {"name": "传播性", "weight": 0.1, "description": "是否易于传播"}
            ],
            "good_examples": [
                "提出了新颖独特的创意视角",
                "创意具有情感共鸣",
                "考虑了受众和场景"
            ],
            "bad_examples": [
                "创意缺乏新意，过于常规",
                "脱离受众和实际场景",
                "创意过于抽象难以落地"
            ],
            "warnings": [
                "避免为创新而创新",
                "注意文化敏感性",
                "考虑版权和原创性"
            ],
            "sub_domains": {
                "content": "内容创作：关注文案、故事、叙事",
                "visual": "视觉创意：关注图像、视频、动画",
                "concept": "概念创意：关注品牌、活动、体验"
            }
        }
    }
    
    def _build_domain_evaluation_guidance(
        self, 
        problem_domain: Optional[str],
        sub_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        beam_state: Optional[dict] = None,
        language: str = "zh",
        include_examples: bool = True,
        include_warnings: bool = True,
        include_criteria: bool = False,
        output_format: str = "markdown"
    ) -> str:
        """
        构建领域特定的评估指导 - 生产级增强版
        
        特性：
        1. 支持多种领域和子领域
        2. 上下文感知的指导内容
        3. 多语言支持
        4. 可配置的内容组件
        5. 领域特定的评估标准
        
        Args:
            problem_domain: 问题领域
            sub_domain: 子领域
            current_depth: 当前深度（用于上下文感知）
            beam_state: 束状态（用于上下文感知）
            language: 语言（zh/en）
            include_examples: 是否包含示例
            include_warnings: 是否包含警告
            include_criteria: 是否包含详细评估标准
            output_format: 输出格式
        
        Returns:
            领域评估指导文本
        """
        if not problem_domain:
            return ""
        
        # 获取领域配置
        domain_config = self._DOMAIN_EVALUATION_GUIDANCE.get(problem_domain)
        if not domain_config:
            return self._build_unknown_domain_guidance(problem_domain, language)
        
        # 获取格式配置
        fmt = self._OUTPUT_FORMATS.get(output_format, self._OUTPUT_FORMATS["markdown"])
        is_english = language == "en"
        
        lines = []
        
        # 标题
        domain_name = domain_config.get("name_en" if is_english else "name", problem_domain)
        icon = domain_config.get("icon", "📋")
        
        header = f"Evaluation Focus for {domain_name}" if is_english else f"{domain_name}评估要点"
        lines.append(f"{fmt['header_prefix']}{icon} {header}\n")
        
        # 领域描述
        description = domain_config.get("description_en" if is_english else "description", "")
        if description:
            lines.append(f"{description}\n")
        
        # 核心要点
        key_points = domain_config.get("key_points_en" if is_english else "key_points", [])
        if key_points:
            points_header = "Key Evaluation Points" if is_english else "核心评估要点"
            lines.append(f"{fmt['subheader_prefix']}{points_header}\n")
            for point in key_points:
                lines.append(f"{fmt['list_prefix']}{point}")
            lines.append("")
        
        # 维度关注度
        dimension_focus = domain_config.get("dimension_focus", {})
        if dimension_focus:
            focus_text = self._build_dimension_focus_text(dimension_focus, fmt, is_english)
            if focus_text:
                lines.append(focus_text)
        
        # 子领域说明
        if sub_domain:
            sub_domains = domain_config.get("sub_domains", {})
            if sub_domain in sub_domains:
                sub_header = f"Sub-domain: {sub_domain}" if is_english else f"子领域: {sub_domain}"
                lines.append(f"{fmt['subheader_prefix']}{sub_header}\n")
                lines.append(f"{sub_domains[sub_domain]}\n")
        
        # 评估标准
        if include_criteria:
            criteria = domain_config.get("evaluation_criteria", [])
            if criteria:
                criteria_text = self._build_criteria_text(criteria, fmt, is_english)
                lines.append(criteria_text)
        
        # 示例
        if include_examples:
            examples_text = self._build_domain_examples_text(domain_config, fmt, is_english)
            if examples_text:
                lines.append(examples_text)
        
        # 警告
        if include_warnings:
            warnings = domain_config.get("warnings", [])
            if warnings:
                warnings_text = self._build_domain_warnings_text(warnings, fmt, is_english)
                lines.append(warnings_text)
        
        # 上下文相关指导
        context_guidance = self._build_domain_context_guidance(
            domain_config, current_depth, beam_state, fmt, is_english
        )
        if context_guidance:
            lines.append(context_guidance)
        
        return "\n".join(lines)
    
    def _build_unknown_domain_guidance(self, problem_domain: str, language: str) -> str:
        """
        构建未知领域的通用指导
        
        Args:
            problem_domain: 领域名称
            language: 语言
        
        Returns:
            通用指导文本
        """
        is_english = language == "en"
        
        if is_english:
            return f"""## Evaluation Guidance for {problem_domain}

This domain is not pre-configured. Please use general evaluation principles:

- Focus on problem relevance and progress
- Consider feasibility and practicality
- Evaluate creativity and innovation
- Check logical coherence
- Assess completeness of the solution
"""
        else:
            return f"""## {problem_domain} 评估指导

该领域尚未预配置。请使用通用评估原则：

- 关注问题相关性和进展
- 考虑可行性和实用性
- 评估创意和创新性
- 检查逻辑连贯性
- 评估解决方案的完整性
"""
    
    def _build_dimension_focus_text(
        self, 
        dimension_focus: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建维度关注度文本
        
        Args:
            dimension_focus: 维度关注度配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            关注度文本
        """
        focus_levels = {
            "high": ("🔴", "High" if is_english else "高"),
            "medium": ("🟡", "Medium" if is_english else "中"),
            "low": ("🟢", "Low" if is_english else "低")
        }
        
        dimension_names = {
            "progress": "Progress" if is_english else "进展性",
            "feasibility": "Feasibility" if is_english else "可行性",
            "creativity": "Creativity" if is_english else "创造性",
            "completeness": "Completeness" if is_english else "完整性",
            "coherence": "Coherence" if is_english else "连贯性"
        }
        
        header = "Dimension Focus" if is_english else "维度关注度"
        lines = [f"{fmt['subheader_prefix']}{header}\n"]
        
        for dim_id, level in dimension_focus.items():
            indicator, level_text = focus_levels.get(level, ("⚪", level))
            dim_name = dimension_names.get(dim_id, dim_id)
            lines.append(f"{fmt['list_prefix']}{indicator} {dim_name}: {level_text}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_criteria_text(
        self, 
        criteria: list, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建评估标准文本
        
        Args:
            criteria: 评估标准列表
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            评估标准文本
        """
        header = "Evaluation Criteria" if is_english else "详细评估标准"
        lines = [f"{fmt['subheader_prefix']}{header}\n"]
        
        for c in criteria:
            name = c.get("name", "")
            weight = c.get("weight", 0)
            description = c.get("description", "")
            weight_pct = int(weight * 100)
            
            lines.append(f"{fmt['list_prefix']}{fmt['bold']}{name}{fmt['bold']} ({weight_pct}%)")
            lines.append(f"{fmt['indent']}{description}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_domain_examples_text(
        self, 
        domain_config: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建领域示例文本
        
        Args:
            domain_config: 领域配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            示例文本
        """
        good_examples = domain_config.get("good_examples", [])
        bad_examples = domain_config.get("bad_examples", [])
        
        if not good_examples and not bad_examples:
            return ""
        
        lines = []
        
        # 好的示例
        if good_examples:
            good_header = "Good Examples" if is_english else "优秀思维示例"
            lines.append(f"{fmt['subheader_prefix']}✅ {good_header}\n")
            for example in good_examples:
                lines.append(f"{fmt['list_prefix']}{example}")
            lines.append("")
        
        # 不好的示例
        if bad_examples:
            bad_header = "Examples to Avoid" if is_english else "应避免的情况"
            lines.append(f"{fmt['subheader_prefix']}❌ {bad_header}\n")
            for example in bad_examples:
                lines.append(f"{fmt['list_prefix']}{example}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _build_domain_warnings_text(
        self, 
        warnings: list, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建领域警告文本
        
        Args:
            warnings: 警告列表
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            警告文本
        """
        if not warnings:
            return ""
        
        header = "Cautions" if is_english else "注意事项"
        lines = [f"{fmt['subheader_prefix']}⚠️ {header}\n"]
        
        for warning in warnings:
            lines.append(f"{fmt['list_prefix']}{warning}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_domain_context_guidance(
        self,
        domain_config: dict,
        current_depth: Optional[int],
        beam_state: Optional[dict],
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建上下文相关的领域指导
        
        Args:
            domain_config: 领域配置
            current_depth: 当前深度
            beam_state: 束状态
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            上下文指导文本
        """
        guidance_items = []
        
        # 深度相关指导
        if current_depth is not None:
            if current_depth == 0:
                guidance_items.append(
                    "Early stage: Focus on exploring different approaches within this domain"
                    if is_english else
                    "初期阶段：重点探索该领域内的不同方法"
                )
            elif current_depth >= self.max_depth - 1:
                guidance_items.append(
                    "Late stage: Prioritize domain-specific completeness and feasibility"
                    if is_english else
                    "后期阶段：优先确保领域特定的完整性和可行性"
                )
        
        # 束状态相关指导
        if beam_state:
            avg_score = beam_state.get("avg_score", 0)
            if avg_score < 5:
                dim_focus = domain_config.get("dimension_focus", {})
                high_priority_dims = [d for d, l in dim_focus.items() if l == "high"]
                if high_priority_dims:
                    dims_text = ", ".join(high_priority_dims)
                    guidance_items.append(
                        f"Low scores: Focus on improving {dims_text}"
                        if is_english else
                        f"分数偏低：重点改善 {dims_text}"
                    )
        
        if not guidance_items:
            return ""
        
        header = "Context-Specific Guidance" if is_english else "上下文特定指导"
        lines = [f"{fmt['subheader_prefix']}📍 {header}\n"]
        for item in guidance_items:
            lines.append(f"{fmt['list_prefix']}{item}")
        lines.append("")
        
        return "\n".join(lines)
    
    def get_domain_evaluation_guidance(self, problem_domain: str) -> dict:
        """
        获取领域的完整评估指导配置
        
        Args:
            problem_domain: 领域名称
        
        Returns:
            领域配置字典
        """
        return self._DOMAIN_EVALUATION_GUIDANCE.get(problem_domain, {}).copy()
    
    def get_available_domains(self) -> list[str]:
        """
        获取所有可用的领域列表
        
        Returns:
            领域ID列表
        """
        return list(self._DOMAIN_EVALUATION_GUIDANCE.keys())
    
    def get_domain_sub_domains(self, problem_domain: str) -> dict:
        """
        获取领域的子领域配置
        
        Args:
            problem_domain: 领域名称
        
        Returns:
            子领域字典
        """
        domain_config = self._DOMAIN_EVALUATION_GUIDANCE.get(problem_domain, {})
        return domain_config.get("sub_domains", {}).copy()
    
    def add_custom_domain(
        self,
        domain_id: str,
        name: str,
        description: str,
        key_points: list[str],
        dimension_focus: Optional[dict] = None,
        evaluation_criteria: Optional[list] = None,
        good_examples: Optional[list] = None,
        bad_examples: Optional[list] = None,
        warnings: Optional[list] = None,
        sub_domains: Optional[dict] = None,
        icon: str = "📋"
    ) -> None:
        """
        添加自定义领域配置
        
        Args:
            domain_id: 领域ID
            name: 领域名称
            description: 领域描述
            key_points: 核心要点列表
            dimension_focus: 维度关注度
            evaluation_criteria: 评估标准
            good_examples: 好的示例
            bad_examples: 不好的示例
            warnings: 警告信息
            sub_domains: 子领域
            icon: 图标
        """
        self._DOMAIN_EVALUATION_GUIDANCE[domain_id] = {
            "name": name,
            "icon": icon,
            "description": description,
            "key_points": key_points,
            "dimension_focus": dimension_focus or {
                "progress": "medium",
                "feasibility": "medium",
                "creativity": "medium",
                "completeness": "medium",
                "coherence": "medium"
            },
            "evaluation_criteria": evaluation_criteria or [],
            "good_examples": good_examples or [],
            "bad_examples": bad_examples or [],
            "warnings": warnings or [],
            "sub_domains": sub_domains or {}
        }
        
        logger.info("Added custom domain: %s", domain_id)
    
    def build_domain_comparison_text(
        self, 
        domains: list[str],
        language: str = "zh"
    ) -> str:
        """
        构建多领域对比文本
        
        Args:
            domains: 领域列表
            language: 语言
        
        Returns:
            对比文本
        """
        is_english = language == "en"
        
        header = "Domain Comparison" if is_english else "领域对比"
        lines = [f"## {header}\n"]
        
        # 表头
        if is_english:
            lines.append("| Domain | Focus | Key Dimension |")
        else:
            lines.append("| 领域 | 关注点 | 关键维度 |")
        lines.append("|--------|--------|------------|")
        
        for domain_id in domains:
            config = self._DOMAIN_EVALUATION_GUIDANCE.get(domain_id)
            if not config:
                continue
            
            name = config.get("name_en" if is_english else "name", domain_id)
            icon = config.get("icon", "📋")
            
            # 获取关键维度
            dim_focus = config.get("dimension_focus", {})
            high_dims = [d for d, l in dim_focus.items() if l == "high"]
            key_dim = ", ".join(high_dims[:2]) if high_dims else "-"
            
            # 获取首要关注点
            key_points = config.get("key_points_en" if is_english else "key_points", [])
            focus = key_points[0][:30] + "..." if key_points and len(key_points[0]) > 30 else (key_points[0] if key_points else "-")
            
            lines.append(f"| {icon} {name} | {focus} | {key_dim} |")
        
        return "\n".join(lines)
    
    # 深度阶段配置
    _DEPTH_STAGE_CONFIG = {
        "initial": {
            "name": "探索初期",
            "name_en": "Initial Exploration",
            "icon": "🌱",
            "description": "思维树的起点，重点是理解问题和发散探索",
            "description_en": "Starting point of the thought tree, focus on understanding the problem and divergent exploration",
            "key_focus": ["开创性", "方向正确性", "多样性"],
            "key_focus_en": ["Originality", "Directional correctness", "Diversity"],
            "dimension_priorities": {
                "creativity": "high",
                "progress": "high",
                "feasibility": "medium",
                "completeness": "low",
                "coherence": "medium"
            },
            "evaluation_tips": [
                "鼓励大胆的假设和探索",
                "不要过早否定看似不完整的思路",
                "关注思维是否打开了新的可能性"
            ],
            "evaluation_tips_en": [
                "Encourage bold hypotheses and exploration",
                "Don't prematurely reject seemingly incomplete ideas",
                "Focus on whether the thought opens new possibilities"
            ],
            "warnings": [
                "避免在初期就追求完美解决方案",
                "警惕过早收敛"
            ],
            "warnings_en": [
                "Avoid pursuing perfect solutions at this stage",
                "Beware of premature convergence"
            ],
            "score_adjustments": {
                "creativity_bonus": 0.1,
                "completeness_penalty_reduction": 0.5
            }
        },
        "early": {
            "name": "方向验证",
            "name_en": "Direction Validation",
            "icon": "🌿",
            "description": "验证初步方向，开始深入具体路径",
            "description_en": "Validate initial directions, start diving into specific paths",
            "key_focus": ["进展性", "可行性", "逻辑连贯"],
            "key_focus_en": ["Progress", "Feasibility", "Logical coherence"],
            "dimension_priorities": {
                "progress": "high",
                "feasibility": "high",
                "creativity": "medium",
                "completeness": "medium",
                "coherence": "high"
            },
            "evaluation_tips": [
                "关注思维是否在正确方向上推进",
                "开始考虑实现的可行性",
                "检查与之前思维的逻辑连贯性"
            ],
            "evaluation_tips_en": [
                "Focus on whether the thought is progressing in the right direction",
                "Start considering implementation feasibility",
                "Check logical coherence with previous thoughts"
            ],
            "warnings": [
                "不要被单一方向锁定",
                "保持对其他可能性的开放"
            ],
            "warnings_en": [
                "Don't get locked into a single direction",
                "Stay open to other possibilities"
            ],
            "score_adjustments": {
                "progress_bonus": 0.1,
                "coherence_bonus": 0.05
            }
        },
        "middle": {
            "name": "深入探索",
            "name_en": "Deep Exploration",
            "icon": "🌳",
            "description": "在有价值的方向上深入，平衡探索与聚焦",
            "description_en": "Go deeper in valuable directions, balance exploration and focus",
            "key_focus": ["均衡评估", "推进作用", "质量提升"],
            "key_focus_en": ["Balanced evaluation", "Advancement", "Quality improvement"],
            "dimension_priorities": {
                "progress": "high",
                "feasibility": "high",
                "creativity": "medium",
                "completeness": "medium",
                "coherence": "high"
            },
            "evaluation_tips": [
                "均衡考虑各个评估维度",
                "关注思维的实质性推进",
                "开始重视解决方案的完整性"
            ],
            "evaluation_tips_en": [
                "Consider all evaluation dimensions in balance",
                "Focus on substantive progress",
                "Start emphasizing solution completeness"
            ],
            "warnings": [
                "避免原地踏步",
                "警惕看似推进但实际绕圈的思维"
            ],
            "warnings_en": [
                "Avoid stagnation",
                "Beware of thoughts that seem to progress but actually circle back"
            ],
            "score_adjustments": {}
        },
        "late": {
            "name": "方案收敛",
            "name_en": "Solution Convergence",
            "icon": "🎯",
            "description": "聚焦于形成完整解决方案，严格评估质量",
            "description_en": "Focus on forming complete solutions, strictly evaluate quality",
            "key_focus": ["完整性", "可执行性", "问题解决"],
            "key_focus_en": ["Completeness", "Executability", "Problem solving"],
            "dimension_priorities": {
                "completeness": "high",
                "feasibility": "high",
                "progress": "medium",
                "creativity": "low",
                "coherence": "high"
            },
            "evaluation_tips": [
                "严格评估解决方案的完整性",
                "确保方案可以实际执行",
                "验证是否真正解决了核心问题"
            ],
            "evaluation_tips_en": [
                "Strictly evaluate solution completeness",
                "Ensure the solution is executable",
                "Verify it truly solves the core problem"
            ],
            "warnings": [
                "不要为了完成而降低质量标准",
                "警惕表面完整但实际空洞的方案"
            ],
            "warnings_en": [
                "Don't lower quality standards just to finish",
                "Beware of superficially complete but hollow solutions"
            ],
            "score_adjustments": {
                "completeness_bonus": 0.15,
                "feasibility_bonus": 0.1,
                "creativity_penalty": 0.05
            }
        },
        "final": {
            "name": "最终收尾",
            "name_en": "Final Stage",
            "icon": "🏁",
            "description": "最后一层，必须形成可交付的解决方案",
            "description_en": "Final layer, must form a deliverable solution",
            "key_focus": ["解决方案质量", "可交付性", "核心问题"],
            "key_focus_en": ["Solution quality", "Deliverability", "Core problem"],
            "dimension_priorities": {
                "completeness": "critical",
                "feasibility": "critical",
                "progress": "low",
                "creativity": "low",
                "coherence": "high"
            },
            "evaluation_tips": [
                "这是最后的机会，必须形成解决方案",
                "对质量的要求应该最为严格",
                "确保方案能够直接使用"
            ],
            "evaluation_tips_en": [
                "This is the last chance, must form a solution",
                "Quality requirements should be strictest",
                "Ensure the solution is immediately usable"
            ],
            "warnings": [
                "不接受不完整的方案",
                "必须解决核心问题"
            ],
            "warnings_en": [
                "Incomplete solutions are not acceptable",
                "Must solve the core problem"
            ],
            "score_adjustments": {
                "completeness_bonus": 0.2,
                "feasibility_bonus": 0.15,
                "incomplete_penalty": 0.3
            }
        }
    }
    
    def _build_depth_evaluation_guidance(
        self, 
        current_depth: int,
        max_depth: Optional[int] = None,
        beam_state: Optional[dict] = None,
        problem_domain: Optional[str] = None,
        language: str = "zh",
        include_tips: bool = True,
        include_warnings: bool = True,
        include_progress: bool = True,
        include_transition: bool = True,
        output_format: str = "markdown"
    ) -> str:
        """
        构建深度感知的评估指导 - 生产级增强版
        
        特性：
        1. 支持多个深度阶段的精细指导
        2. 上下文感知的自适应内容
        3. 多语言支持
        4. 进度可视化
        5. 阶段过渡指导
        6. 基于搜索状态的动态调整
        
        Args:
            current_depth: 当前深度
            max_depth: 最大深度（默认使用实例配置）
            beam_state: 束状态（用于自适应指导）
            problem_domain: 问题领域（用于领域特定调整）
            language: 语言（zh/en）
            include_tips: 是否包含评估提示
            include_warnings: 是否包含警告
            include_progress: 是否包含进度可视化
            include_transition: 是否包含阶段过渡指导
            output_format: 输出格式
        
        Returns:
            深度评估指导文本
        """
        max_depth = max_depth or self.max_depth
        is_english = language == "en"
        fmt = self._OUTPUT_FORMATS.get(output_format, self._OUTPUT_FORMATS["markdown"])
        
        # 确定当前阶段
        stage = self._determine_depth_stage(current_depth, max_depth)
        stage_config = self._DEPTH_STAGE_CONFIG.get(stage, self._DEPTH_STAGE_CONFIG["middle"])
        
        lines = []
        
        # 标题
        stage_name = stage_config.get("name_en" if is_english else "name", stage)
        icon = stage_config.get("icon", "📍")
        
        header = f"Evaluation Focus: {stage_name} (Depth {current_depth + 1}/{max_depth})" if is_english else \
                 f"当前阶段评估重点：{stage_name}（第{current_depth + 1}层/共{max_depth}层）"
        lines.append(f"{fmt['header_prefix']}{icon} {header}\n")
        
        # 进度可视化
        if include_progress:
            progress_text = self._build_depth_progress_visualization(
                current_depth, max_depth, stage, fmt, is_english
            )
            lines.append(progress_text)
        
        # 阶段描述
        description = stage_config.get("description_en" if is_english else "description", "")
        if description:
            lines.append(f"{description}\n")
        
        # 核心关注点
        key_focus = stage_config.get("key_focus_en" if is_english else "key_focus", [])
        if key_focus:
            focus_header = "Key Focus Areas" if is_english else "核心关注点"
            lines.append(f"{fmt['subheader_prefix']}{focus_header}\n")
            for focus in key_focus:
                lines.append(f"{fmt['list_prefix']}{fmt['bold']}{focus}{fmt['bold']}")
            lines.append("")
        
        # 维度优先级
        dimension_priorities = stage_config.get("dimension_priorities", {})
        if dimension_priorities:
            priorities_text = self._build_dimension_priorities_text(
                dimension_priorities, fmt, is_english
            )
            lines.append(priorities_text)
        
        # 评估提示
        if include_tips:
            tips = stage_config.get("evaluation_tips_en" if is_english else "evaluation_tips", [])
            if tips:
                tips_header = "Evaluation Tips" if is_english else "评估提示"
                lines.append(f"{fmt['subheader_prefix']}💡 {tips_header}\n")
                for tip in tips:
                    lines.append(f"{fmt['list_prefix']}{tip}")
                lines.append("")
        
        # 警告
        if include_warnings:
            warnings = stage_config.get("warnings_en" if is_english else "warnings", [])
            if warnings:
                warnings_header = "Cautions" if is_english else "注意事项"
                lines.append(f"{fmt['subheader_prefix']}⚠️ {warnings_header}\n")
                for warning in warnings:
                    lines.append(f"{fmt['list_prefix']}{warning}")
                lines.append("")
        
        # 上下文感知的自适应指导
        if beam_state:
            adaptive_text = self._build_adaptive_depth_guidance(
                stage, beam_state, fmt, is_english
            )
            if adaptive_text:
                lines.append(adaptive_text)
        
        # 领域特定的深度调整
        if problem_domain:
            domain_depth_text = self._build_domain_depth_guidance(
                stage, problem_domain, fmt, is_english
            )
            if domain_depth_text:
                lines.append(domain_depth_text)
        
        # 阶段过渡指导
        if include_transition:
            transition_text = self._build_stage_transition_guidance(
                current_depth, max_depth, stage, fmt, is_english
            )
            if transition_text:
                lines.append(transition_text)
        
        return "\n".join(lines)
    
    def _determine_depth_stage(self, current_depth: int, max_depth: int) -> str:
        """
        确定当前深度所处的阶段
        
        Args:
            current_depth: 当前深度
            max_depth: 最大深度
        
        Returns:
            阶段名称
        """
        if max_depth <= 1:
            return "final"
        
        progress = current_depth / (max_depth - 1) if max_depth > 1 else 1.0
        
        if current_depth == 0:
            return "initial"
        elif current_depth == max_depth - 1:
            return "final"
        elif progress < 0.25:
            return "early"
        elif progress < 0.75:
            return "middle"
        else:
            return "late"
    
    def _build_depth_progress_visualization(
        self, 
        current_depth: int, 
        max_depth: int,
        stage: str,
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建深度进度可视化
        
        Args:
            current_depth: 当前深度
            max_depth: 最大深度
            stage: 当前阶段
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            进度可视化文本
        """
        # 获取格式元素
        bold = fmt.get("bold", "**")
        list_prefix = fmt.get("list_prefix", "- ")
        
        # 计算进度
        progress = (current_depth + 1) / max_depth
        progress_pct = int(progress * 100)
        
        # 进度条
        bar_length = 20
        filled = int(bar_length * progress)
        bar = "█" * filled + "░" * (bar_length - filled)
        
        # 阶段标记
        stage_icons = {
            "initial": "🌱",
            "early": "🌿",
            "middle": "🌳",
            "late": "🎯",
            "final": "🏁"
        }
        stage_icon = stage_icons.get(stage, "📍")
        
        # 构建文本
        lines = []
        
        progress_label = "Search Progress" if is_english else "搜索进度"
        lines.append(f"{list_prefix}{bold}{progress_label}{bold}: [{bar}] {progress_pct}% {stage_icon}")
        
        # 深度标尺
        depth_labels = []
        for i in range(max_depth):
            if i == current_depth:
                depth_labels.append(f"[{i+1}]")
            else:
                depth_labels.append(f" {i+1} ")
        
        depth_line = " → ".join(depth_labels)
        depth_label = "Depth" if is_english else "深度"
        lines.append(f"{list_prefix}{bold}{depth_label}{bold}: {depth_line}")
        
        # 剩余层数提示
        remaining = max_depth - current_depth - 1
        if remaining > 0:
            remaining_text = f"Remaining: {remaining} layer(s)" if is_english else f"剩余: {remaining} 层"
        else:
            remaining_text = "Final layer!" if is_english else "最后一层！"
        lines.append(f"{list_prefix}{bold}{remaining_text}{bold}\n")
        
        return "\n".join(lines)
    
    def _build_dimension_priorities_text(
        self, 
        priorities: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建维度优先级文本
        
        Args:
            priorities: 优先级配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            优先级文本
        """
        priority_indicators = {
            "critical": ("🔴", "Critical" if is_english else "关键"),
            "high": ("🟠", "High" if is_english else "高"),
            "medium": ("🟡", "Medium" if is_english else "中"),
            "low": ("🟢", "Low" if is_english else "低")
        }
        
        dimension_names = {
            "progress": "Progress" if is_english else "进展性",
            "feasibility": "Feasibility" if is_english else "可行性",
            "creativity": "Creativity" if is_english else "创造性",
            "completeness": "Completeness" if is_english else "完整性",
            "coherence": "Coherence" if is_english else "连贯性"
        }
        
        header = "Dimension Priorities at This Stage" if is_english else "本阶段维度优先级"
        lines = [f"{fmt['subheader_prefix']}{header}\n"]
        
        # 按优先级排序
        priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        sorted_dims = sorted(
            priorities.items(), 
            key=lambda x: priority_order.get(x[1], 99)
        )
        
        for dim_id, priority in sorted_dims:
            indicator, priority_text = priority_indicators.get(priority, ("⚪", priority))
            dim_name = dimension_names.get(dim_id, dim_id)
            lines.append(f"{fmt['list_prefix']}{indicator} {dim_name}: {priority_text}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_adaptive_depth_guidance(
        self,
        stage: str,
        beam_state: dict,
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建基于束状态的自适应深度指导
        
        Args:
            stage: 当前阶段
            beam_state: 束状态
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            自适应指导文本
        """
        guidance_items = []
        
        avg_score = beam_state.get("avg_score", 0)
        max_score = beam_state.get("max_score", 0)
        score_trend = beam_state.get("score_trend", "stable")
        solutions_found = beam_state.get("solutions_found", 0)
        diversity_score = beam_state.get("diversity_score", 1.0)
        
        # 根据分数趋势给出指导
        if score_trend == "down":
            if stage in ["initial", "early"]:
                guidance_items.append(
                    "Scores declining: Try more diverse exploration directions"
                    if is_english else
                    "分数呈下降趋势：尝试更多样化的探索方向"
                )
            else:
                guidance_items.append(
                    "Scores declining: May need to backtrack and try different approaches"
                    if is_english else
                    "分数呈下降趋势：可能需要回溯尝试不同方向"
                )
        elif score_trend == "up":
            guidance_items.append(
                "Scores improving: Current direction looks promising"
                if is_english else
                "分数呈上升趋势：当前方向看起来有希望"
            )
        
        # 根据平均分给出指导
        if avg_score < 4:
            guidance_items.append(
                "Low average score: Need significant improvement, consider major direction changes"
                if is_english else
                "平均分较低：需要显著改进，考虑重大方向调整"
            )
        elif avg_score >= 7:
            guidance_items.append(
                "High average score: Quality is good, focus on refinement"
                if is_english else
                "平均分较高：质量良好，专注于完善"
            )
        
        # 根据多样性给出指导
        if diversity_score < 0.3 and stage in ["initial", "early", "middle"]:
            guidance_items.append(
                "Low diversity: Encourage more varied approaches"
                if is_english else
                "多样性不足：鼓励更多不同的方法"
            )
        
        # 根据已发现解决方案给出指导
        if solutions_found > 0:
            if stage in ["late", "final"]:
                guidance_items.append(
                    f"Found {solutions_found} solution(s): Focus on quality improvement"
                    if is_english else
                    f"已发现 {solutions_found} 个解决方案：专注于质量提升"
                )
            else:
                guidance_items.append(
                    f"Found {solutions_found} solution(s): Consider exploring alternatives for comparison"
                    if is_english else
                    f"已发现 {solutions_found} 个解决方案：考虑探索替代方案进行比较"
                )
        
        # 根据最高分给出指导
        if max_score >= 8 and stage in ["middle", "late"]:
            guidance_items.append(
                "High-scoring thoughts exist: Build upon the best directions"
                if is_english else
                "存在高分思维：在最佳方向上继续深入"
            )
        
        if not guidance_items:
            return ""
        
        header = "Adaptive Guidance Based on Current State" if is_english else "基于当前状态的自适应指导"
        lines = [f"{fmt['subheader_prefix']}📊 {header}\n"]
        for item in guidance_items:
            lines.append(f"{fmt['list_prefix']}{item}")
        lines.append("")
        
        return "\n".join(lines)
    
    def _build_domain_depth_guidance(
        self,
        stage: str,
        problem_domain: str,
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建领域特定的深度阶段指导
        
        Args:
            stage: 当前阶段
            problem_domain: 问题领域
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            领域深度指导文本
        """
        # 领域-阶段特定指导
        domain_stage_guidance = {
            "technical": {
                "initial": "技术问题初期：广泛考虑不同技术方案" if not is_english else "Technical initial: Consider various technical solutions",
                "early": "技术问题早期：评估技术可行性和架构选择" if not is_english else "Technical early: Evaluate technical feasibility and architecture choices",
                "middle": "技术问题中期：深入实现细节和性能考量" if not is_english else "Technical middle: Dive into implementation details and performance",
                "late": "技术问题后期：确保方案完整且可实现" if not is_english else "Technical late: Ensure solution is complete and implementable",
                "final": "技术问题收尾：验证所有技术细节和边界情况" if not is_english else "Technical final: Verify all technical details and edge cases"
            },
            "analytical": {
                "initial": "分析问题初期：明确分析框架和数据需求" if not is_english else "Analytical initial: Define analysis framework and data needs",
                "early": "分析问题早期：验证假设和分析方法" if not is_english else "Analytical early: Validate assumptions and analysis methods",
                "middle": "分析问题中期：深入分析并验证中间结论" if not is_english else "Analytical middle: Deepen analysis and verify intermediate conclusions",
                "late": "分析问题后期：综合结论并检验逻辑完整性" if not is_english else "Analytical late: Synthesize conclusions and check logical completeness",
                "final": "分析问题收尾：确保分析严谨且结论可靠" if not is_english else "Analytical final: Ensure rigorous analysis and reliable conclusions"
            },
            "design": {
                "initial": "设计问题初期：探索创意方向和用户需求" if not is_english else "Design initial: Explore creative directions and user needs",
                "early": "设计问题早期：评估设计方向的可行性" if not is_english else "Design early: Evaluate feasibility of design directions",
                "middle": "设计问题中期：细化设计并考虑用户体验" if not is_english else "Design middle: Refine design and consider user experience",
                "late": "设计问题后期：确保设计完整且一致" if not is_english else "Design late: Ensure design is complete and consistent",
                "final": "设计问题收尾：验证设计可实现且满足需求" if not is_english else "Design final: Verify design is implementable and meets requirements"
            },
            "business": {
                "initial": "商业问题初期：理解市场和商业机会" if not is_english else "Business initial: Understand market and business opportunities",
                "early": "商业问题早期：评估商业可行性和风险" if not is_english else "Business early: Evaluate business viability and risks",
                "middle": "商业问题中期：细化商业模式和执行计划" if not is_english else "Business middle: Refine business model and execution plan",
                "late": "商业问题后期：确保方案可执行且有回报" if not is_english else "Business late: Ensure solution is executable with returns",
                "final": "商业问题收尾：验证所有商业假设和关键指标" if not is_english else "Business final: Verify all business assumptions and key metrics"
            }
        }
        
        domain_guidance = domain_stage_guidance.get(problem_domain, {})
        stage_guidance = domain_guidance.get(stage)
        
        if not stage_guidance:
            return ""
        
        header = "Domain-Specific Guidance" if is_english else "领域特定指导"
        return f"{fmt['subheader_prefix']}🎯 {header}\n{fmt['list_prefix']}{stage_guidance}\n"
    
    def _build_stage_transition_guidance(
        self,
        current_depth: int,
        max_depth: int,
        current_stage: str,
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建阶段过渡指导
        
        Args:
            current_depth: 当前深度
            max_depth: 最大深度
            current_stage: 当前阶段
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            过渡指导文本
        """
        remaining = max_depth - current_depth - 1
        
        if remaining <= 0:
            return ""
        
        # 确定下一阶段
        next_stage = self._determine_depth_stage(current_depth + 1, max_depth)
        
        if next_stage == current_stage:
            return ""
        
        next_stage_config = self._DEPTH_STAGE_CONFIG.get(next_stage, {})
        next_stage_name = next_stage_config.get("name_en" if is_english else "name", next_stage)
        next_icon = next_stage_config.get("icon", "📍")
        
        # 过渡提示
        transition_tips = {
            ("initial", "early"): (
                "Moving from exploration to validation: Start focusing on feasibility"
                if is_english else
                "从探索转向验证：开始关注可行性"
            ),
            ("early", "middle"): (
                "Entering deep exploration: Balance between exploration and depth"
                if is_english else
                "进入深入探索：平衡探索广度和深度"
            ),
            ("middle", "late"): (
                "Approaching convergence: Prioritize completeness and quality"
                if is_english else
                "接近收敛阶段：优先考虑完整性和质量"
            ),
            ("late", "final"): (
                "Final stage ahead: Must produce a complete solution"
                if is_english else
                "即将进入最终阶段：必须产出完整解决方案"
            )
        }
        
        tip = transition_tips.get((current_stage, next_stage), "")
        
        if not tip:
            return ""
        
        header = "Next Stage Preview" if is_english else "下一阶段预告"
        lines = [f"{fmt['subheader_prefix']}🔜 {header}\n"]
        lines.append(f"{fmt['list_prefix']}{next_icon} {next_stage_name}")
        lines.append(f"{fmt['list_prefix']}{tip}")
        lines.append("")
        
        return "\n".join(lines)
    
    def get_depth_stage_config(self, stage: str) -> dict:
        """
        获取指定阶段的配置
        
        Args:
            stage: 阶段名称
        
        Returns:
            阶段配置字典
        """
        return self._DEPTH_STAGE_CONFIG.get(stage, {}).copy()


    def get_all_depth_stages(self) -> list[str]:
        """
        获取所有深度阶段列表
        
        Returns:
            阶段名称列表
        """
        return list(self._DEPTH_STAGE_CONFIG.keys())
    
    def get_stage_score_adjustments(self, stage: str) -> dict:
        """
        获取阶段的分数调整配置
        
        Args:
            stage: 阶段名称
        
        Returns:
            分数调整字典
        """
        stage_config = self._DEPTH_STAGE_CONFIG.get(stage, {})
        return stage_config.get("score_adjustments", {}).copy()
    
    def calculate_depth_adjusted_score(
        self, 
        base_score: float, 
        dimension: str,
        current_depth: int,
        max_depth: Optional[int] = None
    ) -> float:
        """
        计算深度调整后的分数
        
        Args:
            base_score: 基础分数
            dimension: 维度名称
            current_depth: 当前深度
            max_depth: 最大深度
        
        Returns:
            调整后的分数
        """
        max_depth = max_depth or self.max_depth
        stage = self._determine_depth_stage(current_depth, max_depth)
        adjustments = self.get_stage_score_adjustments(stage)
        
        # 查找适用的调整
        bonus_key = f"{dimension}_bonus"
        penalty_key = f"{dimension}_penalty"
        reduction_key = f"{dimension}_penalty_reduction"
        
        adjusted_score = base_score
        
        if bonus_key in adjustments:
            adjusted_score += adjustments[bonus_key]
        
        if penalty_key in adjustments and base_score < 5:
            adjusted_score -= adjustments[penalty_key]
        
        if reduction_key in adjustments and base_score < 5:
            # 减少惩罚
            penalty = 5 - base_score
            reduced_penalty = penalty * (1 - adjustments[reduction_key])
            adjusted_score = 5 - reduced_penalty
        
        # 确保分数在有效范围内
        return max(0.0, min(10.0, adjusted_score))
    
    # 解决方案判定标准预设
    _SOLUTION_CRITERIA_PRESETS = {
        "strict": {
            "name": "严格标准",
            "name_en": "Strict Criteria",
            "description": "适用于高风险、高要求的场景",
            "description_en": "Suitable for high-risk, high-requirement scenarios",
            "completeness_threshold": 9,
            "feasibility_threshold": 8,
            "coherence_threshold": 8,
            "overall_threshold": 8.5,
            "confidence_threshold": 0.85,
            "required_elements": [
                "明确的解决步骤",
                "可执行的方案", 
                "针对核心问题",
                "风险评估",
                "可验证的结果"
            ],
            "required_elements_en": [
                "Clear solution steps",
                "Executable plan",
                "Addresses core problem",
                "Risk assessment",
                "Verifiable results"
            ],
            "dimension_weights": {
                "completeness": 0.3,
                "feasibility": 0.3,
                "coherence": 0.2,
                "progress": 0.1,
                "creativity": 0.1
            }
        },
        "standard": {
            "name": "标准标准",
            "name_en": "Standard Criteria",
            "description": "适用于一般场景",
            "description_en": "Suitable for general scenarios",
            "completeness_threshold": 8,
            "feasibility_threshold": 7,
            "coherence_threshold": 7,
            "overall_threshold": 7.5,
            "confidence_threshold": 0.7,
            "required_elements": [
                "明确的解决步骤",
                "可执行的方案",
                "针对核心问题"
            ],
            "required_elements_en": [
                "Clear solution steps",
                "Executable plan",
                "Addresses core problem"
            ],
            "dimension_weights": {
                "completeness": 0.25,
                "feasibility": 0.25,
                "coherence": 0.2,
                "progress": 0.15,
                "creativity": 0.15
            }
        },
        "exploratory": {
            "name": "探索性标准",
            "name_en": "Exploratory Criteria",
            "description": "适用于创新探索、头脑风暴场景",
            "description_en": "Suitable for innovation exploration and brainstorming",
            "completeness_threshold": 6,
            "feasibility_threshold": 5,
            "coherence_threshold": 6,
            "overall_threshold": 6.0,
            "confidence_threshold": 0.5,
            "required_elements": [
                "核心思路",
                "基本可行性"
            ],
            "required_elements_en": [
                "Core idea",
                "Basic feasibility"
            ],
            "dimension_weights": {
                "creativity": 0.3,
                "progress": 0.25,
                "completeness": 0.2,
                "feasibility": 0.15,
                "coherence": 0.1
            }
        },
        "technical": {
            "name": "技术标准",
            "name_en": "Technical Criteria",
            "description": "适用于技术实现类问题",
            "description_en": "Suitable for technical implementation problems",
            "completeness_threshold": 8,
            "feasibility_threshold": 9,
            "coherence_threshold": 8,
            "overall_threshold": 8.0,
            "confidence_threshold": 0.75,
            "required_elements": [
                "具体实现方案",
                "技术可行性验证",
                "边界条件处理",
                "性能考量"
            ],
            "required_elements_en": [
                "Specific implementation plan",
                "Technical feasibility verification",
                "Edge case handling",
                "Performance considerations"
            ],
            "dimension_weights": {
                "feasibility": 0.35,
                "completeness": 0.25,
                "coherence": 0.2,
                "progress": 0.1,
                "creativity": 0.1
            }
        },
        "analytical": {
            "name": "分析标准",
            "name_en": "Analytical Criteria",
            "description": "适用于数据分析、研究类问题",
            "description_en": "Suitable for data analysis and research problems",
            "completeness_threshold": 8,
            "feasibility_threshold": 7,
            "coherence_threshold": 9,
            "overall_threshold": 8.0,
            "confidence_threshold": 0.8,
            "required_elements": [
                "清晰的分析框架",
                "数据支撑",
                "逻辑推理链",
                "结论可靠性说明"
            ],
            "required_elements_en": [
                "Clear analytical framework",
                "Data support",
                "Logical reasoning chain",
                "Conclusion reliability explanation"
            ],
            "dimension_weights": {
                "coherence": 0.35,
                "completeness": 0.25,
                "feasibility": 0.2,
                "progress": 0.1,
                "creativity": 0.1
            }
        }
    }
    
    # 领域特定的解决方案要素
    _DOMAIN_SOLUTION_ELEMENTS = {
        "technical": {
            "required": ["实现方案", "技术选型", "可测试性"],
            "required_en": ["Implementation plan", "Technology selection", "Testability"],
            "preferred": ["性能优化", "扩展性设计", "安全考量"],
            "preferred_en": ["Performance optimization", "Scalability design", "Security considerations"],
            "anti_patterns": ["只有概念没有实现", "忽略错误处理", "硬编码关键参数"],
            "anti_patterns_en": ["Concept only without implementation", "Ignoring error handling", "Hard-coding critical parameters"]
        },
        "analytical": {
            "required": ["分析方法", "数据来源", "结论依据"],
            "required_en": ["Analysis method", "Data source", "Conclusion basis"],
            "preferred": ["多角度验证", "敏感性分析", "局限性说明"],
            "preferred_en": ["Multi-angle verification", "Sensitivity analysis", "Limitations explanation"],
            "anti_patterns": ["结论无数据支撑", "存在逻辑跳跃", "忽略反面证据"],
            "anti_patterns_en": ["Conclusions without data support", "Logical jumps", "Ignoring counter-evidence"]
        },
        "design": {
            "required": ["设计方案", "用户考量", "可实现性"],
            "required_en": ["Design plan", "User considerations", "Implementability"],
            "preferred": ["原型示意", "用户旅程", "设计规范"],
            "preferred_en": ["Prototype sketch", "User journey", "Design specifications"],
            "anti_patterns": ["只追求美观忽略功能", "忽视用户需求", "设计不一致"],
            "anti_patterns_en": ["Pursuing aesthetics while ignoring functionality", "Ignoring user needs", "Design inconsistency"]
        },
        "business": {
            "required": ["商业模式", "可行性分析", "执行计划"],
            "required_en": ["Business model", "Feasibility analysis", "Execution plan"],
            "preferred": ["市场验证", "财务预测", "风险缓解"],
            "preferred_en": ["Market validation", "Financial projections", "Risk mitigation"],
            "anti_patterns": ["缺乏市场调研", "财务预测不切实际", "忽视竞争"],
            "anti_patterns_en": ["Lack of market research", "Unrealistic financial projections", "Ignoring competition"]
        },
        "scientific": {
            "required": ["研究方法", "实验设计", "结果分析"],
            "required_en": ["Research method", "Experimental design", "Result analysis"],
            "preferred": ["可重复性说明", "统计显著性", "文献支撑"],
            "preferred_en": ["Reproducibility explanation", "Statistical significance", "Literature support"],
            "anti_patterns": ["实验设计有漏洞", "结论超出数据范围", "忽略变量控制"],
            "anti_patterns_en": ["Flawed experimental design", "Conclusions beyond data scope", "Ignoring variable control"]
        },
        "creative": {
            "required": ["创意核心", "表达方式", "受众定位"],
            "required_en": ["Creative core", "Expression method", "Audience positioning"],
            "preferred": ["情感共鸣点", "差异化", "传播策略"],
            "preferred_en": ["Emotional resonance points", "Differentiation", "Communication strategy"],
            "anti_patterns": ["创意陈旧", "脱离受众", "难以执行"],
            "anti_patterns_en": ["Stale creativity", "Disconnected from audience", "Difficult to execute"]
        }
    }
    
    def _build_solution_criteria_text(
        self, 
        criteria: Optional[dict] = None,
        preset: Optional[str] = None,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        max_depth: Optional[int] = None,
        language: str = "zh",
        include_examples: bool = True,
        include_anti_patterns: bool = True,
        include_partial_solution: bool = True,
        include_confidence_guide: bool = True,
        output_format: str = "markdown"
    ) -> str:
        """
        构建解决方案判定标准文本 - 生产级增强版
        
        特性：
        1. 支持多种预设标准（严格、标准、探索性、技术、分析）
        2. 领域特定的解决方案要素
        3. 深度感知的标准调整
        4. 多语言支持
        5. 详细的置信度计算指导
        6. 反模式识别
        7. 部分解决方案处理
        
        Args:
            criteria: 自定义标准（覆盖预设）
            preset: 预设标准名称
            problem_domain: 问题领域
            current_depth: 当前深度
            max_depth: 最大深度
            language: 语言（zh/en）
            include_examples: 是否包含示例
            include_anti_patterns: 是否包含反模式
            include_partial_solution: 是否包含部分解决方案处理
            include_confidence_guide: 是否包含置信度计算指导
            output_format: 输出格式
        
        Returns:
            解决方案标准文本
        """
        max_depth = max_depth or self.max_depth
        is_english = language == "en"
        fmt = self._OUTPUT_FORMATS.get(output_format, self._OUTPUT_FORMATS["markdown"])
        
        # 获取基础标准
        base_criteria = self._get_solution_criteria(criteria, preset, problem_domain)
        
        # 深度调整
        if current_depth is not None:
            base_criteria = self._adjust_criteria_by_depth(
                base_criteria, current_depth, max_depth
            )
        
        lines = []
        
        # 标题
        header = "Solution Criteria" if is_english else "解决方案判定标准"
        lines.append(f"{fmt['header_prefix']}🎯 {header}\n")
        
        # 预设信息
        if preset and preset in self._SOLUTION_CRITERIA_PRESETS:
            preset_config = self._SOLUTION_CRITERIA_PRESETS[preset]
            preset_name = preset_config.get("name_en" if is_english else "name", preset)
            preset_desc = preset_config.get("description_en" if is_english else "description", "")
            lines.append(f"{fmt['bold']}Preset: {preset_name}{fmt['bold']}")
            lines.append(f"{preset_desc}\n")
        
        # 定量标准
        quantitative_text = self._build_quantitative_criteria_text(
            base_criteria, fmt, is_english
        )
        lines.append(quantitative_text)
        
        # 定性标准
        qualitative_text = self._build_qualitative_criteria_text(
            base_criteria, problem_domain, fmt, is_english
        )
        lines.append(qualitative_text)
        
        # 维度权重
        if "dimension_weights" in base_criteria:
            weights_text = self._build_dimension_weights_text(
                base_criteria["dimension_weights"], fmt, is_english
            )
            lines.append(weights_text)
        
        # 置信度计算指导
        if include_confidence_guide:
            confidence_text = self._build_confidence_guide_text(
                base_criteria, fmt, is_english
            )
            lines.append(confidence_text)
        
        # 领域特定要素
        if problem_domain:
            domain_elements_text = self._build_domain_elements_text(
                problem_domain, fmt, is_english
            )
            if domain_elements_text:
                lines.append(domain_elements_text)
        
        # 反模式
        if include_anti_patterns:
            anti_patterns_text = self._build_anti_patterns_text(
                problem_domain, fmt, is_english
            )
            if anti_patterns_text:
                lines.append(anti_patterns_text)
        
        # 部分解决方案处理
        if include_partial_solution:
            partial_text = self._build_partial_solution_text(
                base_criteria, fmt, is_english
            )
            lines.append(partial_text)
        
        # 示例
        if include_examples:
            examples_text = self._build_solution_examples_text(
                problem_domain, fmt, is_english
            )
            if examples_text:
                lines.append(examples_text)
        
        # 深度相关提示
        if current_depth is not None:
            depth_hint = self._build_solution_depth_hint(
                current_depth, max_depth, fmt, is_english
            )
            if depth_hint:
                lines.append(depth_hint)
        
        return "\n".join(lines)
    
    def _get_solution_criteria(
        self, 
        criteria: Optional[dict],
        preset: Optional[str],
        problem_domain: Optional[str]
    ) -> dict:
        """
        获取解决方案标准配置
        
        Args:
            criteria: 自定义标准
            preset: 预设名称
            problem_domain: 问题领域
        
        Returns:
            合并后的标准配置
        """
        # 默认标准
        default_criteria = {
            "completeness_threshold": 8,
            "feasibility_threshold": 7,
            "coherence_threshold": 7,
            "overall_threshold": 7.5,
            "confidence_threshold": 0.7,
            "required_elements": ["明确的解决步骤", "可执行的方案", "针对核心问题"],
            "required_elements_en": ["Clear solution steps", "Executable plan", "Addresses core problem"],
            "dimension_weights": {
                "completeness": 0.25,
                "feasibility": 0.25,
                "coherence": 0.2,
                "progress": 0.15,
                "creativity": 0.15
            }
        }
        
        # 应用预设
        if preset and preset in self._SOLUTION_CRITERIA_PRESETS:
            preset_config = self._SOLUTION_CRITERIA_PRESETS[preset]
            default_criteria.update(preset_config)
        elif problem_domain:
            # 根据领域自动选择预设
            domain_preset_map = {
                "technical": "technical",
                "analytical": "analytical",
                "design": "standard",
                "business": "standard",
                "scientific": "analytical",
                "creative": "exploratory"
            }
            auto_preset = domain_preset_map.get(problem_domain)
            if auto_preset and auto_preset in self._SOLUTION_CRITERIA_PRESETS:
                preset_config = self._SOLUTION_CRITERIA_PRESETS[auto_preset]
                default_criteria.update(preset_config)
        
        # 应用自定义标准
        if criteria:
            default_criteria.update(criteria)
        
        return default_criteria
    
    def _adjust_criteria_by_depth(
        self, 
        criteria: dict, 
        current_depth: int,
        max_depth: int
    ) -> dict:
        """
        根据深度调整标准
        
        Args:
            criteria: 基础标准
            current_depth: 当前深度
            max_depth: 最大深度
        
        Returns:
            调整后的标准
        """
        adjusted = criteria.copy()
        
        progress = current_depth / (max_depth - 1) if max_depth > 1 else 1.0
        
        if progress >= 0.8:
            # 接近终点，标准应该更严格
            for key in ["completeness_threshold", "feasibility_threshold", "coherence_threshold"]:
                if key in adjusted:
                    adjusted[key] = min(10, adjusted[key] + 0.5)
            adjusted["confidence_threshold"] = min(1.0, adjusted.get("confidence_threshold", 0.7) + 0.1)
        elif progress <= 0.2:
            # 早期阶段，标准可以稍宽松
            for key in ["completeness_threshold", "overall_threshold"]:
                if key in adjusted:
                    adjusted[key] = max(5, adjusted[key] - 1)
            adjusted["confidence_threshold"] = max(0.5, adjusted.get("confidence_threshold", 0.7) - 0.1)
        
        return adjusted
    
    def _build_quantitative_criteria_text(
        self, 
        criteria: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建定量标准文本
        
        Args:
            criteria: 标准配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            定量标准文本
        """
        header = "Quantitative Criteria" if is_english else "定量标准"
        lines = [f"{fmt['subheader_prefix']}📊 {header}\n"]
        
        threshold_labels = {
            "completeness_threshold": ("Completeness", "完整性"),
            "feasibility_threshold": ("Feasibility", "可行性"),
            "coherence_threshold": ("Coherence", "连贯性"),
            "overall_threshold": ("Overall Score", "综合得分"),
            "progress_threshold": ("Progress", "进展性"),
            "creativity_threshold": ("Creativity", "创造性")
        }
        
        for key, (en_label, zh_label) in threshold_labels.items():
            if key in criteria:
                label = en_label if is_english else zh_label
                value = criteria[key]
                lines.append(f"{fmt['list_prefix']}{label} ≥ {fmt['bold']}{value}{fmt['bold']}")
        
        # 置信度阈值
        conf_threshold = criteria.get("confidence_threshold", 0.7)
        conf_label = "Confidence Threshold" if is_english else "置信度阈值"
        lines.append(f"{fmt['list_prefix']}{conf_label} ≥ {fmt['bold']}{conf_threshold}{fmt['bold']}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_qualitative_criteria_text(
        self, 
        criteria: dict,
        problem_domain: Optional[str],
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建定性标准文本
        
        Args:
            criteria: 标准配置
            problem_domain: 问题领域
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            定性标准文本
        """
        header = "Qualitative Criteria" if is_english else "定性标准"
        lines = [f"{fmt['subheader_prefix']}📝 {header}\n"]
        
        # 必要要素
        required_key = "required_elements_en" if is_english else "required_elements"
        required_elements = criteria.get(required_key, criteria.get("required_elements", []))
        
        required_header = "Required Elements" if is_english else "必须包含的要素"
        lines.append(f"{fmt['bold']}{required_header}:{fmt['bold']}")
        for element in required_elements:
            lines.append(f"{fmt['list_prefix']}✓ {element}")
        
        # 领域特定的额外要素
        if problem_domain and problem_domain in self._DOMAIN_SOLUTION_ELEMENTS:
            domain_elements = self._DOMAIN_SOLUTION_ELEMENTS[problem_domain]
            preferred_key = "preferred_en" if is_english else "preferred"
            preferred = domain_elements.get(preferred_key, [])
            
            if preferred:
                lines.append("")
                preferred_header = "Preferred Elements" if is_english else "优选要素"
                lines.append(f"{fmt['bold']}{preferred_header}:{fmt['bold']}")
                for element in preferred:
                    lines.append(f"{fmt['list_prefix']}○ {element}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_dimension_weights_text(
        self, 
        weights: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建维度权重文本
        
        Args:
            weights: 权重配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            权重文本
        """
        header = "Dimension Weights" if is_english else "维度权重"
        lines = [f"{fmt['subheader_prefix']}⚖️ {header}\n"]
        
        dimension_names = {
            "completeness": ("Completeness", "完整性"),
            "feasibility": ("Feasibility", "可行性"),
            "coherence": ("Coherence", "连贯性"),
            "progress": ("Progress", "进展性"),
            "creativity": ("Creativity", "创造性")
        }
        
        # 按权重排序
        sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
        
        for dim_id, weight in sorted_weights:
            en_name, zh_name = dimension_names.get(dim_id, (dim_id, dim_id))
            name = en_name if is_english else zh_name
            weight_pct = int(weight * 100)
            
            # 权重条
            bar_length = 10
            filled = int(bar_length * weight)
            bar = "█" * filled + "░" * (bar_length - filled)
            
            lines.append(f"{fmt['list_prefix']}{name}: [{bar}] {weight_pct}%")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_confidence_guide_text(
        self, 
        criteria: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建置信度计算指导文本
        
        Args:
            criteria: 标准配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            置信度指导文本
        """
        # 从标准配置中获取阈值
        confidence_threshold = criteria.get("confidence_threshold", 0.7)
        overall_threshold = criteria.get("overall_threshold", 7.5)
        
        header = "Confidence Calculation Guide" if is_english else "置信度计算指导"
        lines = [f"{fmt['subheader_prefix']}🎚️ {header}\n"]
        
        # 显示当前配置的置信度阈值
        threshold_note = f"Current threshold: {confidence_threshold}" if is_english else f"当前阈值: {confidence_threshold}"
        lines.append(f"{fmt['bold']}{threshold_note}{fmt['bold']}\n")
        
        if is_english:
            lines.extend([
                f"{fmt['list_prefix']}**High Confidence (0.85-1.0)**: Fully meets all criteria, no uncertainty",
                f"{fmt['list_prefix']}**Medium-High Confidence (0.7-0.85)**: Meets all major criteria, minor uncertainties",
                f"{fmt['list_prefix']}**Medium Confidence (0.5-0.7)**: Meets most criteria, some uncertainties",
                f"{fmt['list_prefix']}**Low Confidence (0.3-0.5)**: Partially meets criteria, significant uncertainties",
                f"{fmt['list_prefix']}**Very Low Confidence (0.0-0.3)**: Barely meets criteria, high uncertainty"
            ])
            
            lines.append("")
            lines.append(f"{fmt['bold']}Confidence Calculation Formula:{fmt['bold']}")
            lines.append("```")
            lines.append("confidence = (criteria_met / total_criteria) × score_factor × certainty_factor")
            lines.append("```")
            lines.append("Where:")
            lines.append(f"{fmt['list_prefix']}criteria_met: Number of criteria fully met")
            lines.append(f"{fmt['list_prefix']}score_factor: (avg_score - {overall_threshold}) / {overall_threshold}, clamped to [0.8, 1.2]")
            lines.append(f"{fmt['list_prefix']}certainty_factor: 1 - uncertainty_level")
        else:
            lines.extend([
                f"{fmt['list_prefix']}**高置信度 (0.85-1.0)**: 完全满足所有标准，无不确定性",
                f"{fmt['list_prefix']}**中高置信度 (0.7-0.85)**: 满足所有主要标准，少量不确定",
                f"{fmt['list_prefix']}**中等置信度 (0.5-0.7)**: 满足大部分标准，存在一些不确定",
                f"{fmt['list_prefix']}**低置信度 (0.3-0.5)**: 部分满足标准，存在显著不确定",
                f"{fmt['list_prefix']}**很低置信度 (0.0-0.3)**: 勉强满足标准，高度不确定"
            ])
            
            lines.append("")
            lines.append(f"{fmt['bold']}置信度计算公式:{fmt['bold']}")
            lines.append("```")
            lines.append("置信度 = (满足的标准数 / 总标准数) × 分数因子 × 确定性因子")
            lines.append("```")
            lines.append("其中:")
            lines.append(f"{fmt['list_prefix']}满足的标准数: 完全满足的标准数量")
            lines.append(f"{fmt['list_prefix']}分数因子: (平均分 - {overall_threshold}) / {overall_threshold}，限制在 [0.8, 1.2]")
            lines.append(f"{fmt['list_prefix']}确定性因子: 1 - 不确定性程度")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_domain_elements_text(
        self, 
        problem_domain: str, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建领域特定要素文本
        
        Args:
            problem_domain: 问题领域
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            领域要素文本
        """
        if problem_domain not in self._DOMAIN_SOLUTION_ELEMENTS:
            return ""
        
        domain_config = self._DOMAIN_SOLUTION_ELEMENTS[problem_domain]
        
        header = f"Domain-Specific Requirements ({problem_domain})" if is_english else f"领域特定要求（{problem_domain}）"
        lines = [f"{fmt['subheader_prefix']}🏷️ {header}\n"]
        
        # 必要要素
        required_key = "required_en" if is_english else "required"
        required = domain_config.get(required_key, [])
        if required:
            required_header = "Must Include" if is_english else "必须包含"
            lines.append(f"{fmt['bold']}{required_header}:{fmt['bold']}")
            for element in required:
                lines.append(f"{fmt['list_prefix']}✓ {element}")
            lines.append("")
        
        # 优选要素
        preferred_key = "preferred_en" if is_english else "preferred"
        preferred = domain_config.get(preferred_key, [])
        if preferred:
            preferred_header = "Should Include" if is_english else "应当包含"
            lines.append(f"{fmt['bold']}{preferred_header}:{fmt['bold']}")
            for element in preferred:
                lines.append(f"{fmt['list_prefix']}○ {element}")
            lines.append("")
        
        return "\n".join(lines)
    
    def _build_anti_patterns_text(
        self, 
        problem_domain: Optional[str],
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建反模式文本
        
        Args:
            problem_domain: 问题领域
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            反模式文本
        """
        header = "What is NOT a Solution (Anti-Patterns)" if is_english else "以下情况不视为解决方案（反模式）"
        lines = [f"{fmt['subheader_prefix']}❌ {header}\n"]
        
        # 通用反模式
        general_anti_patterns = [
            ("Only restates the problem without providing a solution", "仅重述问题而未提供解决方案"),
            ("Too vague or abstract to be actionable", "过于模糊或抽象，无法执行"),
            ("Contradicts previously established facts", "与先前确立的事实矛盾"),
            ("Ignores critical constraints", "忽略关键约束条件"),
            ("Circular reasoning without new insights", "循环论证，没有新的洞察")
        ]
        
        for en, zh in general_anti_patterns:
            text = en if is_english else zh
            lines.append(f"{fmt['list_prefix']}{text}")
        
        # 领域特定反模式
        if problem_domain and problem_domain in self._DOMAIN_SOLUTION_ELEMENTS:
            domain_config = self._DOMAIN_SOLUTION_ELEMENTS[problem_domain]
            anti_key = "anti_patterns_en" if is_english else "anti_patterns"
            anti_patterns = domain_config.get(anti_key, [])
            
            if anti_patterns:
                lines.append("")
                domain_header = f"Domain-Specific ({problem_domain})" if is_english else f"领域特定（{problem_domain}）"
                lines.append(f"{fmt['bold']}{domain_header}:{fmt['bold']}")
                for pattern in anti_patterns:
                    lines.append(f"{fmt['list_prefix']}{pattern}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_partial_solution_text(
        self, 
        criteria: dict, 
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建部分解决方案处理文本
        
        Args:
            criteria: 标准配置
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            部分解决方案文本
        """
        # 从标准配置中获取阈值来计算部分解决方案的界限
        overall_threshold = criteria.get("overall_threshold", 7.5)
        confidence_threshold = criteria.get("confidence_threshold", 0.7)
        
        # 计算部分解决方案的分数阈值
        promising_threshold = overall_threshold * 0.9  # 70-90%
        potential_threshold = overall_threshold * 0.7  # 50-70%
        weak_threshold = overall_threshold * 0.5  # <50%
        
        header = "Partial Solution Handling" if is_english else "部分解决方案处理"
        lines = [f"{fmt['subheader_prefix']}⚡ {header}\n"]
        
        if is_english:
            lines.extend([
                "If a thought doesn't fully meet the solution criteria but shows significant value:",
                "",
                f"{fmt['list_prefix']}**Promising Partial (score ≥ {promising_threshold:.1f}, confidence ≥ {confidence_threshold * 0.9:.2f})**: Mark as `partial_solution` with high priority",
                f"{fmt['list_prefix']}**Potential Partial (score ≥ {potential_threshold:.1f}, confidence ≥ {confidence_threshold * 0.7:.2f})**: Continue exploration but lower priority",
                f"{fmt['list_prefix']}**Weak Partial (score < {weak_threshold:.1f})**: Do not mark as solution, may explore if no better options",
                "",
                "**Partial Solution Indicators:**",
                f"{fmt['list_prefix']}✓ Solves a major sub-problem",
                f"{fmt['list_prefix']}✓ Provides a clear direction for completion",
                f"{fmt['list_prefix']}✓ Contains key insights even if incomplete"
            ])
        else:
            lines.extend([
                "如果一个思维未完全满足解决方案标准但展现出显著价值：",
                "",
                f"{fmt['list_prefix']}**有希望的部分解决方案 (分数 ≥ {promising_threshold:.1f}，置信度 ≥ {confidence_threshold * 0.9:.2f})**: 标记为 `partial_solution`，高优先级继续探索",
                f"{fmt['list_prefix']}**潜在的部分解决方案 (分数 ≥ {potential_threshold:.1f}，置信度 ≥ {confidence_threshold * 0.7:.2f})**: 继续探索但降低优先级",
                f"{fmt['list_prefix']}**弱部分解决方案 (分数 < {weak_threshold:.1f})**: 不标记为解决方案，仅在没有更好选择时探索",
                "",
                "**部分解决方案指标:**",
                f"{fmt['list_prefix']}✓ 解决了一个主要子问题",
                f"{fmt['list_prefix']}✓ 提供了完成的明确方向",
                f"{fmt['list_prefix']}✓ 包含关键洞察，即使不完整"
            ])
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_solution_examples_text(
        self, 
        problem_domain: Optional[str],
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建解决方案示例文本
        
        Args:
            problem_domain: 问题领域
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            示例文本
        """
        header = "Solution Examples" if is_english else "解决方案示例"
        lines = [f"{fmt['subheader_prefix']}💡 {header}\n"]
        
        # 根据领域提供示例
        domain_examples = {
            "technical": {
                "good": (
                    "Solution: Implement caching with Redis. Steps: 1) Set up Redis, 2) Add cache layer, 3) Implement cache invalidation. Performance: 10x improvement expected.",
                    "解决方案：使用Redis实现缓存。步骤：1）配置Redis，2）添加缓存层，3）实现缓存失效机制。性能：预计提升10倍。"
                ),
                "bad": (
                    "We should improve performance somehow.",
                    "我们应该以某种方式提高性能。"
                )
            },
            "analytical": {
                "good": (
                    "Analysis shows 3 key factors: A (40% impact), B (35%), C (25%). Data from 1000 samples, confidence 95%. Conclusion: Focus on A first.",
                    "分析显示3个关键因素：A（40%影响），B（35%），C（25%）。数据来自1000个样本，置信度95%。结论：优先关注A。"
                ),
                "bad": (
                    "The data suggests something interesting.",
                    "数据显示了一些有趣的东西。"
                )
            },
            "business": {
                "good": (
                    "Strategy: Enter market X with product Y. Timeline: Q1 launch. Investment: $100K. Expected ROI: 3x in 18 months. Risks: Competition (mitigation: differentiation).",
                    "策略：用产品Y进入市场X。时间线：Q1发布。投资：10万美元。预期ROI：18个月3倍。风险：竞争（缓解：差异化）。"
                ),
                "bad": (
                    "We should expand to new markets.",
                    "我们应该扩展到新市场。"
                )
            }
        }
        
        example_config = domain_examples.get(problem_domain, domain_examples.get("technical"))
        if example_config:
            good_header = "Good Example" if is_english else "好的示例"
            bad_header = "Bad Example" if is_english else "不好的示例"
            
            good_text = example_config["good"][0 if is_english else 1]
            bad_text = example_config["bad"][0 if is_english else 1]
            
            lines.append(f"✅ **{good_header}**:")
            lines.append(f"> {good_text}")
            lines.append("")
            lines.append(f"❌ **{bad_header}**:")
            lines.append(f"> {bad_text}")
        
        lines.append("")
        return "\n".join(lines)
    
    def _build_solution_depth_hint(
        self, 
        current_depth: int,
        max_depth: int,
        fmt: dict,
        is_english: bool
    ) -> str:
        """
        构建深度相关的解决方案提示
        
        Args:
            current_depth: 当前深度
            max_depth: 最大深度
            fmt: 格式配置
            is_english: 是否英文
        
        Returns:
            深度提示文本
        """
        remaining = max_depth - current_depth - 1
        
        if remaining <= 0:
            if is_english:
                return f"{fmt['subheader_prefix']}⚠️ **Final Layer Alert**\n\nThis is the final layer. A complete solution MUST be identified if one exists. Apply strictest criteria.\n"
            else:
                return f"{fmt['subheader_prefix']}⚠️ **最后一层警告**\n\n这是最后一层。如果存在完整解决方案，必须识别出来。应用最严格的标准。\n"
        elif remaining == 1:
            if is_english:
                return f"{fmt['subheader_prefix']}📍 **Near Final**\n\nOnly 1 layer remaining. Prioritize identifying near-complete solutions.\n"
            else:
                return f"{fmt['subheader_prefix']}📍 **接近最后**\n\n仅剩1层。优先识别接近完整的解决方案。\n"
        elif remaining <= 2:
            if is_english:
                return f"{fmt['subheader_prefix']}📍 **Late Stage**\n\n{remaining} layers remaining. Start looking for solution candidates.\n"
            else:
                return f"{fmt['subheader_prefix']}📍 **后期阶段**\n\n剩余{remaining}层。开始寻找解决方案候选。\n"
        
        return ""
    
    def get_solution_criteria_presets(self) -> dict:
        """
        获取所有解决方案标准预设
        
        Returns:
            预设字典
        """
        return {k: v.copy() for k, v in self._SOLUTION_CRITERIA_PRESETS.items()}
    
    def get_domain_solution_elements(self, domain: str) -> dict:
        """
        获取领域的解决方案要素配置
        
        Args:
            domain: 领域名称
        
        Returns:
            领域要素配置
        """
        return self._DOMAIN_SOLUTION_ELEMENTS.get(domain, {}).copy()
    
    def calculate_solution_confidence(
        self,
        scores: dict[str, float],
        criteria: Optional[dict] = None,
        preset: Optional[str] = None
    ) -> tuple[float, dict]:
        """
        计算解决方案置信度
        
        Args:
            scores: 各维度得分
            criteria: 自定义标准
            preset: 预设名称
        
        Returns:
            (置信度, 详细信息)
        """
        base_criteria = self._get_solution_criteria(criteria, preset, None)
        
        # 计算满足的标准数
        thresholds = {
            "completeness": base_criteria.get("completeness_threshold", 8),
            "feasibility": base_criteria.get("feasibility_threshold", 7),
            "coherence": base_criteria.get("coherence_threshold", 7),
            "progress": base_criteria.get("progress_threshold", 6),
            "creativity": base_criteria.get("creativity_threshold", 5)
        }
        
        met_count = 0
        total_count = 0
        details = {}
        
        for dim, threshold in thresholds.items():
            if dim in scores:
                total_count += 1
                score = scores[dim]
                met = score >= threshold
                if met:
                    met_count += 1
                details[dim] = {
                    "score": score,
                    "threshold": threshold,
                    "met": met
                }
        
        if total_count == 0:
            return 0.0, {"error": "No scores provided"}
        
        # 基础置信度
        base_confidence = met_count / total_count
        
        # 计算加权平均分
        weights = base_criteria.get("dimension_weights", {})
        weighted_sum = 0
        weight_total = 0
        for dim, score in scores.items():
            w = weights.get(dim, 0.2)
            weighted_sum += score * w
            weight_total += w
        
        avg_score = weighted_sum / weight_total if weight_total > 0 else 5
        overall_threshold = base_criteria.get("overall_threshold", 7.5)
        
        # 分数因子
        score_factor = min(1.2, max(0.8, avg_score / overall_threshold))
        
        # 最终置信度
        confidence = min(1.0, base_confidence * score_factor)
        
        return confidence, {
            "met_count": met_count,
            "total_count": total_count,
            "base_confidence": base_confidence,
            "avg_score": avg_score,
            "score_factor": score_factor,
            "final_confidence": confidence,
            "is_solution": confidence >= base_criteria.get("confidence_threshold", 0.7),
            "details": details
        }
    
    def get_evaluation_dimensions(
        self,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        strategy: Optional[str] = None,
        focus_dimensions: Optional[list[str]] = None,
        language: str = "zh"
    ) -> dict:
        """
        获取评估维度配置 - 生产级增强版
        
        特性：
        1. 上下文感知的权重调整
        2. 多语言支持
        3. 维度筛选
        4. 动态返回
        
        Args:
            problem_domain: 问题领域
            current_depth: 当前深度
            strategy: 评估策略
            focus_dimensions: 重点关注的维度
            language: 语言
            
        Returns:
            评估维度配置字典
        """
        is_english = language == "en"
        
        # 1. 获取基础配置
        if strategy:
            strategy_config = self._EVALUATION_STRATEGIES.get(strategy, self._EVALUATION_STRATEGIES["balanced"])
            # 使用现有逻辑调整权重
            dimensions = self._adjust_dimension_weights(
                strategy_config=strategy_config,
                problem_domain=problem_domain,
                current_depth=current_depth
            )
        else:
            # 仅复制原始配置
            dimensions = {k: v.copy() for k, v in self._EVALUATION_DIMENSIONS.items()}
            # 确保包含 original_weight 等字段，以便统一格式
            for k, v in dimensions.items():
                if "original_weight" not in v:
                    v["original_weight"] = v["weight"]
                if "adjustments_applied" not in v:
                    v["adjustments_applied"] = []
        
        # 2. 应用重点关注维度调整 (如果没有通过 _adjust_dimension_weights 处理)
        if focus_dimensions:
            total_weight = sum(d["weight"] for d in dimensions.values())
            focus_bonus = total_weight * 0.2  # 给予20%的总权重加成
            
            # 增加关注维度的权重
            for dim_id in focus_dimensions:
                if dim_id in dimensions:
                    dimensions[dim_id]["weight"] += focus_bonus / len(focus_dimensions)
                    dimensions[dim_id]["adjustments_applied"].append(f"focus:{dim_id}")
            
            # 重新归一化
            new_total = sum(d["weight"] for d in dimensions.values())
            if new_total > 0:
                for dim in dimensions.values():
                    dim["weight"] /= new_total
        
        # 3. 处理多语言
        if is_english:
            for dim in dimensions.values():
                if "name_en" in dim:
                    dim["name"] = dim["name_en"]
                if "description_en" in dim:
                    dim["description"] = dim["description_en"]
                if "criteria_en" in dim:
                    dim["criteria"] = dim["criteria_en"]
        
        return dimensions
    
    def get_evaluation_strategies(
        self,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        language: str = "zh"
    ) -> dict:
        """
        获取评估策略配置 - 生产级增强版
        
        特性：
        1. 支持上下文感知的策略推荐
        2. 多语言支持
        3. 动态返回
        
        Args:
            problem_domain: 问题领域
            current_depth: 当前深度
            language: 语言
            
        Returns:
            评估策略配置字典（包含 recommended 标记）
        """
        is_english = language == "en"
        strategies = {k: v.copy() for k, v in self._EVALUATION_STRATEGIES.items()}
        
        # 1. 确定推荐策略
        recommended_strategy = None
        if problem_domain or current_depth is not None:
            recommended_strategy = self._select_evaluation_strategy(
                current_depth=current_depth or 0,
                problem_domain=problem_domain
            )
        
        # 2. 处理每个策略
        for strategy_id, strategy_config in strategies.items():
            # 多语言处理
            if is_english:
                if "name_en" in strategy_config:
                    strategy_config["name"] = strategy_config["name_en"]
                if "description_en" in strategy_config:
                    strategy_config["description"] = strategy_config["description_en"]
            
            # 标记推荐策略
            strategy_config["is_recommended"] = (strategy_id == recommended_strategy)
            
        return strategies
    
    def create_evaluator_with_context(
        self,
        evaluation_strategy: Optional[str] = None,
        problem_domain: Optional[str] = None,
        current_depth: int = 0,
        evaluation_focus: Optional[list[str]] = None,
        comparison_enabled: bool = True,
        solution_criteria: Optional[dict] = None
    ) -> AgentCore:
        """
        创建带上下文的评估器 - 生产级增强版
        
        Args:
            evaluation_strategy: 评估策略
            problem_domain: 问题领域
            current_depth: 当前深度
            evaluation_focus: 重点评估的维度列表
            comparison_enabled: 是否启用比较评估
            solution_criteria: 解决方案判定标准
        
        Returns:
            配置好的 AgentCore 实例
        """
        system_prompt = self._evaluator_system_prompt(
            evaluation_strategy=evaluation_strategy,
            problem_domain=problem_domain,
            current_depth=current_depth,
            evaluation_focus=evaluation_focus,
            comparison_enabled=comparison_enabled,
            solution_criteria=solution_criteria
        )
        
        config = AgentConfig(
            name="thought_evaluator_contextual",
            system_prompt=system_prompt
        )
        
        return AgentCore(
            config=config,
            llm_client=self._llm_client
        )
    
    def calculate_weighted_score(
        self, 
        scores: dict, 
        strategy: Optional[str] = None,
        problem_domain: Optional[str] = None,
        current_depth: Optional[int] = None,
        beam_state: Optional[dict] = None,
        custom_weights: Optional[dict] = None
    ) -> float:
        """
        计算加权综合得分 - 增强版
        
        Args:
            scores: 各维度得分字典
            strategy: 评估策略
            problem_domain: 问题领域（用于领域感知权重调整）
            current_depth: 当前深度（用于深度感知权重调整）
            beam_state: 束状态（用于动态权重调整）
            custom_weights: 自定义权重配置
        
        Returns:
            加权综合得分
        """
        strategy_config = self._EVALUATION_STRATEGIES.get(
            strategy or "balanced", 
            self._EVALUATION_STRATEGIES["balanced"]
        )
        
        # 使用增强的权重调整方法
        adjusted_dimensions = self._adjust_dimension_weights(
            strategy_config=strategy_config,
            problem_domain=problem_domain,
            current_depth=current_depth,
            beam_state=beam_state,
            custom_adjustments=custom_weights
        )
        
        total_score = 0.0
        total_weight = 0.0
        
        for dim_id, dim_config in adjusted_dimensions.items():
            if dim_id in scores:
                weight = dim_config["weight"]
                total_score += scores[dim_id] * weight
                total_weight += weight
        
        if total_weight > 0:
            return round(total_score / total_weight, 2)
        return 0.0
    
    def build(
        self, 
        checkpointer: Optional[Any] = None, 
        interrupt_before: Optional[list[str]] = None, 
        interrupt_after: Optional[list[str]] = None,
        debug: bool = False,
        enable_tracing: bool = True,
        graph_name: Optional[str] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict] = None
    ) -> Any:
        """
        构建思维树图 - 生产级增强版
        
        特性：
        1. 支持检查点存储，实现状态持久化和恢复
        2. 支持在指定节点前/后中断，用于人机交互或调试
        3. 支持调试模式，输出详细的执行信息
        4. 支持链路追踪，与监控系统集成
        5. 支持图元数据，便于管理和查询
        
        Args:
            checkpointer: 状态检查点存储器
            interrupt_before: 需要在执行前中断的节点列表
            interrupt_after: 需要在执行后中断的节点列表
            debug: 是否启用调试模式
            enable_tracing: 是否启用链路追踪
            graph_name: 图名称（用于标识和日志）
            tags: 标签列表（用于分类和过滤）
            metadata: 自定义元数据
        
        Returns:
            编译后的 LangGraph
        """
        build_start_time = time.time()
        actual_graph_name = graph_name or f"tree_of_thought_{id(self)}"
        
        # 记录构建开始
        if self._monitoring and enable_tracing:
            span = self._monitoring.tracer.start_trace(f"tot_build.{actual_graph_name}")
            span.add_tag("branching_factor", str(self.branching_factor))
            span.add_tag("max_depth", str(self.max_depth))
            span.add_tag("beam_width", str(self.beam_width))
            if tags:
                span.add_tag("tags", ",".join(tags))
        
        try:
            graph = StateGraph(TreeOfThoughtState)
            
            # 定义所有节点（用于验证 interrupt 参数）
            node_names = ["init", "expand", "evaluate", "select", "extract"]
            
            # 验证 interrupt 参数
            if interrupt_before:
                invalid_nodes = set(interrupt_before) - set(node_names)
                if invalid_nodes:
                    logger.warning(
                        "Invalid interrupt_before nodes: %s. Valid nodes: %s",
                        invalid_nodes, node_names
                    )
                    interrupt_before = [n for n in interrupt_before if n in node_names]
            
            if interrupt_after:
                invalid_nodes = set(interrupt_after) - set(node_names)
                if invalid_nodes:
                    logger.warning(
                        "Invalid interrupt_after nodes: %s. Valid nodes: %s",
                        invalid_nodes, node_names
                    )
                    interrupt_after = [n for n in interrupt_after if n in node_names]
            
            # 添加节点（带调试包装）
            if debug:
                graph.add_node("init", self._wrap_node_for_debug(self._initialize, "init"))
                graph.add_node("expand", self._wrap_node_for_debug(self._expand_beam, "expand"))
                graph.add_node("evaluate", self._wrap_node_for_debug(self._evaluate_nodes, "evaluate"))
                graph.add_node("select", self._wrap_node_for_debug(self._select_beam, "select"))
                graph.add_node("extract", self._wrap_node_for_debug(self._extract_solution, "extract"))
            else:
                graph.add_node("init", self._initialize)
                graph.add_node("expand", self._expand_beam)
                graph.add_node("evaluate", self._evaluate_nodes)
                graph.add_node("select", self._select_beam)
                graph.add_node("extract", self._extract_solution)
            
            # 设置入口
            graph.set_entry_point("init")
            
            # 添加边
            graph.add_edge("init", "expand")
            graph.add_edge("expand", "evaluate")
            graph.add_edge("evaluate", "select")
            
            # 条件路由
            graph.add_conditional_edges(
                "select",
                self._should_continue,
                {
                    "continue": "expand",
                    "extract": "extract"
                }
            )
            
            graph.add_edge("extract", END)
            
            # 编译图
            compiled = graph.compile(
                checkpointer=checkpointer, 
                interrupt_before=interrupt_before, 
                interrupt_after=interrupt_after
            )
            
            # 记录构建完成
            build_duration = time.time() - build_start_time
            
            logger.info(
                "Built Tree of Thought graph: %s (nodes=%d, duration=%.2fs)",
                actual_graph_name, len(node_names), build_duration
            )
            
            # 监控指标
            if self._monitoring and enable_tracing:
                self._monitoring.metrics.gauge_set(
                    "tot_graph_build_duration_seconds",
                    build_duration,
                    labels={"graph_name": actual_graph_name}
                )
                span.finish()
            
            # 存储图元数据（用于后续查询）
            self._graph_metadata = {
                "name": actual_graph_name,
                "node_names": node_names,
                "branching_factor": self.branching_factor,
                "max_depth": self.max_depth,
                "beam_width": self.beam_width,
                "debug": debug,
                "enable_tracing": enable_tracing,
                "tags": tags or [],
                "metadata": metadata or {},
                "build_time": build_start_time,
                "build_duration": build_duration,
                "has_checkpointer": checkpointer is not None,
                "interrupt_before": interrupt_before,
                "interrupt_after": interrupt_after
            }
            
            return compiled
            
        except Exception as e:
            logger.error("Failed to build Tree of Thought graph: %s", e)
            if self._monitoring and enable_tracing:
                span.finish(status="error", error=str(e))
            raise
    
    def _wrap_node_for_debug(self, node_func: Callable, node_name: str) -> Callable:
        """
        包装节点函数以支持调试模式
        
        Args:
            node_func: 原始节点函数
            node_name: 节点名称
        
        Returns:
            包装后的节点函数
        """
        async def wrapped_node(state: TreeOfThoughtState) -> dict:
            start_time = time.time()
            
            # 打印进入节点信息
            logger.debug(
                "[DEBUG] Entering node '%s' | depth=%d | beam_size=%d | best_score=%.2f",
                node_name,
                state.get("current_depth", 0),
                len(state.get("current_beam", [])),
                state.get("best_score", 0.0)
            )
            
            try:
                result = await node_func(state)
                
                duration = time.time() - start_time
                
                # 打印退出节点信息
                logger.debug(
                    "[DEBUG] Exiting node '%s' | duration=%.3fs | keys_updated=%s",
                    node_name,
                    duration,
                    list(result.keys()) if result else []
                )
                
                return result
                
            except Exception as e:
                logger.error(
                    "[DEBUG] Error in node '%s': %s",
                    node_name, str(e)
                )
                raise
        
        return wrapped_node
    
    def get_graph_metadata(
        self,
        include_stats: bool = True,
        include_config: bool = True,
        include_health: bool = True,
        include_history: bool = False,
        history_limit: int = 10,
        format_output: str = "dict"
    ) -> dict:
        """
        获取图元数据 - 生产级增强版
        
        特性：
        1. 支持选择性获取不同类型的元数据
        2. 支持执行统计信息
        3. 支持健康状态检查
        4. 支持搜索历史摘要
        5. 支持多种输出格式
        
        Args:
            include_stats: 是否包含执行统计信息
            include_config: 是否包含配置信息
            include_health: 是否包含健康状态
            include_history: 是否包含搜索历史摘要
            history_limit: 搜索历史返回条数限制
            format_output: 输出格式 ("dict", "json", "summary")
        
        Returns:
            图元数据字典
        """
        from datetime import datetime
        
        # 基础元数据
        base_metadata = getattr(self, "_graph_metadata", {}).copy()
        
        result = {
            "graph_type": "tree_of_thought",
            "pattern_version": "2.0.0",
            "retrieved_at": datetime.now().isoformat()
        }
        
        # 合并基础元数据
        if base_metadata:
            result.update(base_metadata)
        
        # 配置信息
        if include_config:
            result["config"] = {
                "branching_factor": self.branching_factor,
                "max_depth": self.max_depth,
                "beam_width": self.beam_width,
                "evaluation_strategy": self.evaluation_strategy,
                "node_timeout": self.node_timeout,
                "has_llm_client": self._llm_client is not None,
                "has_tool_executor": self._tool_executor is not None,
                "has_memory_system": self._memory is not None
            }
        
        # 执行统计
        if include_stats:
            stats = self._get_execution_stats()
            result["stats"] = stats
        
        # 健康状态
        if include_health:
            health = self._check_health()
            result["health"] = health
        
        # 搜索历史摘要
        if include_history:
            history_summary = self._get_history_summary(limit=history_limit)
            result["history"] = history_summary
        
        # 节点信息
        result["nodes"] = {
            "names": self.get_node_names(),
            "count": len(self.get_node_names()),
            "entry_point": "init",
            "exit_point": "extract",
            "flow": "init -> expand -> evaluate -> select -> extract (or loop back to expand)"
        }
        
        # 格式化输出
        if format_output == "json":
            return {"json": json.dumps(result, ensure_ascii=False, indent=2, default=str)}
        elif format_output == "summary":
            return self._format_metadata_summary(result)
        else:
            return result
    
    def _get_execution_stats(self) -> dict:
        """
        获取执行统计信息
        
        Returns:
            执行统计字典
        """
        history = getattr(self, "_search_history", [])
        
        if not history:
            return {
                "total_executions": 0,
                "successful_executions": 0,
                "failed_executions": 0,
                "success_rate": 0.0,
                "avg_duration_seconds": 0.0,
                "avg_depth_reached": 0.0,
                "avg_nodes_explored": 0.0,
                "total_nodes_generated": self._node_counter
            }
        
        total = len(history)
        successful = sum(1 for h in history if h.get("success", False))
        failed = total - successful
        
        # 计算平均值
        durations = [h.get("duration", 0) for h in history if h.get("duration")]
        depths = [h.get("final_depth", 0) for h in history]
        nodes = [h.get("nodes_explored", 0) for h in history]
        scores = [h.get("best_score", 0) for h in history if h.get("best_score")]
        
        return {
            "total_executions": total,
            "successful_executions": successful,
            "failed_executions": failed,
            "success_rate": round(successful / total, 3) if total > 0 else 0.0,
            "avg_duration_seconds": round(sum(durations) / len(durations), 3) if durations else 0.0,
            "max_duration_seconds": round(max(durations), 3) if durations else 0.0,
            "min_duration_seconds": round(min(durations), 3) if durations else 0.0,
            "avg_depth_reached": round(sum(depths) / len(depths), 2) if depths else 0.0,
            "avg_nodes_explored": round(sum(nodes) / len(nodes), 2) if nodes else 0.0,
            "avg_best_score": round(sum(scores) / len(scores), 3) if scores else 0.0,
            "total_nodes_generated": self._node_counter
        }
    
    def _check_health(self) -> dict:
        """
        检查图的健康状态
        
        Returns:
            健康状态字典
        """
        issues = []
        warnings = []
        status = "healthy"
        
        # 检查 LLM 客户端
        if self._llm_client is None:
            issues.append("LLM client not configured")
            status = "unhealthy"
        
        # 检查记忆系统
        if self._memory is None:
            warnings.append("Memory system not configured (optional)")
        
        # 检查配置合理性
        if self.branching_factor < 1:
            issues.append(f"Invalid branching_factor: {self.branching_factor}")
            status = "unhealthy"
        elif self.branching_factor > 10:
            warnings.append(f"High branching_factor ({self.branching_factor}) may cause performance issues")
        
        if self.max_depth < 1:
            issues.append(f"Invalid max_depth: {self.max_depth}")
            status = "unhealthy"
        elif self.max_depth > 10:
            warnings.append(f"High max_depth ({self.max_depth}) may cause long execution times")
        
        if self.beam_width < 1:
            issues.append(f"Invalid beam_width: {self.beam_width}")
            status = "unhealthy"
        elif self.beam_width > self.branching_factor:
            warnings.append(f"beam_width ({self.beam_width}) > branching_factor ({self.branching_factor})")
        
        if self.node_timeout <= 0:
            issues.append(f"Invalid node_timeout: {self.node_timeout}")
            status = "unhealthy"
        elif self.node_timeout > 120:
            warnings.append(f"High node_timeout ({self.node_timeout}s) may cause long waits")
        
        # 检查图是否已构建
        graph_built = bool(getattr(self, "_graph_metadata", {}))
        
        # 检查执行统计
        stats = self._get_execution_stats()
        if stats["total_executions"] > 0 and stats["success_rate"] < 0.5:
            warnings.append(f"Low success rate: {stats['success_rate']:.1%}")
        
        # 确定最终状态
        if issues:
            status = "unhealthy"
        elif warnings:
            status = "degraded"
        
        return {
            "status": status,
            "is_healthy": status == "healthy",
            "graph_built": graph_built,
            "issues": issues,
            "warnings": warnings,
            "checks": {
                "llm_client": self._llm_client is not None,
                "memory_system": self._memory is not None,
                "tool_executor": self._tool_executor is not None,
                "config_valid": len(issues) == 0,
                "graph_built": graph_built
            }
        }
    
    def _get_history_summary(self, limit: int = 10) -> dict:
        """
        获取搜索历史摘要
        
        Args:
            limit: 返回条数限制
        
        Returns:
            历史摘要字典
        """
        history = getattr(self, "_search_history", [])
        
        if not history:
            return {
                "total_count": 0,
                "recent_executions": []
            }
        
        # 获取最近的执行记录
        recent = history[-limit:] if len(history) > limit else history
        
        # 格式化摘要
        summaries = []
        for idx, h in enumerate(reversed(recent)):
            summaries.append({
                "index": len(history) - idx,
                "task_preview": h.get("task", "")[:100] + ("..." if len(h.get("task", "")) > 100 else ""),
                "success": h.get("success", False),
                "duration_seconds": round(h.get("duration", 0), 2),
                "depth_reached": h.get("final_depth", 0),
                "nodes_explored": h.get("nodes_explored", 0),
                "best_score": round(h.get("best_score", 0), 3),
                "timestamp": h.get("timestamp", "unknown")
            })
        
        return {
            "total_count": len(history),
            "returned_count": len(summaries),
            "recent_executions": summaries
        }
    
    def _format_metadata_summary(self, metadata: dict) -> dict:
        """
        格式化元数据为摘要格式
        
        Args:
            metadata: 完整元数据
        
        Returns:
            摘要格式的元数据
        """
        config = metadata.get("config", {})
        stats = metadata.get("stats", {})
        health = metadata.get("health", {})
        
        summary_text = f"""=== Tree of Thought Graph Summary ===
Type: {metadata.get('graph_type', 'tree_of_thought')}
Version: {metadata.get('pattern_version', 'unknown')}
Status: {health.get('status', 'unknown')}

Configuration:
  - Branching Factor: {config.get('branching_factor', 'N/A')}
  - Max Depth: {config.get('max_depth', 'N/A')}
  - Beam Width: {config.get('beam_width', 'N/A')}
  - Evaluation Strategy: {config.get('evaluation_strategy', 'N/A')}

Statistics:
  - Total Executions: {stats.get('total_executions', 0)}
  - Success Rate: {stats.get('success_rate', 0):.1%}
  - Avg Duration: {stats.get('avg_duration_seconds', 0):.2f}s
  - Avg Depth Reached: {stats.get('avg_depth_reached', 0):.1f}
  - Total Nodes Generated: {stats.get('total_nodes_generated', 0)}

Health:
  - Status: {health.get('status', 'unknown')}
  - Issues: {len(health.get('issues', []))}
  - Warnings: {len(health.get('warnings', []))}
"""
        
        return {
            "summary_text": summary_text,
            "status": health.get("status", "unknown"),
            "config_snapshot": {
                "branching_factor": config.get("branching_factor"),
                "max_depth": config.get("max_depth"),
                "beam_width": config.get("beam_width")
            },
            "stats_snapshot": {
                "total_executions": stats.get("total_executions", 0),
                "success_rate": stats.get("success_rate", 0),
                "avg_duration_seconds": stats.get("avg_duration_seconds", 0)
            }
        }
    
    def record_execution(
        self,
        task: str,
        success: bool,
        duration: float,
        final_depth: int = 0,
        nodes_explored: int = 0,
        best_score: float = 0.0,
        error: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> None:
        """
        记录执行历史
        
        用于跟踪执行统计，支持 get_graph_metadata 的统计功能
        
        Args:
            task: 执行的任务
            success: 是否成功
            duration: 执行时长（秒）
            final_depth: 最终达到的深度
            nodes_explored: 探索的节点数
            best_score: 最佳得分
            error: 错误信息（如果有）
            metadata: 额外的元数据
        """
        from datetime import datetime
        
        record = {
            "task": task,
            "success": success,
            "duration": duration,
            "final_depth": final_depth,
            "nodes_explored": nodes_explored,
            "best_score": best_score,
            "error": error,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        if not hasattr(self, "_search_history"):
            self._search_history = []
        
        self._search_history.append(record)
        
        # 限制历史记录数量
        max_history = 1000
        if len(self._search_history) > max_history:
            self._search_history = self._search_history[-max_history:]
        
        # 记录到监控系统
        if self._monitoring:
            self._monitoring.metrics.counter_inc(
                "tot_executions_total",
                labels={"success": str(success).lower()}
            )
            self._monitoring.metrics.histogram_observe(
                "tot_execution_duration_seconds",
                duration
            )
            if success:
                self._monitoring.metrics.histogram_observe(
                    "tot_best_score",
                    best_score
                )
    
    def clear_history(self) -> int:
        """
        清除执行历史
        
        Returns:
            清除的记录数量
        """
        count = len(getattr(self, "_search_history", []))
        self._search_history = []
        logger.info("Cleared %d execution history records", count)
        return count
    
    def export_metadata(self, filepath: str, format_type: str = "json") -> bool:
        """
        导出元数据到文件
        
        Args:
            filepath: 导出文件路径
            format_type: 文件格式 ("json", "yaml")
        
        Returns:
            是否导出成功
        """
        try:
            metadata = self.get_graph_metadata(
                include_stats=True,
                include_config=True,
                include_health=True,
                include_history=True
            )
            
            if format_type == "json":
                with open(filepath, "w", encoding="utf-8") as f:
                    json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
            elif format_type == "yaml":
                try:
                    import yaml
                    with open(filepath, "w", encoding="utf-8") as f:
                        yaml.dump(metadata, f, allow_unicode=True, default_flow_style=False)
                except ImportError:
                    logger.warning("PyYAML not installed, falling back to JSON")
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)
            else:
                logger.error("Unsupported format: %s", format_type)
                return False
            
            logger.info("Exported metadata to %s", filepath)
            return True
            
        except Exception as e:
            logger.error("Failed to export metadata: %s", e)
            return False
    
    # 节点配置定义
    _NODE_DEFINITIONS = {
        "init": {
            "name": "init",
            "display_name": "初始化",
            "display_name_en": "Initialize",
            "type": "entry",
            "role": "setup",
            "description": "初始化思维树，创建根节点",
            "description_en": "Initialize the thought tree, create root node",
            "is_async": True,
            "timeout_multiplier": 0.5,
            "can_interrupt": True,
            "predecessors": [],
            "successors": ["expand"],
            "state_changes": ["root", "current_beam", "all_nodes"],
            "icon": "🌱"
        },
        "expand": {
            "name": "expand",
            "display_name": "扩展",
            "display_name_en": "Expand",
            "type": "process",
            "role": "generation",
            "description": "为当前束中的节点生成子思维",
            "description_en": "Generate child thoughts for nodes in current beam",
            "is_async": True,
            "timeout_multiplier": 2.0,
            "can_interrupt": True,
            "predecessors": ["init", "select"],
            "successors": ["evaluate"],
            "state_changes": ["current_beam", "all_nodes", "current_depth"],
            "icon": "🌿"
        },
        "evaluate": {
            "name": "evaluate",
            "display_name": "评估",
            "display_name_en": "Evaluate",
            "type": "process",
            "role": "evaluation",
            "description": "使用多维度评估对新节点进行评分",
            "description_en": "Score new nodes using multi-dimensional evaluation",
            "is_async": True,
            "timeout_multiplier": 1.5,
            "can_interrupt": True,
            "predecessors": ["expand"],
            "successors": ["select"],
            "state_changes": ["current_beam"],
            "icon": "⚖️"
        },
        "select": {
            "name": "select",
            "display_name": "选择",
            "display_name_en": "Select",
            "type": "decision",
            "role": "selection",
            "description": "使用 Beam Search 选择最佳节点",
            "description_en": "Select best nodes using Beam Search",
            "is_async": True,
            "timeout_multiplier": 0.5,
            "can_interrupt": True,
            "predecessors": ["evaluate"],
            "successors": ["expand", "extract"],
            "state_changes": ["current_beam", "best_solution", "best_score"],
            "icon": "🎯",
            "is_conditional": True,
            "conditions": {
                "continue": "继续扩展（未达到终止条件）",
                "extract": "提取结果（达到终止条件）"
            }
        },
        "extract": {
            "name": "extract",
            "display_name": "提取",
            "display_name_en": "Extract",
            "type": "exit",
            "role": "output",
            "description": "提取最佳解决方案",
            "description_en": "Extract the best solution",
            "is_async": True,
            "timeout_multiplier": 0.5,
            "can_interrupt": False,
            "predecessors": ["select"],
            "successors": [],
            "state_changes": ["output", "metadata"],
            "icon": "🎁"
        }
    }
    
    def get_node_names(
        self,
        include_details: bool = False,
        node_type: Optional[str] = None,
        language: str = "zh",
        format_output: str = "list"
    ) -> Union[list[str], dict]:
        """
        获取所有节点名称 - 生产级增强版
        
        特性：
        1. 支持获取详细节点信息
        2. 支持按节点类型过滤
        3. 支持多语言
        4. 支持多种输出格式
        
        Args:
            include_details: 是否包含节点详细信息
            node_type: 按类型过滤 ("entry", "process", "decision", "exit", None=全部)
            language: 语言 ("zh", "en")
            format_output: 输出格式 ("list", "dict", "flow", "mermaid")
        
        Returns:
            节点名称列表或详细信息字典
        """
        # 获取所有节点定义
        all_nodes = self._NODE_DEFINITIONS.copy()
        
        # 按类型过滤
        if node_type:
            all_nodes = {
                k: v for k, v in all_nodes.items() 
                if v.get("type") == node_type
            }
        
        # 简单列表模式
        if format_output == "list" and not include_details:
            return list(all_nodes.keys())
        
        # 流程图模式
        if format_output == "flow":
            return self._format_nodes_as_flow(all_nodes, language)
        
        # Mermaid 图模式
        if format_output == "mermaid":
            return self._format_nodes_as_mermaid(all_nodes, language)
        
        # 详细信息模式
        if include_details or format_output == "dict":
            is_english = language == "en"
            result = {}
            
            for node_name, node_def in all_nodes.items():
                node_info = {
                    "name": node_name,
                    "display_name": node_def.get("display_name_en" if is_english else "display_name", node_name),
                    "type": node_def.get("type", "unknown"),
                    "role": node_def.get("role", "unknown"),
                    "description": node_def.get("description_en" if is_english else "description", ""),
                    "icon": node_def.get("icon", "📦"),
                    "is_async": node_def.get("is_async", True),
                    "can_interrupt": node_def.get("can_interrupt", True),
                    "timeout": self.node_timeout * node_def.get("timeout_multiplier", 1.0),
                    "predecessors": node_def.get("predecessors", []),
                    "successors": node_def.get("successors", []),
                    "state_changes": node_def.get("state_changes", [])
                }
                
                # 添加条件信息（如果有）
                if node_def.get("is_conditional"):
                    node_info["is_conditional"] = True
                    node_info["conditions"] = node_def.get("conditions", {})
                
                result[node_name] = node_info
            
            return result
        
        return list(all_nodes.keys())
    
    def _format_nodes_as_flow(self, nodes: dict, language: str = "zh") -> dict:
        """
        格式化节点为流程图格式
        
        Args:
            nodes: 节点定义字典
            language: 语言
        
        Returns:
            流程图格式的字典
        """
        is_english = language == "en"
        
        # 构建流程
        flow_steps = []
        edges = []
        
        # 按执行顺序排列
        order = ["init", "expand", "evaluate", "select", "extract"]
        
        for node_name in order:
            if node_name not in nodes:
                continue
            
            node_def = nodes[node_name]
            
            step = {
                "step": len(flow_steps) + 1,
                "name": node_name,
                "display_name": node_def.get("display_name_en" if is_english else "display_name", node_name),
                "icon": node_def.get("icon", "📦"),
                "type": node_def.get("type", "unknown")
            }
            flow_steps.append(step)
            
            # 构建边
            for successor in node_def.get("successors", []):
                edge = {
                    "from": node_name,
                    "to": successor,
                    "type": "conditional" if node_def.get("is_conditional") else "direct"
                }
                if node_def.get("is_conditional") and successor in node_def.get("conditions", {}):
                    edge["condition"] = node_def["conditions"][successor]
                edges.append(edge)
        
        # 生成文本描述
        if is_english:
            flow_text = " -> ".join([f"{s['icon']} {s['display_name']}" for s in flow_steps])
        else:
            flow_text = " -> ".join([f"{s['icon']} {s['display_name']}" for s in flow_steps])
        
        return {
            "steps": flow_steps,
            "edges": edges,
            "flow_text": flow_text,
            "total_nodes": len(flow_steps),
            "entry_node": "init",
            "exit_node": "extract",
            "conditional_nodes": [n for n, d in nodes.items() if d.get("is_conditional")]
        }
    
    def _format_nodes_as_mermaid(self, nodes: dict, language: str = "zh") -> dict:
        """
        格式化节点为 Mermaid 图格式
        
        Args:
            nodes: 节点定义字典
            language: 语言
        
        Returns:
            Mermaid 格式的字典
        """
        is_english = language == "en"
        
        lines = ["graph TD"]
        
        # 添加节点定义
        for node_name, node_def in nodes.items():
            display_name = node_def.get("display_name_en" if is_english else "display_name", node_name)
            icon = node_def.get("icon", "")
            node_type = node_def.get("type", "process")
            
            # 根据类型选择形状
            if node_type == "entry":
                lines.append(f"    {node_name}([{icon} {display_name}])")
            elif node_type == "exit":
                lines.append(f"    {node_name}[/{icon} {display_name}/]")
            elif node_type == "decision":
                lines.append(f"    {node_name}{{{icon} {display_name}}}")
            else:
                lines.append(f"    {node_name}[{icon} {display_name}]")
        
        lines.append("")
        
        # 添加边
        for node_name, node_def in nodes.items():
            for successor in node_def.get("successors", []):
                if node_def.get("is_conditional") and successor in node_def.get("conditions", {}):
                    condition = node_def["conditions"][successor]
                    lines.append(f"    {node_name} -->|{condition}| {successor}")
                else:
                    lines.append(f"    {node_name} --> {successor}")
        
        lines.append("")
        
        # 添加样式
        lines.append("    %% 样式定义")
        lines.append("    classDef entry fill:#90EE90,stroke:#228B22")
        lines.append("    classDef exit fill:#FFB6C1,stroke:#DC143C")
        lines.append("    classDef decision fill:#FFD700,stroke:#DAA520")
        lines.append("    classDef process fill:#87CEEB,stroke:#4682B4")
        
        # 应用样式
        for node_name, node_def in nodes.items():
            node_type = node_def.get("type", "process")
            lines.append(f"    class {node_name} {node_type}")
        
        mermaid_code = "\n".join(lines)
        
        return {
            "mermaid_code": mermaid_code,
            "node_count": len(nodes),
            "edge_count": sum(len(d.get("successors", [])) for d in nodes.values())
        }
    
    def get_node_info(self, node_name: str, language: str = "zh") -> Optional[dict]:
        """
        获取单个节点的详细信息
        
        Args:
            node_name: 节点名称
            language: 语言
        
        Returns:
            节点信息字典，如果节点不存在则返回 None
        """
        if node_name not in self._NODE_DEFINITIONS:
            return None
        
        is_english = language == "en"
        node_def = self._NODE_DEFINITIONS[node_name]
        
        return {
            "name": node_name,
            "display_name": node_def.get("display_name_en" if is_english else "display_name", node_name),
            "type": node_def.get("type", "unknown"),
            "role": node_def.get("role", "unknown"),
            "description": node_def.get("description_en" if is_english else "description", ""),
            "icon": node_def.get("icon", "📦"),
            "is_async": node_def.get("is_async", True),
            "can_interrupt": node_def.get("can_interrupt", True),
            "timeout": self.node_timeout * node_def.get("timeout_multiplier", 1.0),
            "predecessors": node_def.get("predecessors", []),
            "successors": node_def.get("successors", []),
            "state_changes": node_def.get("state_changes", []),
            "is_conditional": node_def.get("is_conditional", False),
            "conditions": node_def.get("conditions", {})
        }
    
    def get_node_types(self) -> dict:
        """
        获取所有节点类型及其节点
        
        Returns:
            节点类型到节点列表的映射
        """
        types = {}
        for node_name, node_def in self._NODE_DEFINITIONS.items():
            node_type = node_def.get("type", "unknown")
            if node_type not in types:
                types[node_type] = []
            types[node_type].append(node_name)
        return types
    
    def get_node_execution_order(self) -> list[str]:
        """
        获取节点执行顺序
        
        Returns:
            按执行顺序排列的节点名称列表
        """
        return ["init", "expand", "evaluate", "select", "extract"]
    
    def get_conditional_nodes(self) -> list[dict]:
        """
        获取所有条件节点
        
        Returns:
            条件节点信息列表
        """
        result = []
        for node_name, node_def in self._NODE_DEFINITIONS.items():
            if node_def.get("is_conditional"):
                result.append({
                    "name": node_name,
                    "conditions": node_def.get("conditions", {})
                })
        return result
    
    def validate_node_name(self, node_name: str) -> bool:
        """
        验证节点名称是否有效
        
        Args:
            node_name: 节点名称
        
        Returns:
            是否有效
        """
        return node_name in self._NODE_DEFINITIONS
    
    def get_node_dependencies(self, node_name: str) -> dict:
        """
        获取节点的依赖关系
        
        Args:
            node_name: 节点名称
        
        Returns:
            依赖关系字典
        """
        if node_name not in self._NODE_DEFINITIONS:
            return {"error": f"Unknown node: {node_name}"}
        
        node_def = self._NODE_DEFINITIONS[node_name]
        
        # 获取所有前置节点（递归）
        def get_all_predecessors(name: str, visited: set) -> list[str]:
            if name in visited or name not in self._NODE_DEFINITIONS:
                return []
            visited.add(name)
            preds = self._NODE_DEFINITIONS[name].get("predecessors", [])
            result = list(preds)
            for pred in preds:
                result.extend(get_all_predecessors(pred, visited))
            return result
        
        # 获取所有后继节点（递归）
        def get_all_successors(name: str, visited: set) -> list[str]:
            if name in visited or name not in self._NODE_DEFINITIONS:
                return []
            visited.add(name)
            succs = self._NODE_DEFINITIONS[name].get("successors", [])
            result = list(succs)
            for succ in succs:
                result.extend(get_all_successors(succ, visited))
            return result
        
        return {
            "node": node_name,
            "direct_predecessors": node_def.get("predecessors", []),
            "direct_successors": node_def.get("successors", []),
            "all_predecessors": list(set(get_all_predecessors(node_name, set()))),
            "all_successors": list(set(get_all_successors(node_name, set()))),
            "depth_from_entry": self._calculate_depth_from_entry(node_name),
            "depth_to_exit": self._calculate_depth_to_exit(node_name)
        }
    
    def _calculate_depth_from_entry(self, node_name: str) -> int:
        """计算从入口到指定节点的最短路径深度"""
        if node_name == "init":
            return 0
        
        visited = set()
        queue = [("init", 0)]
        
        while queue:
            current, depth = queue.pop(0)
            if current == node_name:
                return depth
            if current in visited:
                continue
            visited.add(current)
            
            if current in self._NODE_DEFINITIONS:
                for succ in self._NODE_DEFINITIONS[current].get("successors", []):
                    if succ not in visited:
                        queue.append((succ, depth + 1))
        
        return -1  # 无法到达
    
    def _calculate_depth_to_exit(self, node_name: str) -> int:
        """计算从指定节点到出口的最短路径深度"""
        if node_name == "extract":
            return 0
        
        visited = set()
        queue = [(node_name, 0)]
        
        while queue:
            current, depth = queue.pop(0)
            if current == "extract":
                return depth
            if current in visited:
                continue
            visited.add(current)
            
            if current in self._NODE_DEFINITIONS:
                for succ in self._NODE_DEFINITIONS[current].get("successors", []):
                    if succ not in visited:
                        queue.append((succ, depth + 1))
        
        return -1  # 无法到达
    
    def get_graph_description(self, include_stats: bool = False) -> str:
        """
        获取图的文本描述
        
        Args:
            include_stats: 是否包含执行统计信息
        
        Returns:
            图描述文本
        """
        metadata = self.get_graph_metadata(
            include_stats=include_stats,
            include_config=True,
            include_health=True
        )
        
        config = metadata.get("config", {})
        health = metadata.get("health", {})
        stats = metadata.get("stats", {})
        
        # 基础描述
        description = f"""Tree of Thought Graph
========================
Name: {metadata.get('name', 'unnamed')}
Type: {metadata.get('graph_type', 'tree_of_thought')}
Version: {metadata.get('pattern_version', 'unknown')}
Status: {health.get('status', 'unknown')}

Configuration:
  - Branching Factor: {config.get('branching_factor', self.branching_factor)}
  - Max Depth: {config.get('max_depth', self.max_depth)}
  - Beam Width: {config.get('beam_width', self.beam_width)}
  - Evaluation Strategy: {config.get('evaluation_strategy', self.evaluation_strategy)}
  - Node Timeout: {config.get('node_timeout', self.node_timeout)}s

Nodes:
  init -> expand -> evaluate -> select -> extract
                                  |
                                  v (continue)
                               expand

Flow:
  1. init: Initialize the thought tree with the root problem
  2. expand: Generate {self.branching_factor} child thoughts for each node in the beam
  3. evaluate: Score each new thought using multi-dimensional evaluation
  4. select: Keep top {self.beam_width} thoughts using beam search
  5. extract: Extract the best solution when done

Termination:
  - Max depth ({self.max_depth}) reached
  - Solution found (is_solution=True)
  - Error state

Health:
  - Status: {health.get('status', 'unknown')}
  - LLM Client: {'✓' if config.get('has_llm_client') else '✗'}
  - Memory System: {'✓' if config.get('has_memory_system') else '✗'}
  - Tool Executor: {'✓' if config.get('has_tool_executor') else '✗'}
  - Issues: {len(health.get('issues', []))}
  - Warnings: {len(health.get('warnings', []))}
"""
        
        # 添加统计信息（如果请求）
        if include_stats and stats:
            description += f"""
Statistics:
  - Total Executions: {stats.get('total_executions', 0)}
  - Success Rate: {stats.get('success_rate', 0):.1%}
  - Avg Duration: {stats.get('avg_duration_seconds', 0):.2f}s
  - Avg Depth Reached: {stats.get('avg_depth_reached', 0):.1f}
  - Avg Nodes Explored: {stats.get('avg_nodes_explored', 0):.1f}
  - Avg Best Score: {stats.get('avg_best_score', 0):.3f}
  - Total Nodes Generated: {stats.get('total_nodes_generated', 0)}
"""
        
        # 添加警告和问题
        issues = health.get("issues", [])
        warnings = health.get("warnings", [])
        
        if issues:
            description += "\nIssues:\n"
            for issue in issues:
                description += f"  ✗ {issue}\n"
        
        if warnings:
            description += "\nWarnings:\n"
            for warning in warnings:
                description += f"  ⚠ {warning}\n"
        
        # 构建元数据信息
        build_metadata = getattr(self, "_graph_metadata", {})
        if build_metadata:
            description += f"""
Build Info:
  - Debug: {build_metadata.get('debug', False)}
  - Tracing: {build_metadata.get('enable_tracing', True)}
  - Checkpointer: {build_metadata.get('has_checkpointer', False)}
  - Interrupt Before: {build_metadata.get('interrupt_before', [])}
  - Interrupt After: {build_metadata.get('interrupt_after', [])}
"""
        
        return description
    
    # 节点ID生成配置
    _NODE_ID_CONFIG = {
        "prefix": "tot",
        "separator": "_",
        "include_timestamp": False,
        "include_depth": False,
        "uuid_length": 12,
        "format": "uuid"  # "uuid", "counter", "hybrid"
    }
    
    # 节点类型前缀映射
    _NODE_TYPE_PREFIXES = {
        "root": "r",
        "thought": "t",
        "solution": "s",
        "pruned": "p"
    }
    
    def _generate_node_id(
        self,
        node_type: str = "thought",
        depth: Optional[int] = None,
        parent_id: Optional[str] = None,
        custom_prefix: Optional[str] = None,
        format_override: Optional[str] = None
    ) -> str:
        """
        生成节点ID - 生产级增强版
        
        特性：
        1. 使用 UUID 确保在分布式环境和持久化恢复场景下的唯一性
        2. 支持多种 ID 格式（uuid, counter, hybrid）
        3. 支持节点类型标识
        4. 支持深度和父节点信息编码
        5. 保持可读性同时保证足够的熵
        
        Args:
            node_type: 节点类型 ("root", "thought", "solution", "pruned")
            depth: 节点深度（可选，用于编码到 ID 中）
            parent_id: 父节点 ID（可选，用于验证和追踪）
            custom_prefix: 自定义前缀（覆盖默认前缀）
            format_override: 格式覆盖 ("uuid", "counter", "hybrid")
        
        Returns:
            唯一的节点 ID
        """
        import uuid as uuid_module
        
        # 递增计数器
        self._node_counter += 1
        
        # 确定使用的格式
        id_format = format_override or self._NODE_ID_CONFIG.get("format", "uuid")
        separator = self._NODE_ID_CONFIG.get("separator", "_")
        
        # 构建前缀
        if custom_prefix:
            prefix = custom_prefix
        else:
            base_prefix = self._NODE_ID_CONFIG.get("prefix", "tot")
            type_prefix = self._NODE_TYPE_PREFIXES.get(node_type, "n")
            prefix = f"{base_prefix}{separator}{type_prefix}"
        
        # 生成 ID 主体
        if id_format == "counter":
            # 简单计数器格式（适用于单实例场景）
            id_body = f"{self._node_counter:06d}"
        elif id_format == "uuid":
            # UUID 格式（适用于分布式场景）
            uuid_length = self._NODE_ID_CONFIG.get("uuid_length", 12)
            id_body = uuid_module.uuid4().hex[:uuid_length]
        elif id_format == "hybrid":
            # 混合格式（计数器 + UUID）
            uuid_length = max(6, self._NODE_ID_CONFIG.get("uuid_length", 12) - 4)
            id_body = f"{self._node_counter:04d}{separator}{uuid_module.uuid4().hex[:uuid_length]}"
        else:
            # 默认使用 UUID
            id_body = uuid_module.uuid4().hex[:12]
        
        # 构建完整 ID
        parts = [prefix, id_body]
        
        # 可选：添加深度信息
        if self._NODE_ID_CONFIG.get("include_depth") and depth is not None:
            parts.insert(1, f"d{depth}")
        
        # 可选：添加时间戳
        if self._NODE_ID_CONFIG.get("include_timestamp"):
            timestamp = int(time.time() * 1000) % 1000000  # 毫秒级时间戳后6位
            parts.insert(-1, f"{timestamp:06d}")
        
        node_id = separator.join(parts)
        
        # 记录生成的 ID（用于统计和调试）
        self._record_node_id_generation(node_id, node_type, depth, parent_id)
        
        return node_id
    
    def _record_node_id_generation(
        self,
        node_id: str,
        node_type: str,
        depth: Optional[int],
        parent_id: Optional[str]
    ) -> None:
        """
        记录节点 ID 生成（用于统计和调试）
        
        Args:
            node_id: 生成的节点 ID
            node_type: 节点类型
            depth: 节点深度
            parent_id: 父节点 ID
        """
        # 初始化 ID 生成记录
        if not hasattr(self, "_node_id_records"):
            self._node_id_records = {
                "total_generated": 0,
                "by_type": {},
                "by_depth": {},
                "recent_ids": []
            }
        
        records = self._node_id_records
        records["total_generated"] += 1
        
        # 按类型统计
        if node_type not in records["by_type"]:
            records["by_type"][node_type] = 0
        records["by_type"][node_type] += 1
        
        # 按深度统计
        if depth is not None:
            depth_key = str(depth)
            if depth_key not in records["by_depth"]:
                records["by_depth"][depth_key] = 0
            records["by_depth"][depth_key] += 1
        
        # 记录最近生成的 ID（保留最近 100 个）
        records["recent_ids"].append({
            "id": node_id,
            "type": node_type,
            "depth": depth,
            "parent_id": parent_id
        })
        if len(records["recent_ids"]) > 100:
            records["recent_ids"] = records["recent_ids"][-100:]
    
    def get_node_id_stats(self) -> dict:
        """
        获取节点 ID 生成统计
        
        Returns:
            统计信息字典
        """
        if not hasattr(self, "_node_id_records"):
            return {
                "total_generated": self._node_counter,
                "by_type": {},
                "by_depth": {},
                "recent_ids": []
            }
        
        return {
            "total_generated": self._node_id_records.get("total_generated", 0),
            "counter_value": self._node_counter,
            "by_type": self._node_id_records.get("by_type", {}),
            "by_depth": self._node_id_records.get("by_depth", {}),
            "recent_count": len(self._node_id_records.get("recent_ids", []))
        }
    
    def validate_node_id(self, node_id: str) -> dict:
        """
        验证节点 ID 格式
        
        Args:
            node_id: 要验证的节点 ID
        
        Returns:
            验证结果字典
        """
        result = {
            "is_valid": False,
            "node_id": node_id,
            "errors": [],
            "warnings": [],
            "parsed": {}
        }
        
        if not node_id:
            result["errors"].append("Node ID is empty")
            return result
        
        separator = self._NODE_ID_CONFIG.get("separator", "_")
        parts = node_id.split(separator)
        
        if len(parts) < 2:
            result["errors"].append(f"Invalid format: expected at least 2 parts separated by '{separator}'")
            return result
        
        # 解析前缀
        prefix = parts[0]
        expected_prefix = self._NODE_ID_CONFIG.get("prefix", "tot")
        
        if not prefix.startswith(expected_prefix):
            result["warnings"].append(f"Unexpected prefix: '{prefix}' (expected: '{expected_prefix}')")
        
        result["parsed"]["prefix"] = prefix
        
        # 检测节点类型
        type_found = None
        for node_type, type_prefix in self._NODE_TYPE_PREFIXES.items():
            full_prefix = f"{expected_prefix}{separator}{type_prefix}"
            if node_id.startswith(full_prefix):
                type_found = node_type
                break
        
        if type_found:
            result["parsed"]["node_type"] = type_found
        
        # 解析 ID 主体
        id_body = parts[-1]
        result["parsed"]["id_body"] = id_body
        
        # 检查 ID 主体的有效性
        if len(id_body) < 4:
            result["warnings"].append(f"ID body is very short: '{id_body}'")
        
        # 尝试解析深度信息
        for part in parts[1:-1]:
            if part.startswith("d") and part[1:].isdigit():
                result["parsed"]["depth"] = int(part[1:])
        
        result["is_valid"] = len(result["errors"]) == 0
        
        return result
    
    def parse_node_id(self, node_id: str) -> dict:
        """
        解析节点 ID 中的信息
        
        Args:
            node_id: 节点 ID
        
        Returns:
            解析后的信息字典
        """
        validation = self.validate_node_id(node_id)
        
        if not validation["is_valid"]:
            return {"error": validation["errors"], "raw": node_id}
        
        return {
            "node_id": node_id,
            "prefix": validation["parsed"].get("prefix"),
            "node_type": validation["parsed"].get("node_type", "unknown"),
            "depth": validation["parsed"].get("depth"),
            "id_body": validation["parsed"].get("id_body"),
            "is_valid": True
        }
    
    def configure_node_id_generation(
        self,
        prefix: Optional[str] = None,
        separator: Optional[str] = None,
        include_timestamp: Optional[bool] = None,
        include_depth: Optional[bool] = None,
        uuid_length: Optional[int] = None,
        format_type: Optional[str] = None
    ) -> dict:
        """
        配置节点 ID 生成参数
        
        Args:
            prefix: ID 前缀
            separator: 分隔符
            include_timestamp: 是否包含时间戳
            include_depth: 是否包含深度
            uuid_length: UUID 长度
            format_type: 格式类型 ("uuid", "counter", "hybrid")
        
        Returns:
            更新后的配置
        """
        if prefix is not None:
            self._NODE_ID_CONFIG["prefix"] = prefix
        if separator is not None:
            self._NODE_ID_CONFIG["separator"] = separator
        if include_timestamp is not None:
            self._NODE_ID_CONFIG["include_timestamp"] = include_timestamp
        if include_depth is not None:
            self._NODE_ID_CONFIG["include_depth"] = include_depth
        if uuid_length is not None:
            if uuid_length < 4:
                logger.warning("UUID length should be at least 4, using 4")
                uuid_length = 4
            elif uuid_length > 32:
                logger.warning("UUID length should not exceed 32, using 32")
                uuid_length = 32
            self._NODE_ID_CONFIG["uuid_length"] = uuid_length
        if format_type is not None:
            if format_type not in ("uuid", "counter", "hybrid"):
                logger.warning("Invalid format type: %s, using 'uuid'", format_type)
                format_type = "uuid"
            self._NODE_ID_CONFIG["format"] = format_type
        
        logger.info("Node ID generation configured: %s", self._NODE_ID_CONFIG)
        
        return self._NODE_ID_CONFIG.copy()
    
    def reset_node_counter(self) -> int:
        """
        重置节点计数器
        
        Returns:
            重置前的计数值
        """
        old_value = self._node_counter
        self._node_counter = 0
        
        # 清除 ID 生成记录
        if hasattr(self, "_node_id_records"):
            self._node_id_records = {
                "total_generated": 0,
                "by_type": {},
                "by_depth": {},
                "recent_ids": []
            }
        
        logger.info("Node counter reset from %d to 0", old_value)
        return old_value
    
    async def _initialize(self, state: TreeOfThoughtState) -> dict:
        """
        初始化思维树 - 生产级增强版
        
        特性：
        1. 兼容多种输入格式
        2. 监控集成
        3. 状态恢复检查
        4. 元数据初始化
        5. 错误处理
        """
        # 1. 输入兼容性处理
        task = state.get("input") or state.get("content", "")
        if not task:
            error_msg = "Task input is empty"
            logger.error(error_msg)
            return {"error": error_msg}
            
        logger.info("Initializing ToT for task: %s...", task[:50])
        
        # 2. 监控集成
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("tot_initialize")
            span.add_tag("task_preview", task[:100])
            span.add_tag("branching_factor", str(self.branching_factor))
        
        try:
            # 3. 使用工厂创建基础状态
            initial_state = create_tree_of_thought_state(
                task_id=state.get("task_id"),
                input_text=task,
                branching_factor=self.branching_factor,
                beam_width=self.beam_width,
                max_depth=self.max_depth,
                # 传递其他可能存在的上下文
                context=state.get("context", {}),
                metadata=state.get("metadata", {})
            )
            
            # 4. 检查是否是恢复执行（如果有根节点ID则可能是恢复）
            if state.get("root_id"):
                logger.info("Resuming existing ToT session with root_id: %s", state.get("root_id"))
                if self._monitoring:
                    span.add_tag("is_resume", "true")
                return {} # 不覆盖现有状态
            
            # 5. 创建根节点
            root_id = self._generate_node_id(node_type="root", depth=0)
            
            # 自动检测问题领域
            problem_domain = self.detect_problem_domain(task)
            
            root_data = {
                "node_id": root_id,
                "thought": f"问题: {task}",
                "thought_type": "root",
                "score": 0.0,
                "depth": 0,
                "parent_id": None,
                "children_ids": [],
                "is_terminal": False,
                "is_solution": False,
                "created_at": time.time(),
                "metadata": {
                    "problem_domain": problem_domain,
                    "initialized_at": time.strftime('%Y-%m-%dT%H:%M:%S')
                }
            }
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "tot_nodes_created",
                    labels={"type": "root"}
                )
                await self._monitoring.metrics.counter_inc(
                    "tot_initializations_total",
                    labels={"status": "success"}
                )
            
            # 6. 返回更新后的状态
            return {
                **initial_state,
                "root_id": root_id,
                "nodes": {root_id: root_data},
                "current_beam": [root_id],
                "best_path": [root_id],
                "total_nodes_generated": 1,
                "agent_state": CoreAgentState.THINKING,
                "problem_domain": problem_domain,
                "start_time": time.time(),
                "last_update": time.time()
            }
            
        except Exception as e:
            error_msg = f"Failed to initialize ToT: {str(e)}"
            logger.error(error_msg, exc_info=True)
            if self._monitoring:
                if span:
                    span.finish(status="error", error=str(e))
                    span = None  # Prevent double finish in finally block
                await self._monitoring.metrics.counter_inc(
                    "tot_initializations_total",
                    labels={"status": "error"}
                )
            return {
                "error": error_msg, 
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _expand_beam(self, state: TreeOfThoughtState) -> dict:
        """
        扩展当前束中的节点
        
        特性：
        1. 上下文感知的思维生成
        2. 智能去重和循环检测
        3. 结构化输出解析
        4. 监控和指标记录
        5. 异常处理和降级策略
        
        Args:
            state: 当前状态
            
        Returns:
            更新后的状态字典
        """
        beam = state.get("current_beam", [])
        nodes = dict(state.get("nodes", {}))
        current_depth = state.get("current_depth", 0)
        task = state.get("input", "")
        total_generated = state.get("total_nodes_generated", 1)
        constraints = state.get("constraints", [])
        
        logger.info("Expanding beam at depth %d (beam size: %d)", 
                    current_depth, len(beam))
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("tot_expand")
            span.add_tag("depth", str(current_depth))
            span.add_tag("beam_size", str(len(beam)))
        
        all_new_ids = []
        
        try:
            # 自动检测问题领域
            problem_domain = state.get("problem_domain") or self.detect_problem_domain(task)
            
            # 收集所有已有的思维（用于避免重复）
            existing_thoughts = self._collect_existing_thoughts(nodes)
            
            for node_id in beam:
                node = nodes.get(node_id)
                if not node or node.get("is_terminal"):
                    continue
                
                # 构建思维路径
                path = self._get_thought_path(nodes, node_id)
                
                # 收集当前分支的思维（用于更精确的避免重复）
                branch_thoughts = [t for t in path if t and not t.startswith("问题:")]
                
                # 创建上下文感知的生成器
                contextual_prompt = self._generator_system_prompt(
                    thinking_strategy=state.get("thinking_strategy"),
                    problem_domain=problem_domain,
                    current_depth=current_depth,
                    previous_thoughts=branch_thoughts,
                    constraints=constraints
                )
                
                # 创建临时生成器（带上下文）
                contextual_generator = AgentCore(
                    config=AgentConfig(
                        name="thought_generator_contextual",
                        system_prompt=contextual_prompt
                    ),
                    llm_client=self._llm_client
                )
                
                # 构建输入
                expand_input = self._build_expand_input(
                    task=task,
                    path=path,
                    current_depth=current_depth,
                    existing_thoughts=existing_thoughts,
                    constraints=constraints
                )
                
                try:
                    result = await asyncio.wait_for(
                        contextual_generator.run(expand_input),
                        timeout=self.node_timeout
                    )
                    thoughts = self._parse_thoughts_enhanced(result.get("output", ""))
                    
                    # 创建子节点
                    for thought_info in thoughts:
                        # 提取思维内容和元数据
                        if isinstance(thought_info, dict):
                            thought_content = thought_info.get("content", "")
                            thought_type = thought_info.get("type", "general")
                            expected_value = thought_info.get("expected_value", "")
                        else:
                            thought_content = str(thought_info)
                            thought_type = "general"
                            expected_value = ""
                        
                        # 检查特殊标记
                        is_solution = "【解决方案】" in thought_content
                        needs_verification = "【需要验证】" in thought_content
                        is_key_insight = "【关键洞察】" in thought_content
                        
                        # 清理特殊标记
                        clean_content = thought_content
                        for marker in ["【解决方案】", "【需要验证】", "【关键洞察】"]:
                            clean_content = clean_content.replace(marker, "").strip()
                        
                        # 跳过重复思维
                        # 1. 简单前缀检查 (兼容旧逻辑)
                        if clean_content[:100] in existing_thoughts:
                            continue
                        
                        # 2. 指纹检查 (增强逻辑)
                        fingerprint = "".join(clean_content.strip().split()).lower()[:100]
                        if fingerprint in existing_thoughts:
                            continue
                            
                        # 根据内容确定节点类型
                        id_node_type = "solution" if is_solution else "thought"
                        
                        child_id = self._generate_node_id(
                            node_type=id_node_type,
                            depth=current_depth + 1,
                            parent_id=node_id
                        )
                        
                        child_data = {
                            "node_id": child_id,
                            "thought": clean_content,
                            "thought_type": thought_type,
                            "expected_value": expected_value,
                            "score": 0.0,
                            "depth": current_depth + 1,
                            "parent_id": node_id,
                            "children_ids": [],
                            "is_terminal": is_solution,
                            "is_solution": is_solution,
                            "needs_verification": needs_verification,
                            "is_key_insight": is_key_insight,
                            "created_at": time.time()
                        }
                        
                        nodes[child_id] = child_data
                        node["children_ids"].append(child_id)
                        all_new_ids.append(child_id)
                        total_generated += 1
                        
                        # 添加到已有思维集合
                        fingerprint = "".join(clean_content.strip().split()).lower()[:100]
                        if fingerprint:
                            existing_thoughts.add(fingerprint)
                        existing_thoughts.add(clean_content[:100])
                        
                except asyncio.TimeoutError:
                    logger.warning("Expansion timeout for node %s", node_id)
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "tot_expand_timeout", labels={"node_id": node_id}
                        )
                except Exception as e:
                    logger.error("Expansion error for node %s: %s", node_id, e)
                    if self._monitoring and span:
                        span.log(f"Expansion error for node {node_id}: {str(e)}")
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "tot_nodes_created",
                    labels={"type": "child"},
                    value=len(all_new_ids)
                )
            
            return {
                "nodes": nodes,
                "current_beam": all_new_ids if all_new_ids else beam,
                "total_nodes_generated": total_generated,
                "problem_domain": problem_domain  # 保存检测到的领域
            }
        except Exception as e:
            logger.error("Fatal error in _expand_beam: %s", e)
            if self._monitoring and span:
                span.finish(status="error", error=str(e))
                span = None
            return {"error": str(e)}
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _collect_existing_thoughts(self, nodes: dict) -> set:
        """
        收集所有已有的思维内容
        
        特性：
        1. 过滤无效或特殊节点（如根问题节点）
        2. 归一化处理（去除空白、统一大小写等）
        3. 支持从节点对象或字典中提取
        4. 使用哈希签名提高效率
        
        Args:
            nodes: 节点字典 {node_id: node_data}
        
        Returns:
            思维内容指纹集合
        """
        thoughts = set()
        
        for node in nodes.values():
            # 支持字典或对象访问
            if isinstance(node, dict):
                thought = node.get("thought", "")
                thought_type = node.get("thought_type", "general")
            else:
                thought = getattr(node, "thought", "")
                thought_type = getattr(node, "thought_type", "general")
            
            # 跳过空内容、根节点和问题节点
            if not thought or thought_type == "root" or thought.startswith("问题:"):
                continue
            
            # 清理和归一化
            # 1. 去除首尾空白
            # 2. 移除可能的序号前缀 (e.g., "1.", "1)")
            # 3. 移除 Markdown 标记
            clean_thought = thought.strip()
            clean_thought = re.sub(r'^[\d\-\.\)]+\s*', '', clean_thought)
            clean_thought = clean_thought.replace('**', '').replace('__', '')
            
            # 生成指纹（取前100字符，小写，去除所有空白）
            # 这种指纹对微小的格式差异不敏感
            fingerprint = "".join(clean_thought.split()).lower()[:100]
            
            if fingerprint:
                thoughts.add(fingerprint)
                
                # 同时保存原始的前100字符，以兼容旧的检查逻辑
                thoughts.add(thought[:100])
        
        return thoughts
    
    def _build_expand_input(
        self, 
        task: str, 
        path: list[str], 
        current_depth: int,
        existing_thoughts: set,
        constraints: Optional[list[str]] = None
    ) -> str:
        """
        构建扩展输入 - 生产级增强版
        
        特性：
        1. 结构化 Markdown 格式
        2. 包含任务、当前路径、深度信息
        3. 包含进度提示和已探索方向（去重）
        4. 包含约束条件提醒
        
        Args:
            task: 任务描述
            path: 当前思维路径
            current_depth: 当前深度
            existing_thoughts: 已有思维集合
            constraints: 约束条件列表
        
        Returns:
            构建的输入文本
        """
        sections = []
        
        # 1. 核心任务
        sections.append(f"## 当前任务\n{task}")
        
        # 2. 思维上下文
        formatted_path = self._format_path(path)
        sections.append(f"## 当前思维路径 (Depth {current_depth})\n{formatted_path}")
        
        # 3. 约束条件 (如果有)
        if constraints:
            constraints_text = "\n".join(f"- {c}" for c in constraints)
            sections.append(f"## 约束条件\n{constraints_text}")
        
        # 4. 状态提示
        progress_pct = (current_depth / self.max_depth) * 100
        if progress_pct < 30:
            stage_hint = "发散阶段：请探索多种可能性，不要过早收敛。"
        elif progress_pct < 70:
            stage_hint = "发展阶段：深化现有思路，评估可行性，剔除不佳路径。"
        else:
            stage_hint = "收敛阶段：整合思路，形成完整解决方案，检查细节。"
            
        hints = [
            f"当前深度: {current_depth + 1} / {self.max_depth}",
            stage_hint
        ]
        sections.append("## 状态提示\n" + "\n".join(f"- {h}" for h in hints))
        
        # 5. 已探索方向 (Negative Prompt)
        # 过滤掉当前路径中的内容，只展示其他分支的思维，避免重复探索
        current_path_content = set(p for p in path if p)
        other_thoughts = [t for t in existing_thoughts if t not in current_path_content]
        
        if other_thoughts:
            # 随机采样一些已探索的方向作为"避免重复"的参考
            import random
            sample_size = min(5, len(other_thoughts))
            samples = random.sample(other_thoughts, sample_size)
            
            explored_text = "\n".join(f"- {t[:50]}..." for t in samples)
            sections.append(f"## 已探索方向 (避免重复)\n{explored_text}")
            
        # 6. 生成指令
        sections.append("## 指令\n基于以上上下文，请生成接下来的思维步骤。")
        
        return "\n\n".join(sections)
    
    def _parse_thoughts_enhanced(self, text: str) -> list:
        """
        增强版思维解析 - 生产级增强版
        
        特性：
        1. 支持 Markdown JSON 代码块提取
        2. 支持结构化文本提取 (## 思维 N)
        3. 支持纯文本列表提取 (-/1.)
        4. 鲁棒的格式修正和清理
        5. 确保返回数量限制
        
        Args:
            text: LLM 输出文本
        
        Returns:
            解析出的思维列表（统一为字典格式）
        """
        thoughts = []
        
        # 1. 尝试提取 JSON 格式 (最高优先级)
        # 查找 ```json ... ``` 或 [ ... ]
        json_pattern = r'```(?:json)?\s*(\[[\s\S]*?\])\s*```'
        json_match = re.search(json_pattern, text)
        if json_match:
            try:
                json_str = json_match.group(1)
                parsed = json.loads(json_str)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, dict):
                            thoughts.append({
                                "content": item.get("content", str(item)),
                                "type": item.get("type", "general"),
                                "expected_value": item.get("expected_value", "")
                            })
                        else:
                            thoughts.append({
                                "content": str(item),
                                "type": "general",
                                "expected_value": ""
                            })
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON thoughts from code block")
        
        # 2. 尝试提取结构化文本格式 (## 思维 N)
        if not thoughts:
            # 格式: ## 思维 N ... \n**内容**: ...
            section_pattern = r'##\s*思维\s*\d+([\s\S]*?)(?=##\s*思维|\Z)'
            sections = re.findall(section_pattern, text)
            
            for section in sections:
                thought_info = self._parse_single_thought(section.strip())
                if thought_info:
                    thoughts.append(thought_info)
        
        # 3. 尝试提取简单的 Markdown 列表 (-/1.)
        if not thoughts:
            lines = text.split('\n')
            current_thought = []
            
            for line in lines:
                line = line.strip()
                # 匹配列表项: "- ", "* ", "1. "
                if re.match(r'^[\-\*]\s|^\d+\.\s', line):
                    if current_thought:
                        content = " ".join(current_thought).strip()
                        if content:
                            thoughts.append({
                                "content": content,
                                "type": "general",
                                "expected_value": ""
                            })
                    # 移除列表标记
                    content = re.sub(r'^[\-\*]\s|^\d+\.\s', '', line).strip()
                    current_thought = [content]
                elif line and current_thought:
                    # 继续当前项
                    current_thought.append(line)
            
            # 添加最后一项
            if current_thought:
                content = " ".join(current_thought).strip()
                if content:
                    thoughts.append({
                        "content": content,
                        "type": "general",
                        "expected_value": ""
                    })
        
        # 4. 降级：按双换行符分割段落
        if not thoughts:
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            for p in paragraphs:
                # 忽略简短的非实质性段落
                if len(p) < 5 or p.lower().startswith(("思维", "thought", "step")):
                    continue
                thoughts.append({
                    "content": p,
                    "type": "general",
                    "expected_value": ""
                })
        
        # 5. 后处理和过滤
        valid_thoughts = []
        for t in thoughts:
            content = t.get("content", "")
            # 过滤空内容或纯元数据行
            if not content or content.lower().strip() in ["content", "内容"]:
                continue
            
            # 清理内容中的 Markdown 标记
            content = content.replace("**内容**:", "").replace("**内容**：", "").strip()
            t["content"] = content
            valid_thoughts.append(t)
            
        return valid_thoughts[:self.branching_factor]
    
    def _parse_single_thought(self, text: str) -> Optional[dict]:
        """
        解析单个思维 - 生产级增强版
        
        特性：
        1. 鲁棒的字段提取（支持多种分隔符和格式）
        2. 支持 JSON 代码块内嵌
        3. 自动清理和规范化
        4. 支持默认值回退
        
        Args:
            text: 单个思维的文本
        
        Returns:
            解析出的思维字典
        """
        # 1. 尝试解析内嵌的 JSON
        json_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', text)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                return {
                    "content": data.get("content", "").strip(),
                    "type": data.get("type", "general").strip(),
                    "expected_value": data.get("expected_value", "").strip()
                }
            except json.JSONDecodeError:
                pass
        
        result = {
            "content": "",
            "type": "general",
            "expected_value": ""
        }
        
        # 2. 提取类型
        # 支持: **类型**: / Type: / [类型]
        type_match = re.search(r'(?:\*\*类型\*\*|Type|\[类型\])[:：]\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        if type_match:
            result["type"] = type_match.group(1).strip()
        
        # 3. 提取预期收益
        # 支持: **预期收益**: / Expected Value: / [收益]
        value_match = re.search(r'(?:\*\*预期收益\*\*|Expected Value|\[预期收益\])[:：]\s*([\s\S]*?)(?:\n\n|$)', text, re.IGNORECASE)
        if value_match:
            result["expected_value"] = value_match.group(1).strip()
        
        # 4. 提取内容
        # 支持: **内容**: / Content: / [内容]
        content_match = re.search(r'(?:\*\*内容\*\*|Content|\[内容\])[:：]\s*([\s\S]*?)(?=(?:\*\*预期收益\*\*|Expected Value|\[预期收益\])|\Z)', text, re.IGNORECASE)
        
        if content_match:
            result["content"] = content_match.group(1).strip()
        else:
            # 如果没有找到明确的"内容"标签，尝试移除已知的其他标签，将剩余部分作为内容
            content = text
            # 移除类型行
            content = re.sub(r'(?:\*\*类型\*\*|Type|\[类型\])[:：]\s*.+?(?:\n|$)', '', content, flags=re.IGNORECASE)
            # 移除收益行
            content = re.sub(r'(?:\*\*预期收益\*\*|Expected Value|\[预期收益\])[:：]\s*[\s\S]*?(\n\n|$)', '', content, flags=re.IGNORECASE)
            # 移除分割线
            content = re.sub(r'^-{3,}$', '', content, flags=re.MULTILINE)
            
            result["content"] = content.strip()
        
        # 5. 最后验证
        if not result["content"]:
            # 如果内容为空，但原始文本不为空，则直接使用原始文本（去除两端空白）
            clean_text = text.strip()
            if clean_text:
                result["content"] = clean_text
            else:
                return None
        
        return result
    
    async def _evaluate_nodes(self, state: TreeOfThoughtState) -> dict:
        """
        评估节点得分
        
        使用上下文感知的多维度评估
        """
        beam = state.get("current_beam", [])
        nodes = dict(state.get("nodes", {}))
        task = state.get("input", "")
        total_evaluated = state.get("total_nodes_evaluated", 0)
        current_depth = state.get("current_depth", 0)
        problem_domain = state.get("problem_domain")
        evaluation_strategy = state.get("evaluation_strategy")
        solution_criteria = state.get("solution_criteria")
        
        logger.info("Evaluating %d nodes at depth %d", len(beam), current_depth)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("tot_evaluate")
            span.add_tag("nodes_count", str(len(beam)))
            span.add_tag("depth", str(current_depth))
        
        # 收集评估统计
        eval_stats = {
            "total": len(beam),
            "success": 0,
            "timeout": 0,
            "error": 0,
            "solutions_found": 0,
            "avg_score": 0.0,
            "max_score": 0.0,
            "min_score": 10.0
        }
        scores_list = []
        
        try:
            # 自动检测问题领域（如果尚未检测）
            if not problem_domain:
                problem_domain = self.detect_problem_domain(task)
            
            # 计算当前束状态（用于智能策略选择）
            beam_state = self.calculate_beam_state(nodes, beam)
            
            # 分析任务特征（用于智能策略选择）
            task_characteristics = state.get("task_characteristics")
            if not task_characteristics:
                task_characteristics = self.analyze_task_characteristics(task)
            
            # 获取策略选择历史
            strategy_history = state.get("strategy_history", [])
            
            # 智能选择评估策略
            selected_strategy = self._select_evaluation_strategy(
                current_depth=current_depth,
                problem_domain=problem_domain,
                beam_state=beam_state,
                task_characteristics=task_characteristics,
                override_strategy=evaluation_strategy,  # 用户指定的策略优先
                selection_history=strategy_history
            )
            
            logger.info(
                "Selected evaluation strategy: %s (depth=%d, domain=%s)",
                selected_strategy, current_depth, problem_domain
            )
            
            # 创建上下文感知的评估器
            contextual_evaluator = self.create_evaluator_with_context(
                evaluation_strategy=selected_strategy,
                problem_domain=problem_domain,
                current_depth=current_depth,
                solution_criteria=solution_criteria
            )
            
            # 收集所有待评估节点的思维（用于比较）
            candidate_thoughts = []
            for node_id in beam:
                node = nodes.get(node_id)
                if node:
                    candidate_thoughts.append({
                        "node_id": node_id,
                        "thought": node.get("thought", ""),
                        "thought_type": node.get("thought_type", "general")
                    })
            
            for node_id in beam:
                node = nodes.get(node_id)
                if not node:
                    continue
                
                # 构建评估路径
                path = self._get_thought_path(nodes, node_id)
                
                # 构建增强的评估输入
                eval_input = self._build_evaluation_input(
                    task=task,
                    path=path,
                    node=node,
                    current_depth=current_depth,
                    candidate_thoughts=candidate_thoughts,
                    problem_domain=problem_domain
                )
                
                try:
                    result = await asyncio.wait_for(
                        contextual_evaluator.run(eval_input),
                        timeout=self.node_timeout
                    )
                    evaluation = self._parse_evaluation_enhanced(result.get("output", ""))
                    
                    # 计算加权得分（使用增强的权重调整）
                    if "scores" in evaluation:
                        weighted_score = self.calculate_weighted_score(
                            scores=evaluation["scores"],
                            strategy=selected_strategy,
                            problem_domain=problem_domain,
                            current_depth=current_depth,
                            beam_state=beam_state
                        )
                        evaluation["weighted_score"] = weighted_score
                        # 如果 LLM 没有返回 overall_score，使用加权得分
                        if "overall_score" not in evaluation:
                            evaluation["overall_score"] = weighted_score
                    
                    overall_score = evaluation.get("overall_score", 0.0)
                    node["score"] = overall_score
                    node["evaluation"] = evaluation
                    node["evaluated_at"] = time.time()
                    total_evaluated += 1
                    eval_stats["success"] += 1
                    
                    # 更新统计
                    scores_list.append(overall_score)
                    eval_stats["max_score"] = max(eval_stats["max_score"], overall_score)
                    eval_stats["min_score"] = min(eval_stats["min_score"], overall_score)
                    
                    # 判断是否为解决方案
                    is_solution = self._check_solution_criteria(evaluation, solution_criteria)
                    if is_solution:
                        node["is_terminal"] = True
                        node["is_solution"] = True
                        node["solution_confidence"] = evaluation.get("solution_confidence", 0.5)
                        eval_stats["solutions_found"] += 1
                        logger.info(
                            "Solution found at node %s with score %.2f (confidence: %.2f)",
                            node_id, overall_score, node["solution_confidence"]
                        )
                    
                    # 记录改进建议
                    if "improvement_suggestions" in evaluation:
                        node["improvement_suggestions"] = evaluation["improvement_suggestions"]
                    if "next_direction_hint" in evaluation:
                        node["next_direction_hint"] = evaluation["next_direction_hint"]
                        
                except asyncio.TimeoutError:
                    logger.warning("Evaluation timeout for node %s", node_id)
                    node["score"] = 0.0
                    node["evaluation_error"] = "timeout"
                    eval_stats["timeout"] += 1
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "tot_evaluate_timeout", labels={"node_id": node_id}
                        )
                except Exception as e:
                    logger.error("Evaluation error for node %s: %s", node_id, e)
                    node["score"] = 0.0
                    node["evaluation_error"] = str(e)
                    eval_stats["error"] += 1
            
            # 计算平均分
            if scores_list:
                eval_stats["avg_score"] = sum(scores_list) / len(scores_list)
            
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "tot_evaluation_batch_size",
                    len(beam)
                )
                await self._monitoring.metrics.histogram_observe(
                    "tot_evaluation_avg_score",
                    eval_stats["avg_score"]
                )
                if eval_stats["solutions_found"] > 0:
                    await self._monitoring.metrics.counter_inc(
                        "tot_solutions_found",
                        value=eval_stats["solutions_found"]
                    )
            
            logger.info(
                "Evaluation complete: success=%d, timeout=%d, error=%d, solutions=%d, avg_score=%.2f, strategy=%s",
                eval_stats["success"], eval_stats["timeout"], eval_stats["error"],
                eval_stats["solutions_found"], eval_stats["avg_score"], selected_strategy
            )
            
            # 计算评估后的束状态
            beam_state_after = self.calculate_beam_state(nodes, beam)
            
            # 更新策略选择历史
            updated_history = self.update_strategy_history(
                history=strategy_history.copy() if strategy_history else [],
                strategy=selected_strategy,
                depth=current_depth,
                beam_state_before=beam_state,
                beam_state_after=beam_state_after
            )
            
            return {
                "nodes": nodes,
                "total_nodes_evaluated": total_evaluated,
                "evaluation_stats": eval_stats,
                "problem_domain": problem_domain,  # 保存检测到的领域
                "task_characteristics": task_characteristics,  # 保存任务特征
                "strategy_history": updated_history,  # 保存策略历史
                "last_strategy": selected_strategy,  # 保存最后使用的策略
                "beam_state": beam_state_after  # 保存当前束状态
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _build_evaluation_input(
        self,
        task: str,
        path: list[str],
        node: dict,
        current_depth: int,
        candidate_thoughts: list[dict],
        problem_domain: Optional[str] = None
    ) -> str:
        """
        构建评估输入 - 生产级增强版
        
        集成领域指导、深度指导和解决方案标准，提供丰富的上下文
        
        Args:
            task: 任务描述
            path: 思维路径
            node: 当前节点
            current_depth: 当前深度
            candidate_thoughts: 候选思维列表（用于比较）
            problem_domain: 问题领域
        
        Returns:
            评估输入文本
        """
        # 1. 基础信息准备
        formatted_path = self._format_path(path)
        thought = node.get("thought", "")
        thought_type = node.get("thought_type", "general")
        expected_value = node.get("expected_value", "")
        
        # 2. 构建领域指导
        domain_guidance = self._build_domain_evaluation_guidance(
            problem_domain=problem_domain,
            current_depth=current_depth,
            include_examples=True,
            include_warnings=True
        )
        
        # 3. 构建深度指导
        depth_guidance = self._build_depth_evaluation_guidance(
            current_depth=current_depth,
            max_depth=self.max_depth,
            problem_domain=problem_domain,
            include_tips=True,
            include_progress=True
        )
        
        # 4. 构建解决方案标准
        solution_criteria_text = self._build_solution_criteria_text(
            problem_domain=problem_domain,
            current_depth=current_depth,
            max_depth=self.max_depth,
            include_examples=True,
            include_confidence_guide=True
        )

        # 5. 构建候选比较信息
        comparison_text = ""
        if len(candidate_thoughts) > 1:
            other_thoughts = [
                c for c in candidate_thoughts 
                if c["node_id"] != node.get("node_id")
            ]
            if other_thoughts:
                comparison_list = "\n".join(
                    f"  - [{c['thought_type']}] {c['thought'][:100]}..." 
                    if len(c['thought']) > 100 else f"  - [{c['thought_type']}] {c['thought']}"
                    for c in other_thoughts[:5]  # 展示前5个
                )
                comparison_text = f"""
## 同层思维比较（Context Comparison）
当前深度还有以下思维可供参考比较：
{comparison_list}

请将待评估思维与上述同层思维进行横向对比，评估其相对优劣。
"""
        
        # 6. 特殊标记信息
        markers = []
        if node.get("needs_verification"):
            markers.append("⚠️ 需要验证")
        if node.get("is_key_insight"):
            markers.append("💡 关键洞察")
        markers_text = f" {', '.join(markers)}" if markers else ""

        # 7. 组装最终提示
        return f"""# 思维节点评估任务

## 原始任务
{task}

## 当前思维路径
{formatted_path}

## 待评估思维节点
**类型**: {thought_type}
**内容**: {thought} {markers_text}
**预期价值**: {expected_value if expected_value else "未指定"}

{domain_guidance}

{depth_guidance}

{comparison_text}

{solution_criteria_text}

## 评估指令
请基于上述信息，对该思维节点进行深入评估。
重点考察：
1. **有效性**: 是否真正推进了问题的解决，而非原地踏步。
2. **逻辑性**: 推理过程是否严密，有无逻辑漏洞。
3. **启发性**: 是否提供了新的视角或关键线索。
4. **风险**: 是否存在错误的假设或潜在的死胡同。

请按照系统指定的 JSON 格式输出评估结果。
"""
    
    def _parse_evaluation_enhanced(self, text: str) -> dict:
        """
        增强版评估结果解析 - 生产级
        
        特性：
        1. 支持多种 JSON 代码块格式
        2. 支持无代码块的 JSON 文本
        3. 内置 JSON 修复机制 (单引号、布尔值等)
        4. 鲁棒的降级处理
        
        Args:
            text: LLM 输出文本
        
        Returns:
            解析出的评估字典
        """
        if not text:
            return self._parse_evaluation_from_text("")
            
        json_str = None
        
        # 1. 尝试提取代码块 (支持 json, JSON, 或无标记)
        # 优先匹配最完整的代码块
        code_block_match = re.search(r'```(?:json|JSON)?\s*(\{[\s\S]*?\})\s*```', text)
        if code_block_match:
            json_str = code_block_match.group(1)
        
        # 2. 如果没有代码块，尝试寻找最外层的花括号
        if not json_str:
            # 使用非贪婪匹配寻找第一对匹配的花括号可能不够，
            # 这里简单寻找第一个 { 和最后一个 }
            start = text.find('{')
            end = text.rfind('}')
            if start != -1 and end != -1 and end > start:
                json_str = text[start:end+1]
        
        # 3. 尝试解析 JSON
        if json_str:
            try:
                # 预处理：清理可能的注释
                cleaned_json = re.sub(r'//.*', '', json_str)  # 移除单行注释
                cleaned_json = re.sub(r'/\*[\s\S]*?\*/', '', cleaned_json) # 移除多行注释
                
                evaluation = json.loads(cleaned_json)
                if isinstance(evaluation, dict):
                    return self._normalize_evaluation(evaluation)
            except json.JSONDecodeError:
                # 4. JSON 修复尝试
                try:
                    # 修复常见错误：单引号转双引号，Python 布尔值转 JSON
                    repaired_json = json_str.replace("'", '"')\
                        .replace("True", "true")\
                        .replace("False", "false")\
                        .replace("None", "null")
                    
                    # 尝试修复末尾逗号
                    repaired_json = re.sub(r',\s*}', '}', repaired_json)
                    repaired_json = re.sub(r',\s*]', ']', repaired_json)
                    
                    # 尝试给未加引号的键添加引号 (简单启发式)
                    # 匹配 { key: 或 , key: 形式
                    repaired_json = re.sub(r'([{,]\s*)([a-zA-Z_]\w*)(\s*:)', r'\1"\2"\3', repaired_json)
                    
                    evaluation = json.loads(repaired_json)
                    if isinstance(evaluation, dict):
                        return self._normalize_evaluation(evaluation)
                except json.JSONDecodeError:
                    logger.warning("Failed to parse JSON evaluation, falling back to text parsing. content snippet: %s", json_str[:100])
        
        # 5. 降级处理：从文本中提取信息
        return self._parse_evaluation_from_text(text)
    
    def _normalize_evaluation(self, evaluation: dict) -> dict:
        """
        标准化评估结果
        
        特性：
        1. 字段缺失自动补全
        2. 数据类型强制转换与校验
        3. 分数范围规范化 (1-10)
        4. 布尔值与置信度标准化
        5. 递归清理嵌套结构
        
        Args:
            evaluation: 原始评估字典
        
        Returns:
            标准化后的评估字典
        """
        result = evaluation.copy()
        
        # 1. 确保 scores 字段存在且类型正确
        if "scores" not in result or not isinstance(result["scores"], dict):
            result["scores"] = {}
        
        # 2. 标准化分数 (维度规范化)
        scores = result["scores"]
        
        # 定义标准维度和可能的别名映射
        dimension_aliases = {
            "progress": ["progress", "progression", "advance", "进展"],
            "feasibility": ["feasibility", "practicality", "doability", "可行性", "可行"],
            "creativity": ["creativity", "innovation", "novelty", "创造性", "创新"],
            "completeness": ["completeness", "coverage", "完整性", "完整"],
            "coherence": ["coherence", "logic", "consistency", "连贯性", "逻辑"]
        }
        
        normalized_scores = {}
        for dim, aliases in dimension_aliases.items():
            score_val = 5  # 默认值
            
            # 尝试从 scores 或根级别查找别名
            found = False
            score_tmp = None # 初始化变量
            for alias in aliases:
                # 检查 scores 字典
                if alias in scores:
                    score_tmp = scores[alias]
                    found = True
                elif alias.lower() in scores: # 忽略大小写
                    score_tmp = scores[alias.lower()]
                    found = True
                # 检查根字典 (有些模型会把分数放在根上)
                elif alias in result:
                    score_tmp = result[alias]
                    found = True
                
                if found:
                    try:
                        # 转换为 float 并规范到 1-10
                        float_val = float(score_tmp)
                        score_val = max(1.0, min(10.0, float_val))
                        break
                    except (ValueError, TypeError):
                        pass
            
            normalized_scores[dim] = score_val
            
        result["scores"] = normalized_scores
        
        # 3. 计算或校验综合分数
        if "overall_score" in result:
            try:
                result["overall_score"] = max(0.0, min(10.0, float(result["overall_score"])))
            except (ValueError, TypeError):
                result["overall_score"] = self.calculate_weighted_score(normalized_scores)
        else:
            result["overall_score"] = self.calculate_weighted_score(normalized_scores)
        
        # 4. 标准化布尔字段 (is_solution)
        is_solution = False
        if "is_solution" in result:
            val = result["is_solution"]
            if isinstance(val, bool):
                is_solution = val
            elif isinstance(val, str):
                is_solution = val.lower() in ["true", "yes", "y", "1", "是", "correct"]
            elif isinstance(val, (int, float)):
                is_solution = val > 0
        result["is_solution"] = is_solution
        
        # 5. 标准化置信度 (0.0 - 1.0)
        conf = 0.0
        if "solution_confidence" in result:
            try:
                conf = float(result["solution_confidence"])
                # 如果是 1-100 的范围，转换为 0-1
                if conf > 1.0:
                    conf = conf / 100.0
                conf = max(0.0, min(1.0, conf))
            except (ValueError, TypeError):
                conf = 0.5 if is_solution else 0.0
        else:
            conf = 0.5 if is_solution else 0.0
        result["solution_confidence"] = conf
        
        # 6. 确保列表字段存在且为列表
        for list_field in ["strengths", "weaknesses", "improvement_suggestions", "risks"]:
            if list_field not in result:
                result[list_field] = []
            elif isinstance(result[list_field], str):
                # 尝试分割字符串
                if "\n" in result[list_field]:
                    result[list_field] = [
                        line.strip().lstrip("-*•").strip() 
                        for line in result[list_field].split("\n") 
                        if line.strip()
                    ]
                else:
                    result[list_field] = [result[list_field]]
            elif not isinstance(result[list_field], list):
                result[list_field] = []
        
        # 7. 确保字符串字段
        for str_field in ["reasoning", "next_direction_hint", "analysis"]:
            if str_field not in result:
                result[str_field] = ""
            elif not isinstance(result[str_field], str):
                result[str_field] = str(result[str_field])
        
        return result
    
    def _parse_evaluation_from_text(self, text: str) -> dict:
        """
        从纯文本中解析评估结果（降级策略） - 生产级增强版
        
        特性：
        1. 正则匹配多种分数格式 (e.g. "8/10", "Score: 8")
        2. 智能提取列表段落 (Strengths, Weaknesses)
        3. 关键词情感微调
        4. 解决方案判定增强
        
        Args:
            text: 评估文本
        
        Returns:
            解析出的评估字典
        """
        evaluation = {
            "scores": {
                "progress": 5,
                "feasibility": 5,
                "creativity": 5,
                "completeness": 5,
                "coherence": 5
            },
            "overall_score": 5.0,
            "is_solution": False,
            "solution_confidence": 0.0,
            "strengths": [],
            "weaknesses": [],
            "improvement_suggestions": [],
            "reasoning": text, # 默认为全部文本，后续尝试剥离
            "next_direction_hint": ""
        }
        
        lower_text = text.lower()
        
        # 1. 尝试从文本中提取分数
        # 支持格式: "Dimension: 8", "Dimension: 8/10", "Dimension... 8"
        score_patterns = {
            "progress": [r'(?:progress|进展)[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', r'progress.*?(\d+)/10'],
            "feasibility": [r'(?:feasibility|可行)[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', r'feasibility.*?(\d+)/10'],
            "creativity": [r'(?:creativity|创造|创新)[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', r'creativity.*?(\d+)/10'],
            "completeness": [r'(?:completeness|完整)[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', r'completeness.*?(\d+)/10'],
            "coherence": [r'(?:coherence|连贯|逻辑)[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', r'coherence.*?(\d+)/10']
        }
        
        for dim, patterns in score_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    try:
                        score = float(match.group(1))
                        # 如果分数大于10，假设是百分制
                        if score > 10:
                            score = score / 10.0
                        evaluation["scores"][dim] = max(1.0, min(10.0, score))
                        break
                    except ValueError:
                        continue

        # 2. 尝试提取综合分数
        overall_match = re.search(r'(?:overall|综合|总)[^:\d]*(?:score|得分)?[^:\d]*[:：]?\s*(\d+(?:\.\d+)?)', text, re.IGNORECASE)
        if overall_match:
            try:
                score = float(overall_match.group(1))
                if score > 10: 
                    score = score / 10.0
                evaluation["overall_score"] = max(1.0, min(10.0, score))
            except ValueError:
                evaluation["overall_score"] = self.calculate_weighted_score(evaluation["scores"])
        else:
            evaluation["overall_score"] = self.calculate_weighted_score(evaluation["scores"])
        
        # 3. 提取列表内容 (Strengths, Weaknesses, Suggestions)
        section_patterns = {
            "strengths": [r'(?:strengths|advantages|pros|优势|优点)[:：]?(.*?)(?=(?:weaknesses|limitations|suggestions|risk|\n\n|\Z))'],
            "weaknesses": [r'(?:weaknesses|limitations|cons|risks|劣势|缺点|风险)[:：]?(.*?)(?=(?:strengths|suggestions|improvement|\n\n|\Z))'],
            "improvement_suggestions": [r'(?:suggestions|improvements|recommendations|建议|改进)[:：]?(.*?)(?=(?:strengths|weaknesses|\n\n|\Z))']
        }
        
        for field_name, patterns in section_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                if match:
                    content = match.group(1).strip()
                    # 尝试拆分列表项
                    items = [
                        line.strip().lstrip("-*•1234567890. ").strip()
                        for line in content.split('\n')
                        if line.strip() and len(line.strip()) > 2
                    ]
                    if items:
                        evaluation[field_name] = items
                    break
        
        # 4. 判断是否为解决方案
        # 增强关键词匹配，区分"找到解决方案"和"需要解决方案"
        solution_positive = ["is a solution", "is the solution", "complete solution", "perfect solution", "fully solves", "是解决方案", "完整解决", "完美解决"]
        solution_negative = ["not a solution", "partial solution", "incomplete", "needs more work", "非解决方案", "部分解决", "未完成"]
        
        is_solution = any(kw in lower_text for kw in solution_positive)
        if any(kw in lower_text for kw in solution_negative):
            is_solution = False
            
        # 如果综合得分很高，也倾向于认为是解决方案
        if evaluation["overall_score"] >= 8.5:
            # 再次确认没有明确的否定词
            if not any(kw in lower_text for kw in solution_negative):
                is_solution = True

        evaluation["is_solution"] = is_solution
        
        # 5. 增强的信度推断
        # 5.1 尝试提取显式数值或文本等级
        if "confidence" in lower_text or "certainty" in lower_text or "置信度" in lower_text:
            conf_match = re.search(r'(?:confidence|certainty|置信度)[^:\d]*[:：]?\s*(?:(\d+(?:\.\d+)?)|(high|medium|low|modest|full|高|中|低))', text, re.IGNORECASE)
            if conf_match:
                val_num = conf_match.group(1)
                val_str = conf_match.group(2)
                
                if val_num:
                    try:
                        conf = float(val_num)
                        if conf > 1.0: 
                            conf = conf / 100.0
                        evaluation["solution_confidence"] = max(0.0, min(1.0, conf))
                    except ValueError:
                        pass
                elif val_str:
                    val_str = val_str.lower()
                    if val_str in ["high", "full", "高"]:
                        evaluation["solution_confidence"] = 0.9
                    elif val_str in ["medium", "modest", "中"]:
                        evaluation["solution_confidence"] = 0.6
                    elif val_str in ["low", "低"]:
                        evaluation["solution_confidence"] = 0.3

        # 5.2 语义推断 (如果尚未确定信度)
        if evaluation["solution_confidence"] == 0.0:
            # 基于否定词降低置信度
            uncertainty_keywords = ["unsure", "doubt", "maybe", "perhaps", "unlikely", "不确定", "可能", "怀疑"]
            if any(kw in lower_text for kw in uncertainty_keywords):
                evaluation["solution_confidence"] = 0.3
            
            # 基于肯定词提高置信度
            certainty_keywords = ["definitely", "certainly", "absolutely", "sure", "confirmed", "确定", "肯定", "完美"]
            if any(kw in lower_text for kw in certainty_keywords):
                evaluation["solution_confidence"] = 0.9

        # 5.3 兜底策略：基于得分推断
        if evaluation["solution_confidence"] == 0.0:
            # 分数越高，置信度越高，但最高不超过 0.95 (留有余地)
            evaluation["solution_confidence"] = min(0.95, evaluation["overall_score"] / 10.0)

        # 6. 提取推理/分析内容
        # 优先寻找明确的标题段落
        reasoning_match = re.search(r'(?:reasoning|analysis|justification|explanation|分析|理由|解释|推理)[:：]?(.*?)(?=(?:strengths|weaknesses|suggestions|scores|\n\n|\Z))', text, re.IGNORECASE | re.DOTALL)
        
        if reasoning_match:
            reasoning_text = reasoning_match.group(1).strip()
        else:
            # 降级：清理文本，移除已知的部分
            lines = text.split('\n')
            clean_lines = []
            
            known_headers = ['score', 'progress', 'feasibility', 'creativity', 'completeness', 'coherence', 
                             'overall', 'strengths', 'weaknesses', 'suggestions', 'confidence', 'is_solution',
                             '得分', '进展', '可行', '创造', '完整', '连贯', '综合', '优势', '劣势', '建议', '信度']
            
            for line in lines:
                clean_line = line.strip()
                if not clean_line:
                    continue
                    
                lower_line = clean_line.lower()
                
                # 跳过分数行 (e.g., "Progress: 8/10", "Score: 5")
                if re.search(r'\d+/10', line) or re.search(r'\d+\.\d+', line):
                    # 简单启发式：如果有数字且包含维度词，跳过
                    if any(h in lower_line for h in known_headers):
                        continue
                
                # 跳过已知的列表头
                is_header = False
                for header in known_headers:
                    # 检查行是否以已知标题开头 (允许少量前缀如 "- ", "# ")
                    if re.match(r'^[-#*]*\s*' + re.escape(header), lower_line):
                        is_header = True
                        break
                
                if is_header:
                    continue
                    
                clean_lines.append(clean_line)
            
            reasoning_text = "\n".join(clean_lines)

        # 最终清理和截断
        if len(reasoning_text) > 1000:
            reasoning_text = reasoning_text[:1000] + "..."
        
        evaluation["reasoning"] = reasoning_text
        
        return evaluation
    
    def _check_solution_criteria(
        self, 
        evaluation: dict, 
        criteria: Optional[dict] = None
    ) -> bool:
        """
        检查是否满足解决方案标准 - 生产级增强版
        
        特性：
        1. 优先尊重 LLM 的直接判断（但在高置信度下）
        2. 支持一票否决 (Veto) 机制
        3. 支持硬性约束 (Hard Constraints)
        4. 支持动态默认标准
        
        Args:
            evaluation: 评估结果
            criteria: 自定义标准
        
        Returns:
            是否为解决方案
        """
        # 1. 准备标准
        default_criteria = {
            "completeness_threshold": 8,
            "feasibility_threshold": 7,
            "overall_threshold": 7.5,
            "confidence_threshold": 0.8,
            "min_safety_score": 3  # 安全/否决阈值
        }
        active_criteria = default_criteria.copy()
        if criteria:
            active_criteria.update(criteria)
            
        scores = evaluation.get("scores", {})
        overall_score = evaluation.get("overall_score", 0)
        confidence = evaluation.get("solution_confidence", 0)
        is_solution_claimed = evaluation.get("is_solution", False)
        
        # 2. 一票否决检查 (Veto Check)
        # 如果任何关键维度分数过低，直接拒绝，即使总体分数很高
        min_safety = active_criteria.get("min_safety_score", 3)
        for dim, score in scores.items():
            if score < min_safety:
                logger.info("Solution rejected due to low score in %s: %.1f < %d", dim, score, min_safety)
                return False
                
        # 3. LLM 覆盖检查 (High Confidence Override)
        # 如果 LLM 明确说是解决方案，且置信度很高，则接受
        confidence_threshold = active_criteria.get("confidence_threshold", 0.8)
        if is_solution_claimed and confidence >= confidence_threshold:
            logger.info("Solution accepted by LLM claim with high confidence: %.2f", confidence)
            return True
            
        # 4. 定量标准检查
        # 4.1 完整性检查
        completeness_threshold = active_criteria.get("completeness_threshold", 8)
        if scores.get("completeness", 0) < completeness_threshold:
            return False
            
        # 4.2 可行性检查
        feasibility_threshold = active_criteria.get("feasibility_threshold", 7)
        if scores.get("feasibility", 0) < feasibility_threshold:
            return False
            
        # 4.3 综合得分检查
        overall_threshold = active_criteria.get("overall_threshold", 7.5)
        if overall_score < overall_threshold:
            return False
            
        # 4.4 自定义维度检查 (如果有)
        if criteria:
            for key, val in criteria.items():
                if key.endswith("_threshold") and key not in ["completeness_threshold", "feasibility_threshold", "overall_threshold", "confidence_threshold"]:
                    dim_name = key.replace("_threshold", "")
                    if dim_name in scores and scores[dim_name] < val:
                        return False

        return True
    
    async def _select_beam(self, state: TreeOfThoughtState) -> dict:
        """
        选择最佳节点作为新的束 - 生产级增强版
        
        特性：
        1. 解决方案优先保留
        2. 低分阈值剪枝
        3. 多样性保留策略 (类型多样性)
        4. 详细的剪枝原因记录
        5. 全局最佳状态更新
        
        Args:
            state: 当前状态
            
        Returns:
            包含新束和更新后状态的字典
        """
        beam = state.get("current_beam", [])
        nodes = state.get("nodes", {})
        current_depth = state.get("current_depth", 0)
        
        logger.info("Selecting beam from %d candidates at depth %d", len(beam), current_depth)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("tot_select")
            span.add_tag("candidates_count", str(len(beam)))
            span.add_tag("depth", str(current_depth))
        
        try:
            # 1. 候选验证与预处理
            valid_candidates = []
            solutions_found = []
            
            for node_id in beam:
                node = nodes.get(node_id)
                if not node:
                    continue
                
                # 检查是否为解决方案
                if node.get("is_solution"):
                    solutions_found.append(node_id)
                
                # 过滤掉错误节点（除非是唯一节点）
                if node.get("evaluation_error") and len(beam) > 1:
                    node["pruned"] = True
                    node["pruned_reason"] = "error"
                    continue
                    
                score = node.get("score", 0.0)
                thought_type = node.get("thought_type", "general")
                valid_candidates.append({
                    "id": node_id,
                    "score": score,
                    "type": thought_type,
                    "content": node.get("thought", "")
                })
            
            # 2. 排序 (分数降序)
            valid_candidates.sort(key=lambda x: x["score"], reverse=True)
            
            # 3. 选择逻辑
            selected_ids = []
            
            # 3.1 解决方案优先
            # 如果发现了解决方案，且分数还可以，优先保留
            for sol_id in solutions_found:
                if sol_id not in selected_ids:
                    selected_ids.append(sol_id)
            
            # 3.2 填充剩余名额 (Top-K + 多样性)
            remaining_slots = self.beam_width - len(selected_ids)
            if remaining_slots > 0:
                # 简单的 Top-K 填充
                for cand in valid_candidates:
                    if len(selected_ids) >= self.beam_width:
                        break
                    
                    if cand["id"] not in selected_ids:
                        # 3.3 低分剪枝 (阈值检查)
                        # 如果已有较好的候选项 (>5)，则丢弃极差的 (<2)
                        # 防止浪费资源在明显错误的路径上
                        if selected_ids and cand["score"] < 2.0 and valid_candidates[0]["score"] > 5.0:
                            continue
                            
                        selected_ids.append(cand["id"])
            
            # 4. 记录剪枝信息
            selected_set = set(selected_ids)
            pruned_ids = [nid for nid in beam if nid not in selected_set]
            
            for nid in pruned_ids:
                if nid in nodes:
                    node = nodes[nid]
                    if not node.get("pruned"): # 避免覆盖之前的错误原因
                        node["pruned"] = True
                        node["pruned_at_depth"] = current_depth
                        node["pruned_reason"] = "rank_limit" if node.get("score", 0) > 0 else "low_score"
            
            # 5. 更新全局最佳状态
            best_score = state.get("best_score", 0.0)
            best_path = state.get("best_path", [])
            best_solution = state.get("best_solution")
            
            # 检查本轮所有候选，更新全局最佳
            current_best_candidate = valid_candidates[0] if valid_candidates else None
            
            if current_best_candidate:
                node_id = current_best_candidate.get("id")
                node_score = current_best_candidate.get("score")
                
                # 如果当前最高分超过历史最高分
                if node_score > best_score:
                    best_score = node_score
                    best_path = self._get_node_path(nodes, node_id)
                    
                    # 如果该节点是解决方案，或者分数极高且看似完整
                    best_node = nodes.get(node_id)
                    if best_node.get("is_solution"):
                        best_solution = self._reconstruct_solution(nodes, node_id)
            
            # 6. 监控指标
            if self._monitoring:
                avg_score = sum(c["score"] for c in valid_candidates if c["id"] in selected_set) / len(selected_set) if selected_set else 0
                await self._monitoring.metrics.gauge_set(
                    "tot_best_score",
                    best_score,
                    labels={"depth": str(current_depth + 1)}
                )
                await self._monitoring.metrics.histogram_observe(
                    "tot_beam_avg_score",
                    avg_score,
                    labels={"depth": str(current_depth)}
                )
                span.add_tag("selected_count", str(len(selected_ids)))
                span.add_tag("pruned_count", str(len(pruned_ids)))
                span.add_tag("best_score_updated", str(best_score))
            
            logger.info(
                "Beam selection complete: selected=%d, pruned=%d, best_score=%.2f", 
                len(selected_ids), len(pruned_ids), best_score
            )
            
            return {
                "current_beam": selected_ids,
                "current_depth": current_depth + 1,
                "best_score": best_score,
                "best_path": best_path,
                "best_solution": best_solution
            }
        except Exception as e:
            logger.error("Fatal error in _select_beam: %s", e)
            if self._monitoring and span:
                span.finish(status="error", error=str(e))
            raise e
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _extract_solution(self, state: TreeOfThoughtState) -> dict:
        """
        提取最佳解决方案 - 生产级增强版
        
        特性：
        1. 多级提取策略 (最佳方案 -> 最佳路径 -> 最高分节点)
        2. 结构化 Markdown 输出报告
        3. 丰富的执行统计与元数据
        4. 增强的记忆存储
        
        Args:
            state: 当前状态
            
        Returns:
            最终结果字典
        """
        nodes = state.get("nodes", {})
        best_solution = state.get("best_solution")
        best_path = state.get("best_path", [])
        best_score = state.get("best_score", 0.0)
        start_time = state.get("start_time", time.time())
        task = state.get("input", "")
        
        execution_time = time.time() - start_time
        
        logger.info("Extracting solution (score=%.2f, path_len=%d)", best_score, len(best_path))
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("tot_extract")
        
        memory_id = None
        final_output = ""
        
        try:
            # 1. 多级提取策略
            extraction_method = "unknown"
            
            # 策略 A: 直接使用已标记的最佳解决方案
            if best_solution:
                final_output = best_solution
                extraction_method = "direct_solution"
            
            # 策略 B: 从最佳路径重建
            elif best_path:
                final_output = self._reconstruct_solution(nodes, best_path[-1])
                extraction_method = "reconstruct_path"
            
            # 策略 C: 寻找最高分节点 (兜底)
            else:
                # 遍历所有节点寻找最高分
                all_nodes = [
                    (nid, node.get("score", 0.0)) 
                    for nid, node in nodes.items()
                    if node.get("score", 0.0) > 0
                ]
                if all_nodes:
                    best_node_id, max_score = max(all_nodes, key=lambda x: x[1])
                    if max_score > best_score:
                        best_score = max_score # 更新 best_score
                    final_output = self._reconstruct_solution(nodes, best_node_id)
                    extraction_method = "best_scoring_node"
                else:
                    final_output = "未找到有效的解决方案。"
                    extraction_method = "failed"

            # 2. 构建结构化报告
            if extraction_method != "failed":
                report_parts = []
                report_parts.append("# 解决方案报告\n")
                
                # 摘要
                report_parts.append("## 摘要\n")
                report_parts.append(f"- **执行时间**: {execution_time:.2f}秒")
                report_parts.append(f"- **置信度/得分**: {best_score:.2f}/10")
                report_parts.append(f"- **思维深度**: {len(best_path) if best_path else 'N/A'}")
                report_parts.append(f"- **搜索节点**: {state.get('total_nodes_generated', 0)} 生成 / {state.get('total_nodes_evaluated', 0)} 评估\n")
                
                # 最终答案
                report_parts.append(f"## 最终答案\n\n{final_output}\n")
                
                # 思维轨迹 (可选，如果内容太长可能需要摘要)
                if best_path:
                    report_parts.append("## 思维推理轨迹\n")
                    path_content = self._get_thought_path(nodes, best_path[-1] if best_path else "")
                    for i, thought in enumerate(path_content):
                        report_parts.append(f"**Step {i+1}**: {thought}")
                
                final_report = "\n".join(report_parts)
            else:
                final_report = f"未能找到解决方案。执行时间: {execution_time:.2f}秒。"

            # 3. 保存到记忆系统
            if self._memory and extraction_method != "failed":
                try:
                    search_record = {
                        "task_preview": task[:200],
                        "best_score": best_score,
                        "solution_preview": final_output[:500],
                        "nodes_stats": {
                            "generated": state.get("total_nodes_generated", 0),
                            "evaluated": state.get("total_nodes_evaluated", 0)
                        },
                        "execution_time": execution_time,
                        "extraction_method": extraction_method
                    }
                    
                    memory_id = await self._memory.episodic.add(
                        content=search_record,
                        metadata={
                            "type": "tree_of_thought_search",
                            "best_score": best_score,
                            "success": best_score > 7.0,
                            "domain": state.get("problem_domain", "general")
                        },
                        importance=min(1.0, best_score / 10.0) # 根据分数决定重要性
                    )
                    
                    # 添加到会话历史
                    self._search_history.append(search_record)
                    
                    logger.info("ToT search saved to memory: %s", memory_id)
                except Exception as e:
                    logger.warning("Failed to save to memory: %s", e)
            
            # 4. 监控指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "tot_total_duration",
                    execution_time,
                    labels={"success": str(best_score > 7.0)}
                )
                await self._monitoring.metrics.histogram_observe(
                    "tot_best_score_final",
                    best_score
                )
                await self._monitoring.metrics.counter_inc(
                    "tot_extraction_method",
                    labels={"method": extraction_method}
                )
            
            logger.info(
                "ToT completed: time=%.2fs, score=%.2f, method=%s",
                execution_time, best_score, extraction_method
            )
            
            return {
                "output": final_report, # 返回完整报告
                "raw_solution": final_output, # 返回纯净答案
                "execution_time": execution_time,
                "best_score": best_score,
                "memory_id": memory_id,
                "agent_state": CoreAgentState.FINISHED
            }
        except Exception as e:
            logger.error("Error in _extract_solution: %s", e)
            if self._monitoring and span:
                span.finish(status="error", error=str(e))
            # 即使出错也尝试返回部分结果
            return {
                "output": f"生成解决方案时发生错误: {str(e)}",
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _should_continue(self, state: TreeOfThoughtState) -> str:
        """
        判断是否继续搜索 - 生产级增强版
        
        决策逻辑：
        1. 已找到最佳解决方案 -> 提取 (Extract)
        2. 达到最大深度 -> 提取 (Extract)
        3. 候选束为空 -> 提取 (Extract)
        4. 发现满足条件的解决方案节点 -> 提取 (Extract)
        5. 超过安全限制 (如节点总数) -> 提取 (Extract)
        6. 其他情况 -> 继续 (Continue)
        
        Args:
            state: 当前状态
            
        Returns:
            "extract" (结束搜索) 或 "continue" (继续搜索)
        """
        current_depth = state.get("current_depth", 0)
        max_depth = state.get("max_depth", self.max_depth)
        
        # 1. 检查是否已锁定最佳解决方案
        if state.get("best_solution"):
            logger.info("Stopping: Best solution found at depth %d", current_depth)
            return "extract"
        
        # 2. 检查深度限制
        if current_depth >= max_depth:
            logger.info("Stopping: Max depth reached (%d/%d)", current_depth, max_depth)
            return "extract"
        
        # 3. 检查束状态
        beam = state.get("current_beam", [])
        if not beam:
            logger.info("Stopping: Beam is empty at depth %d", current_depth)
            return "extract"
        
        # 4. 检查是否在当前束中找到了解决方案
        # 注意：虽然 _evaluate_nodes 可能已经更新了 best_solution，但这里作为双重检查
        # 或者有些策略可能希望找到第一个解决方案就停止，而不是遍历完所有深度
        nodes = state.get("nodes", {})
        for node_id in beam:
            node = nodes.get(node_id, {})
            # 如果是解决方案，且置信度足够高 (可选)
            if node.get("is_solution"):
                logger.info("Stopping: Solution node %s found in beam at depth %d", node_id, current_depth)
                return "extract"
        
        # 5. 安全限制检查 (防止意外的无限循环)
        total_generated = state.get("total_nodes_generated", 0)
        # 宽松的安全上限，避免正常的大规模搜索被截断
        safety_limit = self.max_depth * self.beam_width * self.branching_factor * 3
        if total_generated > safety_limit:
            logger.warning("Stopping: Safety limit reached (nodes generated: %d > %d)", total_generated, safety_limit)
            return "extract"

        # 6. 继续搜索
        logger.info("Continuing search: Depth %d/%d, Beam size %d", current_depth, max_depth, len(beam))
        return "continue"
    
    def _get_thought_path(self, nodes: dict, node_id: str) -> list[str]:
        """
        获取思维路径（思维内容列表） - 生产级增强版
        
        特性：
        1. 防止无限循环 (Safety Counter)
        2. 鲁棒的空值处理
        
        Args:
            nodes: 所有节点字典
            node_id: 当前节点 ID
            
        Returns:
            思维内容列表 (从根到当前)
        """
        path = []
        current_id = node_id
        max_steps = 1000  # 安全计数器
        steps = 0
        
        while current_id and steps < max_steps:
            node = nodes.get(current_id)
            if node:
                path.append(node.get("thought", ""))
                current_id = node.get("parent_id")
                steps += 1
            else:
                logger.warning("Node %s not found in nodes dict while tracing path", current_id)
                break
        
        if steps >= max_steps:
            logger.error("Infinite loop detected in thought path for node %s", node_id)
        
        return list(reversed(path))
    
    def _get_node_path(self, nodes: dict, node_id: str) -> list[str]:
        """
        获取节点ID路径 - 生产级增强版
        
        特性：
        1. 防止无限循环 (Safety Counter)
        2. 鲁棒的节点查找
        
        Args:
            nodes: 所有节点字典
            node_id: 当前节点 ID
            
        Returns:
            节点 ID 列表 (从根到当前)
        """
        path = []
        current_id = node_id
        max_steps = 1000  # 安全计数器
        steps = 0
        
        while current_id and steps < max_steps:
            path.append(current_id)
            node = nodes.get(current_id)
            if node:
                current_id = node.get("parent_id")
                steps += 1
            else:
                logger.warning("Node %s not found in nodes dict while tracing ID path", current_id)
                break
        
        if steps >= max_steps:
            logger.error("Infinite loop detected in node path for node %s", node_id)
        
        return list(reversed(path))
    
    def _format_path(self, thoughts: list[str]) -> str:
        """
        格式化思维路径 - 生产级增强版
        
        特性：
        1. 步骤序号 (Step 1, Step 2...)
        2. 内容截断防止 Context 溢出
        3. 可视化流向指示
        4. Markdown 引用格式优化
        
        Args:
            thoughts: 思维内容列表
            
        Returns:
            格式化后的文本
        """
        if not thoughts:
            return "（空路径）"
        
        formatted_steps = []
        
        for i, thought in enumerate(thoughts):
            # 1. 基础清理
            content = thought.strip()
            if not content:
                content = "（无内容）"
                
            # 2. 智能截断
            # 限制单步长度，避免 Token 消耗过大
            max_len = 800
            if len(content) > max_len:
                content = content[:max_len] + f"... (剩余 {len(content)-max_len} 字已省略)"
            
            # 3. 格式化
            # 使用 Markdown 引用块，并处理多行缩进
            lines = content.split('\n')
            quoted_content = "\n".join([f"> {line}" for line in lines])
            
            step_marker = f"Step {i+1}"
            formatted_steps.append(f"**{step_marker}**:\n{quoted_content}")
            
        return "\n\n\n\n\n".join(formatted_steps)
    
    def _parse_thoughts(self, text: str) -> list[str]:
        """
        解析生成的思维 - 生产级增强版
        
        特性：
        1. 多种分割策略 (标题 -> 代码块 -> 列表 -> 段落)
        2. 结构化数据清洗 (去除多余符号)
        3. 空值和重复值过滤
        4. 数量限制 (branching_factor)
        
        Args:
            text: LLM 生成的文本
            
        Returns:
            思维内容列表
        """
        if not text:
            return []
            
        thoughts = []
        
        # 策略 1: 标准 Markdown 标题分割 (优先)
        # 匹配 "## 思维 1", "### 方案 A", "**思维路径 1**" 等
        header_pattern = r'(?:^|\n)(?:#{2,4}|\*\*)\s*(?:思维|方案|路径|Step|Thought|Option)\s*[\dA-Za-z]+'
        if re.search(header_pattern, text):
            # 使用 split 保留内容
            parts = re.split(header_pattern, text)
            # 第一部分通常是引言，跳过
            potential_thoughts = [p.strip() for p in parts[1:] if p.strip()]
            if potential_thoughts:
                thoughts = potential_thoughts
        
        # 策略 2: JSON 列表分割 (如果生成的是结构化数据)
        if not thoughts:
            json_match = re.search(r'```(?:json)?\s*(\[[\s\S]*?\])\s*```', text)
            if json_match:
                try:
                    data = json.loads(json_match.group(1))
                    if isinstance(data, list):
                        thoughts = [str(item).strip() for item in data if item]
                except json.JSONDecodeError:
                    pass
        
        # 策略 3: 有序列表分割
        if not thoughts:
            # 匹配 "1. ", "2. ", "1) " 开头的段落
            list_pattern = r'(?:^|\n)\s*\d+[.)]\s+'
            if len(re.findall(list_pattern, text)) >= 2: # 至少有两个列表项才认为是列表
                parts = re.split(list_pattern, text)
                potential_thoughts = [p.strip() for p in parts[1:] if p.strip()]
                if potential_thoughts:
                    thoughts = potential_thoughts

        # 策略 4: 双换行段落分割 (保底)
        if not thoughts:
            # 排除过短的段落，可能是标题或无关噪音
            paragraphs = re.split(r'\n\s*\n', text)
            thoughts = [p.strip() for p in paragraphs if len(p.strip()) > 10]
            
        # 后处理：清洗和过滤
        cleaned_thoughts = []
        seen = set()
        
        for t in thoughts:
            # 移除行首的标记符号
            t = re.sub(r'^[-*•]\s+', '', t)
            # 移除 Markdown 代码块标记（如果包裹了整个内容）
            t = re.sub(r'^```\w*\n', '', t)
            t = re.sub(r'\n```$', '', t)
            
            t = t.strip()
            
            # 过滤无效内容
            if not t: continue
            if len(t) < 5: continue # 太短的内容通常无效
            
            # 去重
            # 使用简化的指纹去重（去除空白和标点）
            fingerprint = re.sub(r'[\s\W]', '', t)
            if fingerprint in seen:
                continue
                
            seen.add(fingerprint)
            cleaned_thoughts.append(t)
            
        # 数量限制
        return cleaned_thoughts[:self.branching_factor]
    
    def _parse_evaluation(self, text: Union[str, dict]) -> dict:
        """
        解析评估结果 - 生产级通用接口
        
        特性：
        1. 支持字符串解析 (JSON/Markdown/文本)
        2. 支持直接传入字典 (自动标准化)
        3. 统一调用增强版解析逻辑
        
        Args:
            text: LLM 输出文本 或 已解析的字典
            
        Returns:
            标准化的评估字典
        """
        # 1. 如果已经是字典，直接标准化
        if isinstance(text, dict):
            return self._normalize_evaluation(text)
            
        # 2. 如果是字符串，调用增强版解析
        if isinstance(text, str):
            return self._parse_evaluation_enhanced(text)
            
        # 3. 其他类型，降级返回默认值
        logger.warning("Invalid input type for _parse_evaluation: %s", type(text))
        return self._normalize_evaluation({})
    
    def _reconstruct_solution(self, nodes: dict, node_id: str) -> str:
        """
        重建解决方案 - 生产级增强版
        
        特性：
        1. 结构化 Markdown 输出
        2. 包含完整推理轨迹 (Trajectory)
        3. 包含关键元数据 (分数、深度、步骤数)
        4. 智能提取最终结论
        
        Args:
            nodes: 所有节点字典
            node_id: 解决方案节点 ID
            
        Returns:
            格式化后的解决方案报告 (Markdown)
        """
        # 1. 获取节点 ID 路径
        path_ids = self._get_node_path(nodes, node_id)
        if not path_ids:
            return "未找到解决方案路径"
            
        # 2. 构建节点对象列表
        path_nodes = []
        for pid in path_ids:
            node = nodes.get(pid)
            if node:
                path_nodes.append(node)
            else:
                logger.warning("Node %s missing during solution reconstruction", pid)
        
        if not path_nodes:
            return "无法重建解决方案：节点数据丢失"
            
        # 3. 提取最终结论 (最后一个节点)
        final_node = path_nodes[-1]
        final_content = final_node.get("thought", "").strip()
        final_score = final_node.get("score", 0.0)
        
        # 4. 构建 Markdown 报告
        lines = []
        lines.append("## 💡 Final Solution")
        lines.append("")
        
        # 4.1 核心结论 (引用块)
        lines.append(f"> **Score**: {final_score:.2f} | **Depth**: {len(path_nodes)} | **Steps**: {len(path_nodes)}")
        lines.append("")
        lines.append("### Conclusion")
        lines.append(final_content)
        lines.append("")
        
        # 4.2 推理轨迹 (详情)
        lines.append("### Reasoning Trajectory")
        for i, node in enumerate(path_nodes):
            step_num = i + 1
            content = node.get("thought", "").strip()
            score = node.get("score", 0.0)
            
            # 兼容旧数据结构或不同来源的 type
            node_type = node.get("thought_type", node.get("type", "thought"))
            
            # 截断过长内容用于概览
            preview = content[:150] + "..." if len(content) > 150 else content
            
            lines.append(f"**Step {step_num}** ({node_type}) `score: {score:.2f}`")
            lines.append(f"{preview}")
            lines.append("")
            
        return "\n".join(lines)

    # ========== 生产环境辅助方法 ==========
    
    def get_statistics(self) -> dict:
        """
        获取统计信息 - 生产级增强版
        
        特性：
        1. 基础配置信息
        2. 运行时统计 (节点数、搜索次数)
        3. 性能指标 (平均耗时、成功率 - 如果有历史数据)
        4. 缓存与内存状态
        
        Returns:
            统计信息字典
        """
        stats = {
            # 1. 配置信息
            "config": {
                "branching_factor": self.branching_factor,
                "max_depth": self.max_depth,
                "beam_width": self.beam_width,
                "evaluation_strategy": self.evaluation_strategy,
                "node_timeout": self.node_timeout
            },
            
            # 2. 运行时计数
            "runtime": {
                "total_searches": len(self._search_history),
                "nodes_generated_total": self._node_counter,
                "current_search_depth": getattr(self, "_current_depth", 0)  # 仅在执行中有效
            },
            
            # 3. 历史性能分析 (基于 search_history)
            "performance": self._analyze_history_performance(),
            
            # 4. 系统集成状态
            "system": {
                "has_memory": self._memory is not None,
                "has_monitoring": self._monitoring is not None,
                "graph_metadata_keys": list(self._graph_metadata.keys())
            }
        }
        return stats

    def _analyze_history_performance(self) -> dict:
        """分析历史搜索性能"""
        if not self._search_history:
            return {
                "avg_score": 0.0,
                "avg_depth": 0.0,
                "success_rate": 0.0
            }
            
        total = len(self._search_history)
        total_score = 0.0
        total_depth = 0
        success_count = 0
        
        for record in self._search_history:
            total_score += record.get("best_score", 0.0)
            total_depth += record.get("max_depth_reached", 0)
            if record.get("best_score", 0.0) >= 8.0: # 假设8分以上算成功
                success_count += 1
                
        return {
            "avg_score": round(total_score / total, 2),
            "avg_depth": round(total_depth / total, 2),
            "success_rate": round(success_count / total, 2)
        }
    
    def get_search_history(
        self, 
        limit: int = 20, 
        offset: int = 0,
        success_only: bool = False,
        min_score: float = 0.0,
        reverse: bool = True
    ) -> list[dict]:
        """
        获取搜索历史 - 生产级增强版
        
        Args:
            limit: 返回记录数量限制
            offset: 偏移量 (分页用)
            success_only: 仅返回成功记录 (score >= 8.0)
            min_score: 最低分数过滤
            reverse: 是否倒序 (默认True，最新的在前)
            
        Returns:
            搜索历史列表 (副本)
        """
        # 1. 创建副本以防修改内部状态
        history = [dict(record) for record in self._search_history]
        
        # 2. 排序 (假设列表本身是按时间追加的)
        if reverse:
            history.reverse()
            
        # 3. 过滤
        filtered = []
        for record in history:
            score = record.get("best_score", 0.0)
            
            if success_only and score < 8.0:
                continue
                
            if score < min_score:
                continue
                
            filtered.append(record)
            
        # 4. 分页
        start = offset
        end = offset + limit
        
        return filtered[start:end]
    
    def clear_search_history(
        self, 
        failed_only: bool = False, 
        min_score: Optional[float] = None,
        keep_last: Optional[int] = None
    ) -> int:
        """
        清除搜索历史 - 生产级增强版
        
        Args:
            failed_only: 若为 True，则清除所有失败的搜索 (score < 8.0)
            min_score: 若指定，则清除所有分数低于该值的搜索
            keep_last: 若指定，则在应用上述过滤后，仅保留最近的 N 条记录
            
        Returns:
            被清除的记录数量
        """
        initial_count = len(self._search_history)
        
        if not self._search_history:
            return 0
            
        # 1. 如果没有指定条件，且没有 keep_last，则全量清除
        if not failed_only and min_score is None and keep_last is None:
            self._search_history.clear()
            logger.info("Cleared all search history (%d records)", initial_count)
            return initial_count
            
        # 2. 构建保留列表
        to_keep = []
        for record in self._search_history:
            should_keep = True
            score = record.get("best_score", 0.0)
            
            # 失败过滤
            if failed_only and score < 8.0:
                should_keep = False
            
            # 分数过滤
            if min_score is not None and score < min_score:
                should_keep = False
                
            if should_keep:
                to_keep.append(record)
        
        # 3. 处理 keep_last
        if keep_last is not None:
            if keep_last <= 0:
                to_keep = []
            elif len(to_keep) > keep_last:
                # 保留最后 keep_last 个 (假设列表尾部是最新的)
                to_keep = to_keep[-keep_last:]
        
        # 4. 更新
        cleared_count = initial_count - len(to_keep)
        self._search_history = to_keep
        
        if cleared_count > 0:
            logger.info("Cleared %d search history records", cleared_count)
            
        return cleared_count

    async def execute(
        self,
        task: str,
        context: Optional[dict] = None,
        timeout: Optional[float] = None,
        **kwargs
    ) -> dict:
        """
        执行思维树搜索 - 生产级增强版
        
        Args:
            task: 任务描述
            context: 额外上下文 (包含 user_id, tenant_id 等)
            timeout: 总超时时间
            **kwargs: 传递给 build() 的参数 (如 debug, enable_tracing, graph_name 等)
        
        Returns:
            执行结果字典
        """
        # 1. 输入验证
        if not task or not task.strip():
            raise ValueError("Task description cannot be empty")
            
        start_time = time.time()
        import uuid
        execution_id = str(uuid.uuid4())
        context = context or {}
        
        # 2. 监控 - 开始 (Metrics & Audit)
        if self._monitoring:
            try:
                # 记录审计日志
                await self._monitoring.audit.log(
                    action="agent.pattern.tot.execute",
                    resource_type="tot",
                    resource_id=execution_id,
                    details={"task_preview": task[:50], "execution_id": execution_id},
                    user_id=context.get("user_id", "system"),
                    tenant_id=context.get("tenant_id", "system")
                )
                # 计数器
                await self._monitoring.metrics.counter_inc(
                    "tot_execution_total",
                    labels={"evaluation_strategy": self.evaluation_strategy}
                )
            except Exception as e_start:
                logger.warning("Failed to record start metrics: %s", e_start)

        # 3. 准备状态
        state: TreeOfThoughtState = {
            "input": task,
            "context": context,
            "start_time": start_time
        }
        
        # 4. 构建图 (传递 kwargs)
        # 注入 execution_id 到 metadata
        graph_metadata = kwargs.pop("metadata", {})
        graph_metadata.update({
            "execution_id": execution_id,
            "task_preview": task[:20]
        })
        
        graph = self.build(metadata=graph_metadata, **kwargs)
        
        # 计算超时
        total_timeout = timeout or (self.node_timeout * self.max_depth * 3)
        
        result = {
            "execution_id": execution_id,
            "status": "unknown",
            "best_score": 0.0,
            "output": ""
        }
        
        try:
            # 5. 执行
            final_state = await asyncio.wait_for(
                graph.ainvoke(state),
                timeout=total_timeout
            )
            
            # 6. 处理结果
            duration = time.time() - start_time
            has_error = bool(final_state.get("error"))
            
            result.update({
                "status": "error" if has_error else "success",
                "output": final_state.get("output", ""),
                "best_score": final_state.get("best_score", 0.0),
                "best_path": final_state.get("best_path", []),
                "execution_time": duration,
                "nodes_generated": final_state.get("total_nodes_generated", 0),
                "nodes_evaluated": final_state.get("total_nodes_evaluated", 0),
                "max_depth_reached": final_state.get("current_depth", 0),
                "error": final_state.get("error"),
                "memory_id": final_state.get("memory_id")
            })
            
            # 7. 监控 - 成功
            if self._monitoring:
                try:
                    await self._monitoring.metrics.histogram_observe(
                        "tot_execution_duration",
                        duration,
                        labels={"status": "success" if not has_error else "error"}
                    )
                except Exception as e:
                    logger.warning("Failed to record success metrics: %s", e)
            
        except asyncio.TimeoutError:
            duration = time.time() - start_time
            error_msg = f"Execution timed out after {total_timeout}s"
            logger.error("ToT execution timeout: %s", error_msg)
            
            result.update({
                "status": "timeout",
                "error": error_msg,
                "execution_time": duration
            })
            
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc("tot_execution_timeout")
                except Exception as e:
                    logger.warning("Failed to record timeout metrics: %s", e)
                
        except Exception as e:
            duration = time.time() - start_time
            logger.error("ToT execution failed: %s", e)
            
            result.update({
                "status": "error",
                "error": str(e),
                "execution_time": duration
            })
            
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc("tot_execution_error")
                except Exception as inner_e:
                    logger.warning("Failed to record error metrics: %s", inner_e)

        return result

    def analyze_tree(self, nodes: dict) -> dict:
        """
        分析思维树结构
        
        特性：
        1. 深度分布统计
        2. 分数分布统计
        3. 剪枝率分析
        4. 解决方案路径特征
        
        Args:
            nodes: 节点字典
        
        Returns:
            详细的分析结果字典
        """
        if not nodes:
            return {"total_nodes": 0, "status": "empty"}
        
        total = len(nodes)
        depths = {}
        scores = []
        solutions = []
        pruned_count = 0
        leaf_nodes = 0
        max_depth = 0
        
        # 遍历统计
        for node in nodes.values():
            # 深度分布
            depth = node.get("depth", 0)
            depths[depth] = depths.get(depth, 0) + 1
            max_depth = max(max_depth, depth)
            
            # 分数收集
            score = node.get("score", 0.0)
            if score > 0:
                scores.append(score)
            
            # 状态统计
            if node.get("is_solution"):
                solutions.append(node)
            if node.get("pruned"):
                pruned_count += 1
            if not node.get("children_ids"):
                leaf_nodes += 1
        
        # 计算统计量
        avg_score = sum(scores) / len(scores) if scores else 0.0
        max_score = max(scores) if scores else 0.0
        min_score = min(scores) if scores else 0.0
        
        # 分数分布直方图 (简易版: [0-2, 2-4, 4-6, 6-8, 8-10])
        score_dist = {
            "0-2": len([s for s in scores if 0 <= s < 2]),
            "2-4": len([s for s in scores if 2 <= s < 4]),
            "4-6": len([s for s in scores if 4 <= s < 6]),
            "6-8": len([s for s in scores if 6 <= s < 8]),
            "8-10": len([s for s in scores if 8 <= s <= 10])
        }
        
        # 解决方案分析
        solution_stats = []
        for sol in solutions:
            # 计算该解的路径长度
            path_len = sol.get("depth", 0)
            solution_stats.append({
                "id": sol.get("node_id"),
                "score": sol.get("score", 0.0),
                "depth": path_len
            })
            
        return {
            "total_nodes": total,
            "max_depth": max_depth,
            "leaf_nodes": leaf_nodes,
            "pruned_nodes": pruned_count,
            "pruned_ratio": round(pruned_count / total, 2) if total > 0 else 0.0,
            
            "depth_distribution": dict(sorted(depths.items())),
            
            "score_stats": {
                "average": round(avg_score, 2),
                "max": round(max_score, 2),
                "min": round(min_score, 2),
                "distribution": score_dist
            },
            
            "solutions": {
                "count": len(solutions),
                "details": solution_stats
            }
        }
    
    def visualize_tree(
        self, 
        nodes: dict, 
        root_id: str, 
        output_format: str = "text",
        max_depth: Optional[int] = None
    ) -> str:
        """
        可视化思维树 - 生产级增强版
        
        特性：
        1. 多格式支持 (Text/Mermaid)
        2. 丰富的信息展示 (分数、状态图标)
        3. 深度控制
        
        Args:
            nodes: 节点字典
            root_id: 根节点ID
            output_format: 输出格式 ("text", "mermaid")
            max_depth: 最大显示深度 (None 表示不限制)
            
        Returns:
            可视化文本
        """
        if not nodes or root_id not in nodes:
            return "Empty Tree"

        if output_format.lower() == "mermaid":
            return self._visualize_tree_mermaid(nodes, root_id, max_depth)
        
        # Default to text
        return self._visualize_tree_text(nodes, root_id, max_depth)

    def _visualize_tree_text(self, nodes: dict, root_id: str, max_depth: Optional[int]) -> str:
        """生成文本格式的树可视化"""
        lines = []
        
        def _add_node(node_id: str, prefix: str = "", is_last: bool = True, current_depth: int = 0):
            if max_depth is not None and current_depth > max_depth:
                return

            node = nodes.get(node_id)
            if not node:
                return
            
            # 构建节点信息
            connector = "└── " if is_last else "├── "
            score = node.get("score", 0.0)
            thought = node.get("thought", "").strip().replace("\n", " ")[:50]
            
            # 状态图标
            status_icon = ""
            if node.get("is_solution"):
                status_icon = " [SOLUTION]"
            elif node.get("pruned"):
                status_icon = " [PRUNED]"
            elif node.get("is_terminal"):
                status_icon = " ..."
            
            # 类型标识
            # type_icon = ""
            # thought_type = node.get("thought_type")
            # if thought_type == "criticism":
            #     type_icon = "🤔"
            # elif thought_type == "reflection":
            #     type_icon = "💡"
                
            info = f"[{score:.2f}] {thought}...{status_icon}"
            lines.append(f"{prefix}{connector}{info}")
            
            # 递归子节点
            children = node.get("children_ids", [])
            child_prefix = prefix + ("    " if is_last else "│   ")
            
            for i, child_id in enumerate(children):
                _add_node(child_id, child_prefix, i == len(children) - 1, current_depth + 1)
        
        # 处理根节点
        root = nodes.get(root_id)
        if root:
            root_content = root.get('thought', '').replace("\n", " ")[:50]
            lines.append(f"[ROOT] {root_content}")
            children = root.get("children_ids", [])
            for i, child_id in enumerate(children):
                _add_node(child_id, "", i == len(children) - 1, 1)
                
        return "\n".join(lines)

    def _visualize_tree_mermaid(self, nodes: dict, root_id: str, max_depth: Optional[int]) -> str:
        """生成 Mermaid 格式的树可视化"""
        lines = ["graph TD"]
        
        # 样式定义
        lines.append("  classDef solution fill:#d4edda,stroke:#155724,stroke-width:2px;")
        lines.append("  classDef pruned fill:#f8d7da,stroke:#721c24,stroke-dasharray: 5 5;")
        lines.append("  classDef default fill:#fff,stroke:#333;")
        
        visited = set()
        
        def _traverse(node_id: str, current_depth: int):
            if node_id in visited:
                return
            visited.add(node_id)
            
            if max_depth is not None and current_depth > max_depth:
                return

            node = nodes.get(node_id)
            if not node:
                return

            # 节点内容清理 (Mermaid 需要转义引号)
            content = node.get("thought", "").strip().replace('"', "'").replace("\n", " ")[:30]
            score = node.get("score", 0.0)
            
            # 节点定义
            # ID[Score: 0.8<br/>Content...]
            node_label = f"Score: {score:.2f}<br/>{content}..."
            # 确保ID是安全的，这里假设uuid是安全的，否则需要清理
            safe_id = node_id.replace("-", "_") 
            lines.append(f'  {safe_id}["{node_label}"]')
            
            # 样式应用
            if node.get("is_solution"):
                lines.append(f"  class {safe_id} solution;")
            elif node.get("pruned"):
                lines.append(f"  class {safe_id} pruned;")
                
            # 连接子节点
            for child_id in node.get("children_ids", []):
                child_safe_id = child_id.replace("-", "_")
                lines.append(f"  {safe_id} --> {child_safe_id}")
                _traverse(child_id, current_depth + 1)

        # 根节点ID处理
        _traverse(root_id, 0)
        return "\n".join(lines)

    async def load_search_history_from_memory(
        self, 
        limit: int = 20,
        success_only: bool = False,
        min_score: float = 0.0,
        domain: Optional[str] = None,
        overwrite: bool = False
    ) -> int:
        """
        从记忆系统加载搜索历史 - 生产级增强版
        
        特性：
        1. 多维度过滤 (成功、分数、领域)
        2. 数据去重与合并
        3. 结构完整性校验
        4. 监控集成
        
        Args:
            limit: 最大加载数量
            success_only: 仅加载成功记录
            min_score: 最低分数过滤
            domain: 领域过滤 (如果记录中有 domain 字段)
            overwrite: 是否覆盖现有历史 (False 则追加并去重)
            
        Returns:
            实际加载的记录数量
        """
        if not self._memory:
            logger.warning("Memory system not available")
            return 0
        
        loaded_count = 0
        start_time = time.time()
        
        try:
            # 1. 构建过滤条件
            filters = {"type": "tree_of_thought_search"}
            if success_only:
                filters["success"] = True
            if domain:
                filters["domain"] = domain
                
            # 2. 执行搜索
            results = await self._memory.episodic.search(
                query="tree_of_thought_search", # 使用通用查询词，依靠 filter 过滤
                k=limit * 2, # 获取更多以备客户端过滤
                filters=filters
            )
            
            # 3. 准备容器
            new_records = []
            
            # 4. 处理结果
            for item in results:
                content = item.content
                if not isinstance(content, dict):
                    continue
                    
                # 4.1 客户端过滤 (针对 memory 无法支持的复杂查询)
                score = content.get("best_score", 0.0)
                if min_score > 0 and score < min_score:
                    continue
                    
                # 4.2 结构校验
                if "best_score" not in content or "execution_time" not in content:
                    continue
                    
                # 4.3 注入 Memory ID (便于后续引用)
                content["_memory_id"] = item.memory_id
                content["_loaded_at"] = time.time()
                
                new_records.append(content)
                
            # 5. 合并策略
            if overwrite:
                self._search_history = new_records
                loaded_count = len(new_records)
            else:
                # 去重 (基于 memory_id 或 内容指纹)
                existing_ids = {r.get("_memory_id") for r in self._search_history if r.get("_memory_id")}
                
                for record in new_records:
                    mem_id = record.get("_memory_id")
                    if mem_id and mem_id in existing_ids:
                        continue
                        
                    self._search_history.append(record)
                    existing_ids.add(mem_id)
                    loaded_count += 1
            
            # 限制历史记录总数
            if len(self._search_history) > 1000:
                # 保留最新的 1000 条
                self._search_history = self._search_history[-1000:]
            
            logger.info("Loaded %d search records from memory (overwrite=%s)", loaded_count, overwrite)
            
            # 6. 监控
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "tot_history_load_duration",
                    time.time() - start_time
                )
                await self._monitoring.metrics.counter_inc(
                    "tot_history_loaded_count",
                    value=loaded_count
                )
                
        except Exception as e:
            logger.warning("Failed to load from memory: %s", e)
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc("tot_history_load_error")
                except Exception:
                    pass
        
        return loaded_count
    
    async def find_similar_searches(
        self, 
        task: str, 
        limit: int = 5,
        min_score: float = 0.0,
        success_only: bool = False,
        domain: Optional[str] = None
    ) -> list[dict]:
        """
        查找相似的搜索历史 - 生产级增强版
        
        特性：
        1. 语义相似度搜索
        2. 多维度过滤 (分数、成功状态、领域)
        3. 结果增强 (注入相似度分数)
        4. 监控集成
        
        Args:
            task: 任务描述
            limit: 返回数量
            min_score: 最低分数过滤
            success_only: 仅返回成功记录
            domain: 领域过滤
        
        Returns:
            相似搜索记录列表 (包含 _similarity_score)
        """
        if not self._memory:
            return []
            
        if not task or not task.strip():
            logger.warning("Empty task provided for similarity search")
            return []
        
        start_time = time.time()
        found_count = 0
        
        try:
            # 1. 构建过滤条件
            filters = {"type": "tree_of_thought_search"}
            if success_only:
                filters["success"] = True
            if domain:
                filters["domain"] = domain
                
            # 2. 执行语义搜索
            # 获取更多结果以便后续过滤
            search_k = limit * 2 if min_score > 0 else limit
            
            results = await self._memory.episodic.search(
                query=task,
                k=search_k,
                filters=filters
            )
            
            final_results = []
            
            # 3. 处理与过滤
            for item in results:
                content = item.content
                if not isinstance(content, dict):
                    continue
                
                # 3.1 客户端过滤
                score = content.get("best_score", 0.0)
                if min_score > 0 and score < min_score:
                    continue
                    
                # 3.2 注入元数据
                # 假设 item.score 是相似度分数 (0-1)
                similarity = getattr(item, "score", 0.0)
                content["_similarity_score"] = similarity
                content["_memory_id"] = item.memory_id
                
                final_results.append(content)
                
                if len(final_results) >= limit:
                    break
            
            found_count = len(final_results)
            logger.debug("Found %d similar searches for task: %s", found_count, task[:50])
            
            # 4. 监控
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "tot_similarity_search_duration",
                    time.time() - start_time
                )
                
            return final_results
            
        except Exception as e:
            logger.warning("Failed to search memory: %s", e)
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc("tot_similarity_search_error")
                except Exception:
                    pass
            return []
