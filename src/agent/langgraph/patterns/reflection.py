"""
反思智能体模式

实现两种反思模式:
1. ReflectionPattern - 基本反思（生成-批判-修订循环）
2. ReflexionPattern - Reflexion（批判缺失和多余的细节，指导下一步）

基于现有 AgentCore 和 Planner 模块实现自我改进能力。

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 记忆系统集成（经验存储与检索）
- 结构化评估输出
- 错误处理与超时控制
"""

import asyncio
import json
import logging
import re
import time
from typing import Any, Callable, Optional

from langgraph.graph import StateGraph, END

from agent.langgraph.state import (
    ReflectionState,
    ReflexionState,
    create_reflexion_state
)

from agent.core import AgentCore, AgentConfig, AgentState as CoreAgentState

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# 记忆系统（可选）
from agent.memory import MemorySystem

logger = logging.getLogger(__name__)


# ========== 反思模式 ==========

class ReflectionPattern:
    """
    基本反思模式
    
    实现生成-批判-修订循环:
    1. 生成初始响应
    2. 自我批判
    3. 根据批评修订
    4. 重复直到通过或达到最大修订次数
    
    生产环境增强:
    - 监控集成
    - 结构化评估
    - 超时控制
    """
    
    def __init__(
        self,
        agent_config: Optional[AgentConfig] = None,
        max_revisions: int = 3,
        llm_client: Optional[Any] = None,
        approval_threshold: float = 0.8,
        node_timeout: float = 60.0,
        tool_executor: Optional[Callable] = None
    ):
        """
        初始化反思模式
        
        Args:
            agent_config: 智能体配置
            max_revisions: 最大修订次数
            llm_client: LLM客户端
            approval_threshold: 通过阈值 (0-1, 对应评分 0-10)
            node_timeout: 节点执行超时时间（秒）
            tool_executor: 工具执行器（可选）
        """
        self.config = agent_config or AgentConfig(name="reflector")
        self.max_revisions = max_revisions
        self._llm_client = llm_client
        self.approval_threshold = approval_threshold
        self.node_timeout = node_timeout
        self._tool_executor = tool_executor
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE else None
        
        # 创建生成器和批评者
        self._generator = AgentCore(
            config=self.config,
            llm_client=llm_client,
            tool_executor=tool_executor
        )
        
        self._critic_config = AgentConfig(
            name="critic",
            system_prompt=self._critic_system_prompt()
        )
        self._critic = AgentCore(
            config=self._critic_config,
            llm_client=llm_client
        )
    
    def _critic_system_prompt(self) -> str:
        """
        批评者系统提示词
        
        生成用于指导 Critic 智能体的系统提示词。
        该提示词要求 Critic 以 JSON 格式输出结构化的评估结果。
        """
        threshold_score = int(self.approval_threshold * 10)
        
        return f"""你是一个严格但公正的质量保证(QA)专家，专门负责审核 AI 助手生成的内容。
你的目标是确保响应准确、完整、逻辑严密且符合用户意图。

## 评估维度
请从以下五个维度对响应进行评分 (1-10分)：

1. **Accuracy (准确性)**: 
   - 信息是否真实可靠？
   - 是否存在事实性错误或幻觉？
   - 代码或逻辑是否正确？

2. **Completeness (完整性)**: 
   - 是否回答了用户的所有问题？
   - 是否遗漏了关键细节或边界情况？

3. **Coherence (逻辑性)**: 
   - 结构是否清晰？
   - 段落和论点之间是否连贯？
   - 是否自相矛盾？

4. **Relevance (相关性)**: 
   - 内容是否直接回应任务？
   - 是否存在无关或冗余的信息？

5. **Clarity (清晰度)**: 
   - 表达是否通顺易懂？
   - 术语使用是否恰当？
   - 格式排版是否易读？

## 决策标准
- **通过阈值**: {threshold_score} / 10 分
- **APPROVED**: 总体评分 >= {threshold_score} 且没有严重错误(准确性 >= 8)。
- **NEEDS_REVISION**: 总体评分 < {threshold_score} 或存在事实错误、逻辑漏洞。

## 输出格式
请严格只返回一个有效的 JSON 对象，不要包含 Markdown 标记（如 ```json）。格式如下：

{{
    "status": "APPROVED" | "NEEDS_REVISION",
    "scores": {{
        "accuracy": <1-10>,
        "completeness": <1-10>,
        "coherence": <1-10>,
        "relevance": <1-10>,
        "clarity": <1-10>
    }},
    "overall_score": <1-10>,
    "analysis": "<详细的评估分析，指出具体问题>",
    "strengths": ["<优点1>", "<优点2>"],
    "weaknesses": ["<缺点1>", "<缺点2>"],
    "improvements": ["<具体的改进建议1>", "<具体的改进建议2>"]
}}

注意：
- 即使是微小的错误也应指出。
- 改进建议必须具体、可执行（例如："将第三段的逻辑调整为..." 而不是 "优化结构"）。
- 必须返回纯 JSON 文本。
"""
    
    def build(self, checkpointer: Optional[Any] = None, interrupt_before: Optional[list[str]] = None, interrupt_after: Optional[list[str]] = None) -> Any:
        """
        构建反思图
        
        Args:
            checkpointer: 状态检查点存储器，用于持久化和恢复状态
            interrupt_before: 在这些节点执行前中断（用于人机交互或调试）
            interrupt_after: 在这些节点执行后中断
        
        Returns:
            编译后的 LangGraph Runnable
        """
        graph = StateGraph(ReflectionState)
        
        # 添加节点
        graph.add_node("generate", self._generate)
        graph.add_node("critique", self._critique)
        graph.add_node("revise", self._revise)
        graph.add_node("finalize", self._finalize)
        
        # 设置入口
        graph.set_entry_point("generate")
        
        # 添加边
        graph.add_edge("generate", "critique")
        
        # 条件路由: 根据批评结果决定是修订还是完成
        graph.add_conditional_edges(
            "critique",
            self._should_continue,
            {
                "revise": "revise",
                "finalize": "finalize"
            }
        )
        
        # 修订后重新进行评估
        graph.add_edge("revise", "critique")
        
        # 完成节点指向结束
        graph.add_edge("finalize", END)
        
        # 编译图，支持中断点配置
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after
        )
    
    async def _generate(self, state: ReflectionState) -> dict:
        """
        生成初始响应
        
        执行流程：
        1. 获取输入任务
        2. 启动监控追踪
        3. 调用生成器 Agent 生成初稿（带超时控制）
        4. 记录生成结果和修订历史
        5. 处理可能的超时或异常
        """
        task = state.get("input", "")
        # 如果 state 中没有 input，尝试使用 content (兼容旧版本)
        if not task:
            task = state.get("content", "")
            
        if not task:
            logger.warning("Empty input for generation")
            return {
                "error": "Empty input task",
                "agent_state": CoreAgentState.ERROR
            }
            
        start_time = time.time()
        
        logger.info("Generating initial response for: %s", task[:50])
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflection_generate")
            span.add_tag("task_length", str(len(task)))
        
        try:
            # 增强生成提示词，明确要求高质量初稿
            enhanced_task = f"""请针对以下任务生成一份高质量的初始响应。
你的目标是尽可能准确、全面地回答，为后续的评审和修订奠定良好基础。

任务内容：
{task}
"""
            
            # 带超时执行
            result = await asyncio.wait_for(
                self._generator.run(enhanced_task),
                timeout=self.node_timeout
            )
            output = result.get("output", "")
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_generation_total",
                    labels={"status": "success"}
                )
                await self._monitoring.metrics.histogram_observe(
                    "reflection_generation_duration",
                    time.time() - start_time
                )
            
            return {
                "draft": output,
                "revision_count": 0,
                "revision_history": [{
                    "version": 0,
                    "content": output,
                    "type": "initial",
                    "timestamp": time.time()
                }],
                "agent_state": CoreAgentState.THINKING,
                "start_time": start_time
            }
        except asyncio.TimeoutError:
            logger.error("Generation timeout after %.1fs", self.node_timeout)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_generation_total",
                    labels={"status": "timeout"}
                )
            return {
                "error": f"Generation timed out after {self.node_timeout}s",
                "agent_state": CoreAgentState.ERROR,
                "draft": "（生成超时，请重试或简化任务）" # 提供一个占位符，避免后续步骤崩溃
            }
        except Exception as e:
            logger.error("Generation error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_generation_total",
                    labels={"status": "error"}
                )
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR,
                "draft": f"（生成出错: {str(e)}）"
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _critique(self, state: ReflectionState) -> dict:
        """
        批评响应 - 结构化评估
        
        执行流程：
        1. 获取待评估的草稿和任务
        2. 构建包含详细评分标准的批评输入
        3. 调用 Critic 智能体进行评估
        4. 解析评估结果，判断是否通过
        5. 记录评分指标
        """
        draft = state.get("draft", "")
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        if not draft:
            logger.warning("Empty draft for critique")
            return {
                "critique": "（草稿为空，无法评估）",
                "is_approved": False,
                "overall_score": 0,
                "agent_state": CoreAgentState.ERROR
            }
            
        revision_count = state.get("revision_count", 0)
        
        critique_input = f"""请严格按照质量保证(QA)标准评估以下响应：

## 原始任务
{task}

## 当前响应 (修订版本 {revision_count})
{draft}

请进行详细的多维度评估，指出具体的优缺点，并给出明确的改进建议。
必须返回 JSON 格式结果。"""
        
        logger.info("Critiquing draft (revision %d)", revision_count)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflection_critique")
            span.add_tag("revision", str(revision_count))
        
        try:
            result = await asyncio.wait_for(
                self._critic.run(critique_input),
                timeout=self.node_timeout
            )
            critique_text = result.get("output", "")
            
            # 解析结构化评估
            evaluation = self._parse_critique(critique_text)
            
            # 计算总分和通过状态
            # 优先使用 explicit 的 overall_score
            # 如果没有，尝试计算分项平均分
            scores = evaluation.get("scores", {})
            if "overall_score" in evaluation and evaluation["overall_score"] > 0:
                overall_score = evaluation["overall_score"]
            elif scores:
                valid_scores = [v for v in scores.values() if isinstance(v, (int, float))]
                overall_score = sum(valid_scores) / len(valid_scores) if valid_scores else 0
            else:
                overall_score = 0
                
            # 严格判定：即使分数够，如果状态显示为 NEEDS_REVISION 也视为不通过
            status_approved = evaluation.get("status", "").upper() == "APPROVED"
            score_approved = overall_score >= self.approval_threshold * 10
            
            # 最终通过条件：状态为 APPROVED 且分数达标
            # 或者：如果没有明确状态，仅依赖分数
            is_approved = status_approved and score_approved
            
            # 如果有严重错误（准确性低），强制不通过
            if scores.get("accuracy", 10) < 8:
                is_approved = False
            
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "reflection_critique_score",
                    overall_score,
                    labels={"revision": str(revision_count)}
                )
            
            return {
                "critique": evaluation.get("analysis", critique_text), # 使用分析部分作为主要批评内容
                "is_approved": is_approved,
                "evaluation_scores": scores,
                "overall_score": overall_score,
                "metadata": {
                    "improvements": evaluation.get("improvements", []),
                    "strengths": evaluation.get("strengths", []),
                    "weaknesses": evaluation.get("weaknesses", []),
                    "raw_critique": critique_text
                }
            }
        except asyncio.TimeoutError:
            logger.error("Critique timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("reflection_critique_timeout_total")
            return {
                "critique": "评估超时",
                "is_approved": False, # 超时默认不通过
                "overall_score": 0
            }
        except Exception as e:
            logger.error("Critique error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("reflection_critique_error_total")
            return {
                "critique": f"评估失败: {str(e)}",
                "is_approved": False, # 出错默认不通过
                "overall_score": 0
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _parse_critique(self, text: str) -> dict:
        """
        解析评估结果 JSON
        
        解析 Critic 返回的 JSON 格式评估结果。
        支持从 Markdown 代码块中提取 JSON。
        如果解析失败，尝试使用降级策略解析文本内容。
        """
        clean_text = text.strip()
        
        # 预处理：尝试提取 Markdown 代码块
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

        # 尝试解析 JSON
        try:
            # 查找最外层的大括号
            json_match = re.search(r'\{[\s\S]*\}', clean_text)
            if json_match:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, dict):
                    # 规范化字段类型
                    return {
                        "status": parsed.get("status", "NEEDS_REVISION"),
                        "scores": parsed.get("scores", {}),
                        "overall_score": parsed.get("overall_score", 0),
                        "analysis": parsed.get("analysis", ""),
                        "improvements": parsed.get("improvements", []),
                        "strengths": parsed.get("strengths", []),
                        "weaknesses": parsed.get("weaknesses", [])
                    }
        except json.JSONDecodeError:
            pass
        except Exception as e:
            logger.warning("Critique parsing unexpected error: %s", e)
        
        # 降级处理：从文本中提取信息
        is_approved = "APPROVED" in text.upper()
        
        # 尝试提取评分 (例如 "Score: 8/10", "Rating: 7")
        score = 0
        score_patterns = [
            r'overall_score["\s:]+(\d+)',
            r'score["\s:]+(\d+)',
            r'rating["\s:]+(\d+)',
            r'(\d+)\s*/\s*10'
        ]
        
        for pattern in score_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                break
        
        # 如果没有找到分数，根据状态给个默认值
        if score == 0:
            score = 8 if is_approved else 5
        
        return {
            "status": "APPROVED" if is_approved else "NEEDS_REVISION",
            "scores": {},
            "overall_score": score,
            "analysis": text[:500], # 使用前500字符作为分析摘要
            "improvements": [],
            "strengths": [],
            "weaknesses": []
        }
    
    async def _revise(self, state: ReflectionState) -> dict:
        """
        修订响应
        
        执行流程：
        1. 获取当前草稿、任务和批评意见
        2. 构建详细的修订提示词，整合具体的改进建议
        3. 调用生成器 Agent 进行修订
        4. 记录修订历史和监控指标
        """
        draft = state.get("draft", "")
        critique = state.get("critique", "")
        task = state.get("input", "")
        if not task:
            task = state.get("content", "")
            
        revision_count = state.get("revision_count", 0)
        metadata = state.get("metadata", {})
        
        # 提取详细的评估信息
        improvements = metadata.get("improvements", [])
        weaknesses = metadata.get("weaknesses", [])
        scores = state.get("evaluation_scores", {})
        
        # 构建增强的修订提示
        context_str = ""
        
        if scores:
            low_scores = {k: v for k, v in scores.items() if isinstance(v, (int, float)) and v < 8}
            if low_scores:
                context_str += "\n## 低分项 (需重点关注)\n" + "\n".join(f"- {k}: {v}/10" for k, v in low_scores.items())
        
        if weaknesses:
            context_str += "\n## 发现的问题\n" + "\n".join(f"- {w}" for w in weaknesses)
            
        if improvements:
            context_str += "\n## 改进建议\n" + "\n".join(f"- {i}" for i in improvements)
        
        revise_input = f"""请根据QA专家的评估意见修订你的响应。

## 原始任务
{task}

## 当前草稿 (版本 {revision_count})
{draft}

## 评估意见
{critique}
{context_str}

请生成一个新的、经过改进的版本。
要求：
1. 逐条解决评估中指出的问题。
2. 采纳所有的改进建议。
3. 保持原有优点的同时提升整体质量。
4. 直接输出修订后的完整内容，不要包含"好的，我来修改"等客套话。"""
        
        logger.info("Revising draft (revision %d -> %d)", 
                    revision_count, revision_count + 1)
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflection_revise")
            span.add_tag("revision", str(revision_count + 1))
        
        try:
            result = await asyncio.wait_for(
                self._generator.run(revise_input),
                timeout=self.node_timeout
            )
            revised = result.get("output", "")
            
            # 更新修订历史
            history = list(state.get("revision_history", []))
            history.append({
                "version": revision_count + 1,
                "content": revised,
                "type": "revision",
                "critique": critique[:500], # 保留更多批评上下文
                "score": state.get("overall_score", 0),
                "timestamp": time.time()
            })
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_revision_total",
                    labels={"status": "success"}
                )
                await self._monitoring.metrics.histogram_observe(
                    "reflection_revision_duration",
                    time.time() - start_time
                )
            
            return {
                "draft": revised,
                "revision_count": revision_count + 1,
                "revision_history": history
            }
        except asyncio.TimeoutError:
            logger.error("Revision timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_revision_total",
                    labels={"status": "timeout"}
                )
            return {
                "error": f"Revision timed out after {self.node_timeout}s",
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Revision error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflection_revision_total",
                    labels={"status": "error"}
                )
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _finalize(self, state: ReflectionState) -> dict:
        """
        最终化输出
        
        执行流程：
        1. 计算总执行时间
        2. 记录最终的监控指标
        3. 整理元数据，包括最终得分、迭代次数、评估详情等
        4. 返回最终结果
        """
        start_time = state.get("start_time", time.time())
        execution_time = time.time() - start_time
        revision_count = state.get("revision_count", 0)
        overall_score = state.get("overall_score", 0)
        is_approved = state.get("is_approved", False)
        
        if self._monitoring:
            await self._monitoring.metrics.histogram_observe(
                "reflection_total_duration",
                execution_time,
                labels={
                    "revisions": str(revision_count),
                    "approved": str(is_approved).lower()
                }
            )
            
            # 记录最终得分分布
            await self._monitoring.metrics.histogram_observe(
                "reflection_final_score",
                overall_score,
                labels={"approved": str(is_approved).lower()}
            )
        
        logger.info(
            "Reflection completed: %d revisions, score=%.1f, time=%.2fs, approved=%s",
            revision_count,
            overall_score,
            execution_time,
            is_approved
        )
        
        # 整理修订历史摘要
        history_summary = []
        for item in state.get("revision_history", []):
            history_summary.append({
                "version": item.get("version"),
                "score": item.get("score"),
                "timestamp": item.get("timestamp")
            })
            
        return {
            "output": state.get("draft", ""),
            "agent_state": CoreAgentState.FINISHED,
            "execution_time": execution_time,
            "metadata": {
                **state.get("metadata", {}),
                "final_score": overall_score,
                "total_revisions": revision_count,
                "is_approved": is_approved,
                "evaluation_scores": state.get("evaluation_scores", {}),
                "history_summary": history_summary,
                "completed_at": time.time()
            }
        }
    
    def _should_continue(self, state: ReflectionState) -> str:
        """
        判断是否继续修订
        
        策略：
        1. 如果已通过批评，进入最终化阶段
        2. 如果达到最大修订次数，强制进入最终化阶段
        3. 如果发生错误，终止并进入最终化阶段
        4. 否则，继续进行修订
        """
        revision_count = state.get("revision_count", 0)
        is_approved = state.get("is_approved", False)
        error = state.get("error")
        
        # 1. 已通过批评
        if is_approved:
            logger.info("Draft approved after %d revisions", revision_count)
            return "finalize"
        
        # 2. 达到最大修订次数
        if revision_count >= self.max_revisions:
            logger.warning("Max revisions reached (%d), finalizing", self.max_revisions)
            return "finalize"
        
        # 3. 发生错误
        if error:
            logger.error("Error encountered in reflection loop: %s", error)
            return "finalize"
        
        # 4. 继续修订
        logger.debug("Continuing revision (current: %d, max: %d)", revision_count, self.max_revisions)
        return "revise"


# ========== Reflexion 模式 ==========

class ReflexionPattern:
    """
    Reflexion 模式
    
    扩展基本反思，增加:
    1. 细粒度反馈（缺失/多余的细节）
    2. 经验学习（从过去的尝试中学习）
    3. 指导下一步行动
    
    生产环境增强:
    - 记忆系统集成（持久化经验）
    - 监控集成
    - 超时控制
    
    参考论文: Reflexion: Language Agents with Verbal Reinforcement Learning
    """
    
    def __init__(
        self,
        agent_config: Optional[AgentConfig] = None,
        max_iterations: int = 3,
        llm_client: Optional[Any] = None,
        enable_experience_replay: bool = True,
        node_timeout: float = 60.0,
        tool_executor: Optional[Callable] = None,
        memory_system: Optional[Any] = None
    ):
        """
        初始化 Reflexion 模式
        
        Args:
            agent_config: 智能体配置
            max_iterations: 最大迭代次数
            llm_client: LLM客户端
            enable_experience_replay: 是否启用经验回放
            node_timeout: 节点超时时间（秒）
            tool_executor: 工具执行器
            memory_system: 记忆系统实例（可选）
        """
        self.config = agent_config or AgentConfig(name="reflexion_agent")
        self.max_iterations = max_iterations
        self._llm_client = llm_client
        self.enable_experience_replay = enable_experience_replay
        self.node_timeout = node_timeout
        self._tool_executor = tool_executor
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE else None
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        else:
            self._memory = MemorySystem()
        
        # 本地经验存储（作为记忆系统的备份）
        self._experiences: list[dict] = []
        
        # 创建智能体
        self._agent = AgentCore(
            config=self.config,
            llm_client=llm_client,
            tool_executor=tool_executor
        )
        
        # 创建反思者
        self._reflector_config = AgentConfig(
            name="reflector",
            system_prompt=self._reflector_system_prompt()
        )
        self._reflector = AgentCore(
            config=self._reflector_config,
            llm_client=llm_client
        )
    
    def _reflector_system_prompt(self) -> str:
        """
        Reflexion 反思者系统提示词
        
        生成用于指导 Reflexion Critic 智能体的系统提示词。
        目标是提供细粒度的言语强化学习（Verbal Reinforcement Learning）反馈。
        """
        return """你是一个专家级的Reflexion分析师，专门负责从任务执行结果中提取深刻的教训和改进建议。

你的目标是通过分析"任务"和"执行结果"，提供建设性的反馈，以指导下一次尝试。

## 分析维度
请从以下四个方面进行深入剖析：

1. **Missing Details (缺失的细节)**:
   - 回答是否完整？
   - 是否遗漏了用户显式要求的点？
   - 是否缺少必要的背景信息或步骤？

2. **Redundant Details (多余的细节)**:
   - 是否存在啰嗦、重复或无关的信息？
   - 哪些内容可以精简而不影响核心价值？

3. **Improvement Suggestions (改进建议)**:
   - 具体应该如何修改？（例如："添加关于X的解释"、"删除第二段的废话"）
   - 建议必须具有可操作性。

4. **Lessons Learned (学到的教训)**:
   - 这是一个关键部分。请总结通用的原则或模式，以便在未来的类似任务中应用。
   - 例如："在处理X类问题时，应始终先检查Y条件。"

## 决策标准
- **SUCCESS**: 任务完美完成，无需进一步修改。
- **NEEDS_IMPROVEMENT**: 存在缺陷，需要根据反馈进行重试。

## 输出格式
请严格只返回一个有效的 JSON 对象，不要包含 Markdown 标记。格式如下：

{{
    "status": "SUCCESS" | "NEEDS_IMPROVEMENT",
    "score": <1-10>,
    "missing_details": ["<缺失点1>", "<缺失点2>"],
    "redundant_details": ["<多余点1>", "<多余点2>"],
    "improvement_suggestions": ["<建议1>", "<建议2>"],
    "lessons_learned": ["<教训1>", "<教训2>"]
}}

注意：
- "lessons_learned" 应侧重于**方法论**层面的总结，而不仅仅是针对当前文本的修改意见。
- 只有当结果确实无可挑剔时才返回 "SUCCESS"。
- 必须返回纯 JSON 文本。
"""
    
    def build(self, checkpointer: Optional[Any] = None, interrupt_before: Optional[list[str]] = None, interrupt_after: Optional[list[str]] = None) -> Any:
        """
        构建 Reflexion 图
        
        Args:
            checkpointer: 状态检查点存储器，用于持久化和恢复状态
            interrupt_before: 在这些节点执行前中断（用于人机交互或调试）
            interrupt_after: 在这些节点执行后中断

        Returns:
            编译后的 LangGraph Runnable
        """
        graph = StateGraph(ReflexionState)
        
        # 添加节点
        graph.add_node("prepare", self._prepare)
        graph.add_node("execute", self._execute)
        graph.add_node("reflect", self._reflect)
        graph.add_node("update_memory", self._update_memory)
        graph.add_node("finalize", self._finalize)
        
        # 设置入口
        graph.set_entry_point("prepare")
        
        # 添加边
        graph.add_edge("prepare", "execute")
        graph.add_edge("execute", "reflect")
        
        # 条件路由
        graph.add_conditional_edges(
            "reflect",
            self._should_continue,
            {
                "retry": "update_memory",
                "finalize": "finalize"
            }
        )
        
        graph.add_edge("update_memory", "execute")
        graph.add_edge("finalize", END)
        
        # 编译图，支持中断点配置
        return graph.compile(
            checkpointer=checkpointer,
            interrupt_before=interrupt_before,
            interrupt_after=interrupt_after
        )
    
    async def _prepare(self, state: ReflexionState) -> dict:
        """
        准备执行阶段
        
        执行流程：
        1. 获取任务输入，记录开始时间
        2. 初始化状态（利用 create_reflexion_state）
        3. 检索经验（Experience Retrieval）：
           - 优先尝试从记忆系统（MemorySystem）检索相关经验（Semantic Search）
           - 如果记忆系统不可用或结果不足，尝试使用本地缓存的最近经验
        4. 初始化监控追踪（如果启用了监控）
        5. 返回初始化的上下文状态
        """
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        start_time = time.time()
        
        logger.info("Preparing Reflexion for task: %s", task[:50])
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflexion_prepare")
            span.add_tag("task_length", str(len(task)))
        
        try:
            # 使用工厂创建初始状态
            initial_state = create_reflexion_state(
                task_id=state.get("task_id"),
                input_text=task,
                max_trials=self.max_iterations,
                enable_experience_replay=self.enable_experience_replay
            )
            
            experiences = []
            memory_ids = []
            
            if self.enable_experience_replay:
                # 优先从记忆系统检索相关经验
                if self._memory:
                    try:
                        logger.debug("Searching memory for related experiences...")
                        # 从语义记忆中检索相关经验
                        semantic_results = await self._memory.semantic.search(
                            query=task,
                            k=3,
                            filters={"type": "reflexion_experience"}
                        )
                        for item in semantic_results:
                            if isinstance(item.content, dict):
                                experiences.append(item.content)
                                memory_ids.append(item.id)
                        
                        logger.info("Loaded %d experiences from memory system", len(experiences))
                        if self._monitoring:
                            await self._monitoring.metrics.counter_inc(
                                "reflexion_memory_hits", 
                                labels={"source": "semantic_memory"}
                            )
                    except Exception as e:
                        logger.warning("Failed to load from memory system: %s", e)
                        if self._monitoring:
                            await self._monitoring.metrics.counter_inc("reflexion_memory_error")
                
                # 如果记忆系统没有返回足够的经验，使用本地缓存作为补充
                # 注意：本地缓存通常只在单次运行或无持久化存储时有效
                if len(experiences) < 3 and self._experiences:
                    local_exp = self._experiences[-(3 - len(experiences)):]
                    experiences.extend(local_exp)
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "reflexion_memory_hits", 
                            labels={"source": "local_cache"}
                        )
            
            return {
                **initial_state,
                "experiences": experiences,
                "revision_count": 0,
                "lessons_learned": [],
                "agent_state": CoreAgentState.THINKING,
                "memory_ids": memory_ids,
                "start_time": start_time
            }
        except Exception as e:
            logger.error("Preparation error: %s", e)
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _execute(self, state: ReflexionState) -> dict:
        """
        执行任务
        
        执行流程：
        1. 获取任务输入和上下文（经验、教训）
        2. 构建增强的提示词（Prompt Augmentation）：
           - 整合历史教训（Lessons Learned）
           - 整合相关经验（Few-Shot Examples）
        3. 调用 Agent 执行任务
        4. 记录执行结果和监控指标
        """
        task = state.get("input", "")
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
            if not task:
                return {
                    "error": "Empty input task",
                    "agent_state": CoreAgentState.ERROR
                }

        experiences = state.get("experiences", [])
        lessons = state.get("lessons_learned", [])
        revision_count = state.get("revision_count", 0)
        
        logger.info("Executing task (iteration %d)", revision_count)
        
        start_time = time.time()
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflexion_execute")
            span.add_tag("iteration", str(revision_count))
        
        # 构建增强的任务输入
        # 1. 基础任务
        prompt_parts = [f"## 任务\n{task}"]
        
        # 2. 注入当前会话的教训 (Self-Reflection)
        if lessons:
            lessons_str = "\n".join(f"- {l}" for l in lessons[-5:])  # 限制最近5条
            prompt_parts.append(f"## 从之前的尝试中学到的教训 (必须遵守)\n{lessons_str}")
            prompt_parts.append("请务必避免犯同样的错误，并应用上述教训来改进你的回答。")
        
        # 3. 注入长期记忆中的经验 (Cross-Session Memory)
        # 仅在首次尝试时注入，作为 few-shot context
        if experiences and revision_count == 0:
            exp_strs = []
            for i, e in enumerate(experiences[:3]): # 限制3条
                task_preview = e.get('task', '')[:100]
                lesson = e.get('lesson', '')
                if lesson:
                    exp_strs.append(f"案例 {i+1}:\n- 任务: {task_preview}...\n- 关键教训: {lesson}")
            
            if exp_strs:
                prompt_parts.append("## 参考历史案例\n" + "\n\n".join(exp_strs))
        
        enhanced_input = "\n\n".join(prompt_parts)
        
        try:
            result = await asyncio.wait_for(
                self._agent.run(enhanced_input),
                timeout=self.node_timeout
            )
            output = result.get("output", "")
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflexion_execution_total",
                    labels={"status": "success", "iteration": str(revision_count)}
                )
                await self._monitoring.metrics.histogram_observe(
                    "reflexion_execution_duration",
                    time.time() - start_time,
                    labels={"iteration": str(revision_count)}
                )
            
            return {
                "draft": output,
                "agent_state": CoreAgentState.OBSERVING
            }
        except asyncio.TimeoutError:
            logger.error("Execution timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflexion_execution_total",
                    labels={"status": "timeout", "iteration": str(revision_count)}
                )
            return {
                "error": f"Execution timed out after {self.node_timeout}s",
                "agent_state": CoreAgentState.ERROR,
                "draft": "（执行超时）"
            }
        except Exception as e:
            logger.error("Execution error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflexion_execution_total",
                    labels={"status": "error", "iteration": str(revision_count)}
                )
            return {
                "error": str(e),
                "agent_state": CoreAgentState.ERROR,
                "draft": f"（执行错误: {str(e)}）"
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _reflect(self, state: ReflexionState) -> dict:
        """
        反思执行结果
        
        执行流程：
        1. 获取任务、当前草稿和迭代次数
        2. 构建反思提示词（Reflection Prompt），要求详细分析优缺点
        3. 调用 Reflector 智能体进行反思
        4. 解析反思结果（使用 _parse_reflection）
        5. 判断是否满足成功条件（Status=SUCCESS 或 Score>=8）
        6. 合并新的教训（Lessons Learned）到状态中
        7. 记录反思结果和监控指标
        """
        draft = state.get("draft", "")
        task = state.get("input", "")
        revision_count = state.get("revision_count", 0)
        
        # 兼容 content 字段
        if not task:
            task = state.get("content", "")
            
        logger.info("Reflecting on execution result (iteration %d)", revision_count)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflexion_reflect")
            span.add_tag("iteration", str(revision_count))
            
        reflect_input = f"""请分析以下任务执行结果：

## 任务
{task}

## 执行结果 (第 {revision_count + 1} 次尝试)
{draft}

请提供详细的反思分析，并严格按照系统提示词要求的 JSON 格式返回结果。"""
        
        try:
            result = await asyncio.wait_for(
                self._reflector.run(reflect_input),
                timeout=self.node_timeout
            )
            reflection_text = result.get("output", "")
            
            # 解析反思结果
            reflection = self._parse_reflection(reflection_text)
            
            is_success = reflection.get("status", "").upper() == "SUCCESS"
            score = reflection.get("score", 0)
            
            # 合并教训
            new_lessons = reflection.get("lessons_learned", [])
            all_lessons = list(state.get("lessons_learned", []))
            
            # 去重合并
            for lesson in new_lessons:
                if lesson not in all_lessons:
                    all_lessons.append(lesson)
            
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "reflexion_reflection_score",
                    score,
                    labels={"iteration": str(revision_count)}
                )
                await self._monitoring.metrics.counter_inc(
                    "reflexion_reflection_total",
                    labels={"status": "success", "result": "success" if is_success else "needs_improvement"}
                )
            
            return {
                "critique": reflection_text, # 这里的 critique 对应 Reflexion 论文中的 "Self-Reflection"
                "is_approved": is_success or score >= 8,
                "overall_score": score,
                "missing_details": reflection.get("missing_details", []),
                "redundant_details": reflection.get("redundant_details", []),
                "improvement_suggestions": reflection.get("improvement_suggestions", []),
                "lessons_learned": all_lessons,
                "metadata": {
                     "raw_reflection": reflection_text
                }
            }
        except asyncio.TimeoutError:
            logger.error("Reflection timeout")
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflexion_reflection_total",
                    labels={"status": "timeout"}
                )
            return {
                "critique": "反思超时",
                "is_approved": False,
                "overall_score": 0,
                "agent_state": CoreAgentState.ERROR
            }
        except Exception as e:
            logger.error("Reflection error: %s", e)
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "reflexion_reflection_total",
                    labels={"status": "error"}
                )
            return {
                "critique": f"反思出错: {str(e)}",
                "is_approved": False,
                "overall_score": 0,
                "agent_state": CoreAgentState.ERROR
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _parse_reflection(self, text: str) -> dict:
        """
        解析反思结果 JSON
        
        支持：
        1. 标准 JSON 格式
        2. Markdown 代码块中的 JSON
        3. 降级解析：从文本中提取关键信息
        """
        clean_text = text.strip()
        
        # 预处理：尝试提取 Markdown 代码块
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

        # 尝试解析 JSON
        try:
            # 查找最外层的大括号
            json_match = re.search(r'\{[\s\S]*\}', clean_text)
            if json_match:
                parsed = json.loads(json_match.group())
                if isinstance(parsed, dict):
                    return {
                        "status": parsed.get("status", "NEEDS_IMPROVEMENT"),
                        "score": parsed.get("score", 0),
                        "missing_details": parsed.get("missing_details", []),
                        "redundant_details": parsed.get("redundant_details", []),
                        "improvement_suggestions": parsed.get("improvement_suggestions", []),
                        "lessons_learned": parsed.get("lessons_learned", [])
                    }
        except json.JSONDecodeError:
            pass
        except Exception as e:
            logger.warning("Reflection parsing unexpected error: %s", e)
        
        # 降级处理
        is_success = "SUCCESS" in text.upper()
        
         # 尝试提取分数
        score = 0
        score_patterns = [
            r'score["\s:]+(\d+)',
            r'rating["\s:]+(\d+)',
            r'(\d+)\s*/\s*10'
        ]
        
        for pattern in score_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                break
        
        if score == 0:
            score = 8 if is_success else 5

        # 简单的列表提取逻辑（如果 JSON 解析失败）
        def extract_list(section_name):
            pattern = rf"\*\*?{section_name}\*\*?:?\s*((?:- .+\n?)+)"
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return [line.strip("- ").strip() for line in match.group(1).splitlines() if line.strip().startswith("-")]
            return []

        return {
            "status": "SUCCESS" if is_success else "NEEDS_IMPROVEMENT",
            "score": score,
            "missing_details": extract_list("Missing Details"),
            "redundant_details": extract_list("Redundant Details"),
            "improvement_suggestions": extract_list("Improvement Suggestions"),
            "lessons_learned": extract_list("Lessons Learned")
        }
    
    async def _update_memory(self, state: ReflexionState) -> dict:
        """
        更新记忆 - 存储经验到记忆系统
        
        执行流程：
        1. 获取当前状态（草稿、教训、评分等）
        2. 构建经验记录（Experience Record）
        3. 存储到本地缓存（Local Cache）
        4. 存储到记忆系统（Memory System，如果启用）
        5. 更新状态中的修订历史和 Memory IDs
        6. 记录监控指标
        """
        revision_count = state.get("revision_count", 0)
        lessons = state.get("lessons_learned", [])
        memory_ids = list(state.get("memory_ids", []))
        
        logger.info("Updating memory (iteration %d)", revision_count)
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflexion_update_memory")
            span.add_tag("iteration", str(revision_count))
            
        try:
            # 构建经验记录
            experience = {
                "task": state.get("input", "")[:200],
                "attempt": revision_count,
                "draft": state.get("draft", "")[:500],
                "lesson": lessons[-1] if lessons else "",
                "score": state.get("overall_score", 0),
                "missing_details": state.get("missing_details", []),
                "improvements": state.get("improvement_suggestions", []),
                "timestamp": time.time()
            }
            
            # 存储到本地缓存
            if self.enable_experience_replay:
                self._experiences.append(experience)
                # 限制本地缓存大小
                if len(self._experiences) > 100:
                    self._experiences = self._experiences[-100:]
            
            # 存储到记忆系统
            if self._memory and self.enable_experience_replay:
                try:
                    # 存储到语义记忆
                    memory_id = await self._memory.semantic.add(
                        content=experience,
                        metadata={
                            "type": "reflexion_experience",
                            "task_preview": state.get("input", "")[:50],
                            "score": state.get("overall_score", 0)
                        },
                        importance=min(1.0, state.get("overall_score", 5) / 10)
                    )
                    memory_ids.append(memory_id)
                    logger.debug("Stored experience to memory system: %s", memory_id)
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc("reflexion_memory_stored_total")
                        
                except Exception as e:
                    logger.warning("Failed to store to memory system: %s", e)
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc("reflexion_memory_store_error")
            
            return {
                "revision_count": revision_count + 1,
                "revision_history": state.get("revision_history", []) + [{
                    "version": revision_count + 1,
                    "content": state.get("draft", ""),
                    "critique": state.get("critique", "")[:200],
                    "score": state.get("overall_score", 0),
                    "timestamp": time.time()
                }],
                "memory_ids": memory_ids
            }
        except Exception as e:
            logger.error("Update memory error: %s", e)
            # 即使出错也返回更新后的状态，避免流程卡死，但可能丢失部分记忆
            return {
                "revision_count": revision_count + 1,
                 "revision_history": state.get("revision_history", []),
                 "memory_ids": memory_ids,
                 "error": f"Memory update failed: {str(e)}"
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    async def _finalize(self, state: ReflexionState) -> dict:
        """
        最终化输出
        
        执行流程：
        1. 计算总执行时间
        2. 如果任务成功且记忆系统可用，存储最终的成功经验（High Importance）
        3. 记录最终的监控指标（耗时、得分分布、成功率）
        4. 整理元数据，包括最终得分、迭代次数、教训摘要等
        5. 返回最终结果
        """
        start_time = state.get("start_time", time.time())
        execution_time = time.time() - start_time
        revision_count = state.get("revision_count", 0)
        overall_score = state.get("overall_score", 0)
        is_approved = state.get("is_approved", False)
        
        logger.info(
            "Finalizing Reflexion: %d iterations, score=%.1f, time=%.2fs, success=%s",
            revision_count,
            overall_score,
            execution_time,
            is_approved
        )
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace("reflexion_finalize")
            
        try:
            # 存储最终成功的经验 (Golden Experience)
            if is_approved and self._memory and self.enable_experience_replay:
                try:
                    final_experience = {
                        "task": state.get("input", "")[:200],
                        "final_output": state.get("draft", "")[:1000], # 存储更多内容
                        "lessons_learned": state.get("lessons_learned", []),
                        "total_iterations": revision_count,
                        "final_score": overall_score,
                        "success": True,
                        "timestamp": time.time()
                    }
                    
                    await self._memory.semantic.add(
                        content=final_experience,
                        metadata={
                            "type": "reflexion_success",
                            "task_preview": state.get("input", "")[:50],
                            "score": overall_score,
                            "iterations": revision_count
                        },
                        importance=0.95 # 成功的最终结果具有极高重要性
                    )
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc("reflexion_success_memory_stored")
                        
                except Exception as e:
                    logger.warning("Failed to store final experience: %s", e)
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc("reflexion_success_memory_error")
            
            if self._monitoring:
                # 记录总耗时
                await self._monitoring.metrics.histogram_observe(
                    "reflexion_total_duration",
                    execution_time,
                    labels={
                        "iterations": str(revision_count),
                        "success": str(is_approved).lower()
                    }
                )
                
                # 记录最终得分分布
                await self._monitoring.metrics.histogram_observe(
                    "reflexion_final_score",
                    overall_score,
                    labels={"success": str(is_approved).lower()}
                )
            
            return {
                "output": state.get("draft", ""),
                "agent_state": CoreAgentState.FINISHED,
                "execution_time": execution_time,
                "metadata": {
                    "final_score": overall_score,
                    "total_iterations": revision_count,
                    "is_approved": is_approved,
                    "lessons_learned": state.get("lessons_learned", []),
                    "memory_ids": state.get("memory_ids", []),
                    "completed_at": time.time()
                }
            }
        except Exception as e:
            logger.error("Finalize error: %s", e)
            # 即使出错也尝试返回结果
            return {
                "output": state.get("draft", ""),
                "agent_state": CoreAgentState.FINISHED, # 仍然标记为完成，因为这是最后一步
                "error": str(e)
            }
        finally:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span)
    
    def _should_continue(self, state: ReflexionState) -> str:
        """
        判断是否继续修订
        
        策略：
        1. Success: 如果结果已获得批准 (Status=SUCCESS 或 Score>=8)，结束流程 (finalize)
        2. Max Iterations: 如果达到最大迭代次数，强制结束 (finalize)
        3. Error: 如果流程中发生严重错误，终止 (finalize)
        4. Retry: 否则，进入下一次迭代 (retry -> update_memory -> execute)
        
        日志：
        详细记录决策原因，便于调试和追踪。
        """
        revision_count = state.get("revision_count", 0)
        is_approved = state.get("is_approved", False)
        error = state.get("error")
        
        # 1. 成功批准
        if is_approved:
            logger.info("Reflexion approved after %d iterations", revision_count)
            return "finalize"
        
        # 2. 达到最大迭代限制
        if revision_count >= self.max_iterations:
            logger.warning(
                "Reflexion max iterations reached (%d/%d), finalizing without full approval", 
                revision_count, 
                self.max_iterations
            )
            return "finalize"
        
        # 3. 发生错误
        if error:
            logger.error("Error encountered in Reflexion loop: %s, terminating", error)
            return "finalize"
        
        # 4. 继续重试
        logger.debug(
            "Continuing Reflexion loop (iteration %d/%d). Reason: Not approved yet.", 
            revision_count, 
            self.max_iterations
        )
        return "retry"
    
    def clear_experiences(self) -> int:
        """
        清除本地缓存的经验
        
        注意：
        1. 仅清除当前实例内存中的经验缓存 (self._experiences)
        2. 不会影响 MemorySystem 中的持久化数据
        3. 如果需要重置学习状态，建议调用此方法
        
        Returns:
            int: 清除的经验数量
        """
        count = len(self._experiences)
        self._experiences.clear()
        
        logger.info("Cleared %d experiences from local cache", count)
        
        return count
    
    def get_experiences(self, success_only: bool = False, limit: Optional[int] = None) -> list[dict]:
        """
        获取本地缓存的经验记录
        
        Args:
            success_only: 是否只返回成功的经验 (Score >= 8 或标记为 Success)
            limit: 返回数量限制 (返回最近的 N 条)
            
        Returns:
            list[dict]: 经验记录列表的副本
        """
        experiences = self._experiences
        
        # 筛选
        if success_only:
            experiences = [
                e for e in experiences 
                if e.get("success", False) or e.get("score", 0) >= 8
            ]
            
        # 限制数量
        if limit is not None and limit > 0:
            experiences = experiences[-limit:]
            
        # 返回副本以保护内部状态
        # 使用列表推导式 + dict.copy() 进行浅拷贝 (足够用于当前的数据结构)
        result = [e.copy() for e in experiences]
        
        logger.debug(
            "Retrieved %d experiences (success_only=%s, limit=%s)", 
            len(result), 
            success_only, 
            limit
        )
        
        return result
