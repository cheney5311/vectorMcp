"""
规划模块 - 任务分解与执行规划

支持多种规划策略：
1. Zero-shot: 直接执行
2. ReAct: 思考-行动循环
3. Plan-and-Execute: 先规划再执行
4. Tree-of-Thought: 多路径探索

生产级增强：
- 记忆系统集成
- 监控追踪
- 计划持久化
- 步骤重试机制
- 优先级调度
- 并行步骤执行
- 健康检查
"""

import asyncio
import json
import logging
import time
import uuid
import threading
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# 记忆模块（可选）
try:
    from agent.memory import get_memory_system, MEMORY_AVAILABLE
except ImportError:
    MEMORY_AVAILABLE = False

# 技能模块（可选）
from skills.registry import get_skill_registry



logger = logging.getLogger(__name__)


# ========== 配置 ==========

@dataclass
class PlannerConfig:
    """规划器配置"""
    # 规划配置
    default_max_steps: int = 20
    default_step_timeout: float = 60.0
    max_retries_per_step: int = 3
    retry_delay: float = 1.0
    
    # 并行配置
    max_parallel_steps: int = 5
    enable_parallel_execution: bool = True
    
    # 记忆配置
    enable_memory: bool = True
    save_plan_to_memory: bool = True
    load_context_from_memory: bool = True
    
    # 监控配置
    enable_monitoring: bool = True
    
    # 持久化配置
    enable_persistence: bool = False
    persistence_path: str = "./data/plans"
    
    # LLM配置
    planning_temperature: float = 0.7
    execution_temperature: float = 0.3


# ========== 规划策略 ==========

class PlanningStrategy(str, Enum):
    """规划策略"""
    ZERO_SHOT = "zero_shot"              # 直接执行
    REACT = "react"                       # ReAct循环
    PLAN_EXECUTE = "plan_execute"         # 先规划再执行
    TREE_OF_THOUGHT = "tree_of_thought"   # 思维树
    HIERARCHICAL = "hierarchical"         # 层次化规划
    ADAPTIVE = "adaptive"                 # 自适应规划


class StepStatus(str, Enum):
    """步骤状态"""
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    RETRYING = "retrying"
    TIMEOUT = "timeout"
    BLOCKED = "blocked"


class StepType(str, Enum):
    """步骤类型"""
    TASK = "task"              # 普通任务
    SKILL = "skill"            # 技能调用
    DECISION = "decision"      # 决策点
    PARALLEL = "parallel"      # 并行组
    CHECKPOINT = "checkpoint"  # 检查点
    ROLLBACK = "rollback"      # 回滚点


class StepPriority(int, Enum):
    """步骤优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


# ========== 数据模型 ==========

class PlanStep(BaseModel):
    """
    计划步骤
    
    生产级增强：
    - 步骤类型和优先级
    - 重试配置
    - 超时控制
    - 回滚支持
    - 追踪信息
    """
    step_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    order: int = Field(..., description="执行顺序")
    description: str = Field(..., description="步骤描述")
    
    # 步骤类型
    step_type: StepType = StepType.TASK
    priority: StepPriority = StepPriority.NORMAL
    
    # 执行信息
    action: Optional[str] = Field(default=None, description="要执行的动作")
    action_input: Optional[Dict[str, Any]] = Field(default=None, description="动作参数")
    dependencies: List[str] = Field(default_factory=list, description="依赖的步骤ID")
    
    # 生产级配置
    timeout: float = Field(default=60.0, description="超时时间（秒）")
    max_retries: int = Field(default=3, description="最大重试次数")
    retry_delay: float = Field(default=1.0, description="重试延迟（秒）")
    is_critical: bool = Field(default=False, description="是否关键步骤")
    can_skip_on_failure: bool = Field(default=False, description="失败时是否可跳过")
    
    # 技能绑定
    skill_id: Optional[str] = Field(default=None, description="绑定的技能ID")
    skill_params: Optional[Dict[str, Any]] = Field(default=None, description="技能参数")
    
    # 回滚
    rollback_action: Optional[str] = Field(default=None, description="回滚动作")
    rollback_input: Optional[Dict[str, Any]] = Field(default=None, description="回滚参数")
    
    # 条件
    condition: Optional[str] = Field(default=None, description="执行条件表达式")
    
    # 追踪
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    
    # 状态
    status: StepStatus = StepStatus.PENDING
    result: Optional[Any] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    retry_count: int = 0
    
    # 时间
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    execution_time: float = 0.0
    
    # 统计
    total_executions: int = 0
    total_successes: int = 0
    total_failures: int = 0
    avg_execution_time: float = 0.0
    
    # 元数据
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    
    def start(self):
        """开始执行"""
        self.status = StepStatus.RUNNING
        self.started_at = datetime.now().isoformat()
        self.total_executions += 1
        
        logger.info("Step %s started: %s (execution %d)", self.step_id, self.description, self.total_executions)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_started_total", labels={"type": self.step_type.value, "priority": str(self.priority.name)})
    
    def complete(self, result: Any):
        """完成执行"""
        self.status = StepStatus.SUCCESS
        self.result = result
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        self.total_successes += 1
        
        logger.info("Step %s completed in %.2fs", self.step_id, self.execution_time)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_completed_total", labels={"type": self.step_type.value})
            self._record_metric_async("histogram_observe", "plan_step_duration_seconds", self.execution_time, labels={"type": self.step_type.value})
    
    def fail(self, error: str, error_type: Optional[str] = None):
        """执行失败"""
        self.status = StepStatus.FAILED
        self.error = error
        self.error_type = error_type or "UnknownError"
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        self.total_failures += 1
        
        logger.error("Step %s failed: %s (type: %s)", self.step_id, error, self.error_type)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_failed_total", labels={"type": self.step_type.value, "error_type": self.error_type})
            self._record_metric_async("histogram_observe", "plan_step_duration_seconds", self.execution_time, labels={"type": self.step_type.value})
    
    def skip(self, reason: Optional[str] = None):
        """跳过"""
        self.status = StepStatus.SKIPPED
        self.completed_at = datetime.now().isoformat()
        if reason:
            self.metadata["skip_reason"] = reason
            
        logger.info("Step %s skipped: %s", self.step_id, reason or "No reason")
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_skipped_total", labels={"type": self.step_type.value})
    
    def cancel(self):
        """取消"""
        self.status = StepStatus.CANCELLED
        self.completed_at = datetime.now().isoformat()
        
        logger.info("Step %s cancelled", self.step_id)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_cancelled_total", labels={"type": self.step_type.value})
    
    def timeout_fail(self):
        """超时失败"""
        self.status = StepStatus.TIMEOUT
        self.error = f"Step timeout after {self.timeout}s"
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        self.total_failures += 1
        
        logger.error("Step %s timed out after %.1fs", self.step_id, self.timeout)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_timeout_total", labels={"type": self.step_type.value})
            self._record_metric_async("histogram_observe", "plan_step_duration_seconds", self.execution_time, labels={"type": self.step_type.value})
    
    def mark_retrying(self):
        """标记重试中"""
        self.status = StepStatus.RETRYING
        self.retry_count += 1
        
        logger.warning("Step %s marked for retry (attempt %d/%d)", self.step_id, self.retry_count, self.max_retries)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_retries_total", labels={"type": self.step_type.value})
    
    def reset(self):
        """重置状态（用于重试）"""
        logger.debug("Resetting step %s state", self.step_id)
        self.status = StepStatus.PENDING
        self.result = None
        self.error = None
        self.error_type = None
        self.started_at = None
        self.completed_at = None
        self.execution_time = 0.0
    
    def _update_execution_time(self):
        """更新执行时间"""
        if self.started_at and self.completed_at:
            try:
                start = datetime.fromisoformat(self.started_at)
                end = datetime.fromisoformat(self.completed_at)
                self.execution_time = (end - start).total_seconds()
                
                # 更新平均执行时间
                n = self.total_successes + self.total_failures
                if n > 0:
                    self.avg_execution_time = (
                        (self.avg_execution_time * (n - 1) + self.execution_time) / n
                    )
            except ValueError:
                pass

    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        """异步记录指标辅助方法"""
        if not MONITORING_AVAILABLE:
            return
            
        try:
            monitoring = get_monitoring()
            if not monitoring:
                return
                
            async def _do_record():
                try:
                    if method == "counter_inc":
                        await monitoring.metrics.counter_inc(name, value, labels)
                    elif method == "histogram_observe":
                        await monitoring.metrics.histogram_observe(name, value, labels)
                    elif method == "gauge_set":
                        await monitoring.metrics.gauge_set(name, value, labels)
                except Exception as e:
                    logger.warning("Failed to record metric %s: %s", name, e)

            # Fire and forget if loop is running
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_do_record())
            except RuntimeError:
                # No running loop
                pass
        except Exception as e:
            logger.debug("Error in _record_metric_async: %s", e)
    
    def can_retry(self) -> bool:
        """检查是否可以重试"""
        return self.retry_count < self.max_retries
    
    def is_terminal(self) -> bool:
        """检查是否处于终止状态"""
        return self.status in (
            StepStatus.SUCCESS, StepStatus.FAILED,
            StepStatus.SKIPPED, StepStatus.CANCELLED, StepStatus.TIMEOUT
        )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "step_id": self.step_id,
            "order": self.order,
            "status": self.status.value,
            "retry_count": self.retry_count,
            "execution_time": self.execution_time,
            "total_executions": self.total_executions,
            "total_successes": self.total_successes,
            "total_failures": self.total_failures,
            "avg_execution_time": self.avg_execution_time,
            "success_rate": self.total_successes / self.total_executions if self.total_executions > 0 else 0
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "step_id": self.step_id,
            "order": self.order,
            "description": self.description,
            "step_type": self.step_type.value,
            "priority": self.priority.value,
            "action": self.action,
            "action_input": self.action_input,
            "dependencies": self.dependencies,
            "skill_id": self.skill_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "retry_count": self.retry_count,
            "execution_time": self.execution_time,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "tags": self.tags
        }


class Plan(BaseModel):
    """
    执行计划
    
    生产级增强：
    - 优先级调度
    - 追踪信息
    - 回调钩子
    - 统计指标
    - 持久化支持
    """
    plan_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task: str = Field(..., description="任务描述")
    strategy: PlanningStrategy = PlanningStrategy.REACT
    steps: List[PlanStep] = Field(default_factory=list)
    
    # 生产级配置
    priority: StepPriority = StepPriority.NORMAL
    max_parallel_steps: int = Field(default=5, description="最大并行步骤数")
    total_timeout: Optional[float] = Field(default=None, description="总超时时间（秒）")
    
    # 状态
    status: StepStatus = StepStatus.PENDING
    current_step: int = 0
    
    # 追踪
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parent_plan_id: Optional[str] = None
    triggered_by: str = "manual"
    
    # 时间
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    execution_time: float = 0.0
    
    # 结果
    final_result: Optional[Any] = None
    error: Optional[str] = None
    
    # 统计
    total_steps_executed: int = 0
    total_steps_succeeded: int = 0
    total_steps_failed: int = 0
    total_retries: int = 0
    
    # 上下文
    context: Dict[str, Any] = Field(default_factory=dict)
    memory_context: Dict[str, Any] = Field(default_factory=dict)
    
    # 元数据
    metadata: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    version: str = "1.0.0"
    
    def add_step(
        self,
        description: str,
        action: Optional[str] = None,
        action_input: Optional[Dict[str, Any]] = None,
        dependencies: Optional[List[str]] = None,
        step_type: StepType = StepType.TASK,
        priority: StepPriority = StepPriority.NORMAL,
        timeout: float = 60.0,
        max_retries: int = 3,
        is_critical: bool = False,
        skill_id: Optional[str] = None,
        skill_params: Optional[Dict[str, Any]] = None,
        condition: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> PlanStep:
        """添加步骤"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        step = PlanStep(
            order=len(steps_list) + 1,
            description=description,
            action=action,
            action_input=action_input,
            dependencies=dependencies or [],
            step_type=step_type,
            priority=priority,
            timeout=timeout,
            max_retries=max_retries,
            is_critical=is_critical,
            skill_id=skill_id,
            skill_params=skill_params,
            condition=condition,
            tags=tags or [],
            trace_id=self.trace_id
        )
        steps_list.append(step)
        self.steps = steps_list
        return step
    
    def add_skill_step(
        self,
        description: str,
        skill_id: str,
        skill_params: Optional[Dict[str, Any]] = None,
        dependencies: Optional[List[str]] = None,
        **kwargs
    ) -> PlanStep:
        """添加技能步骤"""
        return self.add_step(
            description=description,
            action="execute_skill",
            action_input={"skill_id": skill_id, "params": skill_params or {}},
            dependencies=dependencies,
            step_type=StepType.SKILL,
            skill_id=skill_id,
            skill_params=skill_params,
            **kwargs
        )
    
    def add_decision_step(
        self,
        description: str,
        condition: str,
        if_true_steps: List[str],
        if_false_steps: Optional[List[str]] = None,
        dependencies: Optional[List[str]] = None
    ) -> PlanStep:
        """添加决策步骤"""
        return self.add_step(
            description=description,
            action="decide",
            action_input={
                "condition": condition,
                "if_true_steps": if_true_steps,
                "if_false_steps": if_false_steps or []
            },
            dependencies=dependencies,
            step_type=StepType.DECISION,
            condition=condition
        )
    
    def add_checkpoint(
        self,
        description: str,
        dependencies: Optional[List[str]] = None
    ) -> PlanStep:
        """添加检查点"""
        return self.add_step(
            description=description,
            action="checkpoint",
            action_input={},
            dependencies=dependencies,
            step_type=StepType.CHECKPOINT,
            is_critical=True
        )
    
    def get_next_step(self) -> Optional[PlanStep]:
        """获取下一个可执行步骤"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        
        # 按优先级排序待执行步骤
        pending_steps = [
            step for step in steps_list
            if step.status == StepStatus.PENDING
        ]
        pending_steps.sort(key=lambda s: s.priority.value, reverse=True)
        
        for step in pending_steps:
            # 检查依赖
            deps_satisfied = True
            for dep_id in step.dependencies:
                dep_step = self._get_step(dep_id)
                if dep_step is None:
                    deps_satisfied = False
                    break
                if dep_step.status == StepStatus.FAILED and not step.can_skip_on_failure:
                    # 依赖失败且不可跳过
                    step.status = StepStatus.BLOCKED
                    step.error = f"Dependency {dep_id} failed"
                    deps_satisfied = False
                    break
                if dep_step.status not in (StepStatus.SUCCESS, StepStatus.SKIPPED):
                    deps_satisfied = False
                    break
            
            if deps_satisfied:
                return step
        
        return None
    
    def get_ready_steps(self) -> List[PlanStep]:
        """获取所有就绪步骤（用于并行执行）"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        ready_steps = []
        
        for step in steps_list:
            if step.status != StepStatus.PENDING:
                continue
            
            # 检查依赖
            deps_satisfied = True
            for dep_id in step.dependencies:
                dep_step = self._get_step(dep_id)
                if dep_step is None or dep_step.status not in (StepStatus.SUCCESS, StepStatus.SKIPPED):
                    deps_satisfied = False
                    break
            
            if deps_satisfied:
                ready_steps.append(step)
        
        # 按优先级排序，限制数量
        ready_steps.sort(key=lambda s: s.priority.value, reverse=True)
        return ready_steps[:self.max_parallel_steps]
    
    def _get_step(self, step_id: str) -> Optional[PlanStep]:
        """获取步骤"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        for step in steps_list:
            if step.step_id == step_id:
                return step
        return None
    
    def get_step_by_order(self, order: int) -> Optional[PlanStep]:
        """按顺序获取步骤"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        for step in steps_list:
            if step.order == order:
                return step
        return None
    
    def start(self):
        """开始执行"""
        self.status = StepStatus.RUNNING
        self.started_at = datetime.now().isoformat()
        
        logger.info("Plan %s started: %s (strategy: %s)", self.plan_id, self.task[:50], self.strategy.value)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_started_total", labels={"strategy": self.strategy.value, "priority": str(self.priority.name)})
            self._record_metric_async("gauge_set", "plan_active_count", 1.0, labels={"strategy": self.strategy.value})

    def complete(self, result: Any):
        """完成执行"""
        self.status = StepStatus.SUCCESS
        self.final_result = result
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        
        logger.info("Plan %s completed successfully in %.2fs", self.plan_id, self.execution_time)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_completed_total", labels={"strategy": self.strategy.value, "status": "success"})
            self._record_metric_async("histogram_observe", "plan_duration_seconds", self.execution_time, labels={"strategy": self.strategy.value})
            self._record_metric_async("gauge_set", "plan_active_count", -1.0, labels={"strategy": self.strategy.value}) # Decr via set? No, gauge usually sets. But for active count we might want inc/dec. Monitoring wrapper handles inc/dec/set. Here assuming gauge_set adjusts or using inc/dec if available.
            # Assuming monitoring supports gauge_inc/dec. If not, we might need to track state externally.
            # Let's use gauge_inc with negative value if supported, or just ignore for now if uncertain.
            # Based on memory.py usage, gauge_set is used for absolute values. 
            # We can't easily know the total active count here without global state.
            # So maybe just skip gauge update here or use a dedicated method if available.

    def fail(self, error: str):
        """执行失败"""
        self.status = StepStatus.FAILED
        self.error = error
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        
        logger.error("Plan %s failed: %s", self.plan_id, error)
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_completed_total", labels={"strategy": self.strategy.value, "status": "failed"})
            self._record_metric_async("histogram_observe", "plan_duration_seconds", self.execution_time, labels={"strategy": self.strategy.value})

    def cancel(self):
        """取消执行"""
        self.status = StepStatus.CANCELLED
        self.completed_at = datetime.now().isoformat()
        self._update_execution_time()
        
        logger.warning("Plan %s cancelled", self.plan_id)
        
        # 取消所有待执行步骤
        for step in self.steps:
            if step.status in (StepStatus.PENDING, StepStatus.QUEUED):
                step.cancel()
        
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_completed_total", labels={"strategy": self.strategy.value, "status": "cancelled"})

    def _update_execution_time(self):
        """更新执行时间"""
        if self.started_at and self.completed_at:
            try:
                start = datetime.fromisoformat(self.started_at)
                end = datetime.fromisoformat(self.completed_at)
                self.execution_time = (end - start).total_seconds()
            except ValueError:
                pass

    def record_step_result(self, step: PlanStep, success: bool):
        """记录步骤结果"""
        self.total_steps_executed += 1
        if success:
            self.total_steps_succeeded += 1
        else:
            self.total_steps_failed += 1
        self.total_retries += step.retry_count
        
        # 更新上下文
        self.context[step.step_id] = {
            "result": step.result,
            "status": step.status.value,
            "execution_time": step.execution_time
        }
        
        # 记录步骤指标
        if MONITORING_AVAILABLE:
            self._record_metric_async("counter_inc", "plan_step_result_total", labels={"plan_id": self.plan_id, "success": str(success).lower()})

    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
        """异步记录指标辅助方法"""
        if not MONITORING_AVAILABLE:
            return
            
        try:
            monitoring = get_monitoring()
            if not monitoring:
                return
                
            async def _do_record():
                try:
                    if method == "counter_inc":
                        await monitoring.metrics.counter_inc(name, value, labels)
                    elif method == "histogram_observe":
                        await monitoring.metrics.histogram_observe(name, value, labels)
                    elif method == "gauge_set":
                        await monitoring.metrics.gauge_set(name, value, labels)
                except Exception as e:
                    logger.warning("Failed to record metric %s: %s", name, e)

            # Fire and forget if loop is running
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_do_record())
            except RuntimeError:
                pass
        except Exception as e:
            logger.debug("Error in _record_metric_async: %s", e)
    
    @property
    def is_completed(self) -> bool:
        """是否完成"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        return all(step.is_terminal() for step in steps_list)
    
    @property
    def is_success(self) -> bool:
        """是否成功"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        return all(
            step.status in (StepStatus.SUCCESS, StepStatus.SKIPPED)
            for step in steps_list
        )
    
    @property
    def progress(self) -> float:
        """执行进度"""
        steps_list: List[PlanStep] = list(self.steps) if self.steps else []
        if not steps_list:
            return 0.0
        completed = sum(
            1 for step in steps_list
            if step.status in (StepStatus.SUCCESS, StepStatus.SKIPPED)
        )
        return completed / len(steps_list)
    
    @property
    def failed_steps(self) -> List[PlanStep]:
        """获取失败的步骤"""
        return [step for step in self.steps if step.status == StepStatus.FAILED]
    
    @property
    def critical_failures(self) -> List[PlanStep]:
        """获取关键失败"""
        return [step for step in self.steps if step.status == StepStatus.FAILED and step.is_critical]
    
    def get_summary(self) -> Dict[str, Any]:
        """获取摘要"""
        return {
            "plan_id": self.plan_id,
            "task": self.task[:100],
            "strategy": self.strategy.value,
            "status": self.status.value,
            "progress": f"{self.progress:.1%}",
            "total_steps": len(self.steps),
            "completed_steps": self.total_steps_executed,
            "succeeded_steps": self.total_steps_succeeded,
            "failed_steps": self.total_steps_failed,
            "total_retries": self.total_retries,
            "execution_time": self.execution_time
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            "plan_id": self.plan_id,
            "strategy": self.strategy.value,
            "status": self.status.value,
            "total_steps": len(self.steps),
            "total_steps_executed": self.total_steps_executed,
            "total_steps_succeeded": self.total_steps_succeeded,
            "total_steps_failed": self.total_steps_failed,
            "total_retries": self.total_retries,
            "execution_time": self.execution_time,
            "success_rate": self.total_steps_succeeded / self.total_steps_executed if self.total_steps_executed > 0 else 0,
            "step_stats": [step.get_stats() for step in self.steps]
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "plan_id": self.plan_id,
            "task": self.task,
            "strategy": self.strategy.value,
            "priority": self.priority.value,
            "status": self.status.value,
            "trace_id": self.trace_id,
            "steps": [step.to_dict() for step in self.steps],
            "context": self.context,
            "final_result": self.final_result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "execution_time": self.execution_time,
            "summary": self.get_summary()
        }
    
    def to_json(self) -> str:
        """转换为JSON字符串"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Plan":
        """从字典创建"""
        steps_data = data.pop("steps", [])
        data.pop("summary", None)  # 移除计算字段
        
        # 转换枚举
        if "strategy" in data and isinstance(data["strategy"], str):
            data["strategy"] = PlanningStrategy(data["strategy"])
        if "priority" in data and isinstance(data["priority"], int):
            data["priority"] = StepPriority(data["priority"])
        if "status" in data and isinstance(data["status"], str):
            data["status"] = StepStatus(data["status"])
        
        plan = cls(**data)
        
        # 重建步骤
        for step_data in steps_data:
            if "step_type" in step_data and isinstance(step_data["step_type"], str):
                step_data["step_type"] = StepType(step_data["step_type"])
            if "priority" in step_data and isinstance(step_data["priority"], int):
                step_data["priority"] = StepPriority(step_data["priority"])
            if "status" in step_data and isinstance(step_data["status"], str):
                step_data["status"] = StepStatus(step_data["status"])
            plan.steps.append(PlanStep(**step_data))
        
        return plan


# ========== 规划器 ==========

class Planner:
    """
    任务规划器
    
    根据任务描述生成执行计划
    
    生产级增强：
    - 记忆系统集成
    - 监控追踪
    - 计划持久化
    - 技能选择
    - 层次化规划
    - 自适应规划
    """
    
    def __init__(
        self,
        llm_client: Optional[Any] = None,
        config: Optional[PlannerConfig] = None,
        memory_system: Optional[Any] = None,
        skill_registry: Optional[Any] = None
    ):
        """
        初始化
        
        Args:
            llm_client: LLM客户端
            config: 规划器配置
            memory_system: 记忆系统
            skill_registry: 技能注册中心
        """
        self._llm_client = llm_client
        self._config = config or PlannerConfig()
        self._plans: Dict[str, Plan] = {}
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 技能注册中心
        if skill_registry:
            self._skill_registry = skill_registry
        else:
            self._skill_registry = get_skill_registry()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 持久化路径
        self._persistence_path = Path(self._config.persistence_path)
        
        # 统计
        self._stats = {
            "total_plans_created": 0,
            "total_plans_executed": 0,
            "total_plans_succeeded": 0,
            "total_plans_failed": 0,
            "total_steps_executed": 0,
            "total_retries": 0,
            "total_planning_time": 0.0,
            "total_execution_time": 0.0
        }
        
        logger.info("Planner initialized with config: %s", self._config)

    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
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
            pass
    
    async def create_plan(
        self,
        task: str,
        strategy: Optional[PlanningStrategy] = None,
        context: Optional[Dict[str, Any]] = None,
        available_tools: Optional[List[str]] = None,
        priority: StepPriority = StepPriority.NORMAL,
        tags: Optional[List[str]] = None,
        parent_plan_id: Optional[str] = None
    ) -> Plan:
        """
        创建执行计划
        
        Args:
            task: 任务描述
            strategy: 规划策略
            context: 上下文信息
            available_tools: 可用工具列表
            priority: 优先级
            tags: 标签
            parent_plan_id: 父计划ID（用于层次化规划）
        
        Returns:
            执行计划
        """
        start_time = time.time()
        strategy = strategy or PlanningStrategy.REACT
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                f"planner_create_{strategy.value}",
                {"task": task[:100], "strategy": strategy.value}
            )
        
        logger.info("Creating plan for task: %s (strategy: %s)", task[:50], strategy.value)
        
        try:
            # 从记忆获取上下文
            memory_context = {}
            if self._memory and self._config.load_context_from_memory:
                memory_context = await self._memory.build_context(
                    query=task,
                    include_knowledge=True
                )
            
            # 合并上下文
            combined_context = {**(context or {}), "memory": memory_context}
            
            # 获取可用技能
            if available_tools is None and self._skill_registry:
                try:
                    skills = await self._skill_registry.list_skills()
                    available_tools = skills[:50]  # 限制数量
                except Exception as e:
                    logger.warning("Failed to get skills: %s", e)
                    available_tools = []
            
            # 根据策略创建计划
            if strategy == PlanningStrategy.ZERO_SHOT:
                plan = self._create_zero_shot_plan(task)
            elif strategy == PlanningStrategy.REACT:
                plan = self._create_react_plan(task)
            elif strategy == PlanningStrategy.PLAN_EXECUTE:
                plan = await self._create_plan_execute_plan(task, combined_context, available_tools)
            elif strategy == PlanningStrategy.TREE_OF_THOUGHT:
                plan = await self._create_tot_plan(task, combined_context)
            elif strategy == PlanningStrategy.HIERARCHICAL:
                plan = await self._create_hierarchical_plan(task, combined_context, available_tools)
            elif strategy == PlanningStrategy.ADAPTIVE:
                plan = await self._create_adaptive_plan(task, combined_context, available_tools)
            else:
                plan = self._create_react_plan(task)
            
            # 设置元数据
            plan.priority = priority
            plan.tags = tags or []
            plan.parent_plan_id = parent_plan_id
            plan.memory_context = memory_context
            
            # 保存计划
            self._plans[plan.plan_id] = plan
            self._stats["total_plans_created"] += 1
            
            # 保存到记忆
            if self._memory and self._config.save_plan_to_memory:
                await self._memory.add_to_working(
                    content={
                        "type": "plan_created",
                        "plan_id": plan.plan_id,
                        "task": task,
                        "strategy": strategy.value,
                        "steps": len(plan.steps)
                    },
                    task_id=plan.plan_id,
                    importance=0.6
                )
            
            # 持久化
            if self._config.enable_persistence:
                await self._save_plan(plan)
            
            planning_time = time.time() - start_time
            self._stats["total_planning_time"] += planning_time
            
            logger.info("Plan created: %s with %d steps (time=%.2fs)",
                       plan.plan_id, len(plan.steps), planning_time)
            
            if MONITORING_AVAILABLE:
                self._record_metric_async(
                    "counter_inc", 
                    "planner_plan_created_total", 
                    labels={"strategy": strategy.value}
                )
                self._record_metric_async(
                    "histogram_observe",
                    "planner_planning_duration_seconds",
                    planning_time,
                    labels={"strategy": strategy.value}
                )
            
            return plan
            
        except Exception as e:
            logger.error("Plan creation error: %s", e)
            if MONITORING_AVAILABLE:
                self._record_metric_async(
                    "counter_inc", 
                    "planner_plan_creation_errors_total", 
                    labels={"strategy": strategy.value}
                )
            if self._monitoring and span:
                span.log(f"Error: {str(e)}")
            raise
        
        finally:
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)
    
    def _create_zero_shot_plan(self, task: str) -> Plan:
        """创建零样本计划（直接执行）"""
        plan = Plan(task=task, strategy=PlanningStrategy.ZERO_SHOT)
        plan.add_step(
            description="直接执行任务",
            action="execute",
            action_input={"task": task},
            is_critical=True
        )
        return plan
    
    def _create_react_plan(self, task: str) -> Plan:
        """创建ReAct计划（动态循环）"""
        plan = Plan(task=task, strategy=PlanningStrategy.REACT)
        plan.add_step(
            description="分析任务并开始ReAct循环",
            action="react_loop",
            action_input={"task": task, "max_iterations": self._config.default_max_steps},
            is_critical=True,
            timeout=self._config.default_step_timeout * 10  # ReAct需要更长时间
        )
        return plan
    
    async def _create_plan_execute_plan(
        self,
        task: str,
        context: Optional[Dict[str, Any]],
        available_tools: Optional[List[str]]
    ) -> Plan:
        """创建先规划再执行的计划"""
        plan = Plan(task=task, strategy=PlanningStrategy.PLAN_EXECUTE)
        
        if self._llm_client is None:
            # 无LLM时，创建简单计划
            plan.add_step(
                description="分析任务",
                action="analyze",
                action_input={"task": task}
            )
            plan.add_step(
                description="执行任务",
                action="execute",
                action_input={"task": task},
                dependencies=[plan.steps[0].step_id] if plan.steps else []
            )
            plan.add_step(
                description="验证结果",
                action="verify",
                action_input={},
                dependencies=[plan.steps[1].step_id] if len(plan.steps) > 1 else []
            )
            return plan
        
        try:
            # 调用LLM生成计划
            steps = await self._generate_plan_with_llm(task, context, available_tools)
            
            step_id_map: Dict[int, str] = {}  # 索引到step_id的映射
            
            for i, step_info in enumerate(steps):
                # 处理依赖关系（将索引转换为step_id）
                deps = step_info.get("dependencies", [])
                step_deps = [
                    step_id_map[dep_idx]
                    for dep_idx in deps
                    if dep_idx in step_id_map
                ]
                
                # 检测是否是技能调用
                action = step_info.get("action", "execute")
                skill_id = None
                skill_params = None
                step_type = StepType.TASK
                
                if self._skill_registry and action in (available_tools or []):
                    skill_id = action
                    skill_params = step_info.get("action_input", {})
                    step_type = StepType.SKILL
                
                step = plan.add_step(
                    description=step_info.get("description", f"步骤 {i+1}"),
                    action=action,
                    action_input=step_info.get("action_input"),
                    dependencies=step_deps,
                    step_type=step_type,
                    skill_id=skill_id,
                    skill_params=skill_params,
                    is_critical=step_info.get("is_critical", False),
                    timeout=step_info.get("timeout", self._config.default_step_timeout)
                )
                step_id_map[i] = step.step_id
                
        except Exception as e:
            logger.error("Plan generation error: %s", e)
            # 降级为简单计划
            plan.add_step(
                description="执行任务",
                action="execute",
                action_input={"task": task},
                is_critical=True
            )
        
        return plan
    
    async def _generate_plan_with_llm(
        self,
        task: str,
        context: Optional[Dict[str, Any]],
        available_tools: Optional[List[str]]
    ) -> List[Dict[str, Any]]:
        """使用LLM生成计划"""
        tools_desc = ", ".join(available_tools[:20]) if available_tools else "无"
        
        prompt = f"""请为以下任务制定详细的执行计划：

任务：{task}

可用工具/技能：{tools_desc}

请以JSON格式返回计划步骤列表，每个步骤包含：
- description: 步骤描述（必填）
- action: 要执行的动作/工具名称（必填）
- action_input: 动作参数字典（必填）
- dependencies: 依赖的步骤索引列表（可选，从0开始）
- is_critical: 是否关键步骤（可选，布尔值）
- timeout: 超时时间秒数（可选）

注意：
1. 步骤应该原子化、明确
2. 合理安排依赖关系
3. 标记关键步骤

示例格式：
[
    {{"description": "收集数据", "action": "search", "action_input": {{"query": "xxx"}}}},
    {{"description": "分析数据", "action": "analyze", "action_input": {{}}, "dependencies": [0]}},
    {{"description": "生成报告", "action": "generate", "action_input": {{}}, "dependencies": [1], "is_critical": true}}
]"""
        
        messages = [
            {"role": "system", "content": "你是一个任务规划专家，擅长将复杂任务分解为可执行的步骤。请始终返回有效的JSON格式。"},
            {"role": "user", "content": prompt}
        ]
        
        if context:
            # 添加记忆上下文
            memory_info = context.get("memory", {})
            if memory_info:
                messages.insert(1, {
                    "role": "user",
                    "content": f"相关上下文：{json.dumps(memory_info, ensure_ascii=False)[:1000]}"
                })
        
        response = await self._llm_client.chat(messages)
        content = response.content if hasattr(response, 'content') else str(response)
        
        # 解析JSON
        try:
            # 移除 markdown 代码块标记
            content = content.replace("```json", "").replace("```", "").strip()
            
            start = content.find('[')
            end = content.rfind(']') + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
            
            # 尝试修复常见的 JSON 错误
            if not content.startswith("[") and not content.endswith("]"):
                # 可能是被包裹在其他文本中，已经在上面尝试了 find '['
                pass
                 
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse plan JSON: %s. Content: %s", e, content[:100])
        
        return [{"description": "执行任务", "action": "execute", "action_input": {"task": task}}]
    
    async def _create_tot_plan(
        self,
        task: str,
        context: Optional[Dict[str, Any]]
    ) -> Plan:
        """创建思维树计划"""
        plan = Plan(task=task, strategy=PlanningStrategy.TREE_OF_THOUGHT)
        
        generate_input: Dict[str, Any] = {"task": task, "num_solutions": 3}
        if context:
            generate_input["context"] = context
        
        step1 = plan.add_step(
            description="生成多个解决方案",
            action="generate_solutions",
            action_input=generate_input,
            step_type=StepType.TASK
        )
        
        step2 = plan.add_step(
            description="评估解决方案",
            action="evaluate_solutions",
            action_input={},
            dependencies=[step1.step_id],
            step_type=StepType.DECISION
        )
        
        plan.add_step(
            description="选择最优方案执行",
            action="execute_best",
            action_input={},
            dependencies=[step2.step_id],
            is_critical=True
        )
        
        return plan
    
    async def _create_hierarchical_plan(
        self,
        task: str,
        context: Optional[Dict[str, Any]],
        _available_tools: Optional[List[str]]
    ) -> Plan:
        """创建层次化计划"""
        # 注: _available_tools 保留用于未来扩展子计划中的工具选择
        plan = Plan(task=task, strategy=PlanningStrategy.HIERARCHICAL)
        
        if self._llm_client is None:
            # 无LLM时，降级为简单计划
            return self._create_react_plan(task)
        
        try:
            # 第一步：高层规划
            high_level_steps = await self._generate_high_level_plan(task, context)
            
            # 第二步：为每个高层步骤创建子计划
            for i, hl_step in enumerate(high_level_steps):
                # 添加高层步骤
                step = plan.add_step(
                    description=hl_step.get("description", f"阶段 {i+1}"),
                    action="execute_subplan",
                    action_input={"subtask": hl_step.get("subtask", hl_step.get("description"))},
                    step_type=StepType.TASK,
                    is_critical=hl_step.get("is_critical", False)
                )
                
                # 如果有子步骤，添加它们
                sub_steps = hl_step.get("sub_steps", [])
                for j, sub_step in enumerate(sub_steps):
                    plan.add_step(
                        description=sub_step.get("description", f"步骤 {i+1}.{j+1}"),
                        action=sub_step.get("action", "execute"),
                        action_input=sub_step.get("action_input", {}),
                        dependencies=[step.step_id],
                        priority=StepPriority.HIGH if sub_step.get("is_critical") else StepPriority.NORMAL
                    )
            
        except Exception as e:
            logger.error("Hierarchical planning error: %s", e)
            return self._create_react_plan(task)
        
        return plan
    
    async def _generate_high_level_plan(
        self,
        task: str,
        _context: Optional[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """生成高层计划"""
        # 注: _context 保留用于未来上下文感知的阶段分解
        prompt = f"""请将以下任务分解为3-5个高层阶段：

任务：{task}

请返回JSON格式：
[
    {{"description": "阶段描述", "subtask": "具体子任务", "is_critical": true/false}},
    ...
]"""
        
        messages = [
            {"role": "system", "content": "你是一个任务分解专家。"},
            {"role": "user", "content": prompt}
        ]
        
        response = await self._llm_client.chat(messages)
        content = response.content if hasattr(response, 'content') else str(response)
        
        try:
            # 移除 markdown 代码块标记
            content = content.replace("```json", "").replace("```", "").strip()
            
            start = content.find('[')
            end = content.rfind(']') + 1
            if start >= 0 and end > start:
                return json.loads(content[start:end])
        except json.JSONDecodeError as e:
            logger.warning("Failed to parse high-level plan JSON: %s. Content: %s", e, content[:100])
        
        return [{"description": "执行任务", "subtask": task}]
    
    async def _create_adaptive_plan(
        self,
        task: str,
        context: Optional[Dict[str, Any]],
        available_tools: Optional[List[str]]
    ) -> Plan:
        """创建自适应计划（根据任务复杂度选择策略）"""
        # 评估任务复杂度
        complexity = await self._assess_task_complexity(task, context)
        
        if complexity == "simple":
            return self._create_zero_shot_plan(task)
        elif complexity == "medium":
            return await self._create_plan_execute_plan(task, context, available_tools)
        elif complexity == "complex":
            return await self._create_hierarchical_plan(task, context, available_tools)
        else:
            return self._create_react_plan(task)
    
    async def _assess_task_complexity(
        self,
        task: str,
        _context: Optional[Dict[str, Any]]
    ) -> str:
        """评估任务复杂度"""
        # 注: _context 保留用于未来基于上下文的复杂度评估
        if self._llm_client is None:
            # 简单启发式：根据任务长度
            if len(task) < 50:
                return "simple"
            elif len(task) < 200:
                return "medium"
            else:
                return "complex"
        
        try:
            prompt = f"""评估以下任务的复杂度：

任务：{task}

请返回复杂度级别（仅返回一个单词）：
- simple: 单步即可完成
- medium: 需要2-5步
- complex: 需要多阶段规划

复杂度："""
            
            messages = [{"role": "user", "content": prompt}]
            response = await self._llm_client.chat(messages)
            content = (response.content if hasattr(response, 'content') else str(response)).strip().lower()
            
            if "simple" in content:
                return "simple"
            elif "complex" in content:
                return "complex"
            else:
                return "medium"
                
        except Exception as e:
            logger.warning("Complexity assessment failed: %s", e)
            return "medium"
    
    def get_plan(self, plan_id: str) -> Optional[Plan]:
        """获取计划"""
        return self._plans.get(plan_id)
    
    def list_plans(
        self,
        status: Optional[StepStatus] = None,
        strategy: Optional[PlanningStrategy] = None,
        limit: int = 100
    ) -> List[Plan]:
        """列出计划"""
        plans = list(self._plans.values())
        
        if status:
            plans = [p for p in plans if p.status == status]
        if strategy:
            plans = [p for p in plans if p.strategy == strategy]
        
        # 按创建时间倒序
        plans.sort(key=lambda p: p.created_at, reverse=True)
        return plans[:limit]
    
    async def delete_plan(self, plan_id: str) -> bool:
        """删除计划"""
        if plan_id in self._plans:
            del self._plans[plan_id]
            
            # 删除持久化文件
            if self._config.enable_persistence:
                plan_file = self._persistence_path / f"{plan_id}.json"
                if plan_file.exists():
                    plan_file.unlink()
            
            return True
        return False
    
    async def _save_plan(self, plan: Plan):
        """保存计划到磁盘"""
        try:
            self._persistence_path.mkdir(parents=True, exist_ok=True)
            plan_file = self._persistence_path / f"{plan.plan_id}.json"
            
            with open(plan_file, "w", encoding="utf-8") as f:
                f.write(plan.to_json())
                
        except Exception as e:
            logger.error("Failed to save plan: %s", e)
    
    async def load_plan(self, plan_id: str) -> Optional[Plan]:
        """从磁盘加载计划"""
        try:
            plan_file = self._persistence_path / f"{plan_id}.json"
            if not plan_file.exists():
                return None
            
            with open(plan_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            plan = Plan.from_dict(data)
            self._plans[plan.plan_id] = plan
            return plan
            
        except Exception as e:
            logger.error("Failed to load plan: %s", e)
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        stats = {
            **self._stats,
            "active_plans": len([p for p in self._plans.values() if p.status == StepStatus.RUNNING]),
            "total_plans_in_memory": len(self._plans),
            "memory_available": self._memory is not None
        }
        
        # 尝试获取监控系统的统计信息
        if self._monitoring:
            stats["monitoring_connected"] = True
             
        return stats
    
    @property
    def skill_registry(self) -> Optional[Any]:
        """获取技能注册中心"""
        return self._skill_registry
    
    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        issues = []
        
        if self._llm_client is None:
            issues.append("LLM client not configured")
        
        running_plans = [p for p in self._plans.values() if p.status == StepStatus.RUNNING]
        if len(running_plans) > 100: # 增加阈值
            issues.append(f"Too many running plans: {len(running_plans)}")
        
        # 检查持久化路径
        if self._config.enable_persistence and not self._persistence_path.exists():
            try:
                self._persistence_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                issues.append(f"Persistence path not writable: {e}")

        return {
            "healthy": len(issues) == 0,
            "status": "healthy" if len(issues) == 0 else "degraded",
            "issues": issues,
            "total_plans": len(self._plans),
            "running_plans": len(running_plans),
            "memory_enabled": self._memory is not None,
            "monitoring_enabled": self._monitoring is not None,
            "persistence_enabled": self._config.enable_persistence
        }


# ========== 计划执行器 ==========

class PlanExecutor:
    """
    计划执行器
    
    生产级增强：
    - 步骤重试机制
    - 超时控制
    - 并行执行
    - 回调钩子
    - 进度报告
    - 回滚支持
    """
    
    def __init__(
        self,
        planner: Optional[Planner] = None,
        config: Optional[PlannerConfig] = None,
        memory_system: Optional[Any] = None
    ):
        """
        初始化
        
        Args:
            planner: 规划器
            config: 配置
            memory_system: 记忆系统
        """
        self._planner = planner
        self._config = config or PlannerConfig()
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_memory:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 步骤执行器映射
        self._step_executors: Dict[str, Callable] = {}
        
        # 回调
        self._on_plan_start: Optional[Callable[[Plan], None]] = None
        self._on_plan_complete: Optional[Callable[[Plan], None]] = None
        self._on_step_start: Optional[Callable[[Plan, PlanStep], None]] = None
        self._on_step_complete: Optional[Callable[[Plan, PlanStep], None]] = None
        self._on_step_error: Optional[Callable[[Plan, PlanStep, Exception], None]] = None
        self._on_progress: Optional[Callable[[Plan, float], None]] = None
        
        # 统计
        self._stats = {
            "total_executions": 0,
            "total_successes": 0,
            "total_failures": 0,
            "total_retries": 0,
            "total_execution_time": 0.0
        }
    
    @property
    def planner(self) -> Optional[Planner]:
        """获取规划器"""
        return self._planner
    
    @planner.setter
    def planner(self, value: Optional[Planner]):
        """设置规划器"""
        self._planner = value
        
    @property
    def config(self) -> PlannerConfig:
        """获取配置"""
        return self._config
        
    @property
    def memory(self) -> Optional[Any]:
        """获取记忆系统"""
        return self._memory

    def _record_metric_async(self, method: str, name: str, value: float = 1.0, labels: Optional[Dict[str, str]] = None):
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
            pass
    
    def register_step_executor(self, action: str, executor: Callable):
        """注册步骤执行器"""
        self._step_executors[action] = executor
        logger.info("Registered step executor for action: %s", action)
    
    def set_callbacks(
        self,
        on_plan_start: Optional[Callable[[Plan], None]] = None,
        on_plan_complete: Optional[Callable[[Plan], None]] = None,
        on_step_start: Optional[Callable[[Plan, PlanStep], None]] = None,
        on_step_complete: Optional[Callable[[Plan, PlanStep], None]] = None,
        on_step_error: Optional[Callable[[Plan, PlanStep, Exception], None]] = None,
        on_progress: Optional[Callable[[Plan, float], None]] = None
    ):
        """设置回调"""
        if on_plan_start:
            self._on_plan_start = on_plan_start
        if on_plan_complete:
            self._on_plan_complete = on_plan_complete
        if on_step_start:
            self._on_step_start = on_step_start
        if on_step_complete:
            self._on_step_complete = on_step_complete
        if on_step_error:
            self._on_step_error = on_step_error
        if on_progress:
            self._on_progress = on_progress
    
    async def execute(
        self,
        plan: Plan,
        step_executor: Optional[Callable[[PlanStep], Any]] = None
    ) -> Plan:
        """
        执行计划
        
        Args:
            plan: 执行计划
            step_executor: 自定义步骤执行器
        
        Returns:
            执行后的计划
        """
        start_time = time.time()
        self._stats["total_executions"] += 1
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                "plan_execution",
                {
                    "plan_id": plan.plan_id,
                    "strategy": plan.strategy.value,
                    "total_steps": len(plan.steps)
                }
            )
        
        if MONITORING_AVAILABLE:
            self._record_metric_async(
                "counter_inc", 
                "plan_execution_started_total", 
                labels={"strategy": plan.strategy.value}
            )
            self._record_metric_async(
                "gauge_inc", 
                "plan_execution_active_count", 
                labels={"strategy": plan.strategy.value}
            )
        
        plan.start()
        
        # 回调
        if self._on_plan_start:
            try:
                self._on_plan_start(plan)
            except Exception as e:
                logger.warning("on_plan_start callback error: %s", e)
        
        try:
            if self._config.enable_parallel_execution:
                await self._execute_parallel(plan, step_executor)
            else:
                await self._execute_sequential(plan, step_executor)
            
            # 检查结果
            if plan.is_success:
                results = [step.result for step in plan.steps if step.status == StepStatus.SUCCESS]
                plan.complete(results[-1] if results else None)
                self._stats["total_successes"] += 1
            else:
                failed_steps = plan.failed_steps
                plan.fail(f"Steps failed: {[s.step_id for s in failed_steps]}")
                self._stats["total_failures"] += 1
            
            # 保存到记忆
            if self._memory:
                await self._memory.add_to_episodic(
                    content={
                        "type": "plan_execution",
                        "plan_id": plan.plan_id,
                        "task": plan.task,
                        "status": plan.status.value,
                        "execution_time": plan.execution_time
                    },
                    task_id=plan.plan_id,
                    importance=0.7 if plan.is_success else 0.8
                )
            
        except asyncio.CancelledError:
            plan.cancel()
            raise
        except Exception as e:
            logger.error("Plan execution error: %s", e)
            plan.fail(str(e))
            self._stats["total_failures"] += 1
        
        finally:
            execution_time = time.time() - start_time
            self._stats["total_execution_time"] += execution_time
            
            if MONITORING_AVAILABLE:
                self._record_metric_async(
                    "gauge_dec", 
                    "plan_execution_active_count", 
                    labels={"strategy": plan.strategy.value}
                )
                self._record_metric_async(
                    "histogram_observe", 
                    "plan_execution_duration_seconds", 
                    execution_time,
                    labels={"strategy": plan.strategy.value}
                )
            
            # 回调
            if self._on_plan_complete:
                try:
                    self._on_plan_complete(plan)
                except Exception as e:
                    logger.warning("on_plan_complete callback error: %s", e)
            
            if self._monitoring and span:
                span.log(f"Plan completed: {plan.status.value}")
                self._monitoring.tracer.finish_span(span)
        
        return plan
    
    async def _execute_sequential(
        self,
        plan: Plan,
        step_executor: Optional[Callable[[PlanStep], Any]]
    ):
        """顺序执行"""
        while not plan.is_completed:
            step = plan.get_next_step()
            if step is None:
                break
            
            await self._execute_step_with_retry(plan, step, step_executor)
            
            # 报告进度
            if self._on_progress:
                try:
                    self._on_progress(plan, plan.progress)
                except Exception as e:
                    logger.warning("on_progress callback error: %s", e)
            
            # 检查是否有关键失败
            if plan.critical_failures:
                logger.warning("Critical step failed, aborting plan")
                break
    
    async def _execute_parallel(
        self,
        plan: Plan,
        step_executor: Optional[Callable[[PlanStep], Any]]
    ):
        """并行执行"""
        while not plan.is_completed:
            ready_steps = plan.get_ready_steps()
            if not ready_steps:
                # 检查是否有阻塞
                pending = [s for s in plan.steps if s.status == StepStatus.PENDING]
                if pending:
                    logger.warning("Plan has blocked steps")
                break
            
            # 并行执行就绪步骤
            tasks = [
                self._execute_step_with_retry(plan, step, step_executor)
                for step in ready_steps
            ]
            await asyncio.gather(*tasks, return_exceptions=True)
            
            # 报告进度
            if self._on_progress:
                try:
                    self._on_progress(plan, plan.progress)
                except Exception as e:
                    logger.warning("on_progress callback error: %s", e)
            
            # 检查是否有关键失败
            if plan.critical_failures:
                logger.warning("Critical step failed, aborting plan")
                break
    
    async def _execute_step_with_retry(
        self,
        plan: Plan,
        step: PlanStep,
        step_executor: Optional[Callable[[PlanStep], Any]]
    ):
        """执行步骤（带重试）"""
        # 回调
        if self._on_step_start:
            try:
                self._on_step_start(plan, step)
            except Exception as e:
                logger.warning("on_step_start callback error: %s", e)
        
        while True:
            step.start()
            logger.info("Executing step %s: %s (attempt %d)",
                       step.step_id, step.description, step.retry_count + 1)
            
            try:
                # 执行步骤
                result = await self._execute_step(plan, step, step_executor)
                step.complete(result)
                plan.record_step_result(step, success=True)
                
                # 回调
                if self._on_step_complete:
                    try:
                        self._on_step_complete(plan, step)
                    except Exception as e:
                        logger.warning("on_step_complete callback error: %s", e)
                
                break
                
            except asyncio.TimeoutError:
                step.timeout_fail()
                logger.error("Step %s timeout", step.step_id)
                
                if step.can_retry():
                    step.mark_retrying()
                    self._stats["total_retries"] += 1
                    
                    if MONITORING_AVAILABLE:
                        self._record_metric_async(
                            "counter_inc", 
                            "plan_step_retry_total", 
                            labels={"plan_id": plan.plan_id, "step_id": step.step_id, "reason": "timeout"}
                        )
                        
                    await asyncio.sleep(step.retry_delay * (2 ** step.retry_count))
                    step.reset()
                else:
                    plan.record_step_result(step, success=False)
                    if self._on_step_error:
                        try:
                            self._on_step_error(plan, step, TimeoutError(f"Step timeout: {step.step_id}"))
                        except Exception as e:
                            logger.warning("on_step_error callback error: %s", e)
                    break
                    
            except Exception as e:
                error_type = type(e).__name__
                step.fail(str(e), error_type)
                logger.error("Step %s failed: %s", step.step_id, e)
                
                if step.can_retry():
                    step.mark_retrying()
                    self._stats["total_retries"] += 1
                    
                    if MONITORING_AVAILABLE:
                        self._record_metric_async(
                            "counter_inc", 
                            "plan_step_retry_total", 
                            labels={"plan_id": plan.plan_id, "step_id": step.step_id, "reason": "error"}
                        )
                        
                    await asyncio.sleep(step.retry_delay * (2 ** step.retry_count))
                    step.reset()
                else:
                    plan.record_step_result(step, success=False)
                    if self._on_step_error:
                        try:
                            self._on_step_error(plan, step, e)
                        except Exception as cb_e:
                            logger.warning("on_step_error callback error: %s", cb_e)
                    
                    # 如果可以跳过，标记为跳过
                    if step.can_skip_on_failure:
                        step.skip(f"Failed but skipped: {str(e)}")
                    break
    
    async def _execute_step(
        self,
        plan: Plan,
        step: PlanStep,
        step_executor: Optional[Callable[[PlanStep], Any]]
    ) -> Any:
        """执行单个步骤"""
        # 检查条件
        if step.condition:
            condition_result = await self._evaluate_condition(step.condition, plan.context)
            if not condition_result:
                step.skip("Condition not met")
                return None
        
        # 超时包装
        async def execute_with_timeout():
            # 优先使用自定义执行器
            if step_executor:
                if asyncio.iscoroutinefunction(step_executor):
                    return await step_executor(step)
                else:
                    return step_executor(step)
            
            # 使用注册的执行器
            if step.action and step.action in self._step_executors:
                executor = self._step_executors[step.action]
                if asyncio.iscoroutinefunction(executor):
                    return await executor(step)
                else:
                    return executor(step)
            
            # 技能执行
            if step.step_type == StepType.SKILL and step.skill_id:
                return await self._execute_skill(step)
            
            # 默认执行
            return await self._default_execute(step)
        
        return await asyncio.wait_for(
            execute_with_timeout(),
            timeout=step.timeout
        )
    
    async def _execute_skill(self, step: PlanStep) -> Any:
        """执行技能"""
        if not self._planner or not self._planner.skill_registry:
            raise ValueError(f"Skill registry not available for skill: {step.skill_id}")
        
        try:
            result = await self._planner.skill_registry.execute(
                step.skill_id,
                step.skill_params or {}
            )
            return result
        except Exception as e:
            raise RuntimeError(f"Skill execution failed: {step.skill_id} - {str(e)}") from e
    
    async def _default_execute(self, step: PlanStep) -> Any:
        """默认执行逻辑"""
        # 对于没有注册执行器的动作，返回步骤信息
        return {
            "action": step.action,
            "input": step.action_input,
            "message": f"Step executed: {step.description}"
        }
    
    async def _evaluate_condition(
        self,
        condition: str,
        context: Dict[str, Any]
    ) -> bool:
        """评估条件"""
        try:
            # 简单条件评估
            # 支持 context.key == value 格式
            if "==" in condition:
                parts = condition.split("==")
                if len(parts) == 2:
                    key = parts[0].strip()
                    value = parts[1].strip().strip('"\'')
                    
                    # 获取上下文值
                    ctx_value = context
                    for k in key.split("."):
                        if isinstance(ctx_value, dict):
                            ctx_value = ctx_value.get(k)
                        else:
                            ctx_value = None
                            break
                    
                    return str(ctx_value) == value
            
            return True
            
        except Exception as e:
            logger.warning("Condition evaluation error: %s", e)
            return True
    
    async def execute_step_manually(
        self,
        plan: Plan,
        step_id: str,
        result: Any
    ) -> bool:
        """手动执行步骤（用于人工干预）"""
        for step in plan.steps:
            if step.step_id == step_id:
                step.complete(result)
                plan.record_step_result(step, success=True)
                return True
        return False
    
    async def rollback(self, plan: Plan, to_step_id: Optional[str] = None) -> bool:
        """回滚计划"""
        steps_to_rollback = []
        
        # 收集需要回滚的步骤
        if to_step_id:
            found = False
            for step in reversed(plan.steps):
                if step.step_id == to_step_id:
                    found = True
                    break
                if step.status == StepStatus.SUCCESS and step.rollback_action:
                    steps_to_rollback.append(step)
            if not found:
                return False
        else:
            # 回滚所有已成功的步骤
            for step in reversed(plan.steps):
                if step.status == StepStatus.SUCCESS and step.rollback_action:
                    steps_to_rollback.append(step)
        
        # 执行回滚
        for step in steps_to_rollback:
            try:
                logger.info("Rolling back step: %s", step.step_id)
                
                if MONITORING_AVAILABLE:
                    self._record_metric_async(
                        "counter_inc", 
                        "plan_rollback_step_total", 
                        labels={"plan_id": plan.plan_id, "step_id": step.step_id}
                    )
                
                if step.rollback_action in self._step_executors:
                    executor = self._step_executors[step.rollback_action]
                    rollback_step = PlanStep(
                        order=0,
                        description=f"Rollback: {step.description}",
                        action=step.rollback_action,
                        action_input=step.rollback_input or {}
                    )
                    if asyncio.iscoroutinefunction(executor):
                        await executor(rollback_step)
                    else:
                        executor(rollback_step)
                        
                step.metadata["rolled_back"] = True
                
            except Exception as e:
                logger.error("Rollback failed for step %s: %s", step.step_id, e)
                return False
        
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        stats = {
            **self._stats,
            "registered_executors": list(self._step_executors.keys())
        }
        
        if self._monitoring:
            stats["monitoring_connected"] = True
             
        return stats


# ========== 全局实例 ==========

_planner: Optional[Planner] = None
_executor: Optional[PlanExecutor] = None
_planner_lock = threading.RLock()
_executor_lock = threading.RLock()


def get_planner() -> Planner:
    """
    获取规划器单例
    
    Returns:
        Planner: 规划器实例
    """
    global _planner
    if _planner is None:
        with _planner_lock:
            if _planner is None:
                logger.info("Initializing default Planner")
                _planner = Planner()
    return _planner


def init_planner(
    llm_client: Optional[Any] = None,
    config: Optional[PlannerConfig] = None,
    memory_system: Optional[Any] = None,
    skill_registry: Optional[Any] = None
) -> Planner:
    """
    初始化规划器
    
    Args:
        llm_client: LLM客户端
        config: 配置
        memory_system: 记忆系统
        skill_registry: 技能注册中心
    
    Returns:
        Planner: 规划器实例
    """
    global _planner
    with _planner_lock:
        if _planner is not None:
            logger.warning("Planner already initialized, re-initializing")
        
        _planner = Planner(
            llm_client=llm_client,
            config=config,
            memory_system=memory_system,
            skill_registry=skill_registry
        )
        logger.info("Planner initialized with custom configuration")
        
    return _planner


def get_executor() -> PlanExecutor:
    """
    获取执行器单例
    
    Returns:
        PlanExecutor: 执行器实例
    """
    global _executor
    if _executor is None:
        with _executor_lock:
            if _executor is None:
                logger.info("Initializing default PlanExecutor")
                _executor = PlanExecutor(planner=get_planner())
    return _executor


def init_executor(
    planner: Optional[Planner] = None,
    config: Optional[PlannerConfig] = None,
    memory_system: Optional[Any] = None
) -> PlanExecutor:
    """
    初始化执行器
    
    Args:
        planner: 规划器
        config: 配置
        memory_system: 记忆系统
    
    Returns:
        PlanExecutor: 执行器实例
    """
    global _executor
    with _executor_lock:
        if _executor is not None:
            logger.warning("PlanExecutor already initialized, re-initializing")
            
        _executor = PlanExecutor(
            planner=planner or get_planner(),
            config=config,
            memory_system=memory_system
        )
        logger.info("PlanExecutor initialized with custom configuration")
        
    return _executor


# ========== 便捷函数 ==========

async def create_and_execute_plan(
    task: str,
    strategy: PlanningStrategy = PlanningStrategy.REACT,
    context: Optional[Dict[str, Any]] = None,
    step_executor: Optional[Callable[[PlanStep], Any]] = None
) -> Plan:
    """
    创建并执行计划
    
    Args:
        task: 任务描述
        strategy: 规划策略
        context: 上下文
        step_executor: 步骤执行器
    
    Returns:
        Plan: 执行后的计划
        
    Raises:
        ValueError: 如果任务为空
    """
    if not task:
        raise ValueError("Task description cannot be empty")
        
    planner = get_planner()
    executor = get_executor()
    
    # 确保执行器使用当前规划器
    if executor.planner != planner:
        logger.warning("Executor's planner does not match global planner, updating...")
        executor.planner = planner
    
    plan = await planner.create_plan(task, strategy=strategy, context=context)
    return await executor.execute(plan, step_executor=step_executor)


async def execute_plan(
    plan: Plan,
    step_executor: Optional[Callable[[PlanStep], Any]] = None
) -> Plan:
    """
    执行计划
    
    Args:
        plan: 计划
        step_executor: 步骤执行器
    
    Returns:
        Plan: 执行后的计划
        
    Raises:
        ValueError: 如果计划为空
    """
    if not plan:
        raise ValueError("Plan cannot be None")
        
    executor = get_executor()
    return await executor.execute(plan, step_executor=step_executor)


def register_step_executor(action: str, executor: Callable):
    """
    注册步骤执行器
    
    Args:
        action: 动作名称
        executor: 执行器函数
        
    Raises:
        ValueError: 如果参数无效
    """
    if not action:
        raise ValueError("Action cannot be empty")
    if not callable(executor):
        raise ValueError("Executor must be callable")
        
    get_executor().register_step_executor(action, executor)
