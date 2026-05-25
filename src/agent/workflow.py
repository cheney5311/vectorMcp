"""
工作流引擎

实现设计文档中的工作流能力：
1. 工作流定义 (YAML/JSON)
2. 触发器 (Webhook/Schedule/Event)
3. 步骤执行 (Skill/Agent/Condition/Approval)
4. 状态管理
5. 人机协作集成
6. 监控与追踪
7. 持久化支持
8. 重试与容错
"""

import asyncio
import json
import logging
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional

import yaml

# 监控集成
try:
    from common.monitoring import MonitoringManager, get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False
    MonitoringManager = None  # type: ignore

# 人机协作集成
try:
    from agent.human_loop import HumanInTheLoop, Priority, get_human_loop
    HUMAN_LOOP_AVAILABLE = True
except ImportError:
    HUMAN_LOOP_AVAILABLE = False
    HumanInTheLoop = None  # type: ignore
    Priority = None  # type: ignore

# 记忆系统集成
try:
    from agent.memory import MemorySystem, MemoryType, get_memory_system
    MEMORY_AVAILABLE = True
except ImportError:
    MEMORY_AVAILABLE = False
    MemorySystem = None  # type: ignore

logger = logging.getLogger(__name__)


# ========== 配置类 ==========

@dataclass
class WorkflowConfig:
    """工作流引擎配置"""
    # 执行配置
    default_timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_exponential_base: float = 2.0
    max_concurrent_executions: int = 100
    max_concurrent_steps: int = 10
    
    # 持久化配置
    enable_persistence: bool = False
    persistence_path: str = "./data/workflows"
    auto_save_interval: float = 30.0
    
    # 监控配置
    enable_monitoring: bool = True
    metrics_prefix: str = "workflow"
    
    # 人机协作配置
    enable_human_loop: bool = True
    default_approval_timeout: float = 3600.0
    auto_approve_in_dev: bool = False
    
    # 记忆系统配置
    enable_memory: bool = True
    save_execution_to_memory: bool = True
    
    # 调度配置
    enable_scheduler: bool = False
    scheduler_check_interval: float = 60.0
    
    # 事件配置
    enable_events: bool = True
    event_queue_size: int = 1000


# ========== 工作流状态 ==========

class WorkflowStatus(str, Enum):
    """工作流状态"""
    PENDING = "pending"          # 等待执行
    RUNNING = "running"          # 执行中
    WAITING = "waiting"          # 等待（人工审批等）
    COMPLETED = "completed"      # 完成
    FAILED = "failed"            # 失败
    CANCELLED = "cancelled"      # 取消
    PAUSED = "paused"            # 暂停
    TIMEOUT = "timeout"          # 超时
    RETRYING = "retrying"        # 重试中


class StepType(str, Enum):
    """步骤类型"""
    SKILL = "skill"              # 技能调用
    AGENT = "agent"              # 智能体调用
    CONDITION = "condition"      # 条件分支
    PARALLEL = "parallel"        # 并行执行
    LOOP = "loop"                # 循环
    APPROVAL = "approval"        # 人工审批
    WEBHOOK = "webhook"          # Webhook 调用
    DELAY = "delay"              # 延迟
    SCRIPT = "script"            # 脚本执行
    SUB_WORKFLOW = "sub_workflow"  # 子工作流
    TRANSFORM = "transform"      # 数据转换
    NOTIFICATION = "notification"  # 通知
    CHECKPOINT = "checkpoint"    # 检查点


class TriggerType(str, Enum):
    """触发器类型"""
    MANUAL = "manual"            # 手动触发
    WEBHOOK = "webhook"          # Webhook 触发
    SCHEDULE = "schedule"        # 定时触发
    EVENT = "event"              # 事件触发
    CRON = "cron"                # Cron 表达式触发
    INTERVAL = "interval"        # 固定间隔触发
    DEPENDENCY = "dependency"    # 依赖触发（另一个工作流完成时）


class StepPriority(str, Enum):
    """步骤优先级"""
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class NotificationType(str, Enum):
    """通知类型"""
    EMAIL = "email"
    WEBHOOK = "webhook"
    SLACK = "slack"
    DINGTALK = "dingtalk"
    SMS = "sms"


# ========== 数据模型 ==========

@dataclass
class WorkflowTrigger:
    """工作流触发器"""
    trigger_id: str = ""
    type: TriggerType = TriggerType.MANUAL
    config: dict = field(default_factory=dict)
    enabled: bool = True
    
    # 调度配置
    cron_expression: str = ""  # Cron 表达式
    interval_seconds: int = 0  # 间隔秒数
    next_run: Optional[datetime] = None
    last_run: Optional[datetime] = None
    
    # 依赖配置
    depends_on_workflow: str = ""  # 依赖的工作流ID
    depends_on_status: WorkflowStatus = WorkflowStatus.COMPLETED
    
    def __post_init__(self):
        if not self.trigger_id:
            self.trigger_id = str(uuid.uuid4())[:8]


@dataclass
class WorkflowStep:
    """工作流步骤"""
    step_id: str
    type: StepType
    name: str = ""
    description: str = ""
    config: dict = field(default_factory=dict)
    input_mapping: dict = field(default_factory=dict)
    output_mapping: dict = field(default_factory=dict)
    on_error: str = "fail"  # fail, skip, retry, fallback
    retry_count: int = 0
    retry_delay: float = 1.0
    timeout: float = 60.0
    conditions: list[dict] = field(default_factory=list)  # 条件分支
    
    # 增强配置
    priority: StepPriority = StepPriority.NORMAL
    requires_approval: bool = False
    approval_config: dict = field(default_factory=dict)
    fallback_step: str = ""  # 降级步骤ID
    depends_on: list[str] = field(default_factory=list)  # 依赖的步骤ID
    tags: list[str] = field(default_factory=list)
    
    # 执行统计
    total_executions: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    avg_duration: float = 0.0


@dataclass
class WorkflowDefinition:
    """工作流定义"""
    workflow_id: str
    name: str
    version: str = "1.0"
    description: str = ""
    triggers: list[WorkflowTrigger] = field(default_factory=list)
    steps: list[WorkflowStep] = field(default_factory=list)
    variables: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    
    # 增强配置
    tags: list[str] = field(default_factory=list)
    category: str = ""
    enabled: bool = True
    max_concurrent_executions: int = 10
    timeout: float = 3600.0  # 整体超时
    
    # 回调配置
    on_start: Optional[str] = None  # Webhook URL
    on_complete: Optional[str] = None
    on_error: Optional[str] = None
    
    # 统计
    total_executions: int = 0
    successful_executions: int = 0
    failed_executions: int = 0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)

    @classmethod
    def from_yaml(cls, yaml_content: str) -> "WorkflowDefinition":
        """从 YAML 解析"""
        data = yaml.safe_load(yaml_content)
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict) -> "WorkflowDefinition":
        """从字典创建"""
        workflow = data.get("workflow", data)

        triggers = [
            WorkflowTrigger(
                trigger_id=t.get("id", ""),
                type=TriggerType(t.get("type", "manual")),
                config=t,
                enabled=t.get("enabled", True),
                cron_expression=t.get("cron", ""),
                interval_seconds=t.get("interval", 0),
                depends_on_workflow=t.get("depends_on", "")
            )
            for t in workflow.get("triggers", [])
        ]

        steps = [
            WorkflowStep(
                step_id=s.get("id", f"step_{i}"),
                type=StepType(s.get("type", "skill") if "type" in s else (
                    "skill" if "skill" in s else "agent"
                )),
                name=s.get("name", s.get("id", f"step_{i}")),
                description=s.get("description", ""),
                config=s,
                input_mapping=s.get("input", {}),
                output_mapping=s.get("output", {}),
                on_error=s.get("on_error", "fail"),
                retry_count=s.get("retry", 0),
                retry_delay=s.get("retry_delay", 1.0),
                timeout=s.get("timeout", 60.0),
                conditions=s.get("conditions", []),
                priority=StepPriority(s.get("priority", "normal")),
                requires_approval=s.get("requires_approval", False),
                approval_config=s.get("approval", {}),
                fallback_step=s.get("fallback", ""),
                depends_on=s.get("depends_on", []),
                tags=s.get("tags", [])
            )
            for i, s in enumerate(workflow.get("steps", []))
        ]

        return cls(
            workflow_id=workflow.get("id", str(uuid.uuid4())),
            name=workflow.get("name", "Unnamed Workflow"),
            version=workflow.get("version", "1.0"),
            description=workflow.get("description", ""),
            triggers=triggers,
            steps=steps,
            variables=workflow.get("variables", {}),
            metadata=workflow.get("metadata", {}),
            tags=workflow.get("tags", []),
            category=workflow.get("category", ""),
            enabled=workflow.get("enabled", True),
            max_concurrent_executions=workflow.get("max_concurrent", 10),
            timeout=workflow.get("timeout", 3600.0),
            on_start=workflow.get("on_start"),
            on_complete=workflow.get("on_complete"),
            on_error=workflow.get("on_error")
        )
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "triggers": [
                {
                    "trigger_id": t.trigger_id,
                    "type": t.type.value,
                    "config": t.config,
                    "enabled": t.enabled,
                    "cron": t.cron_expression,
                    "interval": t.interval_seconds
                }
                for t in self.triggers
            ],
            "steps": [
                {
                    "step_id": s.step_id,
                    "type": s.type.value,
                    "name": s.name,
                    "config": s.config,
                    "timeout": s.timeout,
                    "retry_count": s.retry_count,
                    "on_error": s.on_error
                }
                for s in self.steps
            ],
            "variables": self.variables,
            "metadata": self.metadata,
            "tags": self.tags,
            "category": self.category,
            "enabled": self.enabled,
            "statistics": {
                "total_executions": self.total_executions,
                "successful_executions": self.successful_executions,
                "failed_executions": self.failed_executions,
                "success_rate": self.successful_executions / self.total_executions if self.total_executions > 0 else 0
            },
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }


@dataclass
class StepExecution:
    """步骤执行记录"""
    step_id: str
    execution_id: str = ""
    status: WorkflowStatus = WorkflowStatus.PENDING
    input_data: dict = field(default_factory=dict)
    output_data: dict = field(default_factory=dict)
    error: Optional[str] = None
    error_type: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    retries: int = 0
    
    # 追踪
    trace_id: str = ""
    span_id: str = ""
    
    # 审批
    approval_id: Optional[str] = None
    approved_by: Optional[str] = None
    
    @property
    def duration(self) -> float:
        """执行时长（秒）"""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        elif self.start_time:
            return (datetime.now() - self.start_time).total_seconds()
        return 0.0
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "step_id": self.step_id,
            "execution_id": self.execution_id,
            "status": self.status.value,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "error": self.error,
            "error_type": self.error_type,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration": self.duration,
            "retries": self.retries,
            "trace_id": self.trace_id,
            "approval_id": self.approval_id,
            "approved_by": self.approved_by
        }


@dataclass
class WorkflowExecution:
    """工作流执行实例"""
    execution_id: str
    workflow_id: str
    workflow_version: str = ""
    status: WorkflowStatus = WorkflowStatus.PENDING
    trigger_type: TriggerType = TriggerType.MANUAL
    trigger_data: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    step_executions: dict[str, StepExecution] = field(default_factory=dict)
    current_step: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    error: Optional[str] = None
    error_step: Optional[str] = None
    
    # 追踪
    trace_id: str = ""
    parent_execution_id: Optional[str] = None  # 父工作流执行ID
    
    # 回调
    on_complete_callback: Optional[Callable] = None
    on_error_callback: Optional[Callable] = None
    
    # 元数据
    user_id: Optional[str] = None
    tenant_id: str = "default"
    priority: StepPriority = StepPriority.NORMAL
    tags: list[str] = field(default_factory=list)

    @property
    def execution_time(self) -> float:
        """执行时间"""
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time).total_seconds()
        elif self.start_time:
            return (datetime.now() - self.start_time).total_seconds()
        return 0.0
    
    @property
    def progress(self) -> float:
        """执行进度 (0-1)"""
        if not self.step_executions:
            return 0.0
        completed = sum(
            1 for s in self.step_executions.values()
            if s.status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED)
        )
        return completed / len(self.step_executions) if self.step_executions else 0.0
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "execution_id": self.execution_id,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "status": self.status.value,
            "trigger_type": self.trigger_type.value,
            "trigger_data": self.trigger_data,
            "current_step": self.current_step,
            "progress": self.progress,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "execution_time": self.execution_time,
            "error": self.error,
            "error_step": self.error_step,
            "trace_id": self.trace_id,
            "user_id": self.user_id,
            "tenant_id": self.tenant_id,
            "priority": self.priority.value,
            "tags": self.tags,
            "step_executions": {
                k: v.to_dict() for k, v in self.step_executions.items()
            }
        }


# ========== 表达式求值 ==========

class ExpressionEvaluator:
    """表达式求值器"""

    def __init__(self, context: dict):
        self.context = context

    def evaluate(self, expression: str) -> Any:
        """求值表达式"""
        if not isinstance(expression, str):
            return expression

        # 处理模板表达式 {{ expr }}
        pattern = r'\{\{\s*(.+?)\s*\}\}'
        matches = re.findall(pattern, expression)

        if not matches:
            return expression

        result = expression
        for match in matches:
            value = self._resolve_path(match)
            if result == f"{{{{ {match} }}}}":
                return value
            result = result.replace(f"{{{{ {match} }}}}", str(value))

        return result

    def _resolve_path(self, path: str) -> Any:
        """解析路径表达式"""
        parts = path.strip().split(".")
        value = self.context

        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None

            if value is None:
                return None

        return value

    def evaluate_condition(self, condition: str) -> bool:
        """求值条件表达式"""
        # 简单的条件求值
        evaluated = self.evaluate(condition)

        if isinstance(evaluated, bool):
            return evaluated

        if isinstance(evaluated, str):
            # 支持简单比较
            for op in ["==", "!=", ">=", "<=", ">", "<"]:
                if op in evaluated:
                    left, right = evaluated.split(op)
                    left = left.strip().strip("'\"")
                    right = right.strip().strip("'\"")
                    return eval(f"'{left}' {op} '{right}'")  # pylint: disable=eval-used

        return bool(evaluated)


# ========== 步骤执行器 ==========

class StepExecutor:
    """
    步骤执行器
    
    支持多种步骤类型的执行，集成监控和人机协作
    """

    def __init__(
        self,
        config: Optional[WorkflowConfig] = None,
        monitoring: Optional["MonitoringManager"] = None,
        human_loop: Optional["HumanInTheLoop"] = None
    ):
        self._config = config or WorkflowConfig()
        self._monitoring = monitoring
        self._human_loop = human_loop
        
        # 自定义执行器
        self._skill_executor: Optional[Callable] = None
        self._agent_executor: Optional[Callable] = None
        self._approval_handler: Optional[Callable] = None
        self._notification_handler: Optional[Callable] = None
        self._script_executor: Optional[Callable] = None
        
        # 子工作流引擎引用（稍后注入）
        self._workflow_engine: Optional["WorkflowEngine"] = None
        
        # 统计
        self._total_executions = 0
        self._successful_executions = 0
        self._failed_executions = 0

    def set_workflow_engine(self, engine: "WorkflowEngine"):
        """设置工作流引擎（用于子工作流）"""
        self._workflow_engine = engine

    def set_skill_executor(self, executor: Callable):
        """设置技能执行器"""
        self._skill_executor = executor

    def set_agent_executor(self, executor: Callable):
        """设置智能体执行器"""
        self._agent_executor = executor

    def set_approval_handler(self, handler: Callable):
        """设置审批处理器"""
        self._approval_handler = handler
    
    def set_notification_handler(self, handler: Callable):
        """设置通知处理器"""
        self._notification_handler = handler
    
    def set_script_executor(self, executor: Callable):
        """设置脚本执行器"""
        self._script_executor = executor

    async def execute(
        self,
        step: WorkflowStep,
        context: dict,
        evaluator: ExpressionEvaluator,
        execution: Optional[WorkflowExecution] = None
    ) -> dict:
        """执行步骤"""
        self._total_executions += 1
        start_time = time.time()
        
        # 开始追踪
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"workflow.step.{step.type.value}")
        
        try:
            # 解析输入
            input_data = {}
            for key, expr in step.input_mapping.items():
                input_data[key] = evaluator.evaluate(expr)
            
            # 检查是否需要审批
            if step.requires_approval and self._human_loop:
                approved = await self._request_step_approval(step, input_data, context)
                if not approved:
                    return {"error": "Step approval rejected", "approved": False}

            # 根据步骤类型执行
            result = await self._execute_by_type(step, input_data, context, evaluator, execution)
            
            self._successful_executions += 1
            
            # 监控
            if self._monitoring:
                duration = time.time() - start_time
                await self._monitoring.metrics.counter_inc(
                    f"{self._config.metrics_prefix}_step_executions_total",
                    labels={"step_type": step.type.value, "status": "success"}
                )
                await self._monitoring.metrics.histogram_observe(
                    f"{self._config.metrics_prefix}_step_duration_seconds",
                    duration,
                    labels={"step_type": step.type.value}
                )
            
            return result
            
        except Exception as e:
            self._failed_executions += 1
            logger.error("Step execution failed: %s - %s", step.step_id, e)
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    f"{self._config.metrics_prefix}_step_executions_total",
                    labels={"step_type": step.type.value, "status": "failure"}
                )
            
            raise
        
        finally:
            if span and self._monitoring:
                await self._monitoring.tracer.finish_span(span)
    
    async def _execute_by_type(
        self,
        step: WorkflowStep,
        input_data: dict,
        context: dict,
        evaluator: ExpressionEvaluator,
        execution: Optional[WorkflowExecution]
    ) -> dict:
        """根据类型执行步骤"""
        if step.type == StepType.SKILL:
            return await self._execute_skill(step, input_data)
        elif step.type == StepType.AGENT:
            return await self._execute_agent(step, input_data)
        elif step.type == StepType.CONDITION:
            return await self._execute_condition(step, context, evaluator)
        elif step.type == StepType.APPROVAL:
            return await self._execute_approval(step, input_data, context)
        elif step.type == StepType.WEBHOOK:
            return await self._execute_webhook(step, input_data)
        elif step.type == StepType.DELAY:
            return await self._execute_delay(step)
        elif step.type == StepType.PARALLEL:
            return await self._execute_parallel(step, context, evaluator, execution)
        elif step.type == StepType.LOOP:
            return await self._execute_loop(step, context, evaluator, execution)
        elif step.type == StepType.SCRIPT:
            return await self._execute_script(step, input_data, context)
        elif step.type == StepType.SUB_WORKFLOW:
            return await self._execute_sub_workflow(step, input_data, execution)
        elif step.type == StepType.TRANSFORM:
            return await self._execute_transform(step, input_data, evaluator)
        elif step.type == StepType.NOTIFICATION:
            return await self._execute_notification(step, input_data, context)
        elif step.type == StepType.CHECKPOINT:
            return await self._execute_checkpoint(step, context, execution)
        else:
            raise ValueError(f"Unknown step type: {step.type}")
    
    async def _request_step_approval(
        self,
        step: WorkflowStep,
        input_data: dict,
        context: dict
    ) -> bool:
        """请求步骤审批"""
        if not self._human_loop:
            if self._config.auto_approve_in_dev:
                logger.warning("Auto-approving step %s (dev mode)", step.step_id)
                return True
            return False
        
        approval_config = step.approval_config
        result = await self._human_loop.request_approval(
            operation=f"Execute step: {step.name or step.step_id}",
            details={
                "step_id": step.step_id,
                "step_type": step.type.value,
                "input_data": input_data,
                "context_keys": list(context.keys())
            },
            approvers=approval_config.get("approvers"),
            timeout=approval_config.get("timeout", self._config.default_approval_timeout),
            category="workflow_step"
        )
        
        return result.get("approved", False)

    async def _execute_skill(self, step: WorkflowStep, input_data: dict) -> dict:
        """执行技能"""
        skill_id = step.config.get("skill")
        if not skill_id:
            raise ValueError("Skill step requires 'skill' config")

        if self._skill_executor:
            result = await self._skill_executor(skill_id, input_data)
            return {"result": result}

        # 使用技能注册中心
        try:
            from skills.registry_production import get_skill_registry
            registry = get_skill_registry()
            execution = await registry.execute(skill_id, input_data)
            
            if execution.status == "success":
                return {"result": execution.output_data, "execution_id": execution.execution_id}
            else:
                return {"error": execution.error_message, "execution_id": execution.execution_id}
        except ImportError:
            try:
                from skills import get_skill_registry
                registry = get_skill_registry()
                result = await registry.execute(skill_id, input_data)
                return {"result": result}
            except ImportError:
                return {"result": None, "error": "Skills module not available"}

    async def _execute_agent(self, step: WorkflowStep, input_data: dict) -> dict:
        """执行智能体"""
        if self._agent_executor:
            result = await self._agent_executor(input_data)
            return {"result": result}

        # 使用 AgentCore
        try:
            from agent.core import AgentCore, AgentConfig

            message = input_data.get("message", "")
            system = input_data.get("system", "")

            config = AgentConfig(
                max_iterations=step.config.get("max_iterations", 10),
                system_prompt=system or ""
            )
            agent = AgentCore(config=config)

            result = await agent.run(message)
            return {"result": result}
        except ImportError:
            return {"result": None, "error": "Agent module not available"}

    async def _execute_condition(
        self,
        step: WorkflowStep,
        context: dict,
        evaluator: ExpressionEvaluator
    ) -> dict:
        """执行条件分支"""
        for cond in step.conditions:
            if "if" in cond:
                if evaluator.evaluate_condition(cond["if"]):
                    return {"goto": cond.get("goto"), "condition_met": cond["if"]}
            elif "else" in cond:
                return {"goto": cond.get("goto"), "condition_met": "else"}

        return {"goto": None, "condition_met": None}

    async def _execute_approval(
        self,
        step: WorkflowStep,
        input_data: dict,
        context: dict
    ) -> dict:
        """执行审批"""
        # 使用 HumanInTheLoop
        if self._human_loop:
            result = await self._human_loop.request_approval(
                operation=step.config.get("title", "Workflow Approval"),
                details={
                    "description": step.config.get("description", ""),
                    "data": input_data,
                    **step.config.get("details", {})
                },
                approvers=step.config.get("approvers"),
                timeout=step.config.get("timeout", self._config.default_approval_timeout),
                category="workflow_approval"
            )
            return {
                "approved": result.get("approved", False),
                "approved_by": result.get("approved_by"),
                "approval_id": result.get("request_id"),
                "comments": result.get("comments")
            }
        
        # 使用自定义处理器
        if self._approval_handler:
            result = await self._approval_handler(
                step.config.get("approvers", []),
                input_data,
                step.config.get("timeout", 3600)
            )
            return {"approved": result.get("approved", False), **result}

        # 默认自动批准（开发模式）
        if self._config.auto_approve_in_dev:
            logger.warning("No approval handler set, auto-approving")
            return {"approved": True, "auto_approved": True}
        
        return {"approved": False, "error": "No approval handler configured"}

    async def _execute_webhook(self, step: WorkflowStep, input_data: dict) -> dict:
        """执行 Webhook"""
        url = step.config.get("url")
        if not url:
            raise ValueError("Webhook step requires 'url' config")
        
        method = step.config.get("method", "POST").upper()
        headers = step.config.get("headers", {})

        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                request_kwargs = {
                    "headers": headers,
                    "timeout": aiohttp.ClientTimeout(total=step.timeout)
                }
                
                if method in ("POST", "PUT", "PATCH"):
                    request_kwargs["json"] = input_data.get("payload", input_data)
                
                async with session.request(method, url, **request_kwargs) as response:
                    response_data = None
                    if response.content_type == "application/json":
                        response_data = await response.json()
                    else:
                        response_data = await response.text()
                    
                    return {
                        "status_code": response.status,
                        "response": response_data,
                        "headers": dict(response.headers)
                    }
        except ImportError:
            return {"error": "aiohttp not installed"}
        except Exception as e:
            return {"error": str(e), "error_type": type(e).__name__}

    async def _execute_delay(self, step: WorkflowStep) -> dict:
        """执行延迟"""
        seconds = step.config.get("seconds", 1)
        await asyncio.sleep(seconds)
        return {"delayed": seconds, "timestamp": datetime.now().isoformat()}

    async def _execute_parallel(
        self,
        step: WorkflowStep,
        context: dict,
        evaluator: ExpressionEvaluator,
        execution: Optional[WorkflowExecution]
    ) -> dict:
        """并行执行"""
        parallel_steps = step.config.get("steps", [])
        max_concurrent = step.config.get("max_concurrent", self._config.max_concurrent_steps)
        fail_fast = step.config.get("fail_fast", False)
        
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def execute_with_semaphore(sub_step_config):
            async with semaphore:
                sub_step = WorkflowStep(
                    step_id=sub_step_config.get("id", str(uuid.uuid4())),
                    type=StepType(sub_step_config.get("type", "skill")),
                    name=sub_step_config.get("name", ""),
                    config=sub_step_config,
                    input_mapping=sub_step_config.get("input", {}),
                    timeout=sub_step_config.get("timeout", 60.0)
                )
                return await self.execute(sub_step, context, evaluator, execution)
        
        tasks = [execute_with_semaphore(ps) for ps in parallel_steps]
        
        if fail_fast:
            results = []
            for coro in asyncio.as_completed(tasks):
                try:
                    result = await coro
                    results.append(result)
                except Exception as e:
                    # 取消剩余任务
                    for task in tasks:
                        if hasattr(task, 'cancel'):
                            task.cancel()
                    raise e
        else:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        
        return {
            "results": [
                r if not isinstance(r, Exception) else {"error": str(r)}
                for r in results
            ],
            "total": len(results),
            "successful": sum(1 for r in results if not isinstance(r, Exception) and "error" not in r)
        }
    
    async def _execute_loop(
        self,
        step: WorkflowStep,
        context: dict,
        evaluator: ExpressionEvaluator,
        execution: Optional[WorkflowExecution]
    ) -> dict:
        """执行循环"""
        loop_config = step.config
        loop_type = loop_config.get("loop_type", "for_each")
        max_iterations = loop_config.get("max_iterations", 100)
        
        results = []
        iteration = 0
        
        if loop_type == "for_each":
            # 遍历列表
            items = evaluator.evaluate(loop_config.get("items", "[]"))
            if not isinstance(items, list):
                items = [items]
            
            for item in items[:max_iterations]:
                iteration += 1
                context["loop"] = {"index": iteration - 1, "item": item, "total": len(items)}
                
                loop_step = WorkflowStep(
                    step_id=f"{step.step_id}_iteration_{iteration}",
                    type=StepType(loop_config.get("step_type", "skill")),
                    config=loop_config.get("step_config", {}),
                    input_mapping=loop_config.get("input", {}),
                    timeout=step.timeout
                )
                
                result = await self.execute(loop_step, context, evaluator, execution)
                results.append(result)
        
        elif loop_type == "while":
            # 条件循环
            condition = loop_config.get("condition", "false")
            
            while iteration < max_iterations:
                if not evaluator.evaluate_condition(condition):
                    break
                
                iteration += 1
                context["loop"] = {"index": iteration - 1}
                
                loop_step = WorkflowStep(
                    step_id=f"{step.step_id}_iteration_{iteration}",
                    type=StepType(loop_config.get("step_type", "skill")),
                    config=loop_config.get("step_config", {}),
                    input_mapping=loop_config.get("input", {}),
                    timeout=step.timeout
                )
                
                result = await self.execute(loop_step, context, evaluator, execution)
                results.append(result)
        
        return {"results": results, "iterations": iteration}
    
    async def _execute_script(
        self,
        step: WorkflowStep,
        input_data: dict,
        context: dict
    ) -> dict:
        """执行脚本"""
        if self._script_executor:
            return await self._script_executor(step.config, input_data, context)
        
        # 简单的表达式执行
        script = step.config.get("script", "")
        language = step.config.get("language", "python")
        
        if language == "python":
            # 安全的表达式求值（仅限简单表达式）
            try:
                # 创建安全的命名空间
                safe_globals = {
                    "__builtins__": {},
                    "len": len,
                    "str": str,
                    "int": int,
                    "float": float,
                    "list": list,
                    "dict": dict,
                    "bool": bool,
                    "sum": sum,
                    "min": min,
                    "max": max,
                    "abs": abs,
                    "round": round,
                }
                safe_locals = {
                    "input": input_data,
                    "context": context
                }
                result = eval(script, safe_globals, safe_locals)  # pylint: disable=eval-used
                return {"result": result}
            except Exception as e:
                return {"error": str(e), "error_type": "script_error"}
        
        return {"error": f"Unsupported script language: {language}"}
    
    async def _execute_sub_workflow(
        self,
        step: WorkflowStep,
        input_data: dict,
        parent_execution: Optional[WorkflowExecution]
    ) -> dict:
        """执行子工作流"""
        if not self._workflow_engine:
            return {"error": "Workflow engine not available"}
        
        sub_workflow_id = step.config.get("workflow_id")
        if not sub_workflow_id:
            return {"error": "Sub-workflow step requires 'workflow_id' config"}
        
        wait_for_completion = step.config.get("wait", True)
        
        # 启动子工作流
        sub_execution = await self._workflow_engine.start(
            sub_workflow_id,
            trigger_data=input_data,
            variables=step.config.get("variables", {}),
            parent_execution_id=parent_execution.execution_id if parent_execution else None
        )
        
        if wait_for_completion:
            # 等待完成
            while sub_execution.status in (WorkflowStatus.PENDING, WorkflowStatus.RUNNING, WorkflowStatus.WAITING):
                await asyncio.sleep(1)
                sub_execution = self._workflow_engine.get_execution(sub_execution.execution_id)
                if not sub_execution:
                    break
            
            if sub_execution:
                return {
                    "execution_id": sub_execution.execution_id,
                    "status": sub_execution.status.value,
                    "result": sub_execution.context.get("result"),
                    "error": sub_execution.error
                }
        
        return {
            "execution_id": sub_execution.execution_id,
            "status": sub_execution.status.value,
            "async": True
        }
    
    async def _execute_transform(
        self,
        step: WorkflowStep,
        input_data: dict,
        evaluator: ExpressionEvaluator
    ) -> dict:
        """执行数据转换"""
        transform_config = step.config
        transform_type = transform_config.get("transform_type", "map")
        
        if transform_type == "map":
            # 字段映射
            mapping = transform_config.get("mapping", {})
            result = {}
            for target_key, source_expr in mapping.items():
                result[target_key] = evaluator.evaluate(source_expr)
            return {"result": result}
        
        elif transform_type == "filter":
            # 过滤
            items = input_data.get("items", [])
            condition = transform_config.get("condition", "true")
            filtered = []
            for item in items:
                evaluator.context["item"] = item
                if evaluator.evaluate_condition(condition):
                    filtered.append(item)
            return {"result": filtered}
        
        elif transform_type == "aggregate":
            # 聚合
            items = input_data.get("items", [])
            operation = transform_config.get("operation", "count")
            
            if operation == "count":
                return {"result": len(items)}
            elif operation == "sum":
                field = transform_config.get("field")
                return {"result": sum(item.get(field, 0) for item in items)}
            elif operation == "avg":
                field = transform_config.get("field")
                values = [item.get(field, 0) for item in items]
                return {"result": sum(values) / len(values) if values else 0}
        
        return {"error": f"Unknown transform type: {transform_type}"}
    
    async def _execute_notification(
        self,
        step: WorkflowStep,
        input_data: dict,
        _context: dict  # 预留给扩展使用
    ) -> dict:
        """执行通知"""
        if self._notification_handler:
            return await self._notification_handler(step.config, input_data, _context)
        
        notification_type = NotificationType(step.config.get("type", "webhook"))
        
        if notification_type == NotificationType.WEBHOOK:
            # Webhook 通知
            url = step.config.get("url")
            if url:
                try:
                    import aiohttp
                    async with aiohttp.ClientSession() as session:
                        payload = {
                            "message": step.config.get("message", ""),
                            "data": input_data,
                            "timestamp": datetime.now().isoformat()
                        }
                        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as response:
                            return {"sent": True, "status_code": response.status}
                except Exception as e:
                    return {"sent": False, "error": str(e)}
        
        # 记录通知（默认行为）
        logger.info(
            "Notification [%s]: %s",
            notification_type.value,
            step.config.get("message", "")
        )
        return {"sent": True, "logged": True}
    
    async def _execute_checkpoint(
        self,
        step: WorkflowStep,
        context: dict,
        execution: Optional[WorkflowExecution]
    ) -> dict:
        """执行检查点（保存状态）"""
        checkpoint_id = step.config.get("checkpoint_id", step.step_id)
        
        checkpoint_data = {
            "checkpoint_id": checkpoint_id,
            "timestamp": datetime.now().isoformat(),
            "context": context,
            "execution_id": execution.execution_id if execution else None
        }
        
        # 可以扩展为持久化到存储
        logger.info("Checkpoint saved: %s with %d context keys", checkpoint_id, len(checkpoint_data.get("context", {})))
        
        return {"checkpoint_id": checkpoint_id, "saved": True, "data_size": len(str(checkpoint_data))}
    
    def get_stats(self) -> dict:
        """获取统计"""
        return {
            "total_executions": self._total_executions,
            "successful_executions": self._successful_executions,
            "failed_executions": self._failed_executions,
            "success_rate": self._successful_executions / self._total_executions if self._total_executions > 0 else 1.0
        }


# ========== 工作流引擎 ==========

class WorkflowEngine:
    """
    工作流引擎
    
    生产级特性：
    - 多种步骤类型支持
    - 监控和追踪集成
    - 人机协作集成
    - 持久化支持
    - 调度器支持
    - 事件系统
    """

    def __init__(
        self,
        config: Optional[WorkflowConfig] = None,
        monitoring: Optional["MonitoringManager"] = None,
        human_loop: Optional["HumanInTheLoop"] = None,
        memory: Optional["MemorySystem"] = None
    ):
        self._config = config or WorkflowConfig()
        
        # 监控
        self._monitoring = monitoring
        if self._monitoring is None and self._config.enable_monitoring and MONITORING_AVAILABLE:
            self._monitoring = get_monitoring()
        
        # 人机协作
        self._human_loop = human_loop
        if self._human_loop is None and self._config.enable_human_loop and HUMAN_LOOP_AVAILABLE:
            self._human_loop = get_human_loop()
        
        # 记忆系统
        self._memory = memory
        if self._memory is None and self._config.enable_memory and MEMORY_AVAILABLE:
            self._memory = get_memory_system()
        
        # 工作流和执行管理
        self._workflows: dict[str, WorkflowDefinition] = {}
        self._executions: dict[str, WorkflowExecution] = {}
        
        # 步骤执行器
        self._step_executor = StepExecutor(
            config=self._config,
            monitoring=self._monitoring,
            human_loop=self._human_loop
        )
        self._step_executor.set_workflow_engine(self)
        
        # 事件队列
        self._event_queue: asyncio.Queue = asyncio.Queue(maxsize=self._config.event_queue_size)
        self._event_handlers: dict[str, list[Callable]] = {}
        
        # 回调
        self._on_workflow_start: list[Callable] = []
        self._on_workflow_complete: list[Callable] = []
        self._on_workflow_error: list[Callable] = []
        self._on_step_complete: list[Callable] = []
        
        # 并发控制
        self._execution_semaphore = asyncio.Semaphore(self._config.max_concurrent_executions)
        self._lock = asyncio.Lock()
        
        # 后台任务
        self._running = False
        self._scheduler_task: Optional[asyncio.Task] = None
        self._event_processor_task: Optional[asyncio.Task] = None
        self._auto_save_task: Optional[asyncio.Task] = None

        logger.info("Workflow Engine initialized")

    # ========== 生命周期 ==========
    
    async def start(self):
        """启动引擎"""
        if self._running:
            return
        
        self._running = True
        
        # 加载持久化状态
        if self._config.enable_persistence:
            await self._load_state()
        
        # 启动调度器
        if self._config.enable_scheduler:
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())
        
        # 启动事件处理器
        if self._config.enable_events:
            self._event_processor_task = asyncio.create_task(self._event_processor_loop())
        
        # 启动自动保存
        if self._config.enable_persistence and self._config.auto_save_interval > 0:
            self._auto_save_task = asyncio.create_task(self._auto_save_loop())
        
        logger.info("Workflow engine started")
    
    async def stop(self):
        """停止引擎"""
        if not self._running:
            return
        
        self._running = False
        
        # 停止后台任务
        for task in [self._scheduler_task, self._event_processor_task, self._auto_save_task]:
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # 保存状态
        if self._config.enable_persistence:
            await self._save_state()
        
        logger.info("Workflow engine stopped")

    # ========== 配置 ==========

    def set_skill_executor(self, executor: Callable):
        """设置技能执行器"""
        self._step_executor.set_skill_executor(executor)

    def set_agent_executor(self, executor: Callable):
        """设置智能体执行器"""
        self._step_executor.set_agent_executor(executor)

    def set_approval_handler(self, handler: Callable):
        """设置审批处理器"""
        self._step_executor.set_approval_handler(handler)
    
    def set_notification_handler(self, handler: Callable):
        """设置通知处理器"""
        self._step_executor.set_notification_handler(handler)
    
    def on_workflow_start(self, callback: Callable):
        """注册工作流启动回调"""
        self._on_workflow_start.append(callback)
    
    def on_workflow_complete(self, callback: Callable):
        """注册工作流完成回调"""
        self._on_workflow_complete.append(callback)
    
    def on_workflow_error(self, callback: Callable):
        """注册工作流错误回调"""
        self._on_workflow_error.append(callback)
    
    def on_step_complete(self, callback: Callable):
        """注册步骤完成回调"""
        self._on_step_complete.append(callback)

    # ========== 工作流管理 ==========

    def register_workflow(self, workflow: WorkflowDefinition):
        """注册工作流"""
        self._workflows[workflow.workflow_id] = workflow
        logger.info("Registered workflow: %s (v%s)", workflow.name, workflow.version)
        
        # 监控
        if self._monitoring:
            asyncio.create_task(
                self._monitoring.metrics.gauge_set(
                    f"{self._config.metrics_prefix}_workflows_total",
                    len(self._workflows)
                )
            )

    def register_workflow_from_yaml(self, yaml_content: str) -> str:
        """从 YAML 注册工作流"""
        workflow = WorkflowDefinition.from_yaml(yaml_content)
        self.register_workflow(workflow)
        return workflow.workflow_id
    
    def register_workflow_from_file(self, file_path: str) -> str:
        """从文件注册工作流"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if file_path.endswith('.json'):
            data = json.loads(content)
            workflow = WorkflowDefinition.from_dict(data)
            self.register_workflow(workflow)
            return workflow.workflow_id
        else:
            return self.register_workflow_from_yaml(content)

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowDefinition]:
        """获取工作流定义"""
        return self._workflows.get(workflow_id)

    def list_workflows(
        self,
        category: Optional[str] = None,
        tags: Optional[list[str]] = None,
        enabled_only: bool = False
    ) -> list[WorkflowDefinition]:
        """列出工作流"""
        workflows = list(self._workflows.values())
        
        if category:
            workflows = [w for w in workflows if w.category == category]
        
        if tags:
            workflows = [w for w in workflows if any(t in w.tags for t in tags)]
        
        if enabled_only:
            workflows = [w for w in workflows if w.enabled]
        
        return workflows

    def delete_workflow(self, workflow_id: str):
        """删除工作流"""
        if workflow_id in self._workflows:
            del self._workflows[workflow_id]
            logger.info("Deleted workflow: %s", workflow_id)
    
    def enable_workflow(self, workflow_id: str):
        """启用工作流"""
        if workflow_id in self._workflows:
            self._workflows[workflow_id].enabled = True
    
    def disable_workflow(self, workflow_id: str):
        """禁用工作流"""
        if workflow_id in self._workflows:
            self._workflows[workflow_id].enabled = False

    # ========== 执行管理 ==========

    async def execute(
        self,
        workflow_id: str,
        trigger_data: Optional[dict] = None,
        variables: Optional[dict] = None,
        trigger_type: TriggerType = TriggerType.MANUAL,
        parent_execution_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tenant_id: str = "default",
        priority: StepPriority = StepPriority.NORMAL,
        tags: Optional[list[str]] = None,
        wait: bool = False
    ) -> WorkflowExecution:
        """
        执行工作流
        
        Args:
            workflow_id: 工作流ID
            trigger_data: 触发数据
            variables: 变量覆盖
            trigger_type: 触发类型
            parent_execution_id: 父执行ID（子工作流）
            user_id: 用户ID
            tenant_id: 租户ID
            priority: 优先级
            tags: 标签
            wait: 是否等待完成
        
        Returns:
            执行实例
        """
        workflow = self.get_workflow(workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {workflow_id}")
        
        if not workflow.enabled:
            raise ValueError(f"Workflow is disabled: {workflow_id}")
        
        # 检查并发限制
        running_count = sum(
            1 for e in self._executions.values()
            if e.workflow_id == workflow_id and e.status == WorkflowStatus.RUNNING
        )
        if running_count >= workflow.max_concurrent_executions:
            raise ValueError(f"Workflow concurrent limit reached: {running_count}/{workflow.max_concurrent_executions}")
        
        # 开始追踪
        trace_id = ""
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"workflow.execute.{workflow_id}")
            trace_id = span.trace_id

        # 创建执行实例
        execution = WorkflowExecution(
            execution_id=str(uuid.uuid4()),
            workflow_id=workflow_id,
            workflow_version=workflow.version,
            trigger_type=trigger_type,
            trigger_data=trigger_data or {},
            context={
                "trigger": trigger_data or {},
                "variables": {**workflow.variables, **(variables or {})},
                "steps": {},
                "env": dict(os.environ) if self._config.enable_persistence else {}
            },
            trace_id=trace_id,
            parent_execution_id=parent_execution_id,
            user_id=user_id,
            tenant_id=tenant_id,
            priority=priority,
            tags=tags or []
        )

        async with self._lock:
            self._executions[execution.execution_id] = execution

        # 执行回调
        for callback in self._on_workflow_start:
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(execution)
                else:
                    callback(execution)
            except Exception as e:
                logger.error("Workflow start callback error: %s", e)
        
        # 监控
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                f"{self._config.metrics_prefix}_executions_total",
                labels={"workflow_id": workflow_id, "trigger_type": trigger_type.value}
            )

        # 异步执行
        task = asyncio.create_task(self._run_workflow(workflow, execution))
        
        if wait:
            await task
        
        return execution

    async def _run_workflow(
        self,
        workflow: WorkflowDefinition,
        execution: WorkflowExecution
    ):
        """执行工作流"""
        async with self._execution_semaphore:
            execution.status = WorkflowStatus.RUNNING
            execution.start_time = datetime.now()
            
            # 开始追踪
            span = None
            if self._monitoring:
                span = self._monitoring.tracer.start_trace(f"workflow.run.{workflow.workflow_id}")

            try:
                # 调用 Webhook on_start
                if workflow.on_start:
                    await self._call_webhook(workflow.on_start, {
                        "event": "workflow_start",
                        "execution": execution.to_dict()
                    })
                
                # 构建步骤依赖图
                step_map = {s.step_id: s for s in workflow.steps}
                completed_steps: set[str] = set()
                current_step_index = 0

                while current_step_index < len(workflow.steps):
                    step = workflow.steps[current_step_index]
                    execution.current_step = step.step_id
                    
                    # 检查依赖
                    if step.depends_on:
                        missing_deps = [d for d in step.depends_on if d not in completed_steps]
                        if missing_deps:
                            logger.warning("Step %s waiting for dependencies: %s", step.step_id, missing_deps)
                            await asyncio.sleep(1)
                            continue

                    # 执行步骤（带重试）
                    step_exec = await self._execute_step_with_retry(step, execution, workflow)
                    execution.step_executions[step.step_id] = step_exec
                    
                    # 步骤完成回调
                    for callback in self._on_step_complete:
                        try:
                            if asyncio.iscoroutinefunction(callback):
                                await callback(execution, step_exec)
                            else:
                                callback(execution, step_exec)
                        except Exception as e:
                            logger.error("Step complete callback error: %s", e)

                    # 检查步骤结果
                    if step_exec.status == WorkflowStatus.COMPLETED:
                        completed_steps.add(step.step_id)
                        
                        # 检查跳转
                        goto = step_exec.output_data.get("goto")
                        if goto:
                            target_index = next(
                                (i for i, s in enumerate(workflow.steps) if s.step_id == goto),
                                None
                            )
                            if target_index is not None:
                                current_step_index = target_index
                                continue

                        current_step_index += 1

                    elif step_exec.status == WorkflowStatus.WAITING:
                        execution.status = WorkflowStatus.WAITING
                        return

                    elif step_exec.status == WorkflowStatus.FAILED:
                        # 尝试降级
                        if step.fallback_step and step.fallback_step in step_map:
                            logger.info("Executing fallback step: %s", step.fallback_step)
                            fallback_step = step_map[step.fallback_step]
                            fallback_exec = await self._execute_step_with_retry(fallback_step, execution, workflow)
                            execution.step_executions[fallback_step.step_id] = fallback_exec
                            
                            if fallback_exec.status == WorkflowStatus.COMPLETED:
                                completed_steps.add(step.step_id)
                                current_step_index += 1
                                continue
                        
                        if step.on_error == "skip":
                            current_step_index += 1
                        else:
                            execution.status = WorkflowStatus.FAILED
                            execution.error = step_exec.error
                            execution.error_step = step.step_id
                            break

                if execution.status == WorkflowStatus.RUNNING:
                    execution.status = WorkflowStatus.COMPLETED
                    
                    # 调用 Webhook on_complete
                    if workflow.on_complete:
                        await self._call_webhook(workflow.on_complete, {
                            "event": "workflow_complete",
                            "execution": execution.to_dict()
                        })
                    
                    # 完成回调
                    for callback in self._on_workflow_complete:
                        try:
                            if asyncio.iscoroutinefunction(callback):
                                await callback(execution)
                            else:
                                callback(execution)
                        except Exception as e:
                            logger.error("Workflow complete callback error: %s", e)
                
                # 更新工作流统计
                workflow.total_executions += 1
                if execution.status == WorkflowStatus.COMPLETED:
                    workflow.successful_executions += 1
                else:
                    workflow.failed_executions += 1

            except Exception as e:
                execution.status = WorkflowStatus.FAILED
                execution.error = str(e)
                logger.error("Workflow execution failed: %s", e)
                
                # 调用 Webhook on_error
                if workflow.on_error:
                    await self._call_webhook(workflow.on_error, {
                        "event": "workflow_error",
                        "execution": execution.to_dict(),
                        "error": str(e)
                    })
                
                # 错误回调
                for callback in self._on_workflow_error:
                    try:
                        if asyncio.iscoroutinefunction(callback):
                            await callback(execution, e)
                        else:
                            callback(execution, e)
                    except Exception as cb_err:
                        logger.error("Workflow error callback error: %s", cb_err)

            finally:
                execution.end_time = datetime.now()
                
                # 监控
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        f"{self._config.metrics_prefix}_executions_completed_total",
                        labels={"workflow_id": workflow.workflow_id, "status": execution.status.value}
                    )
                    await self._monitoring.metrics.histogram_observe(
                        f"{self._config.metrics_prefix}_execution_duration_seconds",
                        execution.execution_time,
                        labels={"workflow_id": workflow.workflow_id}
                    )
                
                # 保存到记忆
                if self._memory and self._config.save_execution_to_memory:
                    try:
                        await self._memory.save(
                            content=json.dumps(execution.to_dict()),
                            memory_type=MemoryType.EPISODIC,
                            metadata={
                                "type": "workflow_execution",
                                "workflow_id": workflow.workflow_id,
                                "execution_id": execution.execution_id,
                                "status": execution.status.value
                            }
                        )
                    except Exception as e:
                        logger.error("Failed to save execution to memory: %s", e)
                
                if span and self._monitoring:
                    await self._monitoring.tracer.finish_span(span)
    
    async def _execute_step_with_retry(
        self,
        step: WorkflowStep,
        execution: WorkflowExecution,
        _workflow: WorkflowDefinition  # 预留给扩展使用
    ) -> StepExecution:
        """执行步骤（带重试）"""
        step_exec = StepExecution(
            step_id=step.step_id,
            execution_id=execution.execution_id
        )
        step_exec.start_time = datetime.now()
        step_exec.status = WorkflowStatus.RUNNING
        
        # 追踪
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"workflow.step.{step.step_id}")
            step_exec.trace_id = span.trace_id
            step_exec.span_id = span.span_id

        evaluator = ExpressionEvaluator(execution.context)
        max_retries = step.retry_count if step.on_error == "retry" else 0
        
        for attempt in range(max_retries + 1):
            try:
                # 设置超时
                result = await asyncio.wait_for(
                    self._step_executor.execute(step, execution.context, evaluator, execution),
                    timeout=step.timeout
                )

                step_exec.output_data = result
                step_exec.status = WorkflowStatus.COMPLETED

                # 更新上下文
                execution.context["steps"][step.step_id] = result
                
                # 更新步骤统计
                step.total_executions += 1
                step.successful_executions += 1
                
                break

            except asyncio.TimeoutError:
                step_exec.status = WorkflowStatus.TIMEOUT
                step_exec.error = f"Step timed out after {step.timeout}s"
                step_exec.error_type = "timeout"
                
                if attempt < max_retries:
                    step_exec.retries += 1
                    step_exec.status = WorkflowStatus.RETRYING
                    delay = step.retry_delay * (self._config.retry_exponential_base ** attempt)
                    await asyncio.sleep(delay)
                else:
                    step_exec.status = WorkflowStatus.FAILED

            except Exception as e:
                step_exec.status = WorkflowStatus.FAILED
                step_exec.error = str(e)
                step_exec.error_type = type(e).__name__
                logger.error("Step %s failed (attempt %d): %s", step.step_id, attempt + 1, e)
                
                if attempt < max_retries:
                    step_exec.retries += 1
                    step_exec.status = WorkflowStatus.RETRYING
                    delay = step.retry_delay * (self._config.retry_exponential_base ** attempt)
                    await asyncio.sleep(delay)
                else:
                    step.total_executions += 1
                    step.failed_executions += 1

        step_exec.end_time = datetime.now()
        
        # 更新步骤平均时长
        if step.total_executions > 0:
            step.avg_duration = (
                (step.avg_duration * (step.total_executions - 1) + step_exec.duration)
                / step.total_executions
            )

        return step_exec
    
    async def _call_webhook(self, url: str, payload: dict):
        """调用 Webhook"""
        try:
            import aiohttp
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=10)) as response:
                    if response.status >= 400:
                        logger.warning("Webhook call failed: %s - %d", url, response.status)
        except Exception as e:
            logger.error("Webhook call error: %s - %s", url, e)

    def get_execution(self, execution_id: str) -> Optional[WorkflowExecution]:
        """获取执行实例"""
        return self._executions.get(execution_id)

    def list_executions(
        self,
        workflow_id: Optional[str] = None,
        status: Optional[WorkflowStatus] = None,
        user_id: Optional[str] = None,
        tenant_id: Optional[str] = None,
        limit: int = 100
    ) -> list[WorkflowExecution]:
        """列出执行实例"""
        executions = list(self._executions.values())

        if workflow_id:
            executions = [e for e in executions if e.workflow_id == workflow_id]

        if status:
            executions = [e for e in executions if e.status == status]
        
        if user_id:
            executions = [e for e in executions if e.user_id == user_id]
        
        if tenant_id:
            executions = [e for e in executions if e.tenant_id == tenant_id]
        
        # 按开始时间排序
        executions.sort(key=lambda e: e.start_time or datetime.min, reverse=True)

        return executions[:limit]

    async def resume(self, execution_id: str, input_data: Optional[dict] = None):
        """恢复执行"""
        execution = self.get_execution(execution_id)
        if not execution:
            raise ValueError(f"Execution not found: {execution_id}")

        if execution.status not in (WorkflowStatus.WAITING, WorkflowStatus.PAUSED):
            raise ValueError(f"Execution cannot be resumed: {execution.status}")

        # 更新上下文
        if input_data:
            execution.context["resume_input"] = input_data

        # 获取工作流
        workflow = self.get_workflow(execution.workflow_id)
        if not workflow:
            raise ValueError(f"Workflow not found: {execution.workflow_id}")

        # 继续执行
        execution.status = WorkflowStatus.RUNNING
        asyncio.create_task(self._run_workflow(workflow, execution))
    
    async def pause(self, execution_id: str):
        """暂停执行"""
        execution = self.get_execution(execution_id)
        if execution and execution.status == WorkflowStatus.RUNNING:
            execution.status = WorkflowStatus.PAUSED
            logger.info("Execution paused: %s", execution_id)

    async def cancel(self, execution_id: str):
        """取消执行"""
        execution = self.get_execution(execution_id)
        if execution:
            execution.status = WorkflowStatus.CANCELLED
            execution.end_time = datetime.now()
            logger.info("Execution cancelled: %s", execution_id)
    
    async def retry(self, execution_id: str) -> WorkflowExecution:
        """重试执行"""
        execution = self.get_execution(execution_id)
        if not execution:
            raise ValueError(f"Execution not found: {execution_id}")
        
        # 创建新的执行，复用原参数
        return await self.execute(
            workflow_id=execution.workflow_id,
            trigger_data=execution.trigger_data,
            variables=execution.context.get("variables", {}),
            trigger_type=TriggerType.MANUAL,
            user_id=execution.user_id,
            tenant_id=execution.tenant_id,
            priority=execution.priority,
            tags=execution.tags
        )

    # ========== 事件系统 ==========
    
    def register_event_handler(self, event_type: str, handler: Callable):
        """注册事件处理器"""
        if event_type not in self._event_handlers:
            self._event_handlers[event_type] = []
        self._event_handlers[event_type].append(handler)
    
    async def emit_event(self, event_type: str, data: dict):
        """发送事件"""
        if self._config.enable_events:
            await self._event_queue.put({
                "type": event_type,
                "data": data,
                "timestamp": datetime.now().isoformat()
            })
    
    async def _event_processor_loop(self):
        """事件处理循环"""
        while self._running:
            try:
                event = await asyncio.wait_for(self._event_queue.get(), timeout=1.0)
                event_type = event.get("type")
                
                handlers = self._event_handlers.get(event_type, [])
                for handler in handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(event)
                        else:
                            handler(event)
                    except Exception as e:
                        logger.error("Event handler error: %s", e)
                
                # 检查是否有工作流需要触发
                for workflow in self._workflows.values():
                    for trigger in workflow.triggers:
                        if trigger.type == TriggerType.EVENT and trigger.enabled:
                            trigger_event = trigger.config.get("event_type")
                            if trigger_event == event_type:
                                asyncio.create_task(self.execute(
                                    workflow.workflow_id,
                                    trigger_data=event.get("data"),
                                    trigger_type=TriggerType.EVENT
                                ))
                
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error("Event processor error: %s", e)

    # ========== 调度器 ==========
    
    async def _scheduler_loop(self):
        """调度器循环"""
        while self._running:
            try:
                now = datetime.now()
                
                for workflow in self._workflows.values():
                    if not workflow.enabled:
                        continue
                    
                    for trigger in workflow.triggers:
                        if not trigger.enabled:
                            continue
                        
                        should_trigger = False
                        
                        if trigger.type == TriggerType.INTERVAL:
                            if trigger.interval_seconds > 0:
                                if trigger.last_run is None:
                                    should_trigger = True
                                else:
                                    elapsed = (now - trigger.last_run).total_seconds()
                                    if elapsed >= trigger.interval_seconds:
                                        should_trigger = True
                        
                        # CRON 触发需要额外的库支持，这里简化处理
                        
                        if should_trigger:
                            trigger.last_run = now
                            asyncio.create_task(self.execute(
                                workflow.workflow_id,
                                trigger_type=TriggerType(trigger.type.value)
                            ))
                
                await asyncio.sleep(self._config.scheduler_check_interval)
                
            except Exception as e:
                logger.error("Scheduler error: %s", e)
                await asyncio.sleep(5)

    # ========== 持久化 ==========
    
    async def _save_state(self):
        """保存状态"""
        if not self._config.enable_persistence:
            return
        
        try:
            os.makedirs(self._config.persistence_path, exist_ok=True)
            
            # 保存工作流定义
            workflows_file = os.path.join(self._config.persistence_path, "workflows.json")
            with open(workflows_file, 'w', encoding='utf-8') as f:
                json.dump(
                    {wid: w.to_dict() for wid, w in self._workflows.items()},
                    f, indent=2, ensure_ascii=False
                )
            
            # 保存执行状态
            executions_file = os.path.join(self._config.persistence_path, "executions.json")
            with open(executions_file, 'w', encoding='utf-8') as f:
                json.dump(
                    {eid: e.to_dict() for eid, e in self._executions.items()},
                    f, indent=2, ensure_ascii=False
                )
            
            logger.debug("Workflow state saved")
            
        except Exception as e:
            logger.error("Failed to save workflow state: %s", e)
    
    async def _load_state(self):
        """加载状态"""
        if not self._config.enable_persistence:
            return
        
        try:
            # 加载工作流定义
            workflows_file = os.path.join(self._config.persistence_path, "workflows.json")
            if os.path.exists(workflows_file):
                with open(workflows_file, 'r', encoding='utf-8') as f:
                    workflows_data = json.load(f)
                for wid, wdata in workflows_data.items():
                    workflow = WorkflowDefinition.from_dict(wdata)
                    self._workflows[wid] = workflow
            
            logger.info("Loaded %d workflows from persistence", len(self._workflows))
            
        except Exception as e:
            logger.error("Failed to load workflow state: %s", e)
    
    async def _auto_save_loop(self):
        """自动保存循环"""
        while self._running:
            await asyncio.sleep(self._config.auto_save_interval)
            if self._running:
                await self._save_state()

    # ========== 统计与健康检查 ==========

    def get_stats(self) -> dict:
        """获取统计"""
        by_status = {
            status.value: sum(
                1 for e in self._executions.values() if e.status == status
            )
            for status in WorkflowStatus
        }
        
        workflow_stats = {}
        for wid, workflow in self._workflows.items():
            workflow_stats[wid] = {
                "name": workflow.name,
                "total_executions": workflow.total_executions,
                "successful_executions": workflow.successful_executions,
                "failed_executions": workflow.failed_executions,
                "success_rate": workflow.successful_executions / workflow.total_executions if workflow.total_executions > 0 else 0
            }
        
        return {
            "workflows": len(self._workflows),
            "executions": len(self._executions),
            "by_status": by_status,
            "workflow_stats": workflow_stats,
            "step_executor": self._step_executor.get_stats(),
            "event_queue_size": self._event_queue.qsize() if self._config.enable_events else 0,
            "running": self._running
        }
    
    async def health_check(self) -> dict:
        """健康检查"""
        issues = []
        
        # 检查是否有太多失败的执行
        failed_count = sum(1 for e in self._executions.values() if e.status == WorkflowStatus.FAILED)
        total_count = len(self._executions)
        if total_count > 0 and failed_count / total_count > 0.3:
            issues.append(f"High failure rate: {failed_count}/{total_count}")
        
        # 检查是否有卡住的执行
        stuck_count = sum(
            1 for e in self._executions.values()
            if e.status == WorkflowStatus.RUNNING and e.execution_time > 3600
        )
        if stuck_count > 0:
            issues.append(f"Stuck executions: {stuck_count}")
        
        # 检查事件队列
        if self._config.enable_events and self._event_queue.qsize() > self._config.event_queue_size * 0.9:
            issues.append("Event queue nearly full")
        
        status = "healthy" if not issues else "degraded"
        
        return {
            "status": status,
            "issues": issues,
            "workflows": len(self._workflows),
            "active_executions": sum(1 for e in self._executions.values() if e.status == WorkflowStatus.RUNNING),
            "waiting_executions": sum(1 for e in self._executions.values() if e.status == WorkflowStatus.WAITING),
            "running": self._running
        }


# ========== 全局实例 ==========

_workflow_engine: Optional[WorkflowEngine] = None


def get_workflow_engine() -> WorkflowEngine:
    """获取工作流引擎"""
    global _workflow_engine  # pylint: disable=global-statement
    if _workflow_engine is None:
        _workflow_engine = WorkflowEngine()
    return _workflow_engine


def init_workflow_engine(
    config: Optional[WorkflowConfig] = None,
    monitoring: Optional["MonitoringManager"] = None,
    human_loop: Optional["HumanInTheLoop"] = None,
    memory: Optional["MemorySystem"] = None
) -> WorkflowEngine:
    """初始化工作流引擎"""
    global _workflow_engine  # pylint: disable=global-statement
    _workflow_engine = WorkflowEngine(
        config=config,
        monitoring=monitoring,
        human_loop=human_loop,
        memory=memory
    )
    return _workflow_engine


async def start_engine():
    """启动全局引擎"""
    await get_workflow_engine().start()


async def stop_engine():
    """停止全局引擎"""
    await get_workflow_engine().stop()


# ========== 便捷函数 ==========

def register_workflow(workflow: WorkflowDefinition):
    """注册工作流"""
    get_workflow_engine().register_workflow(workflow)


def register_workflow_from_yaml(yaml_content: str) -> str:
    """从 YAML 注册工作流"""
    return get_workflow_engine().register_workflow_from_yaml(yaml_content)


def register_workflow_from_file(file_path: str) -> str:
    """从文件注册工作流"""
    return get_workflow_engine().register_workflow_from_file(file_path)


async def execute_workflow(
    workflow_id: str,
    trigger_data: Optional[dict] = None,
    variables: Optional[dict] = None,
    wait: bool = False
) -> WorkflowExecution:
    """执行工作流"""
    return await get_workflow_engine().execute(
        workflow_id,
        trigger_data=trigger_data,
        variables=variables,
        wait=wait
    )


def get_execution(execution_id: str) -> Optional[WorkflowExecution]:
    """获取执行实例"""
    return get_workflow_engine().get_execution(execution_id)


def list_workflows() -> list[WorkflowDefinition]:
    """列出所有工作流"""
    return get_workflow_engine().list_workflows()


def list_executions(
    workflow_id: Optional[str] = None,
    status: Optional[WorkflowStatus] = None
) -> list[WorkflowExecution]:
    """列出执行实例"""
    return get_workflow_engine().list_executions(workflow_id=workflow_id, status=status)


async def resume_execution(execution_id: str, input_data: Optional[dict] = None):
    """恢复执行"""
    await get_workflow_engine().resume(execution_id, input_data)


async def cancel_execution(execution_id: str):
    """取消执行"""
    await get_workflow_engine().cancel(execution_id)


def get_workflow_stats() -> dict:
    """获取统计"""
    return get_workflow_engine().get_stats()


async def workflow_health_check() -> dict:
    """健康检查"""
    return await get_workflow_engine().health_check()


# ========== 工作流构建器 ==========

class WorkflowBuilder:
    """工作流构建器"""
    
    def __init__(self, workflow_id: str, name: str):
        self._workflow_id = workflow_id
        self._name = name
        self._version = "1.0"
        self._description = ""
        self._triggers: list[WorkflowTrigger] = []
        self._steps: list[WorkflowStep] = []
        self._variables: dict = {}
        self._metadata: dict = {}
        self._tags: list[str] = []
        self._category = ""
    
    def version(self, version: str) -> "WorkflowBuilder":
        """设置版本"""
        self._version = version
        return self
    
    def description(self, desc: str) -> "WorkflowBuilder":
        """设置描述"""
        self._description = desc
        return self
    
    def tags(self, *tags: str) -> "WorkflowBuilder":
        """设置标签"""
        self._tags = list(tags)
        return self
    
    def category(self, category: str) -> "WorkflowBuilder":
        """设置分类"""
        self._category = category
        return self
    
    def variables(self, **vars) -> "WorkflowBuilder":
        """设置变量"""
        self._variables.update(vars)
        return self
    
    def add_trigger(
        self,
        trigger_type: TriggerType,
        **config
    ) -> "WorkflowBuilder":
        """添加触发器"""
        self._triggers.append(WorkflowTrigger(
            type=trigger_type,
            config=config
        ))
        return self
    
    def add_manual_trigger(self) -> "WorkflowBuilder":
        """添加手动触发器"""
        return self.add_trigger(TriggerType.MANUAL)
    
    def add_webhook_trigger(self, path: str = "") -> "WorkflowBuilder":
        """添加 Webhook 触发器"""
        return self.add_trigger(TriggerType.WEBHOOK, path=path)
    
    def add_interval_trigger(self, seconds: int) -> "WorkflowBuilder":
        """添加间隔触发器"""
        trigger = WorkflowTrigger(
            type=TriggerType.INTERVAL,
            interval_seconds=seconds
        )
        self._triggers.append(trigger)
        return self
    
    def add_event_trigger(self, event_type: str) -> "WorkflowBuilder":
        """添加事件触发器"""
        return self.add_trigger(TriggerType.EVENT, event_type=event_type)
    
    def add_step(
        self,
        step_id: str,
        step_type: StepType,
        name: str = "",
        timeout: float = 60.0,
        retry_count: int = 0,
        on_error: str = "fail",
        **config
    ) -> "WorkflowBuilder":
        """添加步骤"""
        self._steps.append(WorkflowStep(
            step_id=step_id,
            type=step_type,
            name=name or step_id,
            config=config,
            timeout=timeout,
            retry_count=retry_count,
            on_error=on_error
        ))
        return self
    
    def add_skill_step(
        self,
        step_id: str,
        skill_id: str,
        input_mapping: Optional[dict] = None,
        **kwargs
    ) -> "WorkflowBuilder":
        """添加技能步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.SKILL,
            name=kwargs.pop("name", step_id),
            config={"skill": skill_id, **kwargs},
            input_mapping=input_mapping or {},
            timeout=kwargs.get("timeout", 60.0),
            retry_count=kwargs.get("retry_count", 0),
            on_error=kwargs.get("on_error", "fail")
        )
        self._steps.append(step)
        return self
    
    def add_agent_step(
        self,
        step_id: str,
        input_mapping: Optional[dict] = None,
        **kwargs
    ) -> "WorkflowBuilder":
        """添加智能体步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.AGENT,
            name=kwargs.pop("name", step_id),
            config=kwargs,
            input_mapping=input_mapping or {},
            timeout=kwargs.get("timeout", 120.0),
            retry_count=kwargs.get("retry_count", 0)
        )
        self._steps.append(step)
        return self
    
    def add_approval_step(
        self,
        step_id: str,
        title: str,
        approvers: Optional[list[str]] = None,
        timeout: float = 3600.0,
        **kwargs
    ) -> "WorkflowBuilder":
        """添加审批步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.APPROVAL,
            name=title,
            config={
                "title": title,
                "approvers": approvers or [],
                "timeout": timeout,
                **kwargs
            },
            timeout=timeout
        )
        self._steps.append(step)
        return self
    
    def add_condition_step(
        self,
        step_id: str,
        conditions: list[dict]
    ) -> "WorkflowBuilder":
        """添加条件步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.CONDITION,
            name=f"Condition: {step_id}",
            conditions=conditions
        )
        self._steps.append(step)
        return self
    
    def add_delay_step(
        self,
        step_id: str,
        seconds: float
    ) -> "WorkflowBuilder":
        """添加延迟步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.DELAY,
            name=f"Delay {seconds}s",
            config={"seconds": seconds}
        )
        self._steps.append(step)
        return self
    
    def add_notification_step(
        self,
        step_id: str,
        message: str,
        notification_type: NotificationType = NotificationType.WEBHOOK,
        url: str = ""
    ) -> "WorkflowBuilder":
        """添加通知步骤"""
        step = WorkflowStep(
            step_id=step_id,
            type=StepType.NOTIFICATION,
            name=f"Notify: {step_id}",
            config={
                "type": notification_type.value,
                "message": message,
                "url": url
            }
        )
        self._steps.append(step)
        return self
    
    def build(self) -> WorkflowDefinition:
        """构建工作流定义"""
        return WorkflowDefinition(
            workflow_id=self._workflow_id,
            name=self._name,
            version=self._version,
            description=self._description,
            triggers=self._triggers,
            steps=self._steps,
            variables=self._variables,
            metadata=self._metadata,
            tags=self._tags,
            category=self._category
        )
    
    def build_and_register(self) -> str:
        """构建并注册工作流"""
        workflow = self.build()
        register_workflow(workflow)
        return workflow.workflow_id


def workflow(workflow_id: str, name: str) -> WorkflowBuilder:
    """创建工作流构建器"""
    return WorkflowBuilder(workflow_id, name)


# ========== 示例工作流 ==========

def create_approval_workflow(
    workflow_id: str = "approval_workflow",
    name: str = "审批工作流"
) -> WorkflowDefinition:
    """创建示例审批工作流"""
    return (
        workflow(workflow_id, name)
        .description("一个包含审批步骤的示例工作流")
        .tags("approval", "example")
        .add_manual_trigger()
        .add_skill_step("prepare", "text_analysis", input_mapping={"text": "{{ trigger.content }}"})
        .add_approval_step("approve", "请审批此操作", approvers=["admin"], timeout=3600)
        .add_condition_step("check_approval", [
            {"if": "{{ steps.approve.approved }} == true", "goto": "execute"},
            {"else": True, "goto": "reject"}
        ])
        .add_skill_step("execute", "execute_action")
        .add_notification_step("notify_success", "操作已完成")
        .add_skill_step("reject", "send_rejection_notice")
        .build()
    )


def create_data_pipeline_workflow(
    workflow_id: str = "data_pipeline",
    name: str = "数据处理流水线"
) -> WorkflowDefinition:
    """创建数据处理流水线工作流"""
    return (
        workflow(workflow_id, name)
        .description("数据提取、转换、加载流水线")
        .tags("data", "etl", "pipeline")
        .category("data_processing")
        .add_manual_trigger()
        .add_webhook_trigger("/api/pipeline/trigger")
        .add_skill_step("extract", "data_extraction", timeout=300)
        .add_step("transform", StepType.TRANSFORM, name="数据转换", transform_type="map", mapping={
            "processed": "{{ steps.extract.result.data }}"
        })
        .add_skill_step("validate", "data_validation")
        .add_skill_step("load", "data_loading", retry_count=3, on_error="retry")
        .add_notification_step("complete", "数据处理完成")
        .build()
    )
