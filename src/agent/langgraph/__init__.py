"""
LangGraph 集成层

基于现有 MCP + Skills 架构，提供 LangGraph 状态图能力：
- 状态定义：复用 AgentCore、Memory、Planner 等模块的数据结构
- 节点适配器：封装现有模块为 LangGraph 节点
- 图构建器：支持从 WorkflowDefinition 转换，预定义多种图模式
- 持久化：基于 MemorySystem 实现检查点
- 技能绑定：自动将 Skills 转换为 LangGraph 工具
- 高级模式：反思、思维树、LATS、自我发现
- 生产增强：监控、重试、人机协作、超时控制
- 编排器：统一管理图生命周期
"""

# 状态定义
from .state import (
    LangGraphState,
    MultiAgentState,
    ReflectionState,
    PlanExecuteState,
    WorkflowState,
    create_initial_state,
)

# 节点适配器
from .nodes import (
    AgentNode,
    SkillNode,
    PlannerNode,
    MemoryNode,
    SupervisorNode,
    WorkerNode,
)

# 图构建器
from .builder import (
    LangGraphBuilder,
    create_react_agent,
    create_plan_execute_agent,
    create_supervisor_agent,
)

# 持久化
from .checkpointer import (
    MemorySystemCheckpointer,
    WorkingMemoryStore,
    create_simple_checkpointer,
)

# 技能绑定
from .skill_binding import (
    SkillToolBinder,
    create_react_agent_with_skills,
)

# 生产增强
from .production import (
    ProductionConfig,
    MonitoredGraph,
    RetryableNode,
    HumanApprovalNode,
    GuardrailedNode,
    TimeoutNode,
    ProductionGraphBuilder,
    with_retry,
    with_timeout,
    with_guardrails,
    require_approval,
    create_production_graph,
    get_production_builder,
)

# 编排器
from .orchestrator import (
    LangGraphOrchestrator,
    GraphType,
    SessionStatus,
    ExecutionMode,
    GraphRegistration,
    Session,
    ExecutionRequest,
    ExecutionResult,
    get_orchestrator,
    init_orchestrator,
)

__all__ = [
    # 状态
    "LangGraphState",
    "MultiAgentState",
    "ReflectionState",
    "PlanExecuteState",
    "WorkflowState",
    "create_initial_state",
    
    # 节点
    "AgentNode",
    "SkillNode",
    "PlannerNode",
    "MemoryNode",
    "SupervisorNode",
    "WorkerNode",
    
    # 构建器
    "LangGraphBuilder",
    "create_react_agent",
    "create_plan_execute_agent",
    "create_supervisor_agent",
    
    # 持久化
    "MemorySystemCheckpointer",
    "WorkingMemoryStore",
    "create_simple_checkpointer",
    
    # 技能绑定
    "SkillToolBinder",
    "create_react_agent_with_skills",
    
    # 生产增强
    "ProductionConfig",
    "MonitoredGraph",
    "RetryableNode",
    "HumanApprovalNode",
    "GuardrailedNode",
    "TimeoutNode",
    "ProductionGraphBuilder",
    "with_retry",
    "with_timeout",
    "with_guardrails",
    "require_approval",
    "create_production_graph",
    "get_production_builder",
    
    # 编排器
    "LangGraphOrchestrator",
    "GraphType",
    "SessionStatus",
    "ExecutionMode",
    "GraphRegistration",
    "Session",
    "ExecutionRequest",
    "ExecutionResult",
    "get_orchestrator",
    "init_orchestrator",
]

# 高级模式 - 延迟导入以避免循环依赖
def get_patterns():
    """获取高级智能体模式"""
    from .patterns import (
        ReflectionPattern,
        ReflexionPattern,
        TreeOfThoughtPattern,
        LATSPattern,
        SelfDiscoverPattern,
    )
    return {
        "reflection": ReflectionPattern,
        "reflexion": ReflexionPattern,
        "tree_of_thought": TreeOfThoughtPattern,
        "lats": LATSPattern,
        "self_discover": SelfDiscoverPattern,
    }
