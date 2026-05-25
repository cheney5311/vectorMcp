"""
智能体核心模块 (Agent Core)

提供产业级智能体能力：
- ReAct 循环（思考-行动-观察）
- 状态机管理
- 工具调用链
- 规划与反思
- 记忆系统
- 模型路由
- DAG流程编排
- 多模型客户端
- RAG 知识检索
- 工作流引擎
- 多智能体协作
- 人机协作
"""

__version__ = "1.0.0"

from .core import (
    AgentCore,
    AgentState,
    AgentConfig,
    ThinkingResult,
    ActionResult,
    ReActStep,
    create_agent,
    get_agent,
    list_agents,
    remove_agent,
)
from .memory import (
    MemorySystem,
    WorkingMemory,
    EpisodicMemory,
    SemanticMemory,
    MemoryItem,
    MemoryType,
    Conversation,
    get_memory_system,
    init_memory_system,
)
from .planner import (
    Planner,
    Plan,
    PlanStep,
    PlanningStrategy,
    StepStatus,
    get_planner,
    init_planner,
)
from .router import (
    ModelRouter,
    ModelConfig,
    ModelStatus,
    ModelMetrics,
    RoutingStrategy,
    get_model_router,
    init_model_router,
)
from .orchestrator import (
    Orchestrator,
    DAGDefinition,
    DAGExecution,
    DAGBuilder,
    TaskNode,
    TaskStatus,
    RetryPolicy,
    CircuitBreaker,
    CircuitState,
    get_orchestrator,
)
from .client import (
    # 客户端类
    BaseAgentClient,
    OpenAIAgentClient,
    AnthropicAgentClient,
    KimiAgentClientAdapter,
    AgentClient,
    # 消息模型
    AgentMessage,
    AgentResponse,
    StreamChunk,
    # 配置类
    ClientConfig,
    RetryConfig,
    RateLimitConfig,
    CacheConfig,
    # 错误类型
    AgentClientError,
    RateLimitError,
    ClientTimeoutError,
    ClientErrorType,
    # 核心组件
    TokenBucketRateLimiter,
    ResponseCache,
    RetryExecutor,
    # 工厂函数
    get_agent_client,
    get_agent_client_sync,
    quick_chat,
    quick_complete,
)
from .kimi_client import (
    KimiAgentClient,
    KimiConfig,
    KimiMessage,
    KimiResponse,
    KimiToolCall,
    get_kimi_client,
)
from .rag import (
    RAGEngine,
    Document,
    Chunk,
    RetrievalResult,
    RAGResponse,
    IndexStrategy,
    VectorStore,
    EmbeddingModel,
    get_rag_engine,
    index_document,
    rag_query,
    rag_retrieve,
)
from .workflow import (
    WorkflowEngine,
    WorkflowDefinition,
    WorkflowExecution,
    WorkflowStep,
    WorkflowStatus,
    StepType,
    TriggerType,
    get_workflow_engine,
)
from .multi_agent import (
    MultiAgentSystem,
    SupervisorAgent,
    WorkerAgent,
    AgentRole,
    AgentProfile,
    AgentTask,
    CommunicationType,
    create_research_team,
    create_dev_team,
)
from .human_loop import (
    HumanInTheLoop,
    ApprovalManager,
    FeedbackCollector,
    InterventionHandler,
    ApprovalRequest,
    ApprovalStatus,
    Feedback,
    FeedbackType,
    Intervention,
    InterventionType,
    get_human_loop,
)

__all__ = [
    # Core
    "AgentCore",
    "AgentState",
    "AgentConfig",
    "ThinkingResult",
    "ActionResult",
    "ReActStep",
    "create_agent",
    "get_agent",
    "list_agents",
    "remove_agent",
    # Memory
    "MemorySystem",
    "WorkingMemory",
    "EpisodicMemory",
    "SemanticMemory",
    "MemoryItem",
    "MemoryType",
    "Conversation",
    "get_memory_system",
    "init_memory_system",
    # Planner
    "Planner",
    "Plan",
    "PlanStep",
    "PlanningStrategy",
    "StepStatus",
    "get_planner",
    "init_planner",
    # Router
    "ModelRouter",
    "ModelConfig",
    "ModelStatus",
    "ModelMetrics",
    "RoutingStrategy",
    "get_model_router",
    "init_model_router",
    # Orchestrator
    "Orchestrator",
    "DAGDefinition",
    "DAGExecution",
    "DAGBuilder",
    "TaskNode",
    "TaskStatus",
    "RetryPolicy",
    "CircuitBreaker",
    "CircuitState",
    "get_orchestrator",
    # Clients
    "BaseAgentClient",
    "OpenAIAgentClient",
    "AnthropicAgentClient",
    "KimiAgentClientAdapter",
    "AgentClient",
    "AgentMessage",
    "AgentResponse",
    "StreamChunk",
    # Client Config
    "ClientConfig",
    "RetryConfig",
    "RateLimitConfig",
    "CacheConfig",
    # Client Errors
    "AgentClientError",
    "RateLimitError",
    "ClientTimeoutError",
    "ClientErrorType",
    # Client Components
    "TokenBucketRateLimiter",
    "ResponseCache",
    "RetryExecutor",
    # Client Factory
    "get_agent_client",
    "get_agent_client_sync",
    "quick_chat",
    "quick_complete",
    # Kimi Client
    "KimiAgentClient",
    "KimiConfig",
    "KimiMessage",
    "KimiResponse",
    "KimiToolCall",
    "get_kimi_client",
    # RAG
    "RAGEngine",
    "Document",
    "Chunk",
    "RetrievalResult",
    "RAGResponse",
    "IndexStrategy",
    "VectorStore",
    "EmbeddingModel",
    "get_rag_engine",
    "index_document",
    "rag_query",
    "rag_retrieve",
    # Workflow
    "WorkflowEngine",
    "WorkflowDefinition",
    "WorkflowExecution",
    "WorkflowStep",
    "WorkflowStatus",
    "StepType",
    "TriggerType",
    "get_workflow_engine",
    # Multi-Agent
    "MultiAgentSystem",
    "SupervisorAgent",
    "WorkerAgent",
    "AgentRole",
    "AgentProfile",
    "AgentTask",
    "CommunicationType",
    "create_research_team",
    "create_dev_team",
    # Human-in-Loop
    "HumanInTheLoop",
    "ApprovalManager",
    "FeedbackCollector",
    "InterventionHandler",
    "ApprovalRequest",
    "ApprovalStatus",
    "Feedback",
    "FeedbackType",
    "Intervention",
    "InterventionType",
    "get_human_loop",
]
