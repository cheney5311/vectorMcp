"""
公共模块 - 跨层共享组件

包含：
- 配置管理
- 上下文管理
- 监控审计
- 运行时管理
- 通用工具
- 安全护栏
- RBAC 权限控制
"""

__version__ = "1.0.0"

from .config import (
    AppConfig,
    ServerConfig,
    OpenAIConfig,
    AnthropicConfig,
    KimiConfig,
    AgentConfig,
    SkillsConfig,
    get_config,
    reload_config,
)
from .context import (
    ContextManager,
    ContextType,
    ContextEntry,
    SessionContext,
    SkillContext,
    ContextStorage,
    InMemoryContextStorage,
    get_context_manager,
    init_context_manager,
)
from .types import (
    ExecutionStatus,
    ErrorCode,
    Priority,
    ErrorInfo,
    ExecutionMetrics,
    Message,
    ToolCall,
    ToolResult,
    TenantContext,
    ExecutionContext,
)
from .monitoring import (
    MetricsRegistry,
    MetricType,
    Tracer,
    Span,
    AuditLogger,
    AuditAction,
    AuditLog,
    AlertManager,
    AlertSeverity,
    Alert,
    HealthCheck,
    HealthStatus,
    HealthChecker,
    MonitoringManager,
    get_monitoring,
)
from .guardrails import (
    Guardrails,
    InputValidator,
    OutputFilter,
    ContentSafetyChecker,
    Rule,
    CheckResult,
    RiskLevel,
    ContentType,
    ActionType,
    get_guardrails,
)
from .rbac import (
    RBACSystem,
    RoleManager,
    UserManager,
    PolicyEngine,
    Role,
    User,
    Permission,
    PermissionType,
    ResourceType,
    AccessContext,
    AccessDecision,
    get_rbac,
)
from .similarity import SimilarityCalculator

__all__ = [
    # Config
    "AppConfig",
    "ServerConfig",
    "OpenAIConfig",
    "AnthropicConfig",
    "KimiConfig",
    "AgentConfig",
    "SkillsConfig",
    "get_config",
    "reload_config",
    # Context
    "ContextManager",
    "ContextType",
    "ContextEntry",
    "SessionContext",
    "SkillContext",
    "ContextStorage",
    "InMemoryContextStorage",
    "get_context_manager",
    "init_context_manager",
    # Types
    "ExecutionStatus",
    "ErrorCode",
    "Priority",
    "ErrorInfo",
    "ExecutionMetrics",
    "Message",
    "ToolCall",
    "ToolResult",
    "TenantContext",
    "ExecutionContext",
    # Monitoring
    "MetricsRegistry",
    "MetricType",
    "Tracer",
    "Span",
    "AuditLogger",
    "AuditAction",
    "AuditLog",
    "AlertManager",
    "AlertSeverity",
    "Alert",
    "HealthCheck",
    "HealthStatus",
    "HealthChecker",
    "MonitoringManager",
    "get_monitoring",
    # Guardrails
    "Guardrails",
    "InputValidator",
    "OutputFilter",
    "ContentSafetyChecker",
    "Rule",
    "CheckResult",
    "RiskLevel",
    "ContentType",
    "ActionType",
    "get_guardrails",
    # RBAC
    "RBACSystem",
    "RoleManager",
    "UserManager",
    "PolicyEngine",
    "Role",
    "User",
    "Permission",
    "PermissionType",
    "ResourceType",
    "AccessContext",
    "AccessDecision",
    "get_rbac",
    # Similarity
    "SimilarityCalculator",
]
