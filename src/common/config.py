"""
统一配置管理模块

支持：
- 环境变量配置
- 配置文件加载 (YAML/JSON)
- 多环境配置 (dev/staging/production)
- 动态配置更新
- 配置验证
- 敏感配置加密
- 配置热重载
- 配置变更通知
"""

import base64
import hashlib
import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field, field_validator

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False
    yaml = None  # type: ignore

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# 加载环境变量
load_dotenv()


# ========== 环境类型 ==========

class Environment(str, Enum):
    """环境类型"""
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


# ========== 配置变更事件 ==========

@dataclass
class ConfigChangeEvent:
    """配置变更事件"""
    key: str
    old_value: Any
    new_value: Any
    timestamp: datetime = field(default_factory=datetime.now)
    source: str = "env"  # env, file, api


class ServerConfig(BaseModel):
    """服务器配置"""
    host: str = "localhost"
    port: int = 8080
    log_level: str = "INFO"
    debug: bool = False
    
    # 增强配置
    workers: int = 4
    max_connections: int = 1000
    request_timeout: float = 30.0
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    enable_https: bool = False
    ssl_cert_path: Optional[str] = None
    ssl_key_path: Optional[str] = None
    
    @field_validator('log_level')
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level: {v}. Must be one of {valid_levels}")
        return v.upper()


class OpenAIConfig(BaseModel):
    """OpenAI配置"""
    api_key: str = ""
    model: str = "gpt-4o"
    base_url: Optional[str] = None
    max_tokens: int = 4096
    temperature: float = 0.7
    
    # 增强配置
    organization: Optional[str] = None
    timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    
    @field_validator('temperature')
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        if not 0 <= v <= 2:
            raise ValueError("Temperature must be between 0 and 2")
        return v
    
    def is_configured(self) -> bool:
        """检查是否已配置"""
        return bool(self.api_key)


class AnthropicConfig(BaseModel):
    """Anthropic配置"""
    api_key: str = ""
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 4096
    
    # 增强配置
    timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    
    def is_configured(self) -> bool:
        """检查是否已配置"""
        return bool(self.api_key)


class KimiConfig(BaseModel):
    """Kimi配置"""
    # 基础配置
    cli_path: str = "kimi"
    working_dir: Optional[str] = None
    debug: bool = False
    timeout: int = 300
    
    # 重试配置
    max_retries: int = 3
    initial_retry_delay: float = 1.0
    max_retry_delay: float = 30.0
    retry_multiplier: float = 2.0
    
    # 速率限制
    requests_per_minute: int = 60
    
    # 缓存配置
    enable_cache: bool = True
    cache_ttl: int = 3600
    cache_max_size: int = 500
    
    # 熔断器配置
    circuit_failure_threshold: int = 5
    circuit_success_threshold: int = 3
    circuit_timeout: float = 60.0
    
    # 监控
    enable_monitoring: bool = True


class AgentConfig(BaseModel):
    """智能体配置"""
    max_iterations: int = 10
    default_timeout: float = 60.0
    enable_memory: bool = True
    enable_planning: bool = True
    enable_reflection: bool = False
    
    # 增强配置
    step_timeout: float = 30.0
    enable_human_approval: bool = False
    require_approval_tools: list[str] = Field(default_factory=list)
    temperature: float = 0.7
    log_thoughts: bool = False
    log_actions: bool = True


class SkillsConfig(BaseModel):
    """技能服务配置"""
    enable_builtin: bool = True
    max_concurrent: int = 100
    default_timeout: float = 30.0
    enable_retry: bool = True
    max_retries: int = 3
    
    # 增强配置
    enable_caching: bool = True
    cache_ttl: int = 300
    enable_monitoring: bool = True
    rate_limit_per_minute: int = 1000


class MemoryConfigModel(BaseModel):
    """记忆系统配置"""
    # 工作记忆
    working_capacity: int = 20
    working_ttl_seconds: int = 3600
    
    # 情景记忆
    max_conversations: int = 100
    max_messages_per_conversation: int = 100
    conversation_ttl_days: int = 30
    
    # 语义记忆
    semantic_similarity_threshold: float = 0.7
    semantic_max_items: int = 10000
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./memory_store"
    auto_save_interval: int = 300
    
    # 整合
    enable_consolidation: bool = True
    consolidation_interval: int = 600
    consolidation_threshold: int = 10
    
    # 监控
    enable_monitoring: bool = True


class RouterConfig(BaseModel):
    """模型路由器配置"""
    default_strategy: str = "adaptive"
    enable_circuit_breaker: bool = True
    enable_health_check: bool = True
    
    # 熔断器
    circuit_breaker_threshold: int = 5
    circuit_breaker_recovery_timeout: float = 30.0
    
    # 重试
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # 健康检查
    health_check_interval: float = 30.0
    unhealthy_threshold: int = 3
    
    # 评分
    enable_scoring: bool = True
    score_latency_weight: float = 0.3
    score_success_weight: float = 0.4
    score_cost_weight: float = 0.2
    score_load_weight: float = 0.1
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./data/router_state.json"


class WorkflowConfig(BaseModel):
    """工作流引擎配置"""
    default_timeout: float = 60.0
    max_retries: int = 3
    retry_delay: float = 1.0
    max_concurrent_executions: int = 100
    max_concurrent_steps: int = 10
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./data/workflows"
    
    # 人机协作
    enable_human_loop: bool = True
    default_approval_timeout: float = 3600.0
    
    # 调度
    enable_scheduler: bool = False
    scheduler_check_interval: float = 60.0
    
    # 事件
    enable_events: bool = True
    event_queue_size: int = 1000


class OrchestratorConfig(BaseModel):
    """编排引擎配置"""
    default_timeout: float = 60.0
    max_concurrent_dags: int = 50
    max_concurrent_nodes: int = 20
    
    # 重试
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # 熔断器
    enable_circuit_breaker: bool = True
    circuit_failure_threshold: int = 5
    circuit_recovery_timeout: float = 30.0
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./data/orchestrator"
    
    # 监控
    enable_monitoring: bool = True


class PlannerConfig(BaseModel):
    """规划模块配置"""
    default_max_steps: int = 20
    default_step_timeout: float = 60.0
    max_retries_per_step: int = 3
    
    # 策略
    default_strategy: str = "plan_execute"
    enable_adaptive_strategy: bool = True
    
    # 并行
    enable_parallel_execution: bool = True
    max_parallel_steps: int = 5
    
    # 记忆
    enable_memory: bool = True
    save_plans_to_memory: bool = True
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./data/plans"


class RAGConfig(BaseModel):
    """RAG知识检索配置"""
    # 切分
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # 检索
    default_top_k: int = 5
    similarity_threshold: float = 0.5
    enable_hybrid_search: bool = True
    bm25_weight: float = 0.3
    vector_weight: float = 0.7
    
    # 查询扩展
    enable_query_expansion: bool = True
    max_expansion_queries: int = 3
    
    # 重排序
    enable_rerank: bool = True
    
    # 缓存
    enable_cache: bool = True
    cache_ttl: int = 3600
    cache_max_size: int = 1000
    
    # 嵌入
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    
    # 持久化
    enable_persistence: bool = False
    persistence_path: str = "./data/rag_store"


class HumanLoopConfig(BaseModel):
    """人机协作配置"""
    enable_monitoring: bool = True
    enable_escalation: bool = True
    approval_check_interval: float = 10.0
    max_feedbacks: int = 10000
    
    # 超时
    default_approval_timeout: float = 3600.0
    default_confirmation_timeout: float = 60.0
    
    # 通知
    enable_notifications: bool = True
    notification_channels: list[str] = Field(default_factory=lambda: ["webhook"])


class MultiAgentConfig(BaseModel):
    """多智能体配置"""
    max_workers: int = 10
    default_timeout: float = 60.0
    heartbeat_interval: float = 5.0
    task_timeout: float = 300.0
    
    # 通信
    message_ttl_seconds: int = 300
    max_queue_size: int = 1000
    
    # 监控
    enable_monitoring: bool = True
    enable_health_check: bool = True
    health_check_interval: float = 30.0


class MonitoringConfig(BaseModel):
    """监控配置"""
    enable_metrics: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    enable_alerts: bool = True
    
    # 指标
    metrics_export_interval: float = 60.0
    metrics_retention_hours: int = 24
    
    # 追踪
    trace_sample_rate: float = 1.0
    trace_retention_hours: int = 24
    
    # 审计
    audit_retention_days: int = 30
    
    # 告警
    alert_check_interval: float = 60.0


class SecurityConfig(BaseModel):
    """安全配置"""
    # 加密
    enable_encryption: bool = False
    encryption_key: str = ""  # 应该从安全存储获取
    
    # RBAC
    enable_rbac: bool = False
    default_role: str = "user"
    
    # 护栏
    enable_guardrails: bool = True
    max_input_length: int = 10000
    max_output_length: int = 50000
    sensitive_words: list[str] = Field(default_factory=list)
    
    # API 密钥
    enable_api_key_auth: bool = False
    api_key_header: str = "X-API-Key"


class AppConfig(BaseModel):
    """应用配置"""
    # 元数据
    environment: Environment = Environment.DEVELOPMENT
    app_name: str = "mcp-agent-server"
    version: str = "1.0.0"
    
    # 核心配置
    server: ServerConfig = Field(default_factory=ServerConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    anthropic: AnthropicConfig = Field(default_factory=AnthropicConfig)
    kimi: KimiConfig = Field(default_factory=KimiConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    skills: SkillsConfig = Field(default_factory=SkillsConfig)
    memory: MemoryConfigModel = Field(default_factory=MemoryConfigModel)
    
    # 扩展配置
    router: RouterConfig = Field(default_factory=RouterConfig)
    workflow: WorkflowConfig = Field(default_factory=WorkflowConfig)
    orchestrator: OrchestratorConfig = Field(default_factory=OrchestratorConfig)
    planner: PlannerConfig = Field(default_factory=PlannerConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    human_loop: HumanLoopConfig = Field(default_factory=HumanLoopConfig)
    multi_agent: MultiAgentConfig = Field(default_factory=MultiAgentConfig)
    monitoring: MonitoringConfig = Field(default_factory=MonitoringConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)

    @classmethod
    def from_env(cls, environment: Optional[Environment] = None) -> "AppConfig":
        """从环境变量加载配置"""
        env = environment or Environment(os.getenv("APP_ENVIRONMENT", "development"))
        
        return cls(
            environment=env,
            app_name=os.getenv("APP_NAME", "mcp-agent-server"),
            version=os.getenv("APP_VERSION", "1.0.0"),
            
            server=ServerConfig(
                host=os.getenv("MCP_SERVER_HOST", "localhost"),
                port=int(os.getenv("MCP_SERVER_PORT", "8080")),
                log_level=os.getenv("LOG_LEVEL", "INFO"),
                debug=os.getenv("DEBUG", "false").lower() == "true",
                workers=int(os.getenv("SERVER_WORKERS", "4")),
                max_connections=int(os.getenv("SERVER_MAX_CONNECTIONS", "1000")),
                request_timeout=float(os.getenv("SERVER_REQUEST_TIMEOUT", "30.0")),
                cors_origins=os.getenv("CORS_ORIGINS", "*").split(","),
                enable_https=os.getenv("ENABLE_HTTPS", "false").lower() == "true",
                ssl_cert_path=os.getenv("SSL_CERT_PATH"),
                ssl_key_path=os.getenv("SSL_KEY_PATH")
            ),
            openai=OpenAIConfig(
                api_key=os.getenv("OPENAI_API_KEY", ""),
                model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                base_url=os.getenv("OPENAI_BASE_URL"),
                max_tokens=int(os.getenv("OPENAI_MAX_TOKENS", "4096")),
                temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.7")),
                organization=os.getenv("OPENAI_ORGANIZATION"),
                timeout=float(os.getenv("OPENAI_TIMEOUT", "60.0")),
                max_retries=int(os.getenv("OPENAI_MAX_RETRIES", "3")),
                retry_delay=float(os.getenv("OPENAI_RETRY_DELAY", "1.0"))
            ),
            anthropic=AnthropicConfig(
                api_key=os.getenv("ANTHROPIC_API_KEY", ""),
                model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
                max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "4096")),
                timeout=float(os.getenv("ANTHROPIC_TIMEOUT", "60.0")),
                max_retries=int(os.getenv("ANTHROPIC_MAX_RETRIES", "3")),
                retry_delay=float(os.getenv("ANTHROPIC_RETRY_DELAY", "1.0"))
            ),
            kimi=KimiConfig(
                cli_path=os.getenv("KIMI_CLI_PATH", "kimi"),
                working_dir=os.getenv("KIMI_WORKING_DIR"),
                debug=os.getenv("KIMI_DEBUG", "false").lower() == "true",
                timeout=int(os.getenv("KIMI_TIMEOUT", "300")),
                max_retries=int(os.getenv("KIMI_MAX_RETRIES", "3")),
                initial_retry_delay=float(os.getenv("KIMI_INITIAL_RETRY_DELAY", "1.0")),
                max_retry_delay=float(os.getenv("KIMI_MAX_RETRY_DELAY", "30.0")),
                retry_multiplier=float(os.getenv("KIMI_RETRY_MULTIPLIER", "2.0")),
                requests_per_minute=int(os.getenv("KIMI_REQUESTS_PER_MINUTE", "60")),
                enable_cache=os.getenv("KIMI_ENABLE_CACHE", "true").lower() == "true",
                cache_ttl=int(os.getenv("KIMI_CACHE_TTL", "3600")),
                cache_max_size=int(os.getenv("KIMI_CACHE_MAX_SIZE", "500")),
                circuit_failure_threshold=int(os.getenv("KIMI_CIRCUIT_FAILURE_THRESHOLD", "5")),
                circuit_success_threshold=int(os.getenv("KIMI_CIRCUIT_SUCCESS_THRESHOLD", "3")),
                circuit_timeout=float(os.getenv("KIMI_CIRCUIT_TIMEOUT", "60.0")),
                enable_monitoring=os.getenv("KIMI_ENABLE_MONITORING", "true").lower() == "true"
            ),
            agent=AgentConfig(
                max_iterations=int(os.getenv("AGENT_MAX_ITERATIONS", "10")),
                default_timeout=float(os.getenv("AGENT_DEFAULT_TIMEOUT", "60.0")),
                enable_memory=os.getenv("AGENT_ENABLE_MEMORY", "true").lower() == "true",
                enable_planning=os.getenv("AGENT_ENABLE_PLANNING", "true").lower() == "true",
                enable_reflection=os.getenv("AGENT_ENABLE_REFLECTION", "false").lower() == "true",
                step_timeout=float(os.getenv("AGENT_STEP_TIMEOUT", "30.0")),
                enable_human_approval=os.getenv("AGENT_ENABLE_HUMAN_APPROVAL", "false").lower() == "true",
                temperature=float(os.getenv("AGENT_TEMPERATURE", "0.7")),
                log_thoughts=os.getenv("AGENT_LOG_THOUGHTS", "false").lower() == "true",
                log_actions=os.getenv("AGENT_LOG_ACTIONS", "true").lower() == "true"
            ),
            skills=SkillsConfig(
                enable_builtin=os.getenv("SKILLS_ENABLE_BUILTIN", "true").lower() == "true",
                max_concurrent=int(os.getenv("SKILLS_MAX_CONCURRENT", "100")),
                default_timeout=float(os.getenv("SKILLS_DEFAULT_TIMEOUT", "30.0")),
                enable_retry=os.getenv("SKILLS_ENABLE_RETRY", "true").lower() == "true",
                max_retries=int(os.getenv("SKILLS_MAX_RETRIES", "3")),
                enable_caching=os.getenv("SKILLS_ENABLE_CACHING", "true").lower() == "true",
                cache_ttl=int(os.getenv("SKILLS_CACHE_TTL", "300")),
                enable_monitoring=os.getenv("SKILLS_ENABLE_MONITORING", "true").lower() == "true",
                rate_limit_per_minute=int(os.getenv("SKILLS_RATE_LIMIT", "1000"))
            ),
            memory=MemoryConfigModel(
                working_capacity=int(os.getenv("MEMORY_WORKING_CAPACITY", "20")),
                working_ttl_seconds=int(os.getenv("MEMORY_WORKING_TTL", "3600")),
                max_conversations=int(os.getenv("MEMORY_MAX_CONVERSATIONS", "100")),
                max_messages_per_conversation=int(os.getenv("MEMORY_MAX_MESSAGES", "100")),
                conversation_ttl_days=int(os.getenv("MEMORY_CONVERSATION_TTL_DAYS", "30")),
                semantic_similarity_threshold=float(os.getenv("MEMORY_SIMILARITY_THRESHOLD", "0.7")),
                semantic_max_items=int(os.getenv("MEMORY_SEMANTIC_MAX_ITEMS", "10000")),
                enable_persistence=os.getenv("MEMORY_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("MEMORY_PERSISTENCE_PATH", "./memory_store"),
                auto_save_interval=int(os.getenv("MEMORY_AUTO_SAVE_INTERVAL", "300")),
                enable_consolidation=os.getenv("MEMORY_ENABLE_CONSOLIDATION", "true").lower() == "true",
                consolidation_interval=int(os.getenv("MEMORY_CONSOLIDATION_INTERVAL", "600")),
                consolidation_threshold=int(os.getenv("MEMORY_CONSOLIDATION_THRESHOLD", "10")),
                enable_monitoring=os.getenv("MEMORY_ENABLE_MONITORING", "true").lower() == "true"
            ),
            router=RouterConfig(
                default_strategy=os.getenv("ROUTER_DEFAULT_STRATEGY", "adaptive"),
                enable_circuit_breaker=os.getenv("ROUTER_ENABLE_CIRCUIT_BREAKER", "true").lower() == "true",
                enable_health_check=os.getenv("ROUTER_ENABLE_HEALTH_CHECK", "true").lower() == "true",
                circuit_breaker_threshold=int(os.getenv("ROUTER_CIRCUIT_THRESHOLD", "5")),
                circuit_breaker_recovery_timeout=float(os.getenv("ROUTER_CIRCUIT_RECOVERY", "30.0")),
                max_retries=int(os.getenv("ROUTER_MAX_RETRIES", "3")),
                health_check_interval=float(os.getenv("ROUTER_HEALTH_CHECK_INTERVAL", "30.0")),
                enable_scoring=os.getenv("ROUTER_ENABLE_SCORING", "true").lower() == "true",
                enable_persistence=os.getenv("ROUTER_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("ROUTER_PERSISTENCE_PATH", "./data/router_state.json")
            ),
            workflow=WorkflowConfig(
                default_timeout=float(os.getenv("WORKFLOW_DEFAULT_TIMEOUT", "60.0")),
                max_retries=int(os.getenv("WORKFLOW_MAX_RETRIES", "3")),
                max_concurrent_executions=int(os.getenv("WORKFLOW_MAX_CONCURRENT", "100")),
                enable_persistence=os.getenv("WORKFLOW_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("WORKFLOW_PERSISTENCE_PATH", "./data/workflows"),
                enable_human_loop=os.getenv("WORKFLOW_ENABLE_HUMAN_LOOP", "true").lower() == "true",
                enable_scheduler=os.getenv("WORKFLOW_ENABLE_SCHEDULER", "false").lower() == "true",
                enable_events=os.getenv("WORKFLOW_ENABLE_EVENTS", "true").lower() == "true"
            ),
            orchestrator=OrchestratorConfig(
                default_timeout=float(os.getenv("ORCHESTRATOR_DEFAULT_TIMEOUT", "60.0")),
                max_concurrent_dags=int(os.getenv("ORCHESTRATOR_MAX_DAGS", "50")),
                max_concurrent_nodes=int(os.getenv("ORCHESTRATOR_MAX_NODES", "20")),
                enable_circuit_breaker=os.getenv("ORCHESTRATOR_ENABLE_CIRCUIT_BREAKER", "true").lower() == "true",
                enable_persistence=os.getenv("ORCHESTRATOR_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("ORCHESTRATOR_PERSISTENCE_PATH", "./data/orchestrator"),
                enable_monitoring=os.getenv("ORCHESTRATOR_ENABLE_MONITORING", "true").lower() == "true"
            ),
            planner=PlannerConfig(
                default_max_steps=int(os.getenv("PLANNER_MAX_STEPS", "20")),
                default_step_timeout=float(os.getenv("PLANNER_STEP_TIMEOUT", "60.0")),
                default_strategy=os.getenv("PLANNER_DEFAULT_STRATEGY", "plan_execute"),
                enable_parallel_execution=os.getenv("PLANNER_ENABLE_PARALLEL", "true").lower() == "true",
                enable_memory=os.getenv("PLANNER_ENABLE_MEMORY", "true").lower() == "true",
                enable_persistence=os.getenv("PLANNER_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("PLANNER_PERSISTENCE_PATH", "./data/plans")
            ),
            rag=RAGConfig(
                chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "500")),
                chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "50")),
                default_top_k=int(os.getenv("RAG_TOP_K", "5")),
                similarity_threshold=float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.5")),
                enable_hybrid_search=os.getenv("RAG_ENABLE_HYBRID", "true").lower() == "true",
                enable_query_expansion=os.getenv("RAG_ENABLE_EXPANSION", "true").lower() == "true",
                enable_rerank=os.getenv("RAG_ENABLE_RERANK", "true").lower() == "true",
                enable_cache=os.getenv("RAG_ENABLE_CACHE", "true").lower() == "true",
                cache_ttl=int(os.getenv("RAG_CACHE_TTL", "3600")),
                embedding_model=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
                enable_persistence=os.getenv("RAG_ENABLE_PERSISTENCE", "false").lower() == "true",
                persistence_path=os.getenv("RAG_PERSISTENCE_PATH", "./data/rag_store")
            ),
            human_loop=HumanLoopConfig(
                enable_monitoring=os.getenv("HUMAN_LOOP_ENABLE_MONITORING", "true").lower() == "true",
                enable_escalation=os.getenv("HUMAN_LOOP_ENABLE_ESCALATION", "true").lower() == "true",
                approval_check_interval=float(os.getenv("HUMAN_LOOP_CHECK_INTERVAL", "10.0")),
                max_feedbacks=int(os.getenv("HUMAN_LOOP_MAX_FEEDBACKS", "10000")),
                default_approval_timeout=float(os.getenv("HUMAN_LOOP_APPROVAL_TIMEOUT", "3600.0")),
                enable_notifications=os.getenv("HUMAN_LOOP_ENABLE_NOTIFICATIONS", "true").lower() == "true"
            ),
            multi_agent=MultiAgentConfig(
                max_workers=int(os.getenv("MULTI_AGENT_MAX_WORKERS", "10")),
                default_timeout=float(os.getenv("MULTI_AGENT_TIMEOUT", "60.0")),
                heartbeat_interval=float(os.getenv("MULTI_AGENT_HEARTBEAT", "5.0")),
                task_timeout=float(os.getenv("MULTI_AGENT_TASK_TIMEOUT", "300.0")),
                enable_monitoring=os.getenv("MULTI_AGENT_ENABLE_MONITORING", "true").lower() == "true",
                enable_health_check=os.getenv("MULTI_AGENT_ENABLE_HEALTH_CHECK", "true").lower() == "true"
            ),
            monitoring=MonitoringConfig(
                enable_metrics=os.getenv("MONITORING_ENABLE_METRICS", "true").lower() == "true",
                enable_tracing=os.getenv("MONITORING_ENABLE_TRACING", "true").lower() == "true",
                enable_audit=os.getenv("MONITORING_ENABLE_AUDIT", "true").lower() == "true",
                enable_alerts=os.getenv("MONITORING_ENABLE_ALERTS", "true").lower() == "true",
                metrics_export_interval=float(os.getenv("MONITORING_METRICS_INTERVAL", "60.0")),
                trace_sample_rate=float(os.getenv("MONITORING_TRACE_SAMPLE_RATE", "1.0")),
                audit_retention_days=int(os.getenv("MONITORING_AUDIT_RETENTION", "30"))
            ),
            security=SecurityConfig(
                enable_encryption=os.getenv("SECURITY_ENABLE_ENCRYPTION", "false").lower() == "true",
                encryption_key=os.getenv("SECURITY_ENCRYPTION_KEY", ""),
                enable_rbac=os.getenv("SECURITY_ENABLE_RBAC", "false").lower() == "true",
                default_role=os.getenv("SECURITY_DEFAULT_ROLE", "user"),
                enable_guardrails=os.getenv("SECURITY_ENABLE_GUARDRAILS", "true").lower() == "true",
                max_input_length=int(os.getenv("SECURITY_MAX_INPUT_LENGTH", "10000")),
                max_output_length=int(os.getenv("SECURITY_MAX_OUTPUT_LENGTH", "50000")),
                enable_api_key_auth=os.getenv("SECURITY_ENABLE_API_KEY", "false").lower() == "true",
                api_key_header=os.getenv("SECURITY_API_KEY_HEADER", "X-API-Key")
            )
        )
    
    @classmethod
    def from_file(cls, file_path: str) -> "AppConfig":
        """从配置文件加载"""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {file_path}")
        
        if path.suffix in ('.yaml', '.yml'):
            if not YAML_AVAILABLE:
                raise ImportError("PyYAML is required to load YAML config files")
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
        elif path.suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        return cls(**data)
    
    def to_dict(self) -> dict[str, Any]:
        """转换为字典"""
        return self.model_dump()
    
    def to_json(self, indent: int = 2) -> str:
        """转换为 JSON"""
        return self.model_dump_json(indent=indent)
    
    def to_yaml(self) -> str:
        """转换为 YAML"""
        if not YAML_AVAILABLE:
            raise ImportError("PyYAML is required to export YAML")
        return yaml.dump(self.model_dump(), default_flow_style=False, allow_unicode=True)
    
    def save_to_file(self, file_path: str):
        """保存到文件"""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if path.suffix in ('.yaml', '.yml'):
            with open(path, 'w', encoding='utf-8') as f:
                f.write(self.to_yaml())
        elif path.suffix == '.json':
            with open(path, 'w', encoding='utf-8') as f:
                f.write(self.to_json())
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        logger.info("Config saved to %s", file_path)
    
    def get_nested(self, key: str, default: Any = None) -> Any:
        """获取嵌套配置值"""
        parts = key.split('.')
        value: Any = self
        
        for part in parts:
            if hasattr(value, part):
                value = getattr(value, part)
            elif isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return default
        
        return value
    
    def validate_all(self) -> list[str]:
        """验证所有配置"""
        issues = []
        
        # 检查 LLM 配置
        openai_configured = bool(self.openai.api_key) if hasattr(self.openai, 'api_key') else False
        anthropic_configured = bool(self.anthropic.api_key) if hasattr(self.anthropic, 'api_key') else False
        if not openai_configured and not anthropic_configured:
            issues.append("No LLM provider configured (OpenAI or Anthropic)")
        
        # 检查生产环境必需配置
        if self.environment == Environment.PRODUCTION:
            server_debug = getattr(self.server, 'debug', False)
            if server_debug:
                issues.append("Debug mode should be disabled in production")
            
            security_encryption = getattr(self.security, 'enable_encryption', False)
            if not security_encryption:
                issues.append("Encryption should be enabled in production")
            
            encryption_key = getattr(self.security, 'encryption_key', "")
            if encryption_key and len(encryption_key) < 32:
                issues.append("Encryption key should be at least 32 characters")
        
        return issues


# ========== 配置管理器 ==========

class ConfigManager:
    """
    配置管理器
    
    功能：
    - 配置热重载
    - 配置变更通知
    - 多环境支持
    - 配置加密/解密
    """
    
    _instance: Optional["ConfigManager"] = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        self._config: AppConfig = AppConfig.from_env()
        self._listeners: list[Callable[[ConfigChangeEvent], None]] = []
        self._config_files: list[str] = []
        self._watch_thread: Optional[threading.Thread] = None
        self._watching = False
        self._last_hash: str = ""
        self._encryption_key: Optional[bytes] = None
        
        logger.info("ConfigManager initialized")
    
    @property
    def config(self) -> AppConfig:
        """获取当前配置"""
        return self._config
    
    def set_config(self, new_config: AppConfig):
        """设置配置"""
        old_config = self._config
        self._config = new_config
        
        # 通知变更
        self._notify_change(ConfigChangeEvent(
            key="*",
            old_value=old_config,
            new_value=new_config,
            source="api"
        ))
    
    def reload(self, source: str = "env") -> AppConfig:
        """重新加载配置"""
        old_config = self._config
        
        if source == "env":
            load_dotenv(override=True)
            self._config = AppConfig.from_env(self._config.environment)
        elif source == "file" and self._config_files:
            self._config = AppConfig.from_file(self._config_files[0])
        
        # 通知变更
        self._notify_change(ConfigChangeEvent(
            key="*",
            old_value=old_config,
            new_value=self._config,
            source=source
        ))
        
        logger.info("Config reloaded from %s", source)
        return self._config
    
    def load_from_file(self, file_path: str):
        """从文件加载配置"""
        self._config = AppConfig.from_file(file_path)
        self._config_files.append(file_path)
        logger.info("Config loaded from %s", file_path)
    
    def add_listener(self, listener: Callable[[ConfigChangeEvent], None]):
        """添加配置变更监听器"""
        self._listeners.append(listener)
    
    def remove_listener(self, listener: Callable[[ConfigChangeEvent], None]):
        """移除配置变更监听器"""
        if listener in self._listeners:
            self._listeners.remove(listener)
    
    def _notify_change(self, event: ConfigChangeEvent):
        """通知配置变更"""
        for listener in self._listeners:
            try:
                listener(event)
            except Exception as e:
                logger.error("Config change listener error: %s", e)
    
    def watch_file(self, file_path: str, interval: float = 5.0):
        """监视配置文件变更"""
        if file_path not in self._config_files:
            self._config_files.append(file_path)
        
        if self._watching:
            return
        
        self._watching = True
        self._watch_thread = threading.Thread(
            target=self._watch_loop,
            args=(file_path, interval),
            daemon=True
        )
        self._watch_thread.start()
        logger.info("Started watching config file: %s", file_path)
    
    def stop_watching(self):
        """停止监视"""
        self._watching = False
        if self._watch_thread:
            self._watch_thread.join(timeout=2)
    
    def _watch_loop(self, file_path: str, interval: float):
        """文件监视循环"""
        while self._watching:
            try:
                if Path(file_path).exists():
                    current_hash = self._compute_file_hash(file_path)
                    if self._last_hash and current_hash != self._last_hash:
                        logger.info("Config file changed, reloading...")
                        self.load_from_file(file_path)
                    self._last_hash = current_hash
            except Exception as e:
                logger.error("Config watch error: %s", e)
            
            time.sleep(interval)
    
    def _compute_file_hash(self, file_path: str) -> str:
        """计算文件哈希"""
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    # ========== 加密功能 ==========
    
    def set_encryption_key(self, key: str):
        """设置加密密钥"""
        # 使用 SHA256 派生固定长度密钥
        self._encryption_key = hashlib.sha256(key.encode()).digest()
    
    def encrypt_value(self, value: str) -> str:
        """加密配置值（简单的 XOR 加密，生产环境建议使用更强的加密）"""
        if not self._encryption_key:
            raise ValueError("Encryption key not set")
        
        encrypted = bytes([
            ord(c) ^ self._encryption_key[i % len(self._encryption_key)]
            for i, c in enumerate(value)
        ])
        return base64.b64encode(encrypted).decode()
    
    def decrypt_value(self, encrypted: str) -> str:
        """解密配置值"""
        if not self._encryption_key:
            raise ValueError("Encryption key not set")
        
        encrypted_bytes = base64.b64decode(encrypted.encode())
        decrypted = bytes([
            b ^ self._encryption_key[i % len(self._encryption_key)]
            for i, b in enumerate(encrypted_bytes)
        ])
        return decrypted.decode()
    
    # ========== 便捷方法 ==========
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值"""
        return self._config.get_nested(key, default)
    
    def is_production(self) -> bool:
        """是否生产环境"""
        return self._config.environment == Environment.PRODUCTION
    
    def is_debug(self) -> bool:
        """是否调试模式"""
        return self._config.server.debug
    
    def validate(self) -> list[str]:
        """验证配置"""
        return self._config.validate_all()
    
    def get_stats(self) -> dict[str, Any]:
        """获取配置统计"""
        return {
            "environment": self._config.environment.value,
            "app_name": self._config.app_name,
            "version": self._config.version,
            "config_files": self._config_files,
            "watching": self._watching,
            "listeners_count": len(self._listeners),
            "validation_issues": self.validate()
        }


# ========== 全局实例和函数 ==========

_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    """获取配置管理器"""
    global _config_manager  # pylint: disable=global-statement
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager


def get_config() -> AppConfig:
    """获取配置"""
    return get_config_manager().config


def reload_config(source: str = "env") -> AppConfig:
    """重新加载配置"""
    return get_config_manager().reload(source)


def load_config_from_file(file_path: str):
    """从文件加载配置"""
    get_config_manager().load_from_file(file_path)


def watch_config_file(file_path: str, interval: float = 5.0):
    """监视配置文件"""
    get_config_manager().watch_file(file_path, interval)


def on_config_change(listener: Callable[[ConfigChangeEvent], None]):
    """注册配置变更监听器"""
    get_config_manager().add_listener(listener)


def validate_config() -> list[str]:
    """验证配置"""
    return get_config_manager().validate()


# 兼容旧代码
config = get_config()


# ========== 环境特定配置 ==========

def get_environment_config(env: Environment) -> dict[str, Any]:
    """获取环境特定的默认配置"""
    base = {
        Environment.DEVELOPMENT: {
            "server.debug": True,
            "server.log_level": "DEBUG",
            "monitoring.trace_sample_rate": 1.0,
            "security.enable_encryption": False,
        },
        Environment.STAGING: {
            "server.debug": False,
            "server.log_level": "INFO",
            "monitoring.trace_sample_rate": 0.5,
            "security.enable_encryption": True,
        },
        Environment.PRODUCTION: {
            "server.debug": False,
            "server.log_level": "WARNING",
            "monitoring.trace_sample_rate": 0.1,
            "security.enable_encryption": True,
            "security.enable_rbac": True,
        },
        Environment.TESTING: {
            "server.debug": True,
            "server.log_level": "DEBUG",
            "monitoring.enable_metrics": False,
            "monitoring.enable_tracing": False,
        }
    }
    return base.get(env, {})


def create_config_template(file_path: str = "config.template.yaml"):
    """创建配置模板文件"""
    template = AppConfig()
    template.save_to_file(file_path)
    logger.info("Config template created: %s", file_path)
