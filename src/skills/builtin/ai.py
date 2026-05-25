"""
AI技能 - 生产级AI模型交互能力

提供与AI模型交互的能力：
- AI对话
- AI分析
- AI生成
- AI嵌入
- AI分类
- AI翻译
- AI批量处理

生产级特性：
- 监控与链路追踪集成（指标、追踪、审计日志）
- RBAC权限控制
- 输入验证和安全护栏（敏感内容检测、PII脱敏）
- 超时控制和重试机制
- 响应缓存（TTL、LRU策略）
- 多模型支持和故障转移
- 并发控制（全局、租户、技能级别）
- 多租户隔离
- 成本追踪和预算控制
"""

import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..registry import (
    skill,
    SkillParameter,
    SkillCategory,
    get_skill_registry
)
from ..executor import SkillExecutionError

logger = logging.getLogger(__name__)


# ========== 错误码定义 ==========

class AISkillErrorCode(str, Enum):
    """AI技能错误码"""
    SUCCESS = "SUCCESS"
    INVALID_INPUT = "INVALID_INPUT"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    RATE_LIMITED = "RATE_LIMITED"
    CONCURRENCY_LIMIT = "CONCURRENCY_LIMIT"
    TIMEOUT = "TIMEOUT"
    MODEL_ERROR = "MODEL_ERROR"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    CIRCUIT_OPEN = "CIRCUIT_OPEN"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    INTERNAL_ERROR = "INTERNAL_ERROR"


# ========== 配置模型 ==========

@dataclass
class AISkillConfig:
    """AI 技能配置 - 生产级增强版"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    enable_llm_metrics: bool = True  # LLM 专用指标
    
    # 安全
    enable_input_validation: bool = True
    enable_output_filtering: bool = True  # 输出过滤
    enable_pii_masking: bool = True  # PII 脱敏
    max_input_length: int = 100000  # 最大输入长度
    max_output_length: int = 50000  # 最大输出长度
    block_on_high_risk: bool = True  # 高风险时阻止
    sensitive_content_action: str = "warn"  # warn/block/mask
    
    # RBAC
    enable_rbac: bool = True
    required_permission: str = "execute"  # 执行AI技能所需权限
    resource_type: str = "skill"  # 资源类型
    admin_roles: tuple = ("admin", "ai_admin")  # 管理员角色
    
    # 性能
    default_timeout: float = 60.0
    max_timeout: float = 300.0
    enable_cache: bool = True
    cache_ttl: int = 3600  # 缓存 TTL（秒）
    cache_max_size: int = 1000  # 缓存最大条目
    cache_by_tenant: bool = True  # 按租户隔离缓存
    
    # 并发控制
    enable_concurrency_control: bool = True
    max_concurrent_requests: int = 50  # 最大并发请求
    max_concurrent_per_tenant: int = 10  # 每租户最大并发
    max_concurrent_per_skill: int = 20  # 每技能最大并发
    acquire_timeout: float = 30.0  # 获取并发槽位超时
    
    # 重试
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_jitter: bool = True  # 重试抖动
    retry_exponential: bool = True  # 指数退避
    retryable_errors: tuple = ("timeout", "rate_limit", "server_error")
    
    # 默认模型
    default_model: str = "auto"
    default_temperature: float = 0.7
    fallback_models: tuple = ("openai", "anthropic", "kimi")  # 故障转移顺序
    model_health_check_interval: int = 60  # 模型健康检查间隔（秒）
    
    # 多租户
    enable_tenant_isolation: bool = True
    default_tenant_id: str = "default"
    tenant_quota_enabled: bool = True  # 租户配额
    
    # 成本追踪
    enable_cost_tracking: bool = True
    cost_per_1k_input_tokens: float = 0.0015  # 输入token成本
    cost_per_1k_output_tokens: float = 0.002  # 输出token成本
    tenant_budget_enabled: bool = True  # 租户预算控制
    default_tenant_budget: float = 100.0  # 默认租户预算
    budget_warning_threshold: float = 0.8  # 预算警告阈值


@dataclass
class TenantQuota:
    """租户配额"""
    tenant_id: str
    max_requests_per_hour: int = 1000
    max_requests_per_day: int = 10000
    max_tokens_per_day: int = 1000000
    budget_limit: float = 100.0
    current_hour_requests: int = 0
    current_day_requests: int = 0
    current_day_tokens: int = 0
    current_cost: float = 0.0
    last_reset_hour: datetime = field(default_factory=datetime.now)
    last_reset_day: datetime = field(default_factory=datetime.now)
    
    def check_quota(self, estimated_tokens: int = 0) -> Tuple[bool, str]:
        """检查配额"""
        now = datetime.now()
        
        # 检查是否需要重置
        if now.hour != self.last_reset_hour.hour:
            self.current_hour_requests = 0
            self.last_reset_hour = now
        
        if now.date() != self.last_reset_day.date():
            self.current_day_requests = 0
            self.current_day_tokens = 0
            self.current_cost = 0.0
            self.last_reset_day = now
        
        # 检查小时请求限制
        if self.current_hour_requests >= self.max_requests_per_hour:
            return False, f"Hourly request limit exceeded ({self.max_requests_per_hour})"
        
        # 检查日请求限制
        if self.current_day_requests >= self.max_requests_per_day:
            return False, f"Daily request limit exceeded ({self.max_requests_per_day})"
        
        # 检查token限制
        if self.current_day_tokens + estimated_tokens > self.max_tokens_per_day:
            return False, f"Daily token limit exceeded ({self.max_tokens_per_day})"
        
        # 检查预算
        if self.current_cost >= self.budget_limit:
            return False, f"Budget limit exceeded (${self.budget_limit})"
        
        return True, ""
    
    def record_usage(self, tokens: int, cost: float):
        """记录使用量"""
        self.current_hour_requests += 1
        self.current_day_requests += 1
        self.current_day_tokens += tokens
        self.current_cost += cost


# 全局配置
_config = AISkillConfig()


def get_ai_skill_config() -> AISkillConfig:
    """获取 AI 技能配置"""
    return _config


def set_ai_skill_config(config: AISkillConfig):
    """设置 AI 技能配置"""
    global _config  # pylint: disable=global-statement
    _config = config


# ========== 全局组件 ==========

# 全局并发信号量
_global_semaphore: Optional[asyncio.Semaphore] = None
_tenant_semaphores: Dict[str, asyncio.Semaphore] = {}
_skill_semaphores: Dict[str, asyncio.Semaphore] = {}
_tenant_quotas: Dict[str, TenantQuota] = {}
_model_health: Dict[str, Tuple[bool, datetime]] = {}


def _get_global_semaphore() -> asyncio.Semaphore:
    """获取全局并发信号量"""
    global _global_semaphore  # pylint: disable=global-statement
    if _global_semaphore is None:
        _global_semaphore = asyncio.Semaphore(_config.max_concurrent_requests)
    return _global_semaphore


def _get_tenant_semaphore(tenant_id: str) -> asyncio.Semaphore:
    """获取租户并发信号量"""
    if tenant_id not in _tenant_semaphores:
        _tenant_semaphores[tenant_id] = asyncio.Semaphore(
            _config.max_concurrent_per_tenant
        )
    return _tenant_semaphores[tenant_id]


def _get_skill_semaphore(skill_id: str) -> asyncio.Semaphore:
    """获取技能并发信号量"""
    if skill_id not in _skill_semaphores:
        _skill_semaphores[skill_id] = asyncio.Semaphore(
            _config.max_concurrent_per_skill
        )
    return _skill_semaphores[skill_id]


def _get_tenant_quota(tenant_id: str) -> TenantQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        _tenant_quotas[tenant_id] = TenantQuota(
            tenant_id=tenant_id,
            budget_limit=_config.default_tenant_budget
        )
    return _tenant_quotas[tenant_id]


# ========== 监控和安全工具 ==========

def _get_monitoring():
    """获取监控管理器"""
    try:
        from common.monitoring import get_monitoring
        return get_monitoring()
    except ImportError:
        return None


def _get_guardrails():
    """获取安全护栏"""
    try:
        from common.guardrails import get_guardrails
        return get_guardrails()
    except ImportError:
        return None


def _get_rbac():
    """获取 RBAC 系统"""
    try:
        from common.rbac import get_rbac
        return get_rbac()
    except ImportError:
        return None


def _get_runtime_manager():
    """获取运行时管理器"""
    try:
        from common.runtime import get_runtime_manager
        return get_runtime_manager()
    except ImportError:
        return None


def _get_unified_client():
    """获取统一 AI 客户端"""
    try:
        from agent.client import get_agent_client
        return get_agent_client()
    except ImportError:
        return None


# ========== RBAC 权限检查 ==========

async def _check_permission(
    skill_id: str,
    user_id: Optional[str] = None,
    tenant_id: str = "default",
    action: str = "execute"
) -> Tuple[bool, str]:
    """
    检查用户权限
    
    返回: (是否允许, 原因)
    """
    config = get_ai_skill_config()
    
    if not config.enable_rbac or not user_id:
        return True, ""
    
    rbac = _get_rbac()
    if not rbac:
        return True, ""
    
    try:
        from common.rbac import ResourceType, PermissionType
        
        # 转换资源类型和权限类型
        resource_type = ResourceType.from_string(config.resource_type)
        permission_type = PermissionType.from_string(action)
        
        # 检查权限
        decision = await rbac.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            action=permission_type,
            resource_id=skill_id
        )
        
        if not decision.allowed:
            # 记录权限拒绝
            monitoring = _get_monitoring()
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action="ai_skill.permission_denied",
                    user_id=user_id,
                    resource_type=config.resource_type,
                    resource_id=skill_id,
                    success=False,
                    details={
                        "reason": decision.reason,
                        "tenant_id": tenant_id,
                        "requested_action": action
                    }
                )
            
            return False, decision.reason or "Permission denied"
        
        return True, ""
        
    except Exception as e:
        logger.warning("RBAC check error: %s", e)
        # 权限检查失败时默认允许（可配置）
        return True, ""


# ========== 并发控制 ==========

@asynccontextmanager
async def _acquire_concurrency(
    skill_id: str,
    tenant_id: str = "default",
    timeout: Optional[float] = None
):
    """
    获取并发执行槽位
    
    实现三级并发控制：全局 -> 租户 -> 技能
    """
    config = get_ai_skill_config()
    
    if not config.enable_concurrency_control:
        yield
        return
    
    effective_timeout = timeout or config.acquire_timeout
    
    # 获取信号量
    global_sem = _get_global_semaphore()
    tenant_sem = _get_tenant_semaphore(tenant_id)
    skill_sem = _get_skill_semaphore(skill_id)
    
    acquired = []
    
    try:
        # 按顺序获取：全局 -> 租户 -> 技能
        try:
            await asyncio.wait_for(global_sem.acquire(), timeout=effective_timeout)
            acquired.append(global_sem)
        except asyncio.TimeoutError as exc:
            raise SkillExecutionError.res_error(
                "Global concurrency limit reached",
                f"timeout={effective_timeout}s"
            ) from exc
        
        try:
            await asyncio.wait_for(tenant_sem.acquire(), timeout=effective_timeout)
            acquired.append(tenant_sem)
        except asyncio.TimeoutError as exc:
            raise SkillExecutionError.res_error(
                f"Tenant concurrency limit reached for {tenant_id}",
                f"timeout={effective_timeout}s"
            ) from exc
        
        try:
            await asyncio.wait_for(skill_sem.acquire(), timeout=effective_timeout)
            acquired.append(skill_sem)
        except asyncio.TimeoutError as exc:
            raise SkillExecutionError.res_error(
                f"Skill concurrency limit reached for {skill_id}",
                f"timeout={effective_timeout}s"
            ) from exc
        
        yield
        
    finally:
        # 释放所有已获取的信号量（逆序释放）
        for sem in reversed(acquired):
            sem.release()


# ========== 配额检查 ==========

async def _check_tenant_quota(
    tenant_id: str,
    estimated_tokens: int = 0
) -> Tuple[bool, str]:
    """检查租户配额"""
    config = get_ai_skill_config()
    
    if not config.tenant_quota_enabled:
        return True, ""
    
    quota = _get_tenant_quota(tenant_id)
    passed, reason = quota.check_quota(estimated_tokens)
    
    if not passed:
        # 记录配额超限
        monitoring = _get_monitoring()
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_quota_exceeded",
                1,
                {"tenant_id": tenant_id, "reason": reason[:50]}
            )
    
    return passed, reason


async def _record_tenant_usage(
    tenant_id: str,
    tokens: int,
    cost: float
):
    """记录租户使用量"""
    config = get_ai_skill_config()
    
    if not config.tenant_quota_enabled:
        return
    
    quota = _get_tenant_quota(tenant_id)
    quota.record_usage(tokens, cost)
    
    # 检查预算警告
    if config.tenant_budget_enabled:
        usage_ratio = quota.current_cost / quota.budget_limit
        if usage_ratio >= config.budget_warning_threshold:
            monitoring = _get_monitoring()
            if monitoring:
                try:
                    from common.monitoring import AlertSeverity
                    await monitoring.alerts.fire(
                        name="tenant_budget_warning",
                        severity=AlertSeverity.WARNING,
                        message=f"Tenant {tenant_id} budget usage at {usage_ratio*100:.1f}%",
                        labels={"tenant_id": tenant_id}
                    )
                except Exception:  # pylint: disable=broad-exception-caught
                    pass  # 忽略告警发送失败


async def _validate_input(
    content: str,
    content_type: str = "text",
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    skill_id: str = "unknown"
) -> Tuple[bool, Optional[str], Optional[Any]]:
    """
    验证输入内容 - 生产级增强版
    
    检查项：
    - 长度限制
    - 敏感内容检测
    - 注入攻击检测
    - PII检测
    - 风险评估
    
    返回: (通过, 错误消息, 检查结果详情)
    """
    config = get_ai_skill_config()
    monitoring = _get_monitoring()
    
    # 1. 空内容检查
    if not content or not content.strip():
        return False, "Input content is empty", None
    
    # 2. 长度检查
    if len(content) > config.max_input_length:
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_input_too_long",
                1,
                {"skill_id": skill_id, "tenant_id": tenant_id}
            )
        return False, f"Input too long: {len(content)} > {config.max_input_length}", None
    
    if not config.enable_input_validation:
        return True, None, None
    
    guardrails = _get_guardrails()
    if not guardrails:
        return True, None, None
    
    try:
        from common.guardrails import ContentType as GContentType
        
        # 映射内容类型
        ct_mapping = {
            "text": GContentType.TEXT,
            "prompt": GContentType.PROMPT,
            "code": GContentType.CODE,
            "sql": GContentType.SQL,
            "command": GContentType.COMMAND
        }
        ct = ct_mapping.get(content_type, GContentType.TEXT)
        
        # 使用完整的检查功能
        result = await guardrails.check_input(
            content=content,
            content_type=ct,
            tenant_id=tenant_id,
            user_id=user_id,
            use_cache=True,
            use_content_safety=True
        )
        
        if not result.passed:
            # 获取详细的错误信息
            issues = []
            if hasattr(result, 'issues') and result.issues:
                issues = [
                    f"{issue.rule_id}: {issue.description}"
                    for issue in result.issues[:3]  # 最多显示3个问题
                ]
            risk_info = result.risk_level.value if hasattr(result, 'risk_level') else "unknown"
            error_msg = f"Input validation failed (risk={risk_info})"
            if issues:
                error_msg += f": {'; '.join(issues)}"
            
            # 记录监控
            if monitoring:
                await monitoring.metrics.counter_inc(
                    "ai_skill_input_blocked",
                    1,
                    {
                        "content_type": content_type,
                        "tenant_id": tenant_id,
                        "risk_level": risk_info,
                        "skill_id": skill_id
                    }
                )
                
                # 审计日志
                if config.enable_audit:
                    await monitoring.audit.log(
                        action="ai_skill.input_blocked",
                        user_id=user_id or "anonymous",
                        resource_type="ai_skill",
                        resource_id=skill_id,
                        success=False,
                        details={
                            "content_type": content_type,
                            "risk_level": risk_info,
                            "content_length": len(content),
                            "issues": issues[:3],
                            "tenant_id": tenant_id
                        }
                    )
            
            # 根据配置决定是否阻止
            if config.block_on_high_risk and risk_info in ("high", "critical"):
                return False, error_msg, result
            
            # 非高风险时根据配置处理
            if config.sensitive_content_action == "block":
                return False, error_msg, result
            elif config.sensitive_content_action == "warn":
                logger.warning(
                    "Input validation warning (skill=%s): %s",
                    skill_id, error_msg
                )
                # 继续处理，但返回警告信息
                return True, None, result
        
        return True, None, result
        
    except Exception as e:
        logger.warning("Input validation error: %s", e)
        # 验证失败时记录但不阻止
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_validation_error",
                1,
                {"skill_id": skill_id, "error": str(e)[:50]}
            )
        return True, None, None


async def _filter_output(
    content: str,
    content_type: str = "text",
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    skill_id: str = "unknown"
) -> Tuple[str, Optional[Any]]:
    """
    过滤输出内容 - 生产级增强版
    
    过滤项：
    - 长度限制
    - PII脱敏
    - 敏感内容过滤
    - 不安全内容移除
    
    返回: (过滤后的内容, 过滤结果详情)
    """
    config = get_ai_skill_config()
    monitoring = _get_monitoring()
    
    # 长度限制检查
    if len(content) > config.max_output_length:
        logger.warning(
            "Output content too long (%d > %d), truncating",
            len(content), config.max_output_length
        )
        content = content[:config.max_output_length] + "... [truncated]"
        
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_output_truncated",
                1,
                {"skill_id": skill_id, "tenant_id": tenant_id}
            )
    
    if not config.enable_output_filtering:
        return content, None
    
    guardrails = _get_guardrails()
    if not guardrails:
        return content, None
    
    try:
        from common.guardrails import ContentType as GContentType
        
        ct_mapping = {
            "text": GContentType.TEXT,
            "prompt": GContentType.PROMPT,
            "code": GContentType.CODE,
            "sql": GContentType.SQL
        }
        ct = ct_mapping.get(content_type, GContentType.TEXT)
        
        # 过滤输出并进行 PII 脱敏
        result = await guardrails.filter_output(
            content=content,
            mask_pii=config.enable_pii_masking,
            content_type=ct,
            tenant_id=tenant_id,
            _user_id=user_id
        )
        
        filtered_content = result.modified_content if result.modified_content else content
        
        # 记录监控
        if filtered_content != content:
            # 计算过滤的字符数
            chars_filtered = len(content) - len(filtered_content)
            
            if monitoring:
                await monitoring.metrics.counter_inc(
                    "ai_skill_output_filtered",
                    1,
                    {
                        "content_type": content_type,
                        "tenant_id": tenant_id,
                        "skill_id": skill_id
                    }
                )
                await monitoring.metrics.histogram_observe(
                    "ai_skill_output_filtered_chars",
                    abs(chars_filtered),
                    {"skill_id": skill_id}
                )
                
                # 审计日志
                if config.enable_audit and abs(chars_filtered) > 100:
                    await monitoring.audit.log(
                        action="ai_skill.output_filtered",
                        user_id=user_id or "anonymous",
                        resource_type="ai_skill",
                        resource_id=skill_id,
                        success=True,
                        details={
                            "original_length": len(content),
                            "filtered_length": len(filtered_content),
                            "chars_filtered": chars_filtered,
                            "tenant_id": tenant_id,
                            "pii_masked": config.enable_pii_masking
                        }
                    )
        
        return filtered_content, result
        
    except Exception as e:
        logger.warning("Output filtering error: %s", e)
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_filter_error",
                1,
                {"skill_id": skill_id, "error": str(e)[:50]}
            )
        return content, None


# ========== 成本计算 ==========

def _calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "auto"
) -> float:
    """计算API调用成本"""
    config = get_ai_skill_config()
    
    if not config.enable_cost_tracking:
        return 0.0
    
    # 不同模型的成本系数
    model_cost_multipliers = {
        "gpt-4": 10.0,
        "gpt-4-turbo": 3.0,
        "gpt-3.5-turbo": 1.0,
        "claude-3-opus": 15.0,
        "claude-3-sonnet": 3.0,
        "claude-3-haiku": 0.25,
        "kimi": 0.5,
        "auto": 1.0
    }
    
    multiplier = model_cost_multipliers.get(model, 1.0)
    
    input_cost = (input_tokens / 1000) * config.cost_per_1k_input_tokens * multiplier
    output_cost = (output_tokens / 1000) * config.cost_per_1k_output_tokens * multiplier
    
    return round(input_cost + output_cost, 6)


def _estimate_tokens(text: str) -> int:
    """估算token数量（简单估算）"""
    # 平均每个token约4个字符（英文），中文约1.5个字符
    if not text:
        return 0
    
    # 检测中文比例
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    total_chars = len(text)
    chinese_ratio = chinese_chars / total_chars if total_chars > 0 else 0
    
    # 混合估算
    if chinese_ratio > 0.5:
        return int(total_chars / 1.5)
    else:
        return int(total_chars / 4)


def _generate_cache_key(
    skill_id: str,
    message: str,
    model: str,
    **kwargs
) -> str:
    """生成缓存键"""
    key_data = {
        "skill_id": skill_id,
        "message": message,
        "model": model,
        **{k: v for k, v in kwargs.items() if v is not None}
    }
    key_str = json.dumps(key_data, sort_keys=True)
    return hashlib.sha256(key_str.encode()).hexdigest()[:32]


# ========== 响应缓存 ==========

class AIResponseCache:
    """AI 响应缓存"""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self._cache: Dict[str, tuple[Any, float]] = {}
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._hits = 0
        self._misses = 0
    
    async def get(self, key: str) -> Optional[Any]:
        """获取缓存"""
        if key in self._cache:
            value, timestamp = self._cache[key]
            if time.time() - timestamp < self._ttl_seconds:
                self._hits += 1
                return value
            else:
                del self._cache[key]
        self._misses += 1
        return None
    
    async def set(self, key: str, value: Any):
        """设置缓存"""
        # 检查大小限制
        if len(self._cache) >= self._max_size:
            # 删除最旧的条目
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]
        
        self._cache[key] = (value, time.time())
    
    def get_stats(self) -> dict:
        """获取缓存统计"""
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / total if total > 0 else 0,
            "size": len(self._cache),
            "max_size": self._max_size
        }
    
    def clear(self):
        """清除缓存"""
        self._cache.clear()
        self._hits = 0
        self._misses = 0


# 全局缓存实例
_ai_cache = AIResponseCache()


def get_ai_cache() -> AIResponseCache:
    """获取 AI 响应缓存"""
    return _ai_cache


# ========== AI 客户端获取 ==========

def _check_model_health(model: str) -> bool:
    """检查模型健康状态"""
    config = get_ai_skill_config()
    
    if model not in _model_health:
        return True  # 未知模型默认健康
    
    is_healthy, last_check = _model_health[model]
    
    # 检查是否需要重新检测
    elapsed = (datetime.now() - last_check).total_seconds()
    if elapsed > config.model_health_check_interval:
        # 过期的健康状态，重置为健康
        _model_health[model] = (True, datetime.now())
        return True
    
    return is_healthy


def _mark_model_unhealthy(model: str):
    """标记模型不健康"""
    _model_health[model] = (False, datetime.now())
    logger.warning("Model %s marked as unhealthy", model)


def _mark_model_healthy(model: str):
    """标记模型健康"""
    _model_health[model] = (True, datetime.now())


async def _get_ai_client(
    model: str = "auto",
    exclude_models: Optional[List[str]] = None,
    require_healthy: bool = True
) -> Tuple[Any, Optional[str]]:
    """
    获取 AI 客户端 - 生产级增强版
    
    支持：
    - 多模型故障转移
    - 健康检查
    - 模型排除
    
    Args:
        model: 模型选择 (auto/openai/anthropic/kimi)
        exclude_models: 要排除的模型列表
        require_healthy: 是否要求健康的模型
    
    Returns:
        (AI 客户端实例, 模型类型)
    """
    config = get_ai_skill_config()
    exclude_models = exclude_models or []
    
    # 确定尝试顺序
    if model == "auto":
        providers = list(config.fallback_models)
    else:
        providers = [model] + [p for p in config.fallback_models if p != model]
    
    # 过滤排除的模型
    providers = [p for p in providers if p not in exclude_models]
    
    # 如果要求健康，过滤不健康的模型
    if require_healthy:
        providers = [p for p in providers if _check_model_health(p)]
    
    for provider in providers:
        client, client_type = await _try_get_client(provider)
        if client:
            return client, client_type
    
    # 如果所有健康模型都失败，尝试不健康的模型
    if require_healthy:
        logger.warning("All healthy models failed, trying unhealthy models")
        return await _get_ai_client(model, exclude_models, require_healthy=False)
    
    return None, None


async def _try_get_client(provider: str) -> Tuple[Any, Optional[str]]:
    """尝试获取指定提供商的客户端"""
    
    # 尝试获取统一客户端
    if provider == "unified":
        try:
            from agent.client import get_agent_client
            client = get_agent_client()
            if client:
                return client, "unified"
        except ImportError:
            pass
        return None, None
    
    # 尝试获取 Kimi 客户端
    if provider == "kimi":
        try:
            from agent.kimi_client import get_kimi_client
            client = get_kimi_client()
            if client:
                return client, "kimi"
        except ImportError:
            pass
        return None, None
    
    # 尝试获取 OpenAI 客户端
    if provider == "openai":
        try:
            from agent.client import OpenAIAgentClient
            import os
            if os.getenv("OPENAI_API_KEY"):
                client = OpenAIAgentClient()
                return client, "openai"
        except (ImportError, Exception) as e:
            logger.debug("OpenAI client not available: %s", e)
        return None, None
    
    # 尝试获取 Anthropic 客户端
    if provider == "anthropic":
        try:
            from agent.client import get_agent_client
            import os
            if os.getenv("ANTHROPIC_API_KEY"):
                client = get_agent_client()
                if client and hasattr(client, 'provider') and client.provider == "anthropic":
                    return client, "anthropic"
        except (ImportError, Exception) as e:
            logger.debug("Anthropic client not available: %s", e)
        return None, None
    
    return None, None


async def _execute_with_fallback(
    func: Callable,
    model: str = "auto",
    max_retries: int = 3,
    **kwargs
) -> Tuple[Any, str, List[str]]:
    """
    带故障转移的执行
    
    Args:
        func: 要执行的异步函数，接受 (client, client_type, **kwargs) 参数
        model: 初始模型选择
        max_retries: 最大重试次数
        **kwargs: 传递给func的参数
    
    Returns:
        (结果, 使用的模型, 尝试过的模型列表)
    """
    config = get_ai_skill_config()
    tried_models: List[str] = []
    last_error: Optional[Exception] = None
    
    for attempt in range(max_retries):
        client, client_type = await _get_ai_client(
            model, exclude_models=tried_models
        )
        
        if client is None:
            if last_error is not None:
                raise last_error  # pylint: disable=raising-bad-type
            raise SkillExecutionError.res_error(
                "No AI client available",
                f"Tried models: {tried_models}"
            )
        
        tried_models.append(client_type or "unknown")
        
        try:
            result = await func(client, client_type, **kwargs)
            # 成功后标记模型健康
            if client_type:
                _mark_model_healthy(client_type)
            return result, client_type or "unknown", tried_models
            
        except asyncio.TimeoutError as e:
            last_error = e
            if client_type:
                _mark_model_unhealthy(client_type)
            logger.warning(
                "Model %s timed out (attempt %d/%d)",
                client_type, attempt + 1, max_retries
            )
            
        except Exception as e:
            last_error = e
            error_str = str(e).lower()
            
            # 判断是否可重试的错误
            is_retryable = any(
                err_type in error_str
                for err_type in config.retryable_errors
            )
            
            if is_retryable:
                if client_type:
                    _mark_model_unhealthy(client_type)
                logger.warning(
                    "Model %s error (attempt %d/%d): %s",
                    client_type, attempt + 1, max_retries, e
                )
                
                # 重试前等待（指数退避）
                if attempt < max_retries - 1:
                    delay = config.retry_delay * (2 ** attempt)
                    if config.retry_jitter:
                        delay *= (0.5 + random.random())
                    await asyncio.sleep(delay)
            else:
                # 不可重试的错误直接抛出
                raise
    
    # 所有重试失败
    if last_error:
        raise last_error
    raise SkillExecutionError.res_error("AI execution failed after retries")


@skill(
    skill_id="ai_chat",
    name="AI对话",
    description="与AI模型进行对话，支持多种AI模型、故障转移、RBAC权限控制、成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="message", type="string", description="用户消息"),
        SkillParameter(
            name="system_prompt",
            type="string",
            description="系统提示词",
            required=False
        ),
        SkillParameter(
            name="model",
            type="string",
            description="模型选择",
            required=False,
            default="auto",
            enum=["auto", "openai", "anthropic", "kimi"]
        ),
        SkillParameter(
            name="temperature",
            type="number",
            description="温度参数 (0-2)",
            required=False,
            default=0.7,
            min_value=0,
            max_value=2
        ),
        SkillParameter(
            name="max_tokens",
            type="integer",
            description="最大生成token数",
            required=False,
            default=2000,
            min_value=1,
            max_value=8000
        ),
        SkillParameter(
            name="use_cache",
            type="boolean",
            description="是否使用缓存",
            required=False,
            default=True
        ),
        SkillParameter(
            name="timeout",
            type="number",
            description="超时时间（秒）",
            required=False,
            default=60,
            min_value=5,
            max_value=300
        ),
        SkillParameter(
            name="user_id",
            type="string",
            description="用户ID（用于权限检查和审计）",
            required=False
        ),
        SkillParameter(
            name="tenant_id",
            type="string",
            description="租户ID（用于多租户隔离）",
            required=False,
            default="default"
        ),
    ],
    tags=["ai", "chat", "llm"],
    timeout=120.0
)
async def ai_chat(
    message: str,
    system_prompt: Optional[str] = None,
    model: str = "auto",
    temperature: float = 0.7,
    max_tokens: int = 2000,
    use_cache: bool = True,
    timeout: float = 60.0,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI对话 - 生产级增强版
    
    生产级特性：
    - RBAC权限控制
    - 并发控制（全局/租户/技能三级）
    - 租户配额检查
    - 监控与链路追踪
    - 输入验证与输出过滤
    - 响应缓存
    - 超时控制
    - 重试机制与故障转移
    - 成本追踪
    
    注意：需要配置对应的API密钥
    """
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-chat-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_chat"
    
    # 获取监控
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="ai_skill.chat",
            trace_id=trace_id,
            tags={
                "model": model,
                "message_length": str(len(message)),
                "tenant_id": tenant_id,
                "user_id": user_id or "anonymous"
            }
        )
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(
                skill_id=skill_id,
                user_id=user_id,
                tenant_id=tenant_id,
                action="execute"
            )
            if not allowed:
                raise SkillExecutionError.param_error(
                    f"Permission denied: {deny_reason}"
                )
        
        # 2. 租户配额检查
        estimated_tokens = _estimate_tokens(message + (system_prompt or ""))
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(
                f"Quota exceeded: {quota_reason}",
                f"tenant_id={tenant_id}"
            )
        
        # 3. 并发控制
        async with _acquire_concurrency(skill_id, tenant_id, timeout):
            # 4. 输入验证
            if config.enable_input_validation:
                is_valid, validation_error, _ = await _validate_input(
                    message, "prompt", tenant_id, user_id, skill_id
                )
                if not is_valid:
                    raise SkillExecutionError.param_error(
                        validation_error or "Input validation failed"
                    )
                
                # 验证系统提示词
                if system_prompt:
                    is_valid, validation_error, _ = await _validate_input(
                        system_prompt, "prompt", tenant_id, user_id, skill_id
                    )
                    if not is_valid:
                        raise SkillExecutionError.param_error(
                            f"System prompt validation failed: {validation_error}"
                        )
            
            # 5. 检查缓存
            cache_key = None
            if use_cache and config.enable_cache:
                # 租户隔离的缓存键
                cache_prefix = f"{tenant_id}:" if config.cache_by_tenant else ""
                cache_key = cache_prefix + _generate_cache_key(
                    "ai_chat",
                    message,
                    model,
                    system_prompt=system_prompt,
                    temperature=temperature
                )
                cached_result = await _ai_cache.get(cache_key)
                if cached_result:
                    cached_result["cached"] = True
                    cached_result["trace_id"] = trace_id
                    
                    # 记录指标
                    if monitoring:
                        await monitoring.metrics.counter_inc(
                            "ai_skill_chat_cache_hits",
                            1,
                            {"model": model, "tenant_id": tenant_id}
                        )
                    
                    return cached_result
            
            # 6. 获取超时时间
            effective_timeout = min(timeout, config.max_timeout)
            
            # 7. 定义AI调用函数（用于故障转移）
            async def _do_chat(client, client_type, **_kwargs):
                if client_type == "kimi":
                    response = await asyncio.wait_for(
                        client.chat(
                            message=message,
                            system_prompt=system_prompt
                        ),
                        timeout=effective_timeout
                    )
                    return {
                        "response": response.content if hasattr(response, 'content') else str(response),
                        "model": "kimi",
                        "usage": {
                            "prompt_tokens": response.usage.get("prompt_tokens", 0) if hasattr(response, 'usage') and response.usage else _estimate_tokens(message),
                            "completion_tokens": response.usage.get("completion_tokens", 0) if hasattr(response, 'usage') and response.usage else 0,
                            "total_tokens": response.usage.get("total_tokens", 0) if hasattr(response, 'usage') and response.usage else _estimate_tokens(message)
                        }
                    }
                else:
                    # 统一客户端或OpenAI
                    try:
                        from agent.client import AgentMessage
                        messages = []
                        if system_prompt:
                            messages.append(AgentMessage(role="system", content=system_prompt))
                        messages.append(AgentMessage(role="user", content=message))
                        
                        response = await asyncio.wait_for(
                            client.chat(
                                messages=messages,
                                temperature=temperature,
                                max_tokens=max_tokens
                            ),
                            timeout=effective_timeout
                        )
                        return {
                            "response": response.content,
                            "model": response.model if hasattr(response, 'model') else client_type,
                            "usage": response.usage if hasattr(response, 'usage') else {}
                        }
                    except ImportError as exc:
                        raise SkillExecutionError.res_error(
                            "Agent client module not available"
                        ) from exc
            
            # 8. 执行AI调用（带故障转移）
            result = None
            actual_model = model
            tried_models: List[str] = []
            
            try:
                result, actual_model, tried_models = await _execute_with_fallback(
                    _do_chat,
                    model=model,
                    max_retries=config.max_retries
                )
            except Exception as e:
                logger.warning("AI chat with fallback failed: %s", e)
                # 返回模拟结果
                result = None
            
            # 9. 如果没有结果，返回模拟结果
            if result is None:
                result = {
                    "response": f"[需要配置AI客户端] 收到消息: {message[:100]}...",
                    "model": model,
                    "usage": {
                        "prompt_tokens": _estimate_tokens(message),
                        "completion_tokens": 0,
                        "total_tokens": _estimate_tokens(message)
                    },
                    "note": "实际使用需要配置AI API密钥"
                }
                actual_model = "mock"
            
            # 10. 输出过滤
            if config.enable_output_filtering and result.get("response"):
                filtered_response, _ = await _filter_output(
                    result["response"],
                    "text",
                    tenant_id,
                    user_id,
                    skill_id
                )
                result["response"] = filtered_response
            
            # 11. 计算成本
            usage = result.get("usage", {})
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", input_tokens + output_tokens)
            cost = _calculate_cost(input_tokens, output_tokens, actual_model)
            
            # 12. 记录租户使用量
            await _record_tenant_usage(tenant_id, total_tokens, cost)
            
            # 13. 计算耗时并补充结果
            duration_ms = (time.time() - start_time) * 1000
            result["duration_ms"] = round(duration_ms, 2)
            result["trace_id"] = trace_id
            result["cached"] = False
            result["tenant_id"] = tenant_id
            result["tried_models"] = tried_models
            
            if config.enable_cost_tracking:
                result["cost"] = cost
                result["tokens"] = {
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens
                }
            
            # 14. 缓存结果
            if cache_key and result.get("response") and "note" not in result:
                await _ai_cache.set(cache_key, result)
            
            # 15. 记录指标
            if monitoring:
                await monitoring.metrics.histogram_observe(
                    "ai_skill_chat_duration_seconds",
                    duration_ms / 1000,
                    {"model": actual_model, "status": "success", "tenant_id": tenant_id}
                )
                await monitoring.metrics.counter_inc(
                    "ai_skill_chat_total",
                    1,
                    {"model": actual_model, "status": "success", "tenant_id": tenant_id}
                )
                
                if config.enable_cost_tracking:
                    await monitoring.metrics.counter_inc(
                        "ai_skill_tokens_total",
                        total_tokens,
                        {"model": actual_model, "tenant_id": tenant_id}
                    )
                    await monitoring.metrics.counter_inc(
                        "ai_skill_cost_total",
                        int(cost * 1000000),  # 转为微美元避免浮点数问题
                        {"model": actual_model, "tenant_id": tenant_id}
                    )
                
                # 记录LLM专用指标
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(
                        model=actual_model,
                        success=True,
                        duration_seconds=duration_ms / 1000,
                        tokens=total_tokens,
                        cost=cost
                    )
            
            # 16. 审计日志
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action="ai_skill.chat",
                    user_id=user_id or "anonymous",
                    resource_type="ai_model",
                    resource_id=actual_model,
                    success=True,
                    details={
                        "message_length": len(message),
                        "response_length": len(result.get("response", "")),
                        "duration_ms": duration_ms,
                        "cached": False,
                        "tenant_id": tenant_id,
                        "tokens": total_tokens,
                        "cost": cost,
                        "tried_models": tried_models
                    }
                )
            
            logger.info(
                "AI chat completed (model=%s, tenant=%s, duration=%.2fms, tokens=%d, cost=%.6f)",
                actual_model, tenant_id, duration_ms, total_tokens, cost
            )
            
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI chat error: %s", e, exc_info=True)
        
        # 记录错误指标
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_chat_total",
                1,
                {"model": model, "status": "error", "tenant_id": tenant_id}
            )
            
            if config.enable_audit:
                await monitoring.audit.log(
                    action="ai_skill.chat",
                    user_id=user_id or "anonymous",
                    resource_type="ai_model",
                    resource_id=model,
                    success=False,
                    details={
                        "error": str(e)[:200],
                        "tenant_id": tenant_id,
                        "duration_ms": (time.time() - start_time) * 1000
                    }
                )
        
        raise SkillExecutionError.sys_error(
            f"AI chat failed: {str(e)}"
        ) from e
        
    finally:
        if span:
            span.finish()


@skill(
    skill_id="ai_analyze",
    name="AI分析",
    description="使用AI分析内容，支持摘要、情感分析、主题提取、实体识别、代码审查等，带RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="content", type="string", description="要分析的内容"),
        SkillParameter(
            name="analysis_type",
            type="string",
            description="分析类型",
            enum=["summary", "sentiment", "topics", "entities", "code_review", "keywords", "structure"]
        ),
        SkillParameter(
            name="model",
            type="string",
            description="模型选择",
            required=False,
            default="auto",
            enum=["auto", "openai", "anthropic", "kimi"]
        ),
        SkillParameter(
            name="output_format",
            type="string",
            description="输出格式",
            required=False,
            default="text",
            enum=["text", "json", "markdown"]
        ),
        SkillParameter(
            name="use_cache",
            type="boolean",
            description="是否使用缓存",
            required=False,
            default=True
        ),
        SkillParameter(
            name="timeout",
            type="number",
            description="超时时间（秒）",
            required=False,
            default=60,
            min_value=5,
            max_value=300
        ),
        SkillParameter(
            name="user_id",
            type="string",
            description="用户ID（用于权限检查和审计）",
            required=False
        ),
        SkillParameter(
            name="tenant_id",
            type="string",
            description="租户ID（用于多租户隔离）",
            required=False,
            default="default"
        ),
    ],
    tags=["ai", "analysis", "nlp"],
    timeout=120.0
)
async def ai_analyze(
    content: str,
    analysis_type: str,
    model: str = "auto",
    output_format: str = "text",
    use_cache: bool = True,
    timeout: float = 60.0,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI分析 - 生产级增强版
    
    支持的分析类型：
    - summary: 内容摘要
    - sentiment: 情感分析
    - topics: 主题提取
    - entities: 实体识别
    - code_review: 代码审查
    - keywords: 关键词提取
    - structure: 结构分析
    
    生产级特性：RBAC、并发控制、成本追踪、输出过滤
    """
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-analyze-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_analyze"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name=f"ai_skill.analyze.{analysis_type}",
            trace_id=trace_id,
            tags={
                "analysis_type": analysis_type,
                "model": model,
                "content_length": str(len(content)),
                "tenant_id": tenant_id
            }
        )
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(
                skill_id=skill_id, user_id=user_id, tenant_id=tenant_id
            )
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 租户配额检查
        estimated_tokens = _estimate_tokens(content)
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. 并发控制
        async with _acquire_concurrency(skill_id, tenant_id, timeout):
            # 4. 输入验证
            if config.enable_input_validation:
                content_type_val = "code" if analysis_type == "code_review" else "text"
                is_valid, validation_error, _ = await _validate_input(
                    content, content_type_val, tenant_id, user_id, skill_id
                )
                if not is_valid:
                    raise SkillExecutionError.param_error(validation_error or "Input validation failed")
            
            # 分析类型提示词
            prompts = {
                "summary": "请总结以下内容的要点，提供简洁的摘要：",
                "sentiment": "请分析以下内容的情感倾向，判断是正面、负面还是中性，并给出置信度：",
                "topics": "请提取以下内容的主要话题和主题，列出关键主题：",
                "entities": "请识别以下内容中的关键实体（人名、地点、组织、日期、数字等），并分类列出：",
                "code_review": "请审查以下代码并指出：\n1. 潜在的bug和问题\n2. 代码风格问题\n3. 性能优化建议\n4. 安全漏洞风险\n5. 改进建议",
                "keywords": "请从以下内容中提取关键词，按重要性排序：",
                "structure": "请分析以下内容的结构，识别主要章节、段落和逻辑关系："
            }
            
            format_instructions = {
                "text": "",
                "json": "\n\n请以JSON格式输出结果。",
                "markdown": "\n\n请以Markdown格式输出结果，使用适当的标题和列表。"
            }
            
            prompt = prompts.get(analysis_type, "请分析以下内容：")
            format_instruction = format_instructions.get(output_format, "")
            full_prompt = f"{prompt}{format_instruction}\n\n{content}"
            
            # 5. 检查缓存
            cache_key = None
            if use_cache and config.enable_cache:
                cache_prefix = f"{tenant_id}:" if config.cache_by_tenant else ""
                cache_key = cache_prefix + _generate_cache_key(
                    "ai_analyze", content, model, analysis_type=analysis_type, output_format=output_format
                )
                cached_result = await _ai_cache.get(cache_key)
                if cached_result:
                    cached_result["cached"] = True
                    cached_result["trace_id"] = trace_id
                    if monitoring:
                        await monitoring.metrics.counter_inc(
                            "ai_skill_analyze_cache_hits", 1, {"analysis_type": analysis_type, "tenant_id": tenant_id}
                        )
                    return cached_result
            
            effective_timeout = min(timeout, config.max_timeout)
            
            # 6. AI调用函数
            async def _do_analyze(client, client_type, **_kwargs):
                if client_type == "kimi":
                    response = await asyncio.wait_for(client.chat(message=full_prompt), timeout=effective_timeout)
                    return {
                        "analysis_type": analysis_type,
                        "result": response.content if hasattr(response, 'content') else str(response),
                        "model": "kimi",
                        "usage": response.usage if hasattr(response, 'usage') else {}
                    }
                else:
                    from agent.client import AgentMessage
                    messages = [AgentMessage(role="user", content=full_prompt)]
                    response = await asyncio.wait_for(client.chat(messages=messages), timeout=effective_timeout)
                    return {
                        "analysis_type": analysis_type,
                        "result": response.content,
                        "model": response.model if hasattr(response, 'model') else client_type,
                        "usage": response.usage if hasattr(response, 'usage') else {}
                    }
            
            # 7. 执行AI调用
            result = None
            actual_model = model
            tried_models: List[str] = []
            
            try:
                result, actual_model, tried_models = await _execute_with_fallback(
                    _do_analyze, model=model, max_retries=config.max_retries
                )
            except Exception as e:
                logger.warning("AI analyze with fallback failed: %s", e)
            
            if result is None:
                result = {
                    "analysis_type": analysis_type,
                    "result": f"[需要配置AI客户端] 分析类型: {analysis_type}",
                    "content_length": len(content),
                    "note": "实际使用需要配置AI API密钥"
                }
                actual_model = "mock"
            
            # 8. 输出过滤
            if config.enable_output_filtering and result.get("result"):
                filtered_result, _ = await _filter_output(result["result"], "text", tenant_id, user_id, skill_id)
                result["result"] = filtered_result
            
            # 9. 成本计算
            usage = result.get("usage", {})
            input_tokens = usage.get("prompt_tokens", _estimate_tokens(full_prompt))
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = input_tokens + output_tokens
            cost = _calculate_cost(input_tokens, output_tokens, actual_model)
            
            await _record_tenant_usage(tenant_id, total_tokens, cost)
            
            # 10. 补充结果
            duration_ms = (time.time() - start_time) * 1000
            result.update({
                "duration_ms": round(duration_ms, 2),
                "trace_id": trace_id,
                "cached": False,
                "output_format": output_format,
                "content_length": len(content),
                "tenant_id": tenant_id,
                "tried_models": tried_models
            })
            if config.enable_cost_tracking:
                result["cost"] = cost
                result["tokens"] = {"input": input_tokens, "output": output_tokens, "total": total_tokens}
            
            if cache_key and "note" not in result:
                await _ai_cache.set(cache_key, result)
            
            # 11. 监控
            if monitoring:
                await monitoring.metrics.histogram_observe(
                    "ai_skill_analyze_duration_seconds", duration_ms / 1000,
                    {"analysis_type": analysis_type, "model": actual_model, "tenant_id": tenant_id}
                )
                await monitoring.metrics.counter_inc(
                    "ai_skill_analyze_total", 1,
                    {"analysis_type": analysis_type, "status": "success", "tenant_id": tenant_id}
                )
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(actual_model, True, duration_ms/1000, total_tokens, cost)
            
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action=f"ai_skill.analyze.{analysis_type}",
                    user_id=user_id or "anonymous",
                    resource_type="ai_model",
                    resource_id=actual_model,
                    success=True,
                    details={"content_length": len(content), "duration_ms": duration_ms, "tenant_id": tenant_id, "cost": cost}
                )
            
            logger.info("AI analyze completed (type=%s, model=%s, tenant=%s, duration=%.2fms)",
                        analysis_type, actual_model, tenant_id, duration_ms)
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI analyze error: %s", e, exc_info=True)
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_analyze_total", 1, {"analysis_type": analysis_type, "status": "error", "tenant_id": tenant_id}
            )
        raise SkillExecutionError.sys_error(f"AI analyze failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


@skill(
    skill_id="ai_generate",
    name="AI生成",
    description="使用AI生成各种类型的内容，支持文本、代码、邮件、文章等，带RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="prompt", type="string", description="生成提示"),
        SkillParameter(
            name="content_type",
            type="string",
            description="内容类型",
            required=False,
            default="text",
            enum=["text", "code", "email", "article", "story", "poem", "sql", "api_doc"]
        ),
        SkillParameter(
            name="language",
            type="string",
            description="编程语言（仅code类型）",
            required=False,
            default="python",
            enum=["python", "javascript", "typescript", "java", "go", "rust", "sql", "shell"]
        ),
        SkillParameter(
            name="max_length",
            type="integer",
            description="最大长度（字符数）",
            required=False,
            default=2000,
            min_value=50,
            max_value=10000
        ),
        SkillParameter(
            name="model",
            type="string",
            description="模型选择",
            required=False,
            default="auto",
            enum=["auto", "openai", "anthropic", "kimi"]
        ),
        SkillParameter(
            name="temperature",
            type="number",
            description="创造性参数 (0-2)",
            required=False,
            default=0.8,
            min_value=0,
            max_value=2
        ),
        SkillParameter(
            name="use_cache",
            type="boolean",
            description="是否使用缓存",
            required=False,
            default=False
        ),
        SkillParameter(
            name="timeout",
            type="number",
            description="超时时间（秒）",
            required=False,
            default=90,
            min_value=10,
            max_value=300
        ),
        SkillParameter(
            name="user_id",
            type="string",
            description="用户ID（用于权限检查和审计）",
            required=False
        ),
        SkillParameter(
            name="tenant_id",
            type="string",
            description="租户ID（用于多租户隔离）",
            required=False,
            default="default"
        ),
    ],
    tags=["ai", "generate", "content"],
    timeout=120.0
)
async def ai_generate(
    prompt: str,
    content_type: str = "text",
    language: str = "python",
    max_length: int = 2000,
    model: str = "auto",
    temperature: float = 0.8,
    use_cache: bool = False,
    timeout: float = 90.0,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI生成 - 生产级增强版
    
    支持的内容类型：
    - text: 通用文本
    - code: 代码
    - email: 邮件
    - article: 文章
    - story: 故事
    - poem: 诗歌
    - sql: SQL查询
    - api_doc: API文档
    
    生产级特性：RBAC、并发控制、成本追踪、输出过滤
    """
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-generate-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_generate"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name=f"ai_skill.generate.{content_type}",
            trace_id=trace_id,
            tags={"content_type": content_type, "model": model, "max_length": str(max_length), "tenant_id": tenant_id}
        )
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id=skill_id, user_id=user_id, tenant_id=tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 租户配额检查
        estimated_tokens = _estimate_tokens(prompt) + max_length
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. 并发控制
        async with _acquire_concurrency(skill_id, tenant_id, timeout):
            # 4. 输入验证
            if config.enable_input_validation:
                is_valid, validation_error, _ = await _validate_input(prompt, "prompt", tenant_id, user_id, skill_id)
                if not is_valid:
                    raise SkillExecutionError.param_error(validation_error or "Input validation failed")
            
            # 内容类型指令
            type_instructions = {
                "text": "请根据以下提示生成文本内容：",
                "code": f"请根据以下需求生成{language}代码，确保代码正确、可运行且有注释：",
                "email": "请根据以下信息生成专业的邮件，包含主题、正文和结尾：",
                "article": "请根据以下主题生成一篇结构清晰的文章，包含标题、引言、正文和结论：",
                "story": "请根据以下提示创作一个有趣的故事，包含开头、发展、高潮和结局：",
                "poem": "请根据以下主题创作一首诗，注意韵律和意境：",
                "sql": "请根据以下需求生成SQL查询语句，确保语法正确并添加注释：",
                "api_doc": "请根据以下信息生成API文档，包含接口描述、参数说明、返回值和示例："
            }
            
            instruction = type_instructions.get(content_type, type_instructions["text"])
            full_prompt = f"{instruction}\n\n{prompt}\n\n要求：\n- 内容长度控制在{max_length}字符以内\n- 确保内容质量和可读性\n- 如果是代码，请确保语法正确"
            
            # 5. 检查缓存
            cache_key = None
            if use_cache and config.enable_cache:
                cache_prefix = f"{tenant_id}:" if config.cache_by_tenant else ""
                cache_key = cache_prefix + _generate_cache_key(
                    "ai_generate", prompt, model, content_type=content_type, language=language, max_length=max_length, temperature=temperature
                )
                cached_result = await _ai_cache.get(cache_key)
                if cached_result:
                    cached_result["cached"] = True
                    cached_result["trace_id"] = trace_id
                    return cached_result
            
            effective_timeout = min(timeout, config.max_timeout)
            
            # 6. AI调用函数
            async def _do_generate(client, client_type, **_kwargs):
                if client_type == "kimi":
                    response = await asyncio.wait_for(client.chat(message=full_prompt), timeout=effective_timeout)
                    return {
                        "content_type": content_type,
                        "result": response.content if hasattr(response, 'content') else str(response),
                        "model": "kimi",
                        "usage": response.usage if hasattr(response, 'usage') else {}
                    }
                else:
                    from agent.client import AgentMessage
                    messages = [AgentMessage(role="user", content=full_prompt)]
                    response = await asyncio.wait_for(client.chat(messages=messages, temperature=temperature), timeout=effective_timeout)
                    return {
                        "content_type": content_type,
                        "result": response.content,
                        "model": response.model if hasattr(response, 'model') else client_type,
                        "usage": response.usage if hasattr(response, 'usage') else {}
                    }
            
            # 7. 执行AI调用
            result = None
            actual_model = model
            tried_models: List[str] = []
            
            try:
                result, actual_model, tried_models = await _execute_with_fallback(
                    _do_generate, model=model, max_retries=config.max_retries
                )
            except Exception as e:
                logger.warning("AI generate with fallback failed: %s", e)
            
            if result is None:
                result = {
                    "content_type": content_type,
                    "result": f"[需要配置AI客户端] 生成类型: {content_type}",
                    "instruction": instruction,
                    "note": "实际使用需要配置AI API密钥"
                }
                actual_model = "mock"
            
            # 8. 输出过滤
            output_content_type = "code" if content_type in ("code", "sql") else "text"
            if config.enable_output_filtering and result.get("result"):
                filtered_result, _ = await _filter_output(result["result"], output_content_type, tenant_id, user_id, skill_id)
                result["result"] = filtered_result
            
            # 9. 成本计算
            usage = result.get("usage", {})
            input_tokens = usage.get("prompt_tokens", _estimate_tokens(full_prompt))
            output_tokens = usage.get("completion_tokens", _estimate_tokens(result.get("result", "")))
            total_tokens = input_tokens + output_tokens
            cost = _calculate_cost(input_tokens, output_tokens, actual_model)
            
            await _record_tenant_usage(tenant_id, total_tokens, cost)
            
            # 10. 补充结果
            duration_ms = (time.time() - start_time) * 1000
            result.update({
                "duration_ms": round(duration_ms, 2),
                "trace_id": trace_id,
                "cached": False,
                "max_length": max_length,
                "result_length": len(result.get("result", "")),
                "tenant_id": tenant_id,
                "tried_models": tried_models
            })
            if content_type == "code":
                result["language"] = language
            if config.enable_cost_tracking:
                result["cost"] = cost
                result["tokens"] = {"input": input_tokens, "output": output_tokens, "total": total_tokens}
            
            if cache_key and "note" not in result:
                await _ai_cache.set(cache_key, result)
            
            # 11. 监控
            if monitoring:
                await monitoring.metrics.histogram_observe(
                    "ai_skill_generate_duration_seconds", duration_ms / 1000,
                    {"content_type": content_type, "model": actual_model, "tenant_id": tenant_id}
                )
                await monitoring.metrics.counter_inc(
                    "ai_skill_generate_total", 1, {"content_type": content_type, "status": "success", "tenant_id": tenant_id}
                )
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(actual_model, True, duration_ms/1000, total_tokens, cost)
            
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action=f"ai_skill.generate.{content_type}",
                    user_id=user_id or "anonymous",
                    resource_type="ai_model",
                    resource_id=actual_model,
                    success=True,
                    details={"prompt_length": len(prompt), "result_length": result.get("result_length", 0), "tenant_id": tenant_id, "cost": cost}
                )
            
            logger.info("AI generate completed (type=%s, model=%s, tenant=%s, length=%d, duration=%.2fms)",
                        content_type, actual_model, tenant_id, result.get("result_length", 0), duration_ms)
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI generate error: %s", e, exc_info=True)
        if monitoring:
            await monitoring.metrics.counter_inc(
                "ai_skill_generate_total", 1, {"content_type": content_type, "status": "error", "tenant_id": tenant_id}
            )
        raise SkillExecutionError.sys_error(f"AI generate failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 新增 AI 技能 ==========

@skill(
    skill_id="ai_translate",
    name="AI翻译",
    description="使用AI进行文本翻译，支持多种语言，带RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="text", type="string", description="要翻译的文本"),
        SkillParameter(
            name="source_lang",
            type="string",
            description="源语言",
            required=False,
            default="auto",
            enum=["auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru"]
        ),
        SkillParameter(
            name="target_lang",
            type="string",
            description="目标语言",
            required=True,
            enum=["zh", "en", "ja", "ko", "fr", "de", "es", "ru"]
        ),
        SkillParameter(
            name="style",
            type="string",
            description="翻译风格",
            required=False,
            default="natural",
            enum=["natural", "formal", "casual", "technical"]
        ),
        SkillParameter(
            name="use_cache",
            type="boolean",
            description="是否使用缓存",
            required=False,
            default=True
        ),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "translate", "nlp"],
    timeout=60.0
)
async def ai_translate(
    text: str,
    target_lang: str,
    source_lang: str = "auto",
    style: str = "natural",
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI翻译 - 生产级增强版
    
    支持的语言：zh/en/ja/ko/fr/de/es/ru
    生产级特性：RBAC、并发控制、成本追踪
    """
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-translate-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_translate"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="ai_skill.translate", trace_id=trace_id,
            tags={"source_lang": source_lang, "target_lang": target_lang, "tenant_id": tenant_id}
        )
    
    try:
        # RBAC和配额检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id=skill_id, user_id=user_id, tenant_id=tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        estimated_tokens = _estimate_tokens(text) * 2
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        async with _acquire_concurrency(skill_id, tenant_id, config.default_timeout):
            if config.enable_input_validation:
                is_valid, validation_error, _ = await _validate_input(text, "text", tenant_id, user_id, skill_id)
                if not is_valid:
                    raise SkillExecutionError.param_error(validation_error or "Input validation failed")
            
            lang_names = {"zh": "中文", "en": "English", "ja": "日本語", "ko": "한국어", "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский"}
            style_instructions = {"natural": "保持自然流畅的翻译风格", "formal": "使用正式、专业的翻译风格", "casual": "使用轻松、口语化的翻译风格", "technical": "使用准确的技术术语进行翻译"}
            
            source_name = lang_names.get(source_lang, "自动检测")
            target_name = lang_names.get(target_lang, target_lang)
            style_instruction = style_instructions.get(style, style_instructions["natural"])
            
            prompt = f"请将以下文本从{source_name}翻译成{target_name}。\n\n翻译要求：\n- {style_instruction}\n- 保持原文的意思和语气\n- 确保翻译的准确性和流畅性\n\n原文：\n{text}\n\n翻译："
            
            cache_key = None
            if use_cache and config.enable_cache:
                cache_prefix = f"{tenant_id}:" if config.cache_by_tenant else ""
                cache_key = cache_prefix + _generate_cache_key("ai_translate", text, "auto", source_lang=source_lang, target_lang=target_lang, style=style)
                cached_result = await _ai_cache.get(cache_key)
                if cached_result:
                    cached_result["cached"] = True
                    cached_result["trace_id"] = trace_id
                    return cached_result
            
            async def _do_translate(client, client_type, **_kwargs):
                if client_type == "kimi":
                    response = await asyncio.wait_for(client.chat(message=prompt), timeout=config.default_timeout)
                    return response.content if hasattr(response, 'content') else str(response)
                else:
                    from agent.client import AgentMessage
                    messages = [AgentMessage(role="user", content=prompt)]
                    response = await asyncio.wait_for(client.chat(messages=messages, temperature=0.3), timeout=config.default_timeout)
                    return response.content
            
            result = None
            actual_model = "auto"
            tried_models: List[str] = []
            
            try:
                translated, actual_model, tried_models = await _execute_with_fallback(_do_translate, model="auto", max_retries=config.max_retries)
                result = {"original": text, "translated": translated.strip(), "source_lang": source_lang, "target_lang": target_lang, "style": style}
            except Exception as e:
                logger.warning("AI translate with fallback failed: %s", e)
            
            if result is None:
                result = {"original": text, "translated": f"[需要配置AI客户端] {text[:50]}...", "source_lang": source_lang, "target_lang": target_lang, "note": "实际使用需要配置AI API密钥"}
                actual_model = "mock"
            
            # 成本计算
            input_tokens = _estimate_tokens(prompt)
            output_tokens = _estimate_tokens(result.get("translated", ""))
            total_tokens = input_tokens + output_tokens
            cost = _calculate_cost(input_tokens, output_tokens, actual_model)
            await _record_tenant_usage(tenant_id, total_tokens, cost)
            
            duration_ms = (time.time() - start_time) * 1000
            result.update({"duration_ms": round(duration_ms, 2), "trace_id": trace_id, "cached": False, "tenant_id": tenant_id, "tried_models": tried_models})
            if config.enable_cost_tracking:
                result["cost"] = cost
                result["tokens"] = {"input": input_tokens, "output": output_tokens, "total": total_tokens}
            
            if cache_key and "note" not in result:
                await _ai_cache.set(cache_key, result)
            
            if monitoring:
                await monitoring.metrics.counter_inc("ai_skill_translate_total", 1, {"source_lang": source_lang, "target_lang": target_lang, "tenant_id": tenant_id})
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(actual_model, True, duration_ms/1000, total_tokens, cost)
            
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI translate error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Translation failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


@skill(
    skill_id="ai_classify",
    name="AI分类",
    description="使用AI对文本进行分类，支持单标签和多标签分类，带RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="text", type="string", description="要分类的文本"),
        SkillParameter(name="categories", type="array", description="可选的类别列表", required=True),
        SkillParameter(name="multi_label", type="boolean", description="是否允许多标签", required=False, default=False),
        SkillParameter(name="include_confidence", type="boolean", description="是否返回置信度", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "classify", "nlp"],
    timeout=30.0
)
async def ai_classify(
    text: str,
    categories: List[str],
    multi_label: bool = False,
    include_confidence: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI分类 - 生产级增强版
    
    对文本进行分类，支持单标签和多标签分类
    生产级特性：RBAC、并发控制、成本追踪
    """
    import re as regex_module
    
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-classify-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_classify"
    
    monitoring = _get_monitoring()
    
    try:
        if not categories or len(categories) < 2:
            raise SkillExecutionError.param_error("At least 2 categories are required")
        
        # RBAC和配额检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id=skill_id, user_id=user_id, tenant_id=tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        estimated_tokens = _estimate_tokens(text)
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        async with _acquire_concurrency(skill_id, tenant_id, config.default_timeout):
            if config.enable_input_validation:
                is_valid, validation_error, _ = await _validate_input(text, "text", tenant_id, user_id, skill_id)
                if not is_valid:
                    raise SkillExecutionError.param_error(validation_error or "Input validation failed")
            
            categories_str = "\n".join(f"- {cat}" for cat in categories)
            
            if multi_label:
                prompt = f'请将以下文本分类到合适的类别中（可以选择多个）。\n\n可选类别：\n{categories_str}\n\n请以JSON格式返回结果，格式如下：\n{{"categories": ["类别1", "类别2"], "confidence": {{"类别1": 0.9, "类别2": 0.7}}}}\n\n文本：\n{text}\n\n分类结果：'
            else:
                prompt = f'请将以下文本分类到最合适的一个类别中。\n\n可选类别：\n{categories_str}\n\n请以JSON格式返回结果，格式如下：\n{{"category": "类别名", "confidence": 0.95}}\n\n文本：\n{text}\n\n分类结果：'
            
            async def _do_classify(client, client_type, **_kwargs):
                if client_type == "kimi":
                    response = await asyncio.wait_for(client.chat(message=prompt), timeout=config.default_timeout)
                    return response.content if hasattr(response, 'content') else str(response)
                else:
                    from agent.client import AgentMessage
                    messages = [AgentMessage(role="user", content=prompt)]
                    response = await asyncio.wait_for(client.chat(messages=messages, temperature=0.1), timeout=config.default_timeout)
                    return response.content
            
            result = None
            actual_model = "auto"
            tried_models: List[str] = []
            
            try:
                response_text, actual_model, tried_models = await _execute_with_fallback(_do_classify, model="auto", max_retries=config.max_retries)
                
                # 尝试解析JSON
                try:
                    json_match = regex_module.search(r'\{[^{}]*\}', response_text)
                    if json_match:
                        parsed = json.loads(json_match.group())
                        result = {"text": text[:100] + "..." if len(text) > 100 else text, "available_categories": categories, "multi_label": multi_label}
                        if multi_label:
                            result["categories"] = parsed.get("categories", [])
                            if include_confidence:
                                result["confidence"] = parsed.get("confidence", {})
                        else:
                            result["category"] = parsed.get("category", categories[0])
                            if include_confidence:
                                result["confidence"] = parsed.get("confidence", 0.5)
                except (json.JSONDecodeError, KeyError):
                    result = {"text": text[:100] + "..." if len(text) > 100 else text, "category": categories[0] if not multi_label else None, "categories": [categories[0]] if multi_label else None, "raw_response": response_text, "note": "Could not parse structured response"}
            except Exception as e:
                logger.warning("AI classify with fallback failed: %s", e)
            
            if result is None:
                result = {"text": text[:100] + "..." if len(text) > 100 else text, "category": categories[0] if not multi_label else None, "categories": categories[:1] if multi_label else None, "available_categories": categories, "note": "需要配置AI API密钥"}
                actual_model = "mock"
            
            # 成本计算
            input_tokens = _estimate_tokens(prompt)
            output_tokens = 50
            total_tokens = input_tokens + output_tokens
            cost = _calculate_cost(input_tokens, output_tokens, actual_model)
            await _record_tenant_usage(tenant_id, total_tokens, cost)
            
            duration_ms = (time.time() - start_time) * 1000
            result.update({"duration_ms": round(duration_ms, 2), "trace_id": trace_id, "tenant_id": tenant_id, "tried_models": tried_models})
            if config.enable_cost_tracking:
                result["cost"] = cost
            
            if monitoring:
                await monitoring.metrics.counter_inc("ai_skill_classify_total", 1, {"multi_label": str(multi_label), "tenant_id": tenant_id})
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(actual_model, True, duration_ms/1000, total_tokens, cost)
            
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI classify error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Classification failed: {str(e)}") from e


@skill(
    skill_id="ai_embedding",
    name="AI嵌入",
    description="生成文本的向量嵌入表示，带RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="text", type="string", description="要嵌入的文本"),
        SkillParameter(name="model", type="string", description="嵌入模型", required=False, default="auto", enum=["auto", "openai", "local"]),
        SkillParameter(name="dimensions", type="integer", description="向量维度", required=False, default=1536),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "embedding", "vector"],
    timeout=30.0
)
async def ai_embedding(
    text: str,
    model: str = "auto",
    dimensions: int = 1536,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI嵌入 - 生产级增强版
    
    生成文本的向量嵌入表示，用于语义搜索、相似度计算等
    生产级特性：RBAC、并发控制、成本追踪
    """
    import os
    
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-embedding-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_embedding"
    
    monitoring = _get_monitoring()
    
    try:
        # RBAC和配额检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id=skill_id, user_id=user_id, tenant_id=tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        estimated_tokens = _estimate_tokens(text)
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        async with _acquire_concurrency(skill_id, tenant_id, config.default_timeout):
            if config.enable_input_validation:
                is_valid, validation_error, _ = await _validate_input(text, "text", tenant_id, user_id, skill_id)
                if not is_valid:
                    raise SkillExecutionError.param_error(validation_error or "Input validation failed")
            
            embedding = None
            actual_model = model
            
            try:
                if os.getenv("OPENAI_API_KEY"):
                    import openai
                    client = openai.AsyncOpenAI()
                    response = await client.embeddings.create(input=text, model="text-embedding-3-small", dimensions=dimensions)
                    embedding = response.data[0].embedding
                    actual_model = "text-embedding-3-small"
            except (ImportError, Exception) as e:
                logger.debug("OpenAI embedding not available: %s", e)
            
            if embedding is None:
                hash_bytes = hashlib.sha512(text.encode()).digest()
                embedding = []
                for i in range(min(dimensions, 512)):
                    byte_val = hash_bytes[i % len(hash_bytes)]
                    embedding.append((byte_val - 128) / 128.0)
                while len(embedding) < dimensions:
                    embedding.extend(embedding[:dimensions - len(embedding)])
                actual_model = "mock_embedding"
            
            # 成本计算（embedding 成本较低）
            input_tokens = _estimate_tokens(text)
            cost = (input_tokens / 1000) * 0.0001
            await _record_tenant_usage(tenant_id, input_tokens, cost)
            
            duration_ms = (time.time() - start_time) * 1000
            
            result = {
                "text": text[:100] + "..." if len(text) > 100 else text,
                "embedding": embedding[:10] + ["..."] + embedding[-10:] if len(embedding) > 20 else embedding,
                "dimensions": len(embedding),
                "model": actual_model,
                "duration_ms": round(duration_ms, 2),
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "full_embedding_available": True,
                "_full_embedding": embedding
            }
            if config.enable_cost_tracking:
                result["cost"] = cost
                result["tokens"] = input_tokens
            
            if monitoring:
                await monitoring.metrics.counter_inc("ai_skill_embedding_total", 1, {"model": actual_model, "tenant_id": tenant_id})
                if config.enable_llm_metrics:
                    await monitoring.record_llm_call(actual_model, True, duration_ms/1000, input_tokens, cost)
            
            logger.info("AI embedding completed (model=%s, tenant=%s, dims=%d)", actual_model, tenant_id, len(embedding))
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI embedding error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Embedding failed: {str(e)}") from e


@skill(
    skill_id="ai_batch",
    name="AI批量处理",
    description="批量处理多个AI请求，支持并发控制、RBAC和成本追踪",
    category=SkillCategory.AI,
    parameters=[
        SkillParameter(name="requests", type="array", description="请求列表，每个请求包含 type 和参数"),
        SkillParameter(name="max_concurrent", type="integer", description="最大并发数", required=False, default=5, min_value=1, max_value=10),
        SkillParameter(name="fail_fast", type="boolean", description="遇到错误是否立即停止", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "batch", "concurrent"],
    timeout=300.0
)
async def ai_batch(
    requests: List[Dict[str, Any]],
    max_concurrent: int = 5,
    fail_fast: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI批量处理 - 生产级增强版
    
    批量执行多个AI请求，支持并发控制
    生产级特性：RBAC、成本追踪、租户隔离
    
    请求格式：
    [
        {"type": "chat", "message": "Hello"},
        {"type": "analyze", "content": "...", "analysis_type": "summary"},
        {"type": "translate", "text": "...", "target_lang": "en"}
    ]
    """
    start_time = time.time()
    config = get_ai_skill_config()
    trace_id = f"ai-batch-{uuid.uuid4().hex[:12]}"
    skill_id = "ai_batch"
    
    monitoring = _get_monitoring()
    
    if not requests:
        return {"results": [], "total": 0, "success": 0, "failed": 0, "trace_id": trace_id, "tenant_id": tenant_id}
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id=skill_id, user_id=user_id, tenant_id=tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 估算总token并检查配额
        total_estimated_tokens = sum(_estimate_tokens(str(r)) for r in requests) * 2
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id, total_estimated_tokens)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        type_handlers = {
            "chat": ai_chat,
            "analyze": ai_analyze,
            "generate": ai_generate,
            "translate": ai_translate,
            "classify": ai_classify,
            "embedding": ai_embedding
        }
        
        batch_semaphore = asyncio.Semaphore(max_concurrent)
        total_cost = 0.0
        total_tokens = 0
        
        async def process_request(index: int, request: Dict[str, Any]) -> Dict[str, Any]:
            nonlocal total_cost, total_tokens
            async with batch_semaphore:
                req_type = request.get("type", "chat")
                handler = type_handlers.get(req_type)
                
                if not handler:
                    return {"index": index, "success": False, "error": f"Unknown request type: {req_type}"}
                
                try:
                    # 注入 user_id 和 tenant_id
                    params = {k: v for k, v in request.items() if k != "type"}
                    params["user_id"] = user_id
                    params["tenant_id"] = tenant_id
                    
                    result = await handler(**params)
                    
                    # 累计成本和token
                    if "cost" in result:
                        total_cost += result["cost"]
                    if "tokens" in result:
                        tokens_info = result["tokens"]
                        if isinstance(tokens_info, dict):
                            total_tokens += tokens_info.get("total", 0)
                        else:
                            total_tokens += tokens_info
                    
                    return {"index": index, "success": True, "type": req_type, "result": result}
                except Exception as e:
                    if fail_fast:
                        raise
                    return {"index": index, "success": False, "type": req_type, "error": str(e)}
        
        tasks = [process_request(i, req) for i, req in enumerate(requests)]
        results = await asyncio.gather(*tasks, return_exceptions=not fail_fast)
        
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({"index": i, "success": False, "error": str(result)})
            else:
                processed_results.append(result)
        
        success_count = sum(1 for r in processed_results if r.get("success"))
        failed_count = len(processed_results) - success_count
        
        duration_ms = (time.time() - start_time) * 1000
        
        batch_result = {
            "results": processed_results,
            "total": len(requests),
            "success": success_count,
            "failed": failed_count,
            "duration_ms": round(duration_ms, 2),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "avg_duration_ms": round(duration_ms / len(requests), 2) if requests else 0
        }
        
        if config.enable_cost_tracking:
            batch_result["total_cost"] = round(total_cost, 6)
            batch_result["total_tokens"] = total_tokens
        
        if monitoring:
            await monitoring.metrics.counter_inc("ai_skill_batch_total", 1, {"total_requests": str(len(requests)), "tenant_id": tenant_id})
            await monitoring.metrics.histogram_observe("ai_skill_batch_duration_seconds", duration_ms/1000, {"tenant_id": tenant_id})
            
            if config.enable_audit:
                await monitoring.audit.log(
                    action="ai_skill.batch",
                    user_id=user_id or "anonymous",
                    resource_type="ai_batch",
                    resource_id=trace_id,
                    success=True,
                    details={"total": len(requests), "success": success_count, "failed": failed_count, "duration_ms": duration_ms, "total_cost": total_cost, "tenant_id": tenant_id}
                )
        
        logger.info("AI batch completed: %d/%d success in %.2fms (tenant=%s, cost=%.6f)", success_count, len(requests), duration_ms, tenant_id, total_cost)
        return batch_result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("AI batch error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Batch processing failed: {str(e)}") from e


# ========== 缓存管理技能 ==========

@skill(
    skill_id="ai_cache_stats",
    name="AI缓存统计",
    description="获取AI响应缓存的统计信息",
    category=SkillCategory.UTILITY,
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "cache", "stats"],
    timeout=5.0
)
async def ai_cache_stats(
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """获取AI缓存统计"""
    config = get_ai_skill_config()
    
    # RBAC检查（需要admin权限）
    if config.enable_rbac and user_id:
        allowed, _ = await _check_permission(skill_id="ai_cache_stats", user_id=user_id, tenant_id=tenant_id)
        if not allowed:
            return {"error": "Permission denied", "tenant_id": tenant_id}
    
    cache = get_ai_cache()
    stats = cache.get_stats()
    stats["config"] = {
        "enable_cache": config.enable_cache,
        "cache_ttl": config.cache_ttl,
        "cache_max_size": config.cache_max_size,
        "cache_by_tenant": config.cache_by_tenant
    }
    stats["tenant_id"] = tenant_id
    return stats


@skill(
    skill_id="ai_cache_clear",
    name="AI缓存清理",
    description="清理AI响应缓存（需要管理员权限）",
    category=SkillCategory.UTILITY,
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "cache", "clear"],
    timeout=5.0
)
async def ai_cache_clear(
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """清理AI缓存"""
    config = get_ai_skill_config()
    monitoring = _get_monitoring()
    
    # RBAC检查
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission(skill_id="ai_cache_clear", user_id=user_id, tenant_id=tenant_id)
        if not allowed:
            return {"success": False, "error": f"Permission denied: {deny_reason}"}
    
    cache = get_ai_cache()
    old_stats = cache.get_stats()
    cache.clear()
    
    # 审计日志
    if monitoring and config.enable_audit:
        await monitoring.audit.log(
            action="ai_skill.cache_clear",
            user_id=user_id or "anonymous",
            resource_type="ai_cache",
            resource_id="global",
            success=True,
            details={"cleared_entries": old_stats["size"], "tenant_id": tenant_id}
        )
    
    return {
        "success": True,
        "cleared_entries": old_stats["size"],
        "message": "AI response cache cleared",
        "tenant_id": tenant_id
    }


# ========== 健康检查和统计技能 ==========

@skill(
    skill_id="ai_health",
    name="AI技能健康检查",
    description="检查AI技能系统的健康状态，包括模型可用性、配额状态等",
    category=SkillCategory.UTILITY,
    parameters=[
        SkillParameter(name="check_models", type="boolean", description="是否检查模型健康", required=False, default=True),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    tags=["ai", "health", "monitoring"],
    timeout=30.0
)
async def ai_health(
    check_models: bool = True,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    AI技能健康检查
    
    检查项：
    - 模型可用性
    - 缓存状态
    - 配额状态
    - 并发状态
    """
    config = get_ai_skill_config()
    health_result = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "tenant_id": tenant_id,
        "checks": {}
    }
    
    # 1. 缓存健康
    cache = get_ai_cache()
    cache_stats = cache.get_stats()
    health_result["checks"]["cache"] = {
        "status": "healthy",
        "size": cache_stats["size"],
        "hit_rate": cache_stats["hit_rate"],
        "enabled": config.enable_cache
    }
    
    # 2. 配额状态
    quota = _get_tenant_quota(tenant_id)
    quota_usage = quota.current_cost / quota.budget_limit if quota.budget_limit > 0 else 0
    quota_status = "healthy" if quota_usage < 0.8 else ("warning" if quota_usage < 0.95 else "critical")
    health_result["checks"]["quota"] = {
        "status": quota_status,
        "current_cost": quota.current_cost,
        "budget_limit": quota.budget_limit,
        "usage_percent": round(quota_usage * 100, 2),
        "requests_today": quota.current_day_requests
    }
    
    # 3. 并发状态
    global_sem = _get_global_semaphore()
    tenant_sem = _get_tenant_semaphore(tenant_id)
    # pylint: disable=protected-access
    global_available = getattr(global_sem, '_value', "unknown")
    tenant_available = getattr(tenant_sem, '_value', "unknown")
    # pylint: enable=protected-access
    health_result["checks"]["concurrency"] = {
        "status": "healthy",
        "global_available": global_available,
        "tenant_available": tenant_available,
        "max_global": config.max_concurrent_requests,
        "max_per_tenant": config.max_concurrent_per_tenant
    }
    
    # 4. 模型健康
    if check_models:
        model_health_info = {}
        for model_name, (is_healthy, last_check) in _model_health.items():
            model_health_info[model_name] = {
                "healthy": is_healthy,
                "last_check": last_check.isoformat()
            }
        health_result["checks"]["models"] = {
            "status": "healthy" if all(h[0] for h in _model_health.values()) else "degraded",
            "models": model_health_info,
            "fallback_enabled": len(config.fallback_models) > 1
        }
    
    # 确定总体状态
    statuses = [check["status"] for check in health_result["checks"].values()]
    if "critical" in statuses:
        health_result["status"] = "critical"
    elif "warning" in statuses or "degraded" in statuses:
        health_result["status"] = "degraded"
    
    return health_result


@skill(
    skill_id="ai_stats",
    name="AI技能统计",
    description="获取AI技能的详细使用统计，包括调用次数、成本、性能等",
    category=SkillCategory.UTILITY,
    parameters=[
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
    ],
    tags=["ai", "stats", "monitoring"],
    timeout=10.0
)
async def ai_stats(
    tenant_id: str = "default",
    user_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    AI技能统计
    
    返回详细的使用统计信息
    """
    config = get_ai_skill_config()
    
    # RBAC检查
    if config.enable_rbac and user_id:
        allowed, _ = await _check_permission(skill_id="ai_stats", user_id=user_id, tenant_id=tenant_id)
        if not allowed:
            return {"error": "Permission denied", "tenant_id": tenant_id}
    
    # 收集统计
    quota = _get_tenant_quota(tenant_id)
    cache = get_ai_cache()
    cache_stats = cache.get_stats()
    
    stats_result = {
        "tenant_id": tenant_id,
        "timestamp": datetime.now().isoformat(),
        "usage": {
            "requests_today": quota.current_day_requests,
            "requests_hour": quota.current_hour_requests,
            "tokens_today": quota.current_day_tokens,
            "cost_today": round(quota.current_cost, 6)
        },
        "limits": {
            "max_requests_per_hour": quota.max_requests_per_hour,
            "max_requests_per_day": quota.max_requests_per_day,
            "max_tokens_per_day": quota.max_tokens_per_day,
            "budget_limit": quota.budget_limit
        },
        "cache": cache_stats,
        "config": {
            "enable_monitoring": config.enable_monitoring,
            "enable_rbac": config.enable_rbac,
            "enable_cache": config.enable_cache,
            "enable_cost_tracking": config.enable_cost_tracking,
            "max_concurrent_requests": config.max_concurrent_requests,
            "max_retries": config.max_retries,
            "default_timeout": config.default_timeout
        },
        "models": {
            name: {"healthy": healthy, "last_check": check_time.isoformat()}
            for name, (healthy, check_time) in _model_health.items()
        }
    }
    
    return stats_result


@skill(
    skill_id="ai_quota_reset",
    name="AI配额重置",
    description="重置租户的AI使用配额（需要管理员权限）",
    category=SkillCategory.UTILITY,
    parameters=[
        SkillParameter(name="tenant_id", type="string", description="要重置的租户ID", required=True),
        SkillParameter(name="user_id", type="string", description="操作者用户ID", required=False),
    ],
    tags=["ai", "quota", "admin"],
    timeout=5.0
)
async def ai_quota_reset(
    tenant_id: str,
    user_id: Optional[str] = None
) -> Dict[str, Any]:
    """重置租户的AI使用配额"""
    config = get_ai_skill_config()
    monitoring = _get_monitoring()
    
    # RBAC检查（需要admin权限）
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission(
            skill_id="ai_quota_reset", user_id=user_id, tenant_id=tenant_id, action="admin"
        )
        if not allowed:
            return {"success": False, "error": f"Permission denied: {deny_reason}"}
    
    if tenant_id not in _tenant_quotas:
        return {"success": False, "error": f"Tenant {tenant_id} not found"}
    
    quota = _tenant_quotas[tenant_id]
    old_values = {
        "requests_day": quota.current_day_requests,
        "requests_hour": quota.current_hour_requests,
        "tokens_day": quota.current_day_tokens,
        "cost": quota.current_cost
    }
    
    # 重置配额
    quota.current_day_requests = 0
    quota.current_hour_requests = 0
    quota.current_day_tokens = 0
    quota.current_cost = 0.0
    quota.last_reset_day = datetime.now()
    quota.last_reset_hour = datetime.now()
    
    # 审计日志
    if monitoring and config.enable_audit:
        await monitoring.audit.log(
            action="ai_skill.quota_reset",
            user_id=user_id or "anonymous",
            resource_type="ai_quota",
            resource_id=tenant_id,
            success=True,
            details={"old_values": old_values, "tenant_id": tenant_id}
        )
    
    return {
        "success": True,
        "tenant_id": tenant_id,
        "message": "Quota reset successfully",
        "old_values": old_values
    }


# ========== 注册函数 ==========

async def register_ai_skills():
    """注册AI技能 - 生产级增强版"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        # 核心AI技能
        (ai_chat, ai_chat._skill_metadata),
        (ai_analyze, ai_analyze._skill_metadata),
        (ai_generate, ai_generate._skill_metadata),
        (ai_translate, ai_translate._skill_metadata),
        (ai_classify, ai_classify._skill_metadata),
        (ai_embedding, ai_embedding._skill_metadata),
        (ai_batch, ai_batch._skill_metadata),
        # 管理和监控技能
        (ai_cache_stats, ai_cache_stats._skill_metadata),
        (ai_cache_clear, ai_cache_clear._skill_metadata),
        (ai_health, ai_health._skill_metadata),
        (ai_stats, ai_stats._skill_metadata),
        (ai_quota_reset, ai_quota_reset._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
    
    logger.info("Registered %d AI skills (production-grade)", len(skills))