"""
API调用技能 - 生产级第三方API调用能力

包含：
- HTTP请求技能（GET/POST/PUT/DELETE）
- Webhook调用技能
- 常用API集成（天气、快递、汇率、IP查询等）

生产级特性：
- 超时控制和重试机制
- 熔断降级和限流
- RBAC权限控制
- 多租户隔离
- 监控和链路追踪
- 审计日志
- URL安全验证（SSRF防护）
- 响应缓存
- 签名验证
"""

import asyncio
import hashlib
import hmac
import json
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode, urlparse

from ..registry import (
    SkillParameter,
    SkillCategory,
    skill,
    get_skill_registry
)
from ..executor import SkillExecutionError

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

@dataclass
class APISkillConfig:
    """API技能配置 - 生产级增强版"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_url_validation: bool = True
    enable_ssrf_protection: bool = True
    
    # 性能
    default_timeout: float = 30.0
    max_timeout: float = 120.0
    enable_cache: bool = True
    cache_ttl: int = 300  # 缓存TTL（秒）
    cache_max_size: int = 500
    
    # 并发控制
    enable_concurrency_control: bool = True
    max_concurrent_requests: int = 100
    max_concurrent_per_tenant: int = 20
    max_concurrent_per_domain: int = 10
    
    # 熔断器
    enable_circuit_breaker: bool = True
    circuit_failure_threshold: int = 5
    circuit_recovery_timeout: float = 30.0
    
    # 限流
    enable_rate_limit: bool = True
    rate_limit_per_minute: int = 60
    rate_limit_per_tenant: int = 30
    
    # 重试
    max_retries: int = 3
    retry_delay: float = 1.0
    retry_multiplier: float = 2.0
    retry_max_delay: float = 30.0
    
    # URL白名单/黑名单
    allowed_domains: List[str] = field(default_factory=list)
    blocked_domains: List[str] = field(default_factory=lambda: [
        "localhost", "127.0.0.1", "0.0.0.0", "169.254.169.254",
        "metadata.google.internal", "169.254.170.2"
    ])
    allowed_schemes: List[str] = field(default_factory=lambda: ["http", "https"])
    block_private_ips: bool = True
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 1000  # 每日请求限额


# 全局配置实例
_api_skill_config: Optional[APISkillConfig] = None


def get_api_skill_config() -> APISkillConfig:
    """获取API技能配置"""
    global _api_skill_config
    if _api_skill_config is None:
        _api_skill_config = APISkillConfig()
    return _api_skill_config


def set_api_skill_config(config: APISkillConfig) -> None:
    """设置API技能配置"""
    global _api_skill_config
    _api_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantAPIQuota:
    """租户API配额"""
    tenant_id: str
    max_requests_per_day: int = 1000
    max_requests_per_hour: int = 100
    current_day_requests: int = 0
    current_hour_requests: int = 0
    last_reset_day: datetime = field(default_factory=datetime.now)
    last_reset_hour: datetime = field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantAPIQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantAPIQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_api_skill_config()
        _tenant_quotas[tenant_id] = TenantAPIQuota(
            tenant_id=tenant_id,
            max_requests_per_day=config.default_tenant_quota
        )
    
    quota = _tenant_quotas[tenant_id]
    now = datetime.now()
    
    # 重置日配额
    if now.date() > quota.last_reset_day.date():
        quota.current_day_requests = 0
        quota.last_reset_day = now
    
    # 重置小时配额
    if (now - quota.last_reset_hour).total_seconds() >= 3600:
        quota.current_hour_requests = 0
        quota.last_reset_hour = now
    
    return quota


async def _check_tenant_quota(tenant_id: str) -> Tuple[bool, Optional[str]]:
    """检查租户配额"""
    config = get_api_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_requests >= quota.max_requests_per_day:
        return False, f"Daily quota exceeded ({quota.max_requests_per_day})"
    
    if quota.current_hour_requests >= quota.max_requests_per_hour:
        return False, f"Hourly quota exceeded ({quota.max_requests_per_hour})"
    
    return True, None


async def _record_tenant_request(tenant_id: str) -> None:
    """记录租户请求"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_requests += 1
    quota.current_hour_requests += 1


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
    """获取RBAC系统"""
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


async def _check_permission(
    skill_id: str,
    user_id: Optional[str],
    tenant_id: str  # pylint: disable=unused-argument
) -> Tuple[bool, Optional[str]]:
    """检查RBAC权限"""
    config = get_api_skill_config()
    if not config.enable_rbac or not user_id:
        return True, None
    
    rbac = _get_rbac()
    if not rbac:
        return True, None
    
    try:
        from common.rbac import PermissionType, ResourceType
        decision = await rbac.check_permission(
            user_id=user_id,
            resource_type=ResourceType.SKILL,
            action=PermissionType.EXECUTE,
            resource_id=skill_id
        )
        if not decision.allowed:
            return False, decision.reason or f"No execute permission for skill {skill_id}"
        return True, None
    except Exception as e:
        logger.warning("RBAC check failed: %s", e)
        return True, None  # 失败时允许访问


# ========== URL验证和SSRF防护 ==========

def _is_private_ip(ip: str) -> bool:
    """检查是否为私有IP"""
    private_patterns = [
        r'^10\.',
        r'^172\.(1[6-9]|2[0-9]|3[0-1])\.',
        r'^192\.168\.',
        r'^127\.',
        r'^0\.',
        r'^169\.254\.',
        r'^::1$',
        r'^fc00:',
        r'^fe80:',
    ]
    for pattern in private_patterns:
        if re.match(pattern, ip):
            return True
    return False


def _validate_url(url: str) -> Tuple[bool, Optional[str]]:
    """
    验证URL安全性
    
    Returns:
        (is_valid, error_message)
    """
    config = get_api_skill_config()
    
    if not config.enable_url_validation:
        return True, None
    
    try:
        parsed = urlparse(url)
        
        # 检查协议
        if parsed.scheme not in config.allowed_schemes:
            return False, f"Scheme '{parsed.scheme}' not allowed. Allowed: {config.allowed_schemes}"
        
        # 获取主机名
        hostname = parsed.hostname or ""
        
        # 检查黑名单域名
        for blocked in config.blocked_domains:
            if hostname == blocked or hostname.endswith(f".{blocked}"):
                return False, f"Domain '{hostname}' is blocked"
        
        # 检查白名单（如果配置了）
        if config.allowed_domains:
            allowed = False
            for domain in config.allowed_domains:
                if hostname == domain or hostname.endswith(f".{domain}"):
                    allowed = True
                    break
            if not allowed:
                return False, f"Domain '{hostname}' not in allowed list"
        
        # SSRF防护：检查私有IP
        if config.enable_ssrf_protection and config.block_private_ips:
            # 检查是否为IP地址
            ip_pattern = r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$'
            if re.match(ip_pattern, hostname):
                if _is_private_ip(hostname):
                    return False, f"Private IP addresses are blocked: {hostname}"
        
        return True, None
        
    except Exception as e:
        return False, f"Invalid URL format: {str(e)}"


# ========== 熔断器管理 ==========

class DomainCircuitBreaker:
    """域名级熔断器"""
    
    def __init__(self):
        self._breakers: Dict[str, 'CircuitBreakerState'] = {}
        self._lock = asyncio.Lock()
    
    async def get_breaker(self, domain: str) -> 'CircuitBreakerState':
        async with self._lock:
            if domain not in self._breakers:
                config = get_api_skill_config()
                self._breakers[domain] = CircuitBreakerState(
                    domain=domain,
                    failure_threshold=config.circuit_failure_threshold,
                    recovery_timeout=config.circuit_recovery_timeout
                )
            return self._breakers[domain]
    
    async def check(self, domain: str) -> Tuple[bool, Optional[str]]:
        """检查熔断器状态"""
        breaker = await self.get_breaker(domain)
        return breaker.allow_request()
    
    async def record_success(self, domain: str) -> None:
        breaker = await self.get_breaker(domain)
        breaker.record_success()
    
    async def record_failure(self, domain: str) -> None:
        breaker = await self.get_breaker(domain)
        breaker.record_failure()
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            domain: breaker.get_stats()
            for domain, breaker in self._breakers.items()
        }


@dataclass
class CircuitBreakerState:
    """熔断器状态"""
    domain: str
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    
    state: str = "closed"  # closed, open, half_open
    failure_count: int = 0
    success_count: int = 0
    last_failure_time: Optional[float] = None
    total_requests: int = 0
    total_failures: int = 0
    
    def allow_request(self) -> Tuple[bool, Optional[str]]:
        self.total_requests += 1
        
        if self.state == "closed":
            return True, None
        
        if self.state == "open":
            # 检查是否可以进入半开状态
            if self.last_failure_time:
                elapsed = time.time() - self.last_failure_time
                if elapsed >= self.recovery_timeout:
                    self.state = "half_open"
                    return True, None
            return False, f"Circuit breaker is open for domain {self.domain}"
        
        if self.state == "half_open":
            return True, None
        
        return True, None
    
    def record_success(self) -> None:
        self.success_count += 1
        if self.state == "half_open":
            self.state = "closed"
            self.failure_count = 0
    
    def record_failure(self) -> None:
        self.failure_count += 1
        self.total_failures += 1
        self.last_failure_time = time.time()
        
        if self.state == "closed" and self.failure_count >= self.failure_threshold:
            self.state = "open"
            logger.warning("Circuit breaker opened for domain: %s", self.domain)
        elif self.state == "half_open":
            self.state = "open"
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "domain": self.domain,
            "state": self.state,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "total_requests": self.total_requests,
            "total_failures": self.total_failures
        }


# 全局熔断器实例
_domain_circuit_breaker = DomainCircuitBreaker()


# ========== 限流器管理 ==========

class APIRateLimiter:
    """API限流器"""
    
    def __init__(self):
        self._limiters: Dict[str, 'RateLimiterState'] = {}
        self._lock = asyncio.Lock()
    
    async def check(
        self,
        key: str,
        rate_per_minute: int
    ) -> Tuple[bool, Optional[str]]:
        async with self._lock:
            if key not in self._limiters:
                self._limiters[key] = RateLimiterState(rate_per_minute)
            
            limiter = self._limiters[key]
            return limiter.allow_request()
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            key: limiter.get_stats()
            for key, limiter in self._limiters.items()
        }


@dataclass
class RateLimiterState:
    """限流器状态"""
    rate_per_minute: int
    tokens: float = 0.0
    last_update: float = field(default_factory=time.time)
    total_requests: int = 0
    rejected_requests: int = 0
    
    def __post_init__(self):
        self.tokens = float(self.rate_per_minute)
    
    def allow_request(self) -> Tuple[bool, Optional[str]]:
        self._refill()
        self.total_requests += 1
        
        if self.tokens >= 1:
            self.tokens -= 1
            return True, None
        
        self.rejected_requests += 1
        return False, f"Rate limit exceeded ({self.rate_per_minute}/min)"
    
    def _refill(self) -> None:
        now = time.time()
        elapsed = now - self.last_update
        refill_amount = (elapsed / 60.0) * self.rate_per_minute
        self.tokens = min(float(self.rate_per_minute), self.tokens + refill_amount)
        self.last_update = now
    
    def get_stats(self) -> Dict[str, Any]:
        return {
            "rate_per_minute": self.rate_per_minute,
            "available_tokens": round(self.tokens, 2),
            "total_requests": self.total_requests,
            "rejected_requests": self.rejected_requests
        }


# 全局限流器实例
_api_rate_limiter = APIRateLimiter()


# ========== 响应缓存 ==========

@dataclass
class CacheEntry:
    """缓存条目"""
    key: str
    value: Any
    created_at: float
    ttl: int
    hits: int = 0
    
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


class APIResponseCache:
    """API响应缓存"""
    
    def __init__(self, max_size: int = 500, default_ttl: int = 300):
        self._cache: Dict[str, CacheEntry] = {}
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._lock = asyncio.Lock()
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
    
    def _generate_key(self, method: str, url: str, body: Optional[dict] = None) -> str:
        """生成缓存键"""
        key_parts = [method.upper(), url]
        if body:
            key_parts.append(json.dumps(body, sort_keys=True))
        key_str = "|".join(key_parts)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def get(
        self,
        method: str,
        url: str,
        body: Optional[dict] = None
    ) -> Optional[Any]:
        """获取缓存"""
        key = self._generate_key(method, url, body)
        
        async with self._lock:
            entry = self._cache.get(key)
            if entry and not entry.is_expired():
                entry.hits += 1
                self._stats["hits"] += 1
                return entry.value
            
            if entry:
                del self._cache[key]
            
            self._stats["misses"] += 1
            return None
    
    async def set(
        self,
        method: str,
        url: str,
        value: Any,
        body: Optional[dict] = None,
        ttl: Optional[int] = None
    ) -> None:
        """设置缓存"""
        key = self._generate_key(method, url, body)
        
        async with self._lock:
            # 检查容量
            if len(self._cache) >= self._max_size:
                await self._evict_oldest()
            
            self._cache[key] = CacheEntry(
                key=key,
                value=value,
                created_at=time.time(),
                ttl=ttl or self._default_ttl
            )
    
    async def _evict_oldest(self) -> None:
        """淘汰最旧的条目"""
        if not self._cache:
            return
        
        oldest_key = min(
            self._cache.keys(),
            key=lambda k: self._cache[k].created_at
        )
        del self._cache[oldest_key]
        self._stats["evictions"] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        total = self._stats["hits"] + self._stats["misses"]
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "hits": self._stats["hits"],
            "misses": self._stats["misses"],
            "evictions": self._stats["evictions"],
            "hit_rate": round(self._stats["hits"] / total, 4) if total > 0 else 0
        }
    
    def clear(self) -> int:
        """清空缓存"""
        count = len(self._cache)
        self._cache.clear()
        return count


# 全局缓存实例
_api_cache = APIResponseCache()


def get_api_cache() -> APIResponseCache:
    return _api_cache


# ========== 并发控制 ==========

_global_semaphore: Optional[asyncio.Semaphore] = None
_tenant_semaphores: Dict[str, asyncio.Semaphore] = {}
_domain_semaphores: Dict[str, asyncio.Semaphore] = {}


def _get_global_semaphore() -> asyncio.Semaphore:
    global _global_semaphore
    if _global_semaphore is None:
        config = get_api_skill_config()
        _global_semaphore = asyncio.Semaphore(config.max_concurrent_requests)
    return _global_semaphore


def _get_tenant_semaphore(tenant_id: str) -> asyncio.Semaphore:
    if tenant_id not in _tenant_semaphores:
        config = get_api_skill_config()
        _tenant_semaphores[tenant_id] = asyncio.Semaphore(config.max_concurrent_per_tenant)
    return _tenant_semaphores[tenant_id]


def _get_domain_semaphore(domain: str) -> asyncio.Semaphore:
    if domain not in _domain_semaphores:
        config = get_api_skill_config()
        _domain_semaphores[domain] = asyncio.Semaphore(config.max_concurrent_per_domain)
    return _domain_semaphores[domain]


@asynccontextmanager
async def _acquire_concurrency(
    domain: str,
    tenant_id: str,
    timeout: float
):
    """获取并发控制"""
    config = get_api_skill_config()
    
    if not config.enable_concurrency_control:
        yield
        return
    
    global_sem = _get_global_semaphore()
    tenant_sem = _get_tenant_semaphore(tenant_id)
    domain_sem = _get_domain_semaphore(domain)
    
    try:
        await asyncio.wait_for(global_sem.acquire(), timeout=timeout)
        try:
            await asyncio.wait_for(tenant_sem.acquire(), timeout=timeout)
            try:
                await asyncio.wait_for(domain_sem.acquire(), timeout=timeout)
                yield
            finally:
                domain_sem.release()
        finally:
            tenant_sem.release()
    finally:
        global_sem.release()


# ========== HTTP请求技能 ==========

@skill(
    skill_id="http_request",
    name="HTTP请求",
    description="发送HTTP请求到指定URL，支持GET/POST/PUT/DELETE方法，带RBAC、熔断、缓存",
    parameters=[
        SkillParameter(name="url", type="string", description="请求URL", min_length=10, max_length=2000),
        SkillParameter(name="method", type="string", description="HTTP方法", default="GET", enum=["GET", "POST", "PUT", "DELETE", "PATCH"]),
        SkillParameter(name="headers", type="object", description="请求头", required=False, default={}),
        SkillParameter(name="params", type="object", description="查询参数", required=False, default={}),
        SkillParameter(name="body", type="object", description="请求体（JSON格式）", required=False),
        SkillParameter(name="timeout", type="number", description="超时时间（秒）", required=False, default=30, min_value=1, max_value=120),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存（仅GET请求）", required=False, default=False),
        SkillParameter(name="cache_ttl", type="integer", description="缓存TTL（秒）", required=False, default=300),
        SkillParameter(name="retry_count", type="integer", description="重试次数", required=False, default=0, min_value=0, max_value=5),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=60.0,
    tags=["api", "http", "request"]
)
async def http_request_skill(
    url: str,
    method: str = "GET",
    headers: Optional[dict] = None,
    params: Optional[dict] = None,
    body: Optional[dict] = None,
    timeout: int = 30,
    use_cache: bool = False,
    cache_ttl: int = 300,
    retry_count: int = 0,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    HTTP请求技能 - 生产级增强版

    支持GET/POST/PUT/DELETE等HTTP方法
    
    生产级特性：
    - RBAC权限控制
    - URL安全验证（SSRF防护）
    - 熔断器保护
    - 限流控制
    - 响应缓存
    - 重试机制
    - 监控和审计
    """
    import aiohttp

    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"http-{uuid.uuid4().hex[:12]}"
    skill_id = "http_request"
    
    # 解析域名
    parsed_url = urlparse(url)
    domain = parsed_url.hostname or "unknown"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="api_skill.http_request",
            trace_id=trace_id,
            tags={"method": method, "domain": domain, "tenant_id": tenant_id}
        )
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 租户配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. URL安全验证
        url_valid, url_error = _validate_url(url)
        if not url_valid:
            raise SkillExecutionError.param_error(f"URL validation failed: {url_error}")
        
        # 4. 熔断器检查
        if config.enable_circuit_breaker:
            breaker_ok, breaker_reason = await _domain_circuit_breaker.check(domain)
            if not breaker_ok:
                raise SkillExecutionError.res_error(f"Circuit breaker: {breaker_reason}")
        
        # 5. 限流检查
        if config.enable_rate_limit:
            # 全局限流
            rate_ok, rate_reason = await _api_rate_limiter.check(
                "global", config.rate_limit_per_minute
            )
            if not rate_ok:
                raise SkillExecutionError.res_error(f"Rate limit: {rate_reason}")
            
            # 租户限流
            rate_ok, rate_reason = await _api_rate_limiter.check(
                f"tenant:{tenant_id}", config.rate_limit_per_tenant
            )
            if not rate_ok:
                raise SkillExecutionError.res_error(f"Tenant rate limit: {rate_reason}")
        
        # 6. 检查缓存
        if use_cache and method.upper() == "GET" and config.enable_cache:
            cached_result = await _api_cache.get(method, url, body)
            if cached_result:
                cached_result["cached"] = True
                cached_result["trace_id"] = trace_id
                if monitoring:
                    await monitoring.metrics.counter_inc(
                        "api_skill_http_cache_hits", 1, {"domain": domain}
                    )
                return cached_result
        
        # 7. 并发控制下执行请求
        async with _acquire_concurrency(domain, tenant_id, timeout):
            headers = headers or {}
            params = params or {}
            
            # 默认请求头
            if "Content-Type" not in headers and body:
                headers["Content-Type"] = "application/json"
            if "User-Agent" not in headers:
                headers["User-Agent"] = "AgentSkills/2.0 (Production)"
            
            # 添加追踪头
            headers["X-Trace-ID"] = trace_id
            headers["X-Tenant-ID"] = tenant_id
            
            effective_timeout = min(timeout, config.max_timeout)
            
            # 8. 执行请求（带重试）
            last_error: Optional[Exception] = None
            result: Optional[Dict[str, Any]] = None
            attempts = 0
            
            for attempt in range(retry_count + 1):
                attempts = attempt + 1
                try:
                    async with aiohttp.ClientSession() as session:
                        request_url = url
                        if params:
                            request_url = f"{url}?{urlencode(params)}"
                        
                        async with session.request(
                            method=method,
                            url=request_url,
                            headers=headers,
                            json=body if body else None,
                            timeout=aiohttp.ClientTimeout(total=effective_timeout)
                        ) as response:
                            response_text = await response.text()
                            
                            response_json = None
                            try:
                                response_json = json.loads(response_text)
                            except json.JSONDecodeError:
                                pass
                            
                            elapsed = time.time() - start_time
                            is_success = 200 <= response.status < 300
                            
                            result = {
                                "status_code": response.status,
                                "headers": dict(response.headers),
                                "body": response_json if response_json else response_text,
                                "content_type": response.content_type,
                                "elapsed_seconds": round(elapsed, 3),
                                "is_success": is_success,
                                "trace_id": trace_id,
                                "tenant_id": tenant_id,
                                "domain": domain,
                                "attempts": attempts,
                                "cached": False
                            }
                            
                            # 记录成功/失败
                            if is_success:
                                if config.enable_circuit_breaker:
                                    await _domain_circuit_breaker.record_success(domain)
                            else:
                                if config.enable_circuit_breaker and response.status >= 500:
                                    await _domain_circuit_breaker.record_failure(domain)
                            
                            break
                            
                except asyncio.TimeoutError as e:
                    last_error = e
                    if config.enable_circuit_breaker:
                        await _domain_circuit_breaker.record_failure(domain)
                    if attempt < retry_count:
                        delay = config.retry_delay * (config.retry_multiplier ** attempt)
                        delay = min(delay, config.retry_max_delay)
                        await asyncio.sleep(delay)
                        
                except aiohttp.ClientError as e:
                    last_error = e
                    if config.enable_circuit_breaker:
                        await _domain_circuit_breaker.record_failure(domain)
                    if attempt < retry_count:
                        delay = config.retry_delay * (config.retry_multiplier ** attempt)
                        delay = min(delay, config.retry_max_delay)
                        await asyncio.sleep(delay)
            
            if result is None:
                if isinstance(last_error, asyncio.TimeoutError):
                    raise SkillExecutionError.res_error(
                        f"Request timeout ({effective_timeout}s) after {attempts} attempts",
                        f"URL: {url}"
                    )
                raise SkillExecutionError.res_error(
                    f"Request failed after {attempts} attempts: {str(last_error)}",
                    f"URL: {url}"
                )
            
            # 9. 缓存成功响应
            if use_cache and method.upper() == "GET" and result.get("is_success") and config.enable_cache:
                await _api_cache.set(method, url, result, body, cache_ttl)
            
            # 10. 记录请求
            await _record_tenant_request(tenant_id)
            
            # 11. 监控指标
            duration_ms = (time.time() - start_time) * 1000
            if monitoring:
                await monitoring.metrics.histogram_observe(
                    "api_skill_http_duration_seconds", duration_ms / 1000,
                    {"method": method, "domain": domain, "status": str(result.get("status_code", 0))}
                )
                await monitoring.metrics.counter_inc(
                    "api_skill_http_total", 1,
                    {"method": method, "domain": domain, "success": str(result.get("is_success", False))}
                )
            
            # 12. 审计日志
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action="api_skill.http_request",
                    user_id=user_id or "anonymous",
                    resource_type="api_endpoint",
                    resource_id=domain,
                    success=result.get("is_success", False),
                    details={
                        "method": method,
                        "url": url[:200],
                        "status_code": result.get("status_code"),
                        "duration_ms": duration_ms,
                        "tenant_id": tenant_id,
                        "attempts": attempts
                    }
                )
            
            logger.info(
                "HTTP request completed: %s %s -> %s (%.2fms, attempts=%d)",
                method, domain, result.get("status_code"), duration_ms, attempts
            )
            
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("HTTP request error: %s", e, exc_info=True)
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_http_total", 1, {"method": method, "domain": domain, "success": "False"}
            )
        raise SkillExecutionError.sys_error(f"HTTP request failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== Webhook调用技能 ==========

class WebhookSignatureType(str, Enum):
    """Webhook签名类型"""
    HMAC_SHA256 = "hmac_sha256"
    HMAC_SHA1 = "hmac_sha1"
    MD5 = "md5"


def _generate_webhook_signature(
    payload: dict,
    secret: str,
    timestamp: str,
    signature_type: str = "hmac_sha256"
) -> str:
    """生成Webhook签名"""
    payload_str = json.dumps(payload, sort_keys=True)
    sign_data = f"{timestamp}.{payload_str}"
    
    if signature_type == "hmac_sha256":
        return hmac.new(secret.encode(), sign_data.encode(), hashlib.sha256).hexdigest()
    elif signature_type == "hmac_sha1":
        return hmac.new(secret.encode(), sign_data.encode(), hashlib.sha1).hexdigest()
    elif signature_type == "md5":
        return hashlib.md5(f"{secret}{sign_data}".encode()).hexdigest()
    else:
        return hmac.new(secret.encode(), sign_data.encode(), hashlib.sha256).hexdigest()


@skill(
    skill_id="webhook_call",
    name="Webhook调用",
    description="调用Webhook接口，发送通知或触发事件，支持多种签名方式和重试策略",
    parameters=[
        SkillParameter(name="webhook_url", type="string", description="Webhook URL", min_length=10),
        SkillParameter(name="payload", type="object", description="发送的数据", required=True),
        SkillParameter(name="secret", type="string", description="签名密钥（可选）", required=False),
        SkillParameter(name="signature_type", type="string", description="签名类型", required=False, default="hmac_sha256", enum=["hmac_sha256", "hmac_sha1", "md5"]),
        SkillParameter(name="retry_count", type="integer", description="重试次数", required=False, default=3, min_value=0, max_value=5),
        SkillParameter(name="timeout", type="number", description="超时时间（秒）", required=False, default=10, min_value=1, max_value=60),
        SkillParameter(name="custom_headers", type="object", description="自定义请求头", required=False),
        SkillParameter(name="idempotency_key", type="string", description="幂等键", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=60.0,
    tags=["api", "webhook", "notification"]
)
async def webhook_call_skill(
    webhook_url: str,
    payload: dict,
    secret: Optional[str] = None,
    signature_type: str = "hmac_sha256",
    retry_count: int = 3,
    timeout: float = 10.0,
    custom_headers: Optional[dict] = None,
    idempotency_key: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    Webhook调用技能 - 生产级增强版

    支持多种签名验证方式和重试机制
    
    生产级特性：
    - RBAC权限控制
    - 多种签名方式（HMAC-SHA256/SHA1/MD5）
    - 幂等性支持
    - 指数退避重试
    - 监控和审计
    """
    import aiohttp

    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"webhook-{uuid.uuid4().hex[:12]}"
    skill_id = "webhook_call"
    
    # 解析域名
    parsed_url = urlparse(webhook_url)
    domain = parsed_url.hostname or "unknown"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="api_skill.webhook_call",
            trace_id=trace_id,
            tags={"domain": domain, "tenant_id": tenant_id}
        )
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. URL安全验证
        url_valid, url_error = _validate_url(webhook_url)
        if not url_valid:
            raise SkillExecutionError.param_error(f"URL validation failed: {url_error}")
        
        # 3. 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 4. 熔断器检查
        if config.enable_circuit_breaker:
            breaker_ok, breaker_reason = await _domain_circuit_breaker.check(domain)
            if not breaker_ok:
                raise SkillExecutionError.res_error(f"Circuit breaker: {breaker_reason}")
        
        # 5. 构建请求头
        timestamp = str(int(time.time()))
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "AgentSkills-Webhook/2.0 (Production)",
            "X-Webhook-Timestamp": timestamp,
            "X-Trace-ID": trace_id,
            "X-Tenant-ID": tenant_id
        }
        
        # 添加签名
        if secret:
            signature = _generate_webhook_signature(payload, secret, timestamp, signature_type)
            headers["X-Webhook-Signature"] = signature
            headers["X-Signature-Type"] = signature_type
        
        # 添加幂等键
        if idempotency_key:
            headers["X-Idempotency-Key"] = idempotency_key
        else:
            headers["X-Idempotency-Key"] = trace_id
        
        # 合并自定义头
        if custom_headers:
            headers.update(custom_headers)
        
        effective_timeout = min(timeout, config.max_timeout)
        
        # 6. 并发控制下执行请求
        async with _acquire_concurrency(domain, tenant_id, effective_timeout):
            last_error: Optional[str] = None
            result: Optional[Dict[str, Any]] = None
            attempts = 0
            
            for attempt in range(retry_count + 1):
                attempts = attempt + 1
                try:
                    async with aiohttp.ClientSession() as session:
                        async with session.post(
                            webhook_url,
                            headers=headers,
                            json=payload,
                            timeout=aiohttp.ClientTimeout(total=effective_timeout)
                        ) as response:
                            response_text = await response.text()
                            
                            # 尝试解析JSON响应
                            response_json = None
                            try:
                                response_json = json.loads(response_text)
                            except json.JSONDecodeError:
                                pass
                            
                            is_success = 200 <= response.status < 300
                            
                            if is_success:
                                if config.enable_circuit_breaker:
                                    await _domain_circuit_breaker.record_success(domain)
                                
                                result = {
                                    "success": True,
                                    "status_code": response.status,
                                    "response": response_json if response_json else response_text,
                                    "attempts": attempts,
                                    "trace_id": trace_id,
                                    "tenant_id": tenant_id
                                }
                                break
                            else:
                                last_error = f"HTTP {response.status}: {response_text[:200]}"
                                if response.status >= 500 and config.enable_circuit_breaker:
                                    await _domain_circuit_breaker.record_failure(domain)
                                
                                # 仅对5xx错误重试
                                if response.status < 500:
                                    result = {
                                        "success": False,
                                        "status_code": response.status,
                                        "error": last_error,
                                        "attempts": attempts,
                                        "trace_id": trace_id
                                    }
                                    break
                
                except asyncio.TimeoutError:
                    last_error = f"Request timeout ({effective_timeout}s)"
                    if config.enable_circuit_breaker:
                        await _domain_circuit_breaker.record_failure(domain)
                        
                except aiohttp.ClientError as e:
                    last_error = str(e)
                    if config.enable_circuit_breaker:
                        await _domain_circuit_breaker.record_failure(domain)
                
                # 指数退避重试
                if attempt < retry_count:
                    delay = config.retry_delay * (config.retry_multiplier ** attempt)
                    delay = min(delay, config.retry_max_delay)
                    await asyncio.sleep(delay)
            
            if result is None:
                result = {
                    "success": False,
                    "error": last_error,
                    "attempts": attempts,
                    "trace_id": trace_id,
                    "tenant_id": tenant_id
                }
            
            # 7. 记录请求
            await _record_tenant_request(tenant_id)
            
            # 8. 监控指标
            duration_ms = (time.time() - start_time) * 1000
            if monitoring:
                await monitoring.metrics.histogram_observe(
                    "api_skill_webhook_duration_seconds", duration_ms / 1000,
                    {"domain": domain, "success": str(result.get("success", False))}
                )
                await monitoring.metrics.counter_inc(
                    "api_skill_webhook_total", 1,
                    {"domain": domain, "success": str(result.get("success", False)), "tenant_id": tenant_id}
                )
            
            # 9. 审计日志
            if monitoring and config.enable_audit:
                await monitoring.audit.log(
                    action="api_skill.webhook_call",
                    user_id=user_id or "anonymous",
                    resource_type="webhook_endpoint",
                    resource_id=domain,
                    success=result.get("success", False),
                    details={
                        "url": webhook_url[:200],
                        "status_code": result.get("status_code"),
                        "duration_ms": duration_ms,
                        "attempts": attempts,
                        "tenant_id": tenant_id
                    }
                )
            
            logger.info(
                "Webhook call %s: %s (%.2fms, attempts=%d)",
                "succeeded" if result.get("success") else "failed",
                domain, duration_ms, attempts
            )
            
            return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Webhook call error: %s", e, exc_info=True)
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_webhook_total", 1, {"domain": domain, "success": "False"}
            )
        raise SkillExecutionError.sys_error(f"Webhook call failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 天气查询技能 ==========

@skill(
    skill_id="weather_query",
    name="天气查询",
    description="查询指定城市的天气信息，支持缓存和多租户",
    parameters=[
        SkillParameter(name="city", type="string", description="城市名称", min_length=2, max_length=50),
        SkillParameter(name="api_key", type="string", description="API密钥（可选）", required=False),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=15.0,
    tags=["api", "weather", "query"]
)
async def weather_query_skill(
    city: str,
    api_key: Optional[str] = None,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    天气查询技能 - 生产级增强版
    
    生产级特性：RBAC、缓存、监控
    
    注意：这是一个示例实现，生产环境应接入真实的天气API
    """
    import random
    import os as os_module
    
    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"weather-{uuid.uuid4().hex[:12]}"
    skill_id = "weather_query"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. 检查缓存
        cache_key = f"weather:{city.lower()}"
        if use_cache and config.enable_cache:
            cached = await _api_cache.get("GET", cache_key)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 4. 调用真实API（如果配置了）
        real_api_key = api_key or os_module.getenv("WEATHER_API_KEY")
        result: Optional[Dict[str, Any]] = None
        
        if real_api_key:
            try:
                # 调用真实天气API
                api_result = await http_request_skill(
                    url=f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={real_api_key}&units=metric&lang=zh_cn",
                    method="GET",
                    timeout=10,
                    user_id=user_id,
                    tenant_id=tenant_id
                )
                if api_result.get("is_success") and api_result.get("body"):
                    body = api_result["body"]
                    if isinstance(body, dict):
                        result = {
                            "city": city,
                            "temperature": body.get("main", {}).get("temp"),
                            "temperature_unit": "℃",
                            "humidity": body.get("main", {}).get("humidity"),
                            "humidity_unit": "%",
                            "wind_speed": body.get("wind", {}).get("speed"),
                            "wind_unit": "m/s",
                            "condition": body.get("weather", [{}])[0].get("description", "未知"),
                            "source": "openweathermap"
                        }
            except Exception as e:
                logger.debug("Real weather API failed, using mock data: %s", e)
        
        # 5. 模拟数据（如果没有真实API）
        if result is None:
            weather_conditions = ["晴", "多云", "阴", "小雨", "中雨", "大雨", "雪"]
            result = {
                "city": city,
                "temperature": random.randint(-10, 40),
                "temperature_unit": "℃",
                "humidity": random.randint(30, 90),
                "humidity_unit": "%",
                "wind_speed": random.randint(0, 50),
                "wind_unit": "km/h",
                "condition": random.choice(weather_conditions),
                "source": "mock",
                "note": "This is simulated data. Set WEATHER_API_KEY for real data."
            }
        
        # 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "update_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "cached": False,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 6. 缓存结果
        if use_cache and config.enable_cache and "note" not in result:
            await _api_cache.set("GET", cache_key, result, ttl=1800)  # 30分钟缓存
        
        # 7. 记录请求和监控
        await _record_tenant_request(tenant_id)
        
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_weather_total", 1, {"city": city[:20], "tenant_id": tenant_id}
            )
        
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Weather query error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Weather query failed: {str(e)}") from e


# ========== 快递查询技能 ==========

# 快递公司名称映射
CARRIER_NAMES = {
    "sf": "顺丰快递",
    "yd": "韵达快递",
    "yt": "圆通快递",
    "zto": "中通快递",
    "sto": "申通快递",
    "jd": "京东物流",
    "ems": "EMS邮政",
    "auto": "自动识别"
}


@skill(
    skill_id="express_query",
    name="快递查询",
    description="查询快递物流信息，支持缓存和多租户",
    parameters=[
        SkillParameter(name="tracking_number", type="string", description="快递单号", min_length=8, max_length=30),
        SkillParameter(name="carrier", type="string", description="快递公司", required=False, default="auto", enum=["auto", "sf", "yd", "yt", "zto", "sto", "jd", "ems"]),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=15.0,
    tags=["api", "express", "logistics"]
)
async def express_query_skill(
    tracking_number: str,
    carrier: str = "auto",
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    快递查询技能 - 生产级增强版
    
    生产级特性：RBAC、缓存、监控
    
    注意：这是一个示例实现，生产环境应接入真实的快递API
    """
    import random
    import os as os_module
    
    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"express-{uuid.uuid4().hex[:12]}"
    skill_id = "express_query"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. 检查缓存
        cache_key = f"express:{tracking_number}:{carrier}"
        if use_cache and config.enable_cache:
            cached = await _api_cache.get("GET", cache_key)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 4. 调用真实API（如果配置了）
        express_api_key = os_module.getenv("EXPRESS_API_KEY")
        result: Optional[Dict[str, Any]] = None
        
        if express_api_key:
            try:
                # 调用真实快递API（示例：快递100）
                api_result = await http_request_skill(
                    url="https://api.kuaidi100.com/query",
                    method="POST",
                    body={"com": carrier, "num": tracking_number},
                    headers={"Authorization": f"Bearer {express_api_key}"},
                    timeout=10,
                    user_id=user_id,
                    tenant_id=tenant_id
                )
                if api_result.get("is_success") and api_result.get("body"):
                    body = api_result["body"]
                    if isinstance(body, dict) and body.get("data"):
                        result = {
                            "tracking_number": tracking_number,
                            "carrier": CARRIER_NAMES.get(carrier, carrier),
                            "status": body.get("state_name", "未知"),
                            "is_delivered": body.get("state") == "3",
                            "history": body.get("data", []),
                            "source": "kuaidi100"
                        }
            except Exception as e:
                logger.debug("Real express API failed, using mock data: %s", e)
        
        # 5. 模拟数据
        if result is None:
            statuses = [
                {"time": "2026-01-28 10:00:00", "status": "快件已揽收", "location": "深圳市"},
                {"time": "2026-01-28 15:30:00", "status": "快件已到达深圳转运中心", "location": "深圳转运中心"},
                {"time": "2026-01-28 18:00:00", "status": "快件已发出，下一站：北京", "location": "深圳转运中心"},
                {"time": "2026-01-29 08:00:00", "status": "快件已到达北京转运中心", "location": "北京转运中心"},
                {"time": "2026-01-29 10:30:00", "status": "快件正在派送中", "location": "北京市朝阳区"},
            ]
            num_statuses = random.randint(1, len(statuses))
            current_statuses = statuses[:num_statuses]
            
            result = {
                "tracking_number": tracking_number,
                "carrier": CARRIER_NAMES.get(carrier, carrier),
                "status": current_statuses[-1]["status"] if current_statuses else "未查询到信息",
                "is_delivered": num_statuses == len(statuses),
                "history": current_statuses,
                "source": "mock",
                "note": "This is simulated data. Set EXPRESS_API_KEY for real data."
            }
        
        # 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "update_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "cached": False,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 6. 缓存结果（物流数据缓存10分钟）
        if use_cache and config.enable_cache and not result.get("is_delivered"):
            await _api_cache.set("GET", cache_key, result, ttl=600)
        
        # 7. 记录请求和监控
        await _record_tenant_request(tenant_id)
        
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_express_total", 1, {"carrier": carrier, "tenant_id": tenant_id}
            )
        
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Express query error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Express query failed: {str(e)}") from e


# ========== 汇率查询技能 ==========

# 模拟汇率数据（相对于USD）
DEFAULT_RATES_TO_USD = {
    "USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 148.5,
    "CNY": 7.24, "HKD": 7.82, "KRW": 1335.0, "SGD": 1.34,
    "AUD": 1.53, "CAD": 1.36, "CHF": 0.88, "INR": 83.0
}


@skill(
    skill_id="exchange_rate",
    name="汇率查询",
    description="查询货币汇率并进行换算，支持缓存",
    parameters=[
        SkillParameter(name="from_currency", type="string", description="源货币代码", default="USD", enum=["USD", "EUR", "GBP", "JPY", "CNY", "HKD", "KRW", "SGD", "AUD", "CAD", "CHF", "INR"]),
        SkillParameter(name="to_currency", type="string", description="目标货币代码", default="CNY", enum=["USD", "EUR", "GBP", "JPY", "CNY", "HKD", "KRW", "SGD", "AUD", "CAD", "CHF", "INR"]),
        SkillParameter(name="amount", type="number", description="金额", required=False, default=1, min_value=0),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=15.0,
    tags=["api", "finance", "exchange"]
)
async def exchange_rate_skill(
    from_currency: str = "USD",
    to_currency: str = "CNY",
    amount: float = 1,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    汇率查询技能 - 生产级增强版
    
    生产级特性：RBAC、缓存、监控
    
    注意：生产环境应接入真实的汇率API
    """
    import os as os_module
    
    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"exchange-{uuid.uuid4().hex[:12]}"
    skill_id = "exchange_rate"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. 检查缓存
        cache_key = f"exchange:{from_currency}:{to_currency}"
        cached_rate = None
        if use_cache and config.enable_cache:
            cached = await _api_cache.get("GET", cache_key)
            if cached:
                cached_rate = cached.get("rate")
        
        # 4. 调用真实API（如果配置了）
        exchange_api_key = os_module.getenv("EXCHANGE_API_KEY")
        rate: Optional[float] = cached_rate
        source = "cache" if cached_rate else "mock"
        
        if rate is None and exchange_api_key:
            try:
                api_result = await http_request_skill(
                    url=f"https://api.exchangerate-api.com/v4/latest/{from_currency}",
                    method="GET",
                    timeout=10,
                    user_id=user_id,
                    tenant_id=tenant_id
                )
                if api_result.get("is_success") and api_result.get("body"):
                    body = api_result["body"]
                    if isinstance(body, dict) and "rates" in body:
                        rate = body["rates"].get(to_currency)
                        source = "exchangerate-api"
            except Exception as e:
                logger.debug("Real exchange API failed, using mock data: %s", e)
        
        # 5. 使用模拟数据
        if rate is None:
            from_rate = DEFAULT_RATES_TO_USD.get(from_currency, 1.0)
            to_rate = DEFAULT_RATES_TO_USD.get(to_currency, 1.0)
            rate = to_rate / from_rate
            source = "mock"
        
        converted_amount = amount * rate
        
        # 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result = {
            "from_currency": from_currency,
            "to_currency": to_currency,
            "rate": round(rate, 6),
            "amount": amount,
            "converted_amount": round(converted_amount, 2),
            "update_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "source": source,
            "cached": source == "cache",
            "duration_ms": round(duration_ms, 2)
        }
        
        if source == "mock":
            result["note"] = "This is simulated data. Set EXCHANGE_API_KEY for real data."
        
        # 6. 缓存结果（汇率缓存1小时）
        if use_cache and config.enable_cache and source != "cache":
            await _api_cache.set("GET", cache_key, {"rate": rate}, ttl=3600)
        
        # 7. 记录请求和监控
        await _record_tenant_request(tenant_id)
        
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_exchange_total", 1,
                {"from": from_currency, "to": to_currency, "tenant_id": tenant_id}
            )
        
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Exchange rate query error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Exchange rate query failed: {str(e)}") from e


# ========== IP查询技能 ==========

def _validate_ip_address(ip: str) -> Tuple[bool, str, Optional[str]]:
    """
    验证IP地址格式
    
    Returns:
        (is_valid, ip_version, error_message)
    """
    # IPv4验证
    ipv4_pattern = r'^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$'
    ipv4_match = re.match(ipv4_pattern, ip)
    if ipv4_match:
        octets = [int(g) for g in ipv4_match.groups()]
        if all(0 <= o <= 255 for o in octets):
            return True, "ipv4", None
        return False, "", "Invalid IPv4 address: octet out of range"
    
    # IPv6简单验证
    if ":" in ip:
        # 简化的IPv6验证
        parts = ip.split(":")
        if 2 <= len(parts) <= 8:
            return True, "ipv6", None
        return False, "", "Invalid IPv6 address format"
    
    return False, "", f"Invalid IP address format: {ip}"


@skill(
    skill_id="ip_lookup",
    name="IP地址查询",
    description="查询IP地址的地理位置信息，支持IPv4和IPv6，带缓存",
    parameters=[
        SkillParameter(name="ip", type="string", description="IP地址", min_length=7, max_length=45),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.API,
    timeout=10.0,
    tags=["api", "ip", "geo"]
)
async def ip_lookup_skill(
    ip: str,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    IP地址查询技能 - 生产级增强版
    
    生产级特性：RBAC、缓存、IP验证、监控
    
    注意：生产环境应接入真实的IP查询API
    """
    import random
    import os as os_module
    
    start_time = time.time()
    config = get_api_skill_config()
    trace_id = f"ip-{uuid.uuid4().hex[:12]}"
    skill_id = "ip_lookup"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 3. IP格式验证
        is_valid, ip_version, ip_error = _validate_ip_address(ip)
        if not is_valid:
            raise SkillExecutionError.param_error(ip_error or f"Invalid IP address: {ip}")
        
        # 4. 检查是否为私有IP
        if _is_private_ip(ip):
            return {
                "ip": ip,
                "ip_version": ip_version,
                "is_private": True,
                "country": "Private Network",
                "region": "N/A",
                "city": "N/A",
                "isp": "Private Network",
                "trace_id": trace_id,
                "tenant_id": tenant_id,
                "note": "Private IP addresses cannot be geolocated"
            }
        
        # 5. 检查缓存
        cache_key = f"ip:{ip}"
        if use_cache and config.enable_cache:
            cached = await _api_cache.get("GET", cache_key)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 6. 调用真实API（如果配置了）
        ip_api_key = os_module.getenv("IP_API_KEY")
        result: Optional[Dict[str, Any]] = None
        
        if ip_api_key:
            try:
                api_result = await http_request_skill(
                    url=f"http://ip-api.com/json/{ip}",
                    method="GET",
                    timeout=5,
                    user_id=user_id,
                    tenant_id=tenant_id
                )
                if api_result.get("is_success") and api_result.get("body"):
                    body = api_result["body"]
                    if isinstance(body, dict) and body.get("status") == "success":
                        result = {
                            "ip": ip,
                            "ip_version": ip_version,
                            "is_private": False,
                            "country": body.get("country", "Unknown"),
                            "country_code": body.get("countryCode"),
                            "region": body.get("regionName", "Unknown"),
                            "city": body.get("city", "Unknown"),
                            "isp": body.get("isp", "Unknown"),
                            "latitude": body.get("lat"),
                            "longitude": body.get("lon"),
                            "timezone": body.get("timezone"),
                            "source": "ip-api"
                        }
            except Exception as e:
                logger.debug("Real IP API failed, using mock data: %s", e)
        
        # 7. 模拟数据
        if result is None:
            locations = [
                {"country": "中国", "region": "北京市", "city": "北京", "isp": "中国电信", "tz": "Asia/Shanghai", "lat": 39.9, "lon": 116.4},
                {"country": "中国", "region": "上海市", "city": "上海", "isp": "中国联通", "tz": "Asia/Shanghai", "lat": 31.2, "lon": 121.5},
                {"country": "中国", "region": "广东省", "city": "深圳", "isp": "中国移动", "tz": "Asia/Shanghai", "lat": 22.5, "lon": 114.1},
                {"country": "美国", "region": "加利福尼亚", "city": "旧金山", "isp": "Comcast", "tz": "America/Los_Angeles", "lat": 37.8, "lon": -122.4},
                {"country": "日本", "region": "东京都", "city": "东京", "isp": "NTT", "tz": "Asia/Tokyo", "lat": 35.7, "lon": 139.7},
            ]
            location = random.choice(locations)
            
            result = {
                "ip": ip,
                "ip_version": ip_version,
                "is_private": False,
                "country": location["country"],
                "region": location["region"],
                "city": location["city"],
                "isp": location["isp"],
                "latitude": location["lat"] + random.uniform(-0.5, 0.5),
                "longitude": location["lon"] + random.uniform(-0.5, 0.5),
                "timezone": location["tz"],
                "source": "mock",
                "note": "This is simulated data. Set IP_API_KEY for real data."
            }
        
        # 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "cached": False,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 8. 缓存结果（IP数据缓存24小时）
        if use_cache and config.enable_cache and "note" not in result:
            await _api_cache.set("GET", cache_key, result, ttl=86400)
        
        # 9. 记录请求和监控
        await _record_tenant_request(tenant_id)
        
        if monitoring:
            await monitoring.metrics.counter_inc(
                "api_skill_ip_lookup_total", 1, {"tenant_id": tenant_id}
            )
        
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("IP lookup error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"IP lookup failed: {str(e)}") from e


# ========== 健康检查和统计技能 ==========

@skill(
    skill_id="api_health",
    name="API技能健康检查",
    description="检查API技能系统的健康状态，包括熔断器、限流器、缓存状态",
    parameters=[
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["api", "health", "monitoring"]
)
async def api_health_skill(
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    API技能健康检查
    
    检查项：
    - 熔断器状态
    - 限流器状态
    - 缓存状态
    - 配额状态
    """
    config = get_api_skill_config()
    
    health_result = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "tenant_id": tenant_id,
        "checks": {}
    }
    
    # 1. 熔断器状态
    breaker_stats = _domain_circuit_breaker.get_stats()
    open_breakers = [d for d, s in breaker_stats.items() if s.get("state") == "open"]
    health_result["checks"]["circuit_breaker"] = {
        "status": "degraded" if open_breakers else "healthy",
        "total_domains": len(breaker_stats),
        "open_breakers": open_breakers,
        "enabled": config.enable_circuit_breaker
    }
    
    # 2. 限流器状态
    rate_limiter_stats = _api_rate_limiter.get_stats()
    health_result["checks"]["rate_limiter"] = {
        "status": "healthy",
        "total_limiters": len(rate_limiter_stats),
        "enabled": config.enable_rate_limit
    }
    
    # 3. 缓存状态
    cache_stats = _api_cache.get_stats()
    health_result["checks"]["cache"] = {
        "status": "healthy",
        "size": cache_stats["size"],
        "max_size": cache_stats["max_size"],
        "hit_rate": cache_stats["hit_rate"],
        "enabled": config.enable_cache
    }
    
    # 4. 租户配额状态
    quota = _get_tenant_quota(tenant_id)
    quota_usage = quota.current_day_requests / quota.max_requests_per_day if quota.max_requests_per_day > 0 else 0
    quota_status = "healthy" if quota_usage < 0.8 else ("warning" if quota_usage < 0.95 else "critical")
    health_result["checks"]["quota"] = {
        "status": quota_status,
        "requests_today": quota.current_day_requests,
        "max_per_day": quota.max_requests_per_day,
        "usage_percent": round(quota_usage * 100, 2),
        "enabled": config.tenant_quota_enabled
    }
    
    # 5. 并发状态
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
    
    # 确定总体状态
    statuses = [check.get("status", "healthy") for check in health_result["checks"].values()]
    if "critical" in statuses:
        health_result["status"] = "critical"
    elif "degraded" in statuses or "warning" in statuses:
        health_result["status"] = "degraded"
    
    return health_result


@skill(
    skill_id="api_stats",
    name="API技能统计",
    description="获取API技能的详细使用统计",
    parameters=[
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["api", "stats", "monitoring"]
)
async def api_stats_skill(
    tenant_id: str = "default",
    user_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    API技能统计
    
    返回详细的使用统计信息
    """
    config = get_api_skill_config()
    
    # RBAC检查
    if config.enable_rbac and user_id:
        allowed, _ = await _check_permission("api_stats", user_id, tenant_id)
        if not allowed:
            return {"error": "Permission denied", "tenant_id": tenant_id}
    
    # 收集统计
    quota = _get_tenant_quota(tenant_id)
    cache_stats = _api_cache.get_stats()
    breaker_stats = _domain_circuit_breaker.get_stats()
    rate_limiter_stats = _api_rate_limiter.get_stats()
    
    return {
        "tenant_id": tenant_id,
        "timestamp": datetime.now().isoformat(),
        "usage": {
            "requests_today": quota.current_day_requests,
            "requests_hour": quota.current_hour_requests,
            "max_per_day": quota.max_requests_per_day,
            "max_per_hour": quota.max_requests_per_hour
        },
        "cache": cache_stats,
        "circuit_breakers": breaker_stats,
        "rate_limiters": rate_limiter_stats,
        "config": {
            "enable_rbac": config.enable_rbac,
            "enable_cache": config.enable_cache,
            "enable_circuit_breaker": config.enable_circuit_breaker,
            "enable_rate_limit": config.enable_rate_limit,
            "enable_ssrf_protection": config.enable_ssrf_protection,
            "max_concurrent_requests": config.max_concurrent_requests,
            "max_retries": config.max_retries,
            "default_timeout": config.default_timeout
        }
    }


@skill(
    skill_id="api_cache_clear",
    name="API缓存清理",
    description="清理API响应缓存（需要管理员权限）",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=5.0,
    tags=["api", "cache", "admin"]
)
async def api_cache_clear_skill(
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """清理API缓存"""
    config = get_api_skill_config()
    monitoring = _get_monitoring()
    
    # RBAC检查
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission("api_cache_clear", user_id, tenant_id)
        if not allowed:
            return {"success": False, "error": f"Permission denied: {deny_reason}"}
    
    old_stats = _api_cache.get_stats()
    cleared_count = _api_cache.clear()
    
    # 审计日志
    if monitoring and config.enable_audit:
        await monitoring.audit.log(
            action="api_skill.cache_clear",
            user_id=user_id or "anonymous",
            resource_type="api_cache",
            resource_id="global",
            success=True,
            details={"cleared_entries": cleared_count, "tenant_id": tenant_id}
        )
    
    return {
        "success": True,
        "cleared_entries": cleared_count,
        "old_stats": old_stats,
        "message": "API response cache cleared",
        "tenant_id": tenant_id
    }


@skill(
    skill_id="api_quota_reset",
    name="API配额重置",
    description="重置租户的API使用配额（需要管理员权限）",
    parameters=[
        SkillParameter(name="target_tenant_id", type="string", description="要重置的租户ID", required=True),
        SkillParameter(name="user_id", type="string", description="操作者用户ID", required=False),
    ],
    category=SkillCategory.UTILITY,
    timeout=5.0,
    tags=["api", "quota", "admin"]
)
async def api_quota_reset_skill(
    target_tenant_id: str,
    user_id: Optional[str] = None
) -> Dict[str, Any]:
    """重置租户的API使用配额"""
    config = get_api_skill_config()
    monitoring = _get_monitoring()
    
    # RBAC检查
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission("api_quota_reset", user_id, target_tenant_id)
        if not allowed:
            return {"success": False, "error": f"Permission denied: {deny_reason}"}
    
    if target_tenant_id not in _tenant_quotas:
        return {"success": False, "error": f"Tenant {target_tenant_id} not found"}
    
    quota = _tenant_quotas[target_tenant_id]
    old_values = {
        "requests_day": quota.current_day_requests,
        "requests_hour": quota.current_hour_requests
    }
    
    # 重置配额
    quota.current_day_requests = 0
    quota.current_hour_requests = 0
    quota.last_reset_day = datetime.now()
    quota.last_reset_hour = datetime.now()
    
    # 审计日志
    if monitoring and config.enable_audit:
        await monitoring.audit.log(
            action="api_skill.quota_reset",
            user_id=user_id or "anonymous",
            resource_type="api_quota",
            resource_id=target_tenant_id,
            success=True,
            details={"old_values": old_values}
        )
    
    return {
        "success": True,
        "tenant_id": target_tenant_id,
        "message": "Quota reset successfully",
        "old_values": old_values
    }


# ========== 注册技能 ==========

async def register_api_skills():
    """注册所有API技能 - 生产级增强版"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        # 核心API技能
        (http_request_skill, http_request_skill._skill_metadata),
        (webhook_call_skill, webhook_call_skill._skill_metadata),
        # 常用API集成
        (weather_query_skill, weather_query_skill._skill_metadata),
        (express_query_skill, express_query_skill._skill_metadata),
        (exchange_rate_skill, exchange_rate_skill._skill_metadata),
        (ip_lookup_skill, ip_lookup_skill._skill_metadata),
        # 管理和监控
        (api_health_skill, api_health_skill._skill_metadata),
        (api_stats_skill, api_stats_skill._skill_metadata),
        (api_cache_clear_skill, api_cache_clear_skill._skill_metadata),
        (api_quota_reset_skill, api_quota_reset_skill._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
    
    logger.info("Registered %d API skills (production-grade)", len(skills))
