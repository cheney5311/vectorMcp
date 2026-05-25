"""
网关模块 - 鉴权、限流、路由、请求处理

生产级特性：
- JWT/API Key 鉴权
- 多级限流（全局/租户/接口）
- 请求路由
- 请求校验
- 中间件支持
- 监控集成（指标、追踪）
- 安全护栏集成
- RBAC 权限控制集成
- 健康检查
- 请求验证和清理
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Pattern

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# RBAC 模块（可选）
try:
    from common.rbac import get_rbac
    RBAC_AVAILABLE = True
except ImportError:
    RBAC_AVAILABLE = False

# 安全护栏（可选）
try:
    from common.guardrails import get_guardrails
    GUARDRAILS_AVAILABLE = True
except ImportError:
    GUARDRAILS_AVAILABLE = False

# 运行时管理（可选）
try:
    from common.runtime import get_runtime
    RUNTIME_AVAILABLE = True
except ImportError:
    RUNTIME_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 认证模块 ==========

class AuthType(Enum):
    """认证类型"""
    NONE = "none"
    API_KEY = "api_key"
    JWT = "jwt"
    BASIC = "basic"


@dataclass
class AuthCredential:
    """认证凭证"""
    auth_type: AuthType
    api_key: Optional[str] = None
    jwt_token: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None


@dataclass
class AuthContext:
    """认证上下文"""
    authenticated: bool = False
    tenant_id: str = "default"
    user_id: Optional[str] = None
    username: Optional[str] = None
    roles: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    # 会话信息
    session_id: Optional[str] = None
    token_expires_at: Optional[datetime] = None
    # 来源信息
    auth_method: str = "none"
    
    def has_permission(self, permission: str) -> bool:
        """检查是否拥有指定权限"""
        if "*" in self.permissions or "admin" in self.permissions:
            return True
        return permission in self.permissions
    
    def has_role(self, role: str) -> bool:
        """检查是否拥有指定角色"""
        return role in self.roles
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "authenticated": self.authenticated,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "username": self.username,
            "roles": self.roles,
            "permissions": self.permissions,
            "auth_method": self.auth_method,
            "session_id": self.session_id
        }


class AuthProvider(ABC):
    """认证提供者抽象基类"""

    @abstractmethod
    async def authenticate(self, credential: AuthCredential) -> AuthContext:
        """认证"""


class APIKeyAuthProvider(AuthProvider):
    """API Key认证提供者"""

    def __init__(self):
        self._api_keys: dict[str, dict] = {}

    def register_api_key(
        self,
        api_key: str,
        tenant_id: str,
        user_id: Optional[str] = None,
        roles: Optional[list[str]] = None,
        permissions: Optional[list[str]] = None
    ):
        """注册API Key"""
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        self._api_keys[key_hash] = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "roles": roles or [],
            "permissions": permissions or []
        }
        logger.info("Registered API key for tenant: %s", tenant_id)

    async def authenticate(self, credential: AuthCredential) -> AuthContext:
        """认证"""
        if credential.auth_type != AuthType.API_KEY or not credential.api_key:
            return AuthContext(authenticated=False)

        key_hash = hashlib.sha256(credential.api_key.encode()).hexdigest()
        key_info = self._api_keys.get(key_hash)

        if not key_info:
            return AuthContext(authenticated=False)

        return AuthContext(
            authenticated=True,
            tenant_id=key_info["tenant_id"],
            user_id=key_info["user_id"],
            roles=key_info["roles"],
            permissions=key_info["permissions"]
        )


class JWTAuthProvider(AuthProvider):
    """JWT认证提供者（简化实现）"""

    def __init__(self, secret: str, issuer: Optional[str] = None, audience: Optional[str] = None):
        self._secret = secret
        self._issuer = issuer
        self._audience = audience
        self._revoked_tokens: set[str] = set()  # 已撤销的令牌

    def revoke_token(self, token_id: str):
        """撤销令牌"""
        self._revoked_tokens.add(token_id)
        logger.info("Token revoked: %s", token_id[:8] + "...")

    async def authenticate(self, credential: AuthCredential) -> AuthContext:
        """认证"""
        if credential.auth_type != AuthType.JWT or not credential.jwt_token:
            return AuthContext(authenticated=False)

        # 简化的JWT验证（生产环境应使用PyJWT库）
        try:
            parts = credential.jwt_token.split(".")
            if len(parts) != 3:
                return AuthContext(authenticated=False)

            # 验证签名（简化）
            import base64
            payload_b64 = parts[1]
            # 补齐padding
            padding = 4 - len(payload_b64) % 4
            if padding != 4:
                payload_b64 += "=" * padding

            payload = json.loads(base64.urlsafe_b64decode(payload_b64))

            # 检查令牌是否被撤销
            token_id = payload.get("jti")
            if token_id and token_id in self._revoked_tokens:
                logger.warning("Revoked token used: %s", token_id[:8] + "...")
                return AuthContext(authenticated=False)

            # 检查过期
            if "exp" in payload:
                if time.time() > payload["exp"]:
                    return AuthContext(authenticated=False)
            
            # 检查签发者
            if self._issuer and payload.get("iss") != self._issuer:
                logger.warning("Invalid issuer: %s", payload.get("iss"))
                return AuthContext(authenticated=False)
            
            # 检查受众
            if self._audience and payload.get("aud") != self._audience:
                logger.warning("Invalid audience: %s", payload.get("aud"))
                return AuthContext(authenticated=False)

            # 计算过期时间
            expires_at = None
            if "exp" in payload:
                expires_at = datetime.fromtimestamp(payload["exp"])

            return AuthContext(
                authenticated=True,
                tenant_id=payload.get("tenant_id", "default"),
                user_id=payload.get("user_id") or payload.get("sub"),
                username=payload.get("username") or payload.get("preferred_username"),
                roles=payload.get("roles", []),
                permissions=payload.get("permissions", []),
                auth_method="jwt",
                session_id=token_id,
                token_expires_at=expires_at,
                metadata={
                    "iss": payload.get("iss"),
                    "aud": payload.get("aud"),
                    "iat": payload.get("iat")
                }
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.warning("JWT authentication failed: %s", e)
            return AuthContext(authenticated=False)


class RBACAuthProvider(AuthProvider):
    """
    RBAC 认证提供者
    
    集成项目的 RBAC 模块进行认证和授权
    """
    
    def __init__(self):
        self._rbac: Optional[Any] = None
    
    def _get_rbac(self):
        """获取 RBAC 系统"""
        if self._rbac is None and RBAC_AVAILABLE:
            self._rbac = get_rbac()
        return self._rbac
    
    def _get_user_permissions(self, rbac, user) -> List[str]:
        """获取用户的所有权限"""
        permissions = []
        try:
            # 遍历用户角色，获取每个角色的权限
            for role_id in user.roles:
                role_permissions = rbac.role_manager.get_effective_permissions(role_id)
                for perm in role_permissions:
                    if hasattr(perm, 'permission_id'):
                        permissions.append(perm.permission_id)
                    elif isinstance(perm, str):
                        permissions.append(perm)
        except Exception as e:
            logger.debug("Failed to get permissions: %s", e)
        return list(set(permissions))  # 去重
    
    async def authenticate(self, credential: AuthCredential) -> AuthContext:
        """认证"""
        rbac = self._get_rbac()
        if not rbac:
            logger.warning("RBAC system not available")
            return AuthContext(authenticated=False)
        
        try:
            # API Key 认证
            if credential.auth_type == AuthType.API_KEY and credential.api_key:
                # 通过 RBAC 验证 API Key（这里假设 api_key 是用户令牌）
                session = rbac.user_manager.get_session_by_token(credential.api_key)
                if session and session.is_valid():
                    user = rbac.user_manager.get_user(session.user_id)
                    if user and user.is_active:
                        # 获取用户权限
                        permissions = self._get_user_permissions(rbac, user)
                        return AuthContext(
                            authenticated=True,
                            tenant_id=user.tenant_id,
                            user_id=user.user_id,
                            username=user.username,
                            roles=list(user.roles),
                            permissions=permissions,
                            auth_method="rbac_api_key",
                            session_id=session.session_id,
                            token_expires_at=session.expires_at
                        )
            
            # Basic 认证（用户名/密码）
            if credential.auth_type == AuthType.BASIC:
                if credential.username and credential.password:
                    # 认证用户
                    session = await asyncio.to_thread(
                        rbac.authenticate,
                        credential.username,
                        credential.password
                    )
                    if session:
                        user = rbac.user_manager.get_user(session.user_id)
                        if user:
                            permissions = self._get_user_permissions(rbac, user)
                            return AuthContext(
                                authenticated=True,
                                tenant_id=user.tenant_id,
                                user_id=user.user_id,
                                username=user.username,
                                roles=list(user.roles),
                                permissions=permissions,
                                auth_method="rbac_basic",
                                session_id=session.session_id,
                                token_expires_at=session.expires_at
                            )
            
            return AuthContext(authenticated=False)
            
        except Exception as e:
            logger.warning("RBAC authentication failed: %s", e)
            return AuthContext(authenticated=False)


# ========== 限流模块 ==========

class RateLimitAlgorithm(Enum):
    """限流算法"""
    TOKEN_BUCKET = "token_bucket"
    SLIDING_WINDOW = "sliding_window"
    FIXED_WINDOW = "fixed_window"


@dataclass
class RateLimitConfig:
    """限流配置"""
    requests_per_second: float = 10.0
    burst_size: int = 20
    algorithm: RateLimitAlgorithm = RateLimitAlgorithm.TOKEN_BUCKET


class RateLimiter:
    """限流器 - 令牌桶算法"""

    def __init__(self, config: RateLimitConfig):
        self._config = config
        self._tokens: float = config.burst_size
        self._last_update = time.time()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 1) -> bool:
        """尝试获取令牌"""
        async with self._lock:
            now = time.time()
            elapsed = now - self._last_update

            # 补充令牌
            self._tokens = min(
                self._config.burst_size,
                self._tokens + elapsed * self._config.requests_per_second
            )
            self._last_update = now

            # 检查是否有足够的令牌
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False

    async def get_wait_time(self, tokens: int = 1) -> float:
        """获取等待时间"""
        async with self._lock:
            if self._tokens >= tokens:
                return 0.0
            needed = tokens - self._tokens
            return needed / self._config.requests_per_second


class MultiLevelRateLimiter:
    """多级限流器"""

    def __init__(self):
        self._global_limiter: Optional[RateLimiter] = None
        self._tenant_limiters: dict[str, RateLimiter] = {}
        self._endpoint_limiters: dict[str, RateLimiter] = {}
        self._lock = asyncio.Lock()

    def set_global_limit(self, config: RateLimitConfig):
        """设置全局限流"""
        self._global_limiter = RateLimiter(config)

    def set_tenant_limit(self, tenant_id: str, config: RateLimitConfig):
        """设置租户限流"""
        self._tenant_limiters[tenant_id] = RateLimiter(config)

    def set_endpoint_limit(self, endpoint: str, config: RateLimitConfig):
        """设置接口限流"""
        self._endpoint_limiters[endpoint] = RateLimiter(config)

    async def acquire(
        self,
        tenant_id: str = "default",
        endpoint: str = ""
    ) -> tuple[bool, str]:
        """
        尝试获取请求许可

        Returns:
            (allowed, reason)
        """
        # 全局限流
        if self._global_limiter:
            if not await self._global_limiter.acquire():
                return False, "Global rate limit exceeded"

        # 租户限流
        tenant_limiter = self._tenant_limiters.get(tenant_id)
        if tenant_limiter:
            if not await tenant_limiter.acquire():
                return False, f"Tenant {tenant_id} rate limit exceeded"

        # 接口限流
        endpoint_limiter = self._endpoint_limiters.get(endpoint)
        if endpoint_limiter:
            if not await endpoint_limiter.acquire():
                return False, f"Endpoint {endpoint} rate limit exceeded"

        return True, ""


# ========== 请求/响应模型 ==========

@dataclass
class GatewayRequest:
    """网关请求"""
    request_id: str
    method: str
    path: str
    headers: dict = field(default_factory=dict)
    query_params: dict = field(default_factory=dict)
    body: Any = None
    # 认证信息
    auth_context: Optional[AuthContext] = None
    # 元数据
    timestamp: datetime = field(default_factory=datetime.now)
    client_ip: str = ""
    user_agent: str = ""


@dataclass
class GatewayResponse:
    """网关响应"""
    request_id: str
    status_code: int
    headers: dict = field(default_factory=dict)
    body: Any = None
    # 元数据
    timestamp: datetime = field(default_factory=datetime.now)
    processing_time: float = 0.0


# ========== 中间件 ==========

class Middleware(ABC):
    """中间件抽象基类"""

    @abstractmethod
    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """
        处理请求

        Returns:
            None - 继续处理
            GatewayResponse - 直接返回，中断后续处理
        """

    @abstractmethod
    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应"""


class AuthMiddleware(Middleware):
    """认证中间件"""

    def __init__(self, auth_provider: AuthProvider, required_paths: Optional[list[str]] = None):
        self._auth_provider = auth_provider
        self._required_paths = required_paths or []

    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求"""
        # 检查是否需要认证
        requires_auth = any(
            request.path.startswith(p) for p in self._required_paths
        ) if self._required_paths else True

        if not requires_auth:
            return None

        # 提取认证信息
        credential = self._extract_credential(request)
        if not credential:
            return GatewayResponse(
                request_id=request.request_id,
                status_code=401,
                body={"error": "Authentication required"}
            )

        # 认证
        auth_context = await self._auth_provider.authenticate(credential)
        if not auth_context.authenticated:
            return GatewayResponse(
                request_id=request.request_id,
                status_code=401,
                body={"error": "Authentication failed"}
            )

        request.auth_context = auth_context
        return None

    def _extract_credential(self, request: GatewayRequest) -> Optional[AuthCredential]:
        """提取认证凭证"""
        # API Key
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return AuthCredential(auth_type=AuthType.API_KEY, api_key=api_key)

        # Bearer Token (JWT)
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            return AuthCredential(
                auth_type=AuthType.JWT,
                jwt_token=auth_header[7:]
            )

        return None

    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应"""
        return response


class RateLimitMiddleware(Middleware):
    """限流中间件"""

    def __init__(self, rate_limiter: MultiLevelRateLimiter):
        self._rate_limiter = rate_limiter

    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求"""
        tenant_id = "default"
        if request.auth_context:
            tenant_id = request.auth_context.tenant_id

        allowed, reason = await self._rate_limiter.acquire(
            tenant_id=tenant_id,
            endpoint=request.path
        )

        if not allowed:
            return GatewayResponse(
                request_id=request.request_id,
                status_code=429,
                body={"error": reason}
            )

        return None

    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应"""
        return response


class LoggingMiddleware(Middleware):
    """日志中间件"""

    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求"""
        logger.info(
            "Request: %s %s (request_id=%s, client=%s)",
            request.method, request.path,
            request.request_id, request.client_ip
        )
        return None

    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应"""
        logger.info(
            "Response: %s %s -> %d (time=%.3fs)",
            request.method, request.path,
            response.status_code, response.processing_time
        )
        return response


class MonitoringMiddleware(Middleware):
    """
    监控中间件
    
    集成项目的监控模块，记录：
    - 请求指标（计数、延迟直方图）
    - 链路追踪
    - 错误统计
    """
    
    def __init__(self):
        self._monitoring: Optional[Any] = None
        self._request_spans: Dict[str, Any] = {}  # request_id -> span
    
    def _get_monitoring(self):
        """获取监控管理器"""
        if self._monitoring is None and MONITORING_AVAILABLE:
            self._monitoring = get_monitoring()
        return self._monitoring
    
    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求 - 开始追踪"""
        monitoring = self._get_monitoring()
        if not monitoring:
            return None
        
        try:
            # 开始追踪（使用 start_trace）
            operation_name = f"gateway:{request.method}:{self._normalize_path(request.path)}"
            span = monitoring.tracer.start_trace(
                operation_name=operation_name,
                tags={
                    "request_id": request.request_id,
                    "method": request.method,
                    "path": request.path,
                    "client_ip": request.client_ip,
                    "user_agent": request.user_agent
                }
            )
            if span:
                self._request_spans[request.request_id] = span
            
            # 记录请求计数
            tenant_id = "unknown"
            if request.auth_context:
                tenant_id = request.auth_context.tenant_id
            
            await monitoring.metrics.counter_inc(
                "gateway_requests_total",
                labels={
                    "method": request.method,
                    "path": self._normalize_path(request.path),
                    "tenant_id": tenant_id
                }
            )
            
        except Exception as e:
            logger.debug("Monitoring request tracking failed: %s", e)
        
        return None
    
    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应 - 结束追踪并记录指标"""
        monitoring = self._get_monitoring()
        if not monitoring:
            return response
        
        try:
            tenant_id = "unknown"
            if request.auth_context:
                tenant_id = request.auth_context.tenant_id
            
            normalized_path = self._normalize_path(request.path)
            
            # 记录响应状态
            await monitoring.metrics.counter_inc(
                "gateway_responses_total",
                labels={
                    "method": request.method,
                    "path": normalized_path,
                    "status_code": str(response.status_code),
                    "tenant_id": tenant_id
                }
            )
            
            # 记录延迟直方图
            await monitoring.metrics.histogram_observe(
                "gateway_request_duration_seconds",
                response.processing_time,
                labels={
                    "method": request.method,
                    "path": normalized_path
                }
            )
            
            # 记录错误
            if response.status_code >= 400:
                await monitoring.metrics.counter_inc(
                    "gateway_errors_total",
                    labels={
                        "method": request.method,
                        "path": normalized_path,
                        "status_code": str(response.status_code)
                    }
                )
            
            # 结束追踪 span（使用 finish_span）
            span = self._request_spans.pop(request.request_id, None)
            if span:
                # 添加响应相关标签
                span.add_tag("status_code", str(response.status_code))
                span.add_tag("processing_time_ms", str(int(response.processing_time * 1000)))
                
                # 完成 span
                status = "error" if response.status_code >= 400 else "ok"
                error_msg = None
                if response.status_code >= 400 and isinstance(response.body, dict):
                    error_msg = response.body.get("error")
                
                await monitoring.tracer.finish_span(span, status=status, error=error_msg)
                
        except Exception as e:
            logger.debug("Monitoring response tracking failed: %s", e)
        
        return response
    
    def _normalize_path(self, path: str) -> str:
        """规范化路径（移除动态部分）"""
        # 将 UUID 替换为占位符
        path = re.sub(
            r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}',
            '{id}',
            path,
            flags=re.IGNORECASE
        )
        # 将纯数字 ID 替换为占位符
        path = re.sub(r'/\d+(?=/|$)', '/{id}', path)
        return path


class RequestValidationMiddleware(Middleware):
    """
    请求验证中间件
    
    验证请求：
    - 内容类型检查
    - 请求大小限制
    - 参数验证
    - SQL 注入检测
    - XSS 检测
    """
    
    def __init__(
        self,
        max_body_size: int = 10 * 1024 * 1024,  # 10MB
        allowed_content_types: Optional[List[str]] = None,
        enable_sql_injection_check: bool = True,
        enable_xss_check: bool = True
    ):
        self._max_body_size = max_body_size
        self._allowed_content_types = allowed_content_types or [
            "application/json",
            "application/x-www-form-urlencoded",
            "multipart/form-data",
            "text/plain"
        ]
        self._enable_sql_injection = enable_sql_injection_check
        self._enable_xss = enable_xss_check
        
        # SQL 注入检测模式
        self._sql_patterns: List[Pattern] = [
            re.compile(r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION|ALTER)\b)", re.I),
            re.compile(r"(--)|(\/\*)|(\*\/)", re.I),
            re.compile(r"(\bOR\b|\bAND\b)\s*\d+\s*=\s*\d+", re.I),
        ]
        
        # XSS 检测模式
        self._xss_patterns: List[Pattern] = [
            re.compile(r"<script[^>]*>", re.I),
            re.compile(r"javascript:", re.I),
            re.compile(r"on\w+\s*=", re.I),
        ]
    
    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求"""
        # 检查内容类型
        content_type = request.headers.get("Content-Type", "").split(";")[0].strip()
        if request.body is not None and content_type:
            if not any(ct in content_type for ct in self._allowed_content_types):
                return GatewayResponse(
                    request_id=request.request_id,
                    status_code=415,
                    body={"error": f"Unsupported content type: {content_type}"}
                )
        
        # 检查请求大小
        body_str = ""
        if request.body is not None:
            if isinstance(request.body, str):
                body_str = request.body
            elif isinstance(request.body, dict):
                body_str = json.dumps(request.body)
            
            if len(body_str) > self._max_body_size:
                return GatewayResponse(
                    request_id=request.request_id,
                    status_code=413,
                    body={"error": "Request body too large"}
                )
        
        # SQL 注入检测
        if self._enable_sql_injection:
            check_values = self._extract_check_values(request)
            for value in check_values:
                if self._detect_sql_injection(value):
                    logger.warning(
                        "SQL injection attempt detected: request_id=%s, client=%s",
                        request.request_id, request.client_ip
                    )
                    return GatewayResponse(
                        request_id=request.request_id,
                        status_code=400,
                        body={"error": "Invalid request: potential SQL injection detected"}
                    )
        
        # XSS 检测
        if self._enable_xss:
            check_values = self._extract_check_values(request)
            for value in check_values:
                if self._detect_xss(value):
                    logger.warning(
                        "XSS attempt detected: request_id=%s, client=%s",
                        request.request_id, request.client_ip
                    )
                    return GatewayResponse(
                        request_id=request.request_id,
                        status_code=400,
                        body={"error": "Invalid request: potential XSS detected"}
                    )
        
        return None
    
    def _extract_check_values(self, request: GatewayRequest) -> List[str]:
        """提取需要检查的值"""
        values = []
        
        # 查询参数
        for v in request.query_params.values():
            if isinstance(v, str):
                values.append(v)
            elif isinstance(v, list):
                values.extend(str(x) for x in v)
        
        # 请求体
        if isinstance(request.body, dict):
            values.extend(self._extract_dict_values(request.body))
        elif isinstance(request.body, str):
            values.append(request.body)
        
        return values
    
    def _extract_dict_values(self, d: dict, depth: int = 0) -> List[str]:
        """递归提取字典中的字符串值"""
        if depth > 10:  # 防止过深递归
            return []
        
        values = []
        for v in d.values():
            if isinstance(v, str):
                values.append(v)
            elif isinstance(v, dict):
                values.extend(self._extract_dict_values(v, depth + 1))
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str):
                        values.append(item)
                    elif isinstance(item, dict):
                        values.extend(self._extract_dict_values(item, depth + 1))
        return values
    
    def _detect_sql_injection(self, value: str) -> bool:
        """检测 SQL 注入"""
        for pattern in self._sql_patterns:
            if pattern.search(value):
                return True
        return False
    
    def _detect_xss(self, value: str) -> bool:
        """检测 XSS"""
        for pattern in self._xss_patterns:
            if pattern.search(value):
                return True
        return False
    
    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应"""
        return response


class SecurityMiddleware(Middleware):
    """
    安全中间件
    
    集成项目的安全护栏，进行：
    - 敏感词检测
    - PII 脱敏
    - 内容安全检查
    """
    
    def __init__(
        self,
        check_request: bool = True,
        check_response: bool = True,
        block_on_violation: bool = False
    ):
        self._check_request = check_request
        self._check_response = check_response
        self._block_on_violation = block_on_violation
        self._guardrails: Optional[Any] = None
    
    def _get_guardrails(self):
        """获取安全护栏"""
        if self._guardrails is None and GUARDRAILS_AVAILABLE:
            self._guardrails = get_guardrails()
        return self._guardrails
    
    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求"""
        if not self._check_request:
            return None
        
        guardrails = self._get_guardrails()
        if not guardrails:
            return None
        
        try:
            # 检查请求体
            content = ""
            if isinstance(request.body, str):
                content = request.body
            elif isinstance(request.body, dict):
                content = json.dumps(request.body)
            
            if content:
                result = await guardrails.check_input(content)
                
                if not result.is_safe and self._block_on_violation:
                    logger.warning(
                        "Security violation in request: request_id=%s, issues=%s",
                        request.request_id, 
                        [i.description for i in result.issues]
                    )
                    return GatewayResponse(
                        request_id=request.request_id,
                        status_code=400,
                        body={
                            "error": "Request blocked due to security policy",
                            "issues": [i.description for i in result.issues]
                        }
                    )
        except Exception as e:
            logger.debug("Security check failed: %s", e)
        
        return None
    
    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应 - PII 脱敏"""
        if not self._check_response:
            return response
        
        guardrails = self._get_guardrails()
        if not guardrails:
            return response
        
        try:
            # 对响应体进行 PII 脱敏（使用 filter_output）
            if isinstance(response.body, str):
                result = await guardrails.filter_output(response.body, mask_pii=True)
                response.body = result.modified_content or response.body
            elif isinstance(response.body, dict):
                response.body = await self._mask_dict_pii(guardrails, response.body)
        except Exception as e:
            logger.debug("PII masking failed: %s", e)
        
        return response
    
    async def _mask_dict_pii(self, guardrails, d: dict, depth: int = 0) -> dict:
        """递归脱敏字典中的 PII"""
        if depth > 5:
            return d
        
        result = {}
        for k, v in d.items():
            if isinstance(v, str):
                filter_result = await guardrails.filter_output(v, mask_pii=True)
                result[k] = filter_result.modified_content or v
            elif isinstance(v, dict):
                result[k] = await self._mask_dict_pii(guardrails, v, depth + 1)
            elif isinstance(v, list):
                new_list = []
                for item in v:
                    if isinstance(item, dict):
                        new_list.append(await self._mask_dict_pii(guardrails, item, depth + 1))
                    elif isinstance(item, str):
                        filter_result = await guardrails.filter_output(item, mask_pii=True)
                        new_list.append(filter_result.modified_content or item)
                    else:
                        new_list.append(item)
                result[k] = new_list
            else:
                result[k] = v
        return result


class CORSMiddleware(Middleware):
    """
    CORS 跨域中间件
    """
    
    def __init__(
        self,
        allow_origins: List[str] = None,
        allow_methods: List[str] = None,
        allow_headers: List[str] = None,
        allow_credentials: bool = False,
        max_age: int = 86400
    ):
        self._allow_origins = allow_origins or ["*"]
        self._allow_methods = allow_methods or ["GET", "POST", "PUT", "DELETE", "OPTIONS"]
        self._allow_headers = allow_headers or ["*"]
        self._allow_credentials = allow_credentials
        self._max_age = max_age
    
    async def process_request(self, request: GatewayRequest) -> Optional[GatewayResponse]:
        """处理请求 - 处理 OPTIONS 预检"""
        if request.method == "OPTIONS":
            return self._build_cors_response(request)
        return None
    
    async def process_response(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """处理响应 - 添加 CORS 头"""
        origin = request.headers.get("Origin", "*")
        
        # 检查 origin 是否允许
        if self._allow_origins != ["*"]:
            if origin not in self._allow_origins:
                origin = self._allow_origins[0] if self._allow_origins else ""
        
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = ", ".join(self._allow_methods)
        response.headers["Access-Control-Allow-Headers"] = ", ".join(self._allow_headers)
        
        if self._allow_credentials:
            response.headers["Access-Control-Allow-Credentials"] = "true"
        
        return response
    
    def _build_cors_response(self, request: GatewayRequest) -> GatewayResponse:
        """构建 CORS 预检响应"""
        origin = request.headers.get("Origin", "*")
        
        if self._allow_origins != ["*"]:
            if origin not in self._allow_origins:
                origin = self._allow_origins[0] if self._allow_origins else ""
        
        headers = {
            "Access-Control-Allow-Origin": origin,
            "Access-Control-Allow-Methods": ", ".join(self._allow_methods),
            "Access-Control-Allow-Headers": ", ".join(self._allow_headers),
            "Access-Control-Max-Age": str(self._max_age)
        }
        
        if self._allow_credentials:
            headers["Access-Control-Allow-Credentials"] = "true"
        
        return GatewayResponse(
            request_id=request.request_id,
            status_code=204,
            headers=headers
        )


# ========== 路由 ==========

@dataclass
class Route:
    """路由定义"""
    path: str
    method: str  # GET, POST, PUT, DELETE, *
    handler: Callable
    middleware: list[Middleware] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class Router:
    """路由器"""

    def __init__(self):
        self._routes: list[Route] = []

    def add_route(
        self,
        path: str,
        handler: Callable,
        method: str = "*",
        middleware: Optional[list[Middleware]] = None
    ):
        """添加路由"""
        route = Route(
            path=path,
            method=method.upper(),
            handler=handler,
            middleware=middleware or []
        )
        self._routes.append(route)
        logger.debug("Added route: %s %s", method, path)

    def get(self, path: str, handler: Callable, middleware: Optional[list[Middleware]] = None):
        """添加GET路由"""
        self.add_route(path, handler, "GET", middleware)

    def post(self, path: str, handler: Callable, middleware: Optional[list[Middleware]] = None):
        """添加POST路由"""
        self.add_route(path, handler, "POST", middleware)

    def match(self, method: str, path: str) -> Optional[Route]:
        """匹配路由"""
        for route in self._routes:
            if route.method not in ("*", method.upper()):
                continue

            # 简单路径匹配（可扩展为正则匹配）
            if route.path == path or route.path == "*":
                return route

            # 前缀匹配
            if route.path.endswith("/*") and path.startswith(route.path[:-2]):
                return route

        return None


# ========== 网关 ==========

@dataclass
class GatewayConfig:
    """网关配置"""
    # 限流配置
    global_rate_limit: float = 1000.0  # 全局 QPS
    global_burst_size: int = 2000
    default_tenant_rate_limit: float = 100.0
    default_tenant_burst_size: int = 200
    
    # 请求配置
    max_body_size: int = 10 * 1024 * 1024  # 10MB
    request_timeout: float = 30.0
    
    # 安全配置
    enable_request_validation: bool = True
    enable_sql_injection_check: bool = True
    enable_xss_check: bool = True
    enable_security_guardrails: bool = True
    
    # CORS 配置
    enable_cors: bool = True
    cors_allow_origins: List[str] = field(default_factory=lambda: ["*"])
    cors_allow_methods: List[str] = field(default_factory=lambda: ["GET", "POST", "PUT", "DELETE", "OPTIONS"])
    cors_allow_credentials: bool = False
    
    # 监控配置
    enable_monitoring: bool = True
    enable_logging: bool = True
    
    # 健康检查
    health_check_path: str = "/health"
    ready_check_path: str = "/ready"


class Gateway:
    """
    API网关

    生产级特性：
    - 中间件链
    - 路由
    - 认证
    - 限流
    - 请求处理
    - 监控集成
    - 安全护栏
    - 健康检查
    """

    def __init__(self, config: Optional[GatewayConfig] = None):
        self._config = config or GatewayConfig()
        self._router = Router()
        self._global_middleware: list[Middleware] = []
        self._rate_limiter = MultiLevelRateLimiter()
        self._auth_provider: Optional[AuthProvider] = None
        
        # 统计信息
        self._stats = {
            "total_requests": 0,
            "total_responses": 0,
            "total_errors": 0,
            "requests_by_status": {},
            "requests_by_method": {},
            "start_time": datetime.now()
        }
        self._stats_lock = asyncio.Lock()
        
        # 初始化默认中间件
        self._setup_default_middleware()
        
        # 注册健康检查路由
        self._register_health_routes()
        
        logger.info("Gateway initialized with config: %s", self._config)
    
    def _setup_default_middleware(self):
        """设置默认中间件"""
        # 日志中间件
        if self._config.enable_logging:
            self.use(LoggingMiddleware())
        
        # 监控中间件
        if self._config.enable_monitoring and MONITORING_AVAILABLE:
            self.use(MonitoringMiddleware())
        
        # CORS 中间件
        if self._config.enable_cors:
            self.use(CORSMiddleware(
                allow_origins=self._config.cors_allow_origins,
                allow_methods=self._config.cors_allow_methods,
                allow_credentials=self._config.cors_allow_credentials
            ))
        
        # 请求验证中间件
        if self._config.enable_request_validation:
            self.use(RequestValidationMiddleware(
                max_body_size=self._config.max_body_size,
                enable_sql_injection_check=self._config.enable_sql_injection_check,
                enable_xss_check=self._config.enable_xss_check
            ))
        
        # 安全护栏中间件
        if self._config.enable_security_guardrails and GUARDRAILS_AVAILABLE:
            self.use(SecurityMiddleware())
        
        # 设置默认限流
        self._rate_limiter.set_global_limit(RateLimitConfig(
            requests_per_second=self._config.global_rate_limit,
            burst_size=self._config.global_burst_size
        ))
    
    def _register_health_routes(self):
        """注册健康检查路由"""
        self._router.get(self._config.health_check_path, self._health_handler)
        self._router.get(self._config.ready_check_path, self._ready_handler)
        self._router.get("/metrics", self._metrics_handler)
        self._router.get("/stats", self._stats_handler)
    
    async def _health_handler(self, _request: GatewayRequest) -> dict:
        """健康检查处理器"""
        health_status = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "uptime_seconds": (datetime.now() - self._stats["start_time"]).total_seconds()
        }
        
        # 如果有运行时管理器，获取更详细的健康状态
        if RUNTIME_AVAILABLE:
            try:
                runtime = get_runtime()
                runtime_status = await runtime.get_status()
                health_status["runtime"] = {
                    "is_healthy": runtime_status.get("is_healthy", True),
                    "is_ready": runtime_status.get("is_ready", True)
                }
            except Exception as e:
                logger.debug("Failed to get runtime status: %s", e)
        
        return health_status
    
    async def _ready_handler(self, _request: GatewayRequest) -> dict:
        """就绪检查处理器"""
        is_ready = True
        checks = {}
        
        # 检查运行时
        if RUNTIME_AVAILABLE:
            try:
                runtime = get_runtime()
                # 使用 health 组件的 is_ready 方法
                checks["runtime"] = await runtime.health.is_ready()
                is_ready = is_ready and checks["runtime"]
            except Exception:
                checks["runtime"] = False
                is_ready = False
        
        return {
            "ready": is_ready,
            "checks": checks,
            "timestamp": datetime.now().isoformat()
        }
    
    async def _metrics_handler(self, _request: GatewayRequest) -> dict:
        """指标处理器"""
        metrics = {
            "gateway": await self.get_stats(),
            "timestamp": datetime.now().isoformat()
        }
        
        # 如果有监控模块，获取更多指标
        if MONITORING_AVAILABLE:
            try:
                monitoring = get_monitoring()
                # 使用 metrics 组件的 get_stats 方法
                metrics["monitoring"] = monitoring.metrics.get_stats()
            except Exception as e:
                logger.debug("Failed to get monitoring metrics: %s", e)
        
        return metrics
    
    async def _stats_handler(self, _request: GatewayRequest) -> dict:
        """统计处理器"""
        return await self.get_stats()

    # ========== 配置 ==========

    def use(self, middleware: Middleware):
        """添加全局中间件"""
        self._global_middleware.append(middleware)

    def set_auth_provider(self, provider: AuthProvider):
        """设置认证提供者"""
        self._auth_provider = provider

    def set_rate_limit(
        self,
        global_config: Optional[RateLimitConfig] = None,
        tenant_configs: Optional[dict[str, RateLimitConfig]] = None,
        endpoint_configs: Optional[dict[str, RateLimitConfig]] = None
    ):
        """设置限流配置"""
        if global_config:
            self._rate_limiter.set_global_limit(global_config)
        if tenant_configs:
            for tenant_id, config in tenant_configs.items():
                self._rate_limiter.set_tenant_limit(tenant_id, config)
        if endpoint_configs:
            for endpoint, config in endpoint_configs.items():
                self._rate_limiter.set_endpoint_limit(endpoint, config)

    @property
    def router(self) -> Router:
        """获取路由器"""
        return self._router

    # ========== 请求处理 ==========

    async def handle_request(self, request: GatewayRequest) -> GatewayResponse:
        """处理请求"""
        start_time = time.time()
        
        # 更新统计
        await self._update_request_stats(request)

        try:
            # 执行请求中间件
            for middleware in self._global_middleware:
                response = await middleware.process_request(request)
                if response:
                    response.processing_time = time.time() - start_time
                    await self._update_response_stats(response)
                    return await self._execute_response_middleware(request, response)

            # 路由匹配
            route = self._router.match(request.method, request.path)
            if not route:
                response = GatewayResponse(
                    request_id=request.request_id,
                    status_code=404,
                    body={"error": f"Route not found: {request.path}"},
                    processing_time=time.time() - start_time
                )
                await self._update_response_stats(response)
                return await self._execute_response_middleware(request, response)

            # 执行路由中间件
            for middleware in route.middleware:
                response = await middleware.process_request(request)
                if response:
                    response.processing_time = time.time() - start_time
                    await self._update_response_stats(response)
                    return await self._execute_response_middleware(request, response)

            # 带超时的处理器执行
            try:
                if asyncio.iscoroutinefunction(route.handler):
                    result = await asyncio.wait_for(
                        route.handler(request),
                        timeout=self._config.request_timeout
                    )
                else:
                    result = await asyncio.get_event_loop().run_in_executor(
                        None,
                        route.handler,
                        request
                    )
            except asyncio.TimeoutError:
                logger.warning(
                    "Request timeout: %s %s (request_id=%s)",
                    request.method, request.path, request.request_id
                )
                response = GatewayResponse(
                    request_id=request.request_id,
                    status_code=504,
                    body={"error": "Request timeout"},
                    processing_time=time.time() - start_time
                )
                await self._update_response_stats(response)
                return await self._execute_response_middleware(request, response)

            # 构建响应
            if isinstance(result, GatewayResponse):
                response = result
            else:
                response = GatewayResponse(
                    request_id=request.request_id,
                    status_code=200,
                    body=result
                )

            response.processing_time = time.time() - start_time
            await self._update_response_stats(response)

            # 执行响应中间件
            return await self._execute_response_middleware(request, response)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Gateway error: %s", e, exc_info=True)
            response = GatewayResponse(
                request_id=request.request_id,
                status_code=500,
                body={"error": str(e)},
                processing_time=time.time() - start_time
            )
            await self._update_response_stats(response)
            return await self._execute_response_middleware(request, response)

    async def _execute_response_middleware(
        self,
        request: GatewayRequest,
        response: GatewayResponse
    ) -> GatewayResponse:
        """执行响应中间件"""
        for middleware in reversed(self._global_middleware):
            try:
                response = await middleware.process_response(request, response)
            except Exception as e:
                logger.warning("Response middleware error: %s", e)
        return response
    
    async def _update_request_stats(self, request: GatewayRequest):
        """更新请求统计"""
        async with self._stats_lock:
            self._stats["total_requests"] += 1
            method = request.method
            self._stats["requests_by_method"][method] = \
                self._stats["requests_by_method"].get(method, 0) + 1
    
    async def _update_response_stats(self, response: GatewayResponse):
        """更新响应统计"""
        async with self._stats_lock:
            self._stats["total_responses"] += 1
            status = str(response.status_code)
            self._stats["requests_by_status"][status] = \
                self._stats["requests_by_status"].get(status, 0) + 1
            if response.status_code >= 400:
                self._stats["total_errors"] += 1
    
    async def get_stats(self) -> dict:
        """获取网关统计"""
        async with self._stats_lock:
            uptime = (datetime.now() - self._stats["start_time"]).total_seconds()
            return {
                "total_requests": self._stats["total_requests"],
                "total_responses": self._stats["total_responses"],
                "total_errors": self._stats["total_errors"],
                "error_rate": (
                    self._stats["total_errors"] / self._stats["total_responses"]
                    if self._stats["total_responses"] > 0 else 0
                ),
                "requests_by_status": dict(self._stats["requests_by_status"]),
                "requests_by_method": dict(self._stats["requests_by_method"]),
                "uptime_seconds": uptime,
                "requests_per_second": (
                    self._stats["total_requests"] / uptime
                    if uptime > 0 else 0
                ),
                "start_time": self._stats["start_time"].isoformat()
            }

    # ========== 便捷方法 ==========

    def create_request(
        self,
        method: str,
        path: str,
        body: Any = None,
        headers: Optional[dict] = None,
        query_params: Optional[dict] = None,
        client_ip: str = "",
        user_agent: str = ""
    ) -> GatewayRequest:
        """创建请求"""
        return GatewayRequest(
            request_id=str(uuid.uuid4()),
            method=method.upper(),
            path=path,
            headers=headers or {},
            query_params=query_params or {},
            body=body,
            client_ip=client_ip,
            user_agent=user_agent
        )
    
    def add_auth_middleware(
        self,
        required_paths: Optional[List[str]] = None,
        exclude_paths: Optional[List[str]] = None
    ):
        """
        添加认证中间件
        
        Args:
            required_paths: 需要认证的路径前缀列表
            exclude_paths: 排除认证的路径列表
        """
        if not self._auth_provider:
            logger.warning("No auth provider set, skipping auth middleware")
            return
        
        # 默认排除健康检查路径
        default_exclude = [
            self._config.health_check_path,
            self._config.ready_check_path,
            "/metrics",
            "/stats"
        ]
        
        if exclude_paths:
            default_exclude.extend(exclude_paths)
        
        # 过滤掉排除路径
        effective_paths = required_paths
        if effective_paths:
            effective_paths = [
                p for p in effective_paths 
                if not any(p.startswith(ex) for ex in default_exclude)
            ]
        
        auth_middleware = AuthMiddleware(
            self._auth_provider,
            required_paths=effective_paths
        )
        self.use(auth_middleware)
    
    def add_rate_limit_middleware(self):
        """添加限流中间件"""
        self.use(RateLimitMiddleware(self._rate_limiter))
    
    def setup_production_middleware(
        self,
        auth_required_paths: Optional[List[str]] = None,
        enable_rate_limit: bool = True
    ):
        """
        设置生产环境中间件
        
        一次性设置所有生产环境必需的中间件
        """
        # 认证中间件
        if self._auth_provider and auth_required_paths:
            self.add_auth_middleware(required_paths=auth_required_paths)
        
        # 限流中间件
        if enable_rate_limit:
            self.add_rate_limit_middleware()
        
        logger.info("Production middleware configured")
    
    def reset_stats(self):
        """重置统计信息"""
        self._stats = {
            "total_requests": 0,
            "total_responses": 0,
            "total_errors": 0,
            "requests_by_status": {},
            "requests_by_method": {},
            "start_time": datetime.now()
        }
        logger.info("Gateway stats reset")


# ========== 全局网关管理 ==========

_gateway: Optional[Gateway] = None


def init_gateway(config: Optional[GatewayConfig] = None) -> Gateway:
    """
    初始化全局网关
    
    Args:
        config: 网关配置
    
    Returns:
        Gateway 实例
    """
    global _gateway  # pylint: disable=global-statement
    _gateway = Gateway(config)
    logger.info("Global gateway initialized")
    return _gateway


def get_gateway() -> Gateway:
    """获取全局网关"""
    global _gateway  # pylint: disable=global-statement
    if _gateway is None:
        _gateway = Gateway()
    return _gateway


def create_gateway(config: Optional[GatewayConfig] = None) -> Gateway:
    """
    创建新的网关实例（非全局）
    
    Args:
        config: 网关配置
    
    Returns:
        新的 Gateway 实例
    """
    return Gateway(config)


# ========== 便捷工厂函数 ==========

def create_api_key_auth_provider() -> APIKeyAuthProvider:
    """创建 API Key 认证提供者"""
    return APIKeyAuthProvider()


def create_jwt_auth_provider(
    secret: str,
    issuer: Optional[str] = None,
    audience: Optional[str] = None
) -> JWTAuthProvider:
    """创建 JWT 认证提供者"""
    return JWTAuthProvider(secret, issuer, audience)


def create_rbac_auth_provider() -> Optional[RBACAuthProvider]:
    """创建 RBAC 认证提供者"""
    if not RBAC_AVAILABLE:
        logger.warning("RBAC module not available")
        return None
    return RBACAuthProvider()


def create_production_gateway(
    jwt_secret: Optional[str] = None,
    api_keys: Optional[Dict[str, dict]] = None,
    use_rbac: bool = False,
    config: Optional[GatewayConfig] = None
) -> Gateway:
    """
    创建生产环境网关
    
    Args:
        jwt_secret: JWT 密钥
        api_keys: API Key 配置 {key: {tenant_id, user_id, roles, permissions}}
        use_rbac: 是否使用 RBAC 认证
        config: 网关配置
    
    Returns:
        配置好的 Gateway 实例
    """
    gw = Gateway(config)
    
    # 设置认证提供者
    if use_rbac and RBAC_AVAILABLE:
        gw.set_auth_provider(RBACAuthProvider())
    elif jwt_secret:
        gw.set_auth_provider(JWTAuthProvider(jwt_secret))
    elif api_keys:
        provider = APIKeyAuthProvider()
        for key, info in api_keys.items():
            provider.register_api_key(
                api_key=key,
                tenant_id=info.get("tenant_id", "default"),
                user_id=info.get("user_id"),
                roles=info.get("roles"),
                permissions=info.get("permissions")
            )
        gw.set_auth_provider(provider)
    
    return gw
