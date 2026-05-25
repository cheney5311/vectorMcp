"""
HTTP服务接入层 - 生产级REST API服务

核心功能：
- RESTful API：标准化技能调用接口
- 请求验证：签名验证、租户白名单
- 响应标准化：统一返回格式
- 批量调用：支持批量技能执行
- 异步任务：长耗时任务异步处理
- WebSocket：实时通知支持

生产级特性：
- 监控与链路追踪集成
- 审计日志
- RBAC 权限控制
- 输入验证和安全护栏
- 超时控制和并发限制
- 错误处理和响应格式化
- 健康检查和就绪检查

依赖：aiohttp（需要安装）
"""

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from skills.models import (
    SkillRequest,
    SkillResponse,
    SkillErrorInfo,
    BatchSkillResponse,
    ErrorCode
)
from skills.executor import get_skill_executor, SkillExecutor
from common.runtime import get_runtime, RuntimeManager, init_runtime
from skills.registry import get_skill_registry, SkillRegistry

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

@dataclass
class HTTPServerConfig:
    """HTTP 服务器配置"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_input_validation: bool = True
    enable_signature_validation: bool = False
    
    # 性能
    default_timeout: float = 60.0
    max_timeout: float = 300.0
    max_concurrent_requests: int = 100
    max_batch_size: int = 50
    
    # 限流
    enable_rate_limit: bool = True
    global_rate_limit: float = 100.0  # 每秒请求数
    tenant_rate_limit: float = 50.0
    
    # 响应
    include_trace_id: bool = True
    include_duration: bool = True


class HTTPErrorCode(str, Enum):
    """HTTP 错误码"""
    SUCCESS = "SUCCESS"
    BAD_REQUEST = "BAD_REQUEST"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    RATE_LIMITED = "RATE_LIMITED"
    TIMEOUT = "TIMEOUT"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"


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


async def _check_permission(
    user_id: Optional[str],
    resource_type: str,
    action: str,
    resource_id: str = "*"
) -> bool:
    """检查权限"""
    if not user_id:
        return True
    
    rbac = _get_rbac()
    if not rbac:
        return True
    
    try:
        from common.rbac import ResourceType, PermissionType
        
        res_type = ResourceType.from_string(resource_type) if hasattr(ResourceType, 'from_string') else ResourceType.SKILL
        perm_type = PermissionType.from_string(action) if hasattr(PermissionType, 'from_string') else PermissionType.EXECUTE
        
        decision = await rbac.check_permission(
            user_id=user_id,
            resource_type=res_type,
            action=perm_type,
            resource_id=resource_id
        )
        return decision.allowed
    except Exception as e:
        logger.warning("Permission check failed: %s", e)
        return True


async def _validate_input(content: str, content_type: str = "text") -> tuple[bool, Optional[str]]:
    """验证输入"""
    guardrails = _get_guardrails()
    if not guardrails:
        return True, None
    
    try:
        from common.guardrails import ContentType
        
        ct = ContentType.TEXT
        if content_type == "json":
            ct = ContentType.JSON
        elif content_type == "code":
            ct = ContentType.CODE
        
        result = await guardrails.check_input(content, ct)
        if not result.passed:
            return False, f"Input validation failed: {result.risk_level.value}"
        return True, None
    except Exception as e:
        logger.warning("Input validation failed: %s", e)
        return True, None


# ========== HTTP响应模型 ==========

@dataclass
class HTTPResponse:
    """HTTP响应"""
    status: int
    data: Any = None
    error: Optional[dict] = None
    request_id: str = ""
    trace_id: str = ""
    timestamp: str = ""
    duration_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self, include_trace: bool = True, include_duration: bool = True) -> dict:
        """转换为字典"""
        result = {
            "status": self.status,
            "request_id": self.request_id,
            "timestamp": self.timestamp
        }
        if include_trace and self.trace_id:
            result["trace_id"] = self.trace_id
        if include_duration and self.duration_ms > 0:
            result["duration_ms"] = round(self.duration_ms, 2)
        if self.data is not None:
            result["data"] = self.data
        if self.error is not None:
            result["error"] = self.error
        if self.metadata:
            result["metadata"] = self.metadata
        return result

    @classmethod
    def success(
        cls,
        data: Any,
        request_id: str = "",
        trace_id: str = "",
        duration_ms: float = 0.0
    ) -> "HTTPResponse":
        """成功响应"""
        return cls(
            status=200,
            data=data,
            request_id=request_id,
            trace_id=trace_id,
            duration_ms=duration_ms
        )

    @classmethod
    def created(
        cls,
        data: Any,
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """创建成功响应"""
        return cls(status=201, data=data, request_id=request_id, trace_id=trace_id)

    @classmethod
    def accepted(
        cls,
        data: Any,
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """接受响应（异步任务）"""
        return cls(status=202, data=data, request_id=request_id, trace_id=trace_id)

    @classmethod
    def bad_request(
        cls,
        message: str,
        request_id: str = "",
        trace_id: str = "",
        code: str = "BAD_REQUEST"
    ) -> "HTTPResponse":
        """错误请求响应"""
        return cls(
            status=400,
            error={"code": code, "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def unauthorized(
        cls,
        message: str = "Unauthorized",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """未授权响应"""
        return cls(
            status=401,
            error={"code": "UNAUTHORIZED", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def forbidden(
        cls,
        message: str = "Forbidden",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """禁止访问响应"""
        return cls(
            status=403,
            error={"code": "FORBIDDEN", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def not_found(
        cls,
        message: str = "Not Found",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """未找到响应"""
        return cls(
            status=404,
            error={"code": "NOT_FOUND", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def validation_error(
        cls,
        message: str,
        request_id: str = "",
        trace_id: str = "",
        details: Optional[dict] = None
    ) -> "HTTPResponse":
        """验证错误响应"""
        error_data = {"code": "VALIDATION_ERROR", "message": message}
        if details:
            error_data["details"] = details
        return cls(
            status=422,
            error=error_data,
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def too_many_requests(
        cls,
        message: str = "Too Many Requests",
        request_id: str = "",
        trace_id: str = "",
        retry_after: Optional[int] = None
    ) -> "HTTPResponse":
        """请求过多响应"""
        error_data = {"code": "TOO_MANY_REQUESTS", "message": message}
        if retry_after:
            error_data["retry_after"] = retry_after
        return cls(
            status=429,
            error=error_data,
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def timeout(
        cls,
        message: str = "Request Timeout",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """超时响应"""
        return cls(
            status=504,
            error={"code": "TIMEOUT", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def internal_error(
        cls,
        message: str = "Internal Server Error",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """内部错误响应"""
        return cls(
            status=500,
            error={"code": "INTERNAL_ERROR", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )

    @classmethod
    def service_unavailable(
        cls,
        message: str = "Service Unavailable",
        request_id: str = "",
        trace_id: str = ""
    ) -> "HTTPResponse":
        """服务不可用响应"""
        return cls(
            status=503,
            error={"code": "SERVICE_UNAVAILABLE", "message": message},
            request_id=request_id,
            trace_id=trace_id
        )


# ========== 请求处理器 ==========

class SkillAPIHandler:
    """
    技能API处理器

    提供标准化的REST API接口
    
    生产级特性：
    - 监控与链路追踪
    - 审计日志
    - 权限控制
    - 输入验证
    - 超时控制
    - 并发限制
    """

    def __init__(
        self,
        executor: Optional[SkillExecutor] = None,
        registry: Optional[SkillRegistry] = None,
        runtime: Optional[RuntimeManager] = None,
        config: Optional[HTTPServerConfig] = None
    ):
        self._executor = executor or get_skill_executor()
        self._registry = registry or get_skill_registry()
        self._runtime = runtime or get_runtime()
        self._config = config or HTTPServerConfig()
        
        # 监控
        self._monitoring = _get_monitoring()
        
        # 并发控制
        self._request_semaphore = asyncio.Semaphore(self._config.max_concurrent_requests)
        
        # 统计
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "total_batch_requests": 0,
            "async_tasks_submitted": 0,
            "timeouts": 0,
            "permission_denied": 0,
            "validation_errors": 0
        }
        
        logger.info("SkillAPIHandler initialized with config: %s", self._config)

    async def _check_skill_permission(
        self,
        skill_id: str,
        user_id: Optional[str],
        request_id: str,
        trace_id: str,
        tenant_id: str
    ) -> Optional[HTTPResponse]:
        """检查技能执行权限"""
        if self._config.enable_rbac:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="skill",
                action="execute",
                resource_id=skill_id
            )
            if not has_perm:
                self._stats["permission_denied"] += 1
                
                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    await self._monitoring.audit.log(
                        action="skill.execute.denied",
                        user_id=user_id or "anonymous",
                        resource_type="skill",
                        resource_id=skill_id,
                        success=False,
                        details={"reason": "permission_denied", "tenant_id": tenant_id}
                    )
                
                return HTTPResponse.forbidden(
                    f"Permission denied for skill: {skill_id}",
                    request_id,
                    trace_id
                )
        return None

    async def _validate_skill_input(
        self,
        params: dict,
        request_id: str,
        trace_id: str
    ) -> Optional[HTTPResponse]:
        """验证技能输入"""
        if self._config.enable_input_validation and params:
            params_str = json.dumps(params)
            is_valid, validation_error = await _validate_input(params_str, "json")
            if not is_valid:
                self._stats["validation_errors"] += 1
                return HTTPResponse.validation_error(
                    validation_error or "Input validation failed",
                    request_id,
                    trace_id
                )
        return None

    async def _execute_skill_sync(
        self,
        skill_request: SkillRequest,
        timeout: float,
        request_id: str,
        trace_id: str
    ) -> Tuple[Optional[SkillResponse], Optional[HTTPResponse]]:
        """同步执行技能"""
        async with self._request_semaphore:
            try:
                response = await asyncio.wait_for(
                    self._executor.execute(skill_request),
                    timeout=timeout
                )
                return response, None
            except asyncio.TimeoutError:
                self._stats["timeouts"] += 1
                return None, HTTPResponse.timeout(
                    f"Skill execution timed out after {timeout}s",
                    request_id,
                    trace_id
                )

    async def _check_skill_permission_wrapper(
        self,
        skill_id: str,
        user_id: Optional[str],
        request_id: str,
        trace_id: str,
        tenant_id: str
    ) -> Optional[HTTPResponse]:
        """Wrapper for skill permission check"""
        return await self._check_skill_permission(
            skill_id, user_id, request_id, trace_id, tenant_id
        )

    async def _build_and_validate_skill_request(
        self,
        request_data: dict,
        request_id: str,
        trace_id: str,
        tenant_id: str,
        skill_id: str
    ) -> Tuple[Optional[SkillRequest], Optional[HTTPResponse]]:
        """Build and validate skill request object"""
        # 输入验证
        validation_error = await self._validate_skill_input(
            request_data.get("params", {}), request_id, trace_id
        )
        if validation_error:
            return None, validation_error

        # 构建技能请求
        skill_request = SkillRequest(
            skill_id=skill_id,
            task_id=request_data.get("task_id", str(uuid.uuid4())),
            tenant_id=tenant_id,
            request_id=request_id,
            params=request_data.get("params", {}),
            context=request_data.get("context"),
            control=request_data.get("control")
        )
        return skill_request, None

    async def _handle_execution_success(
        self,
        response: SkillResponse,
        request_id: str,
        trace_id: str,
        duration_ms: float,
        skill_id: str,
        tenant_id: str,
        user_id: Optional[str],
        task_id: str
    ) -> HTTPResponse:
        """Handle successful execution"""
        self._stats["successful_requests"] += 1
        
        # 记录指标
        if self._monitoring:
            await self._monitoring.metrics.histogram_observe(
                "http_skill_execute_duration_seconds",
                duration_ms / 1000,
                {"skill_id": skill_id, "status": "success"}
            )
            await self._monitoring.metrics.counter_inc(
                "http_skill_execute_total",
                1,
                {"skill_id": skill_id, "status": "success"}
            )
        
        # 审计日志
        if self._monitoring and self._config.enable_audit:
            await self._monitoring.audit.log(
                action="skill.execute",
                user_id=user_id or "anonymous",
                resource_type="skill",
                resource_id=skill_id,
                success=True,
                details={
                    "tenant_id": tenant_id,
                    "duration_ms": duration_ms,
                    "task_id": task_id
                }
            )
        
        return HTTPResponse.success(
            response.model_dump(),
            request_id,
            trace_id,
            duration_ms
        )

    async def _handle_execution_failure(
        self,
        response: SkillResponse,
        request_id: str,
        trace_id: str,
        duration_ms: float,
        skill_id: str
    ) -> HTTPResponse:
        """Handle failed execution"""
        self._stats["failed_requests"] += 1
        
        # 记录错误指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "http_skill_execute_total",
                1,
                {"skill_id": skill_id, "status": "error"}
            )
        
        return HTTPResponse(
            status=self._error_code_to_http_status(response.error),
            data=response.model_dump(),
            request_id=request_id,
            trace_id=trace_id,
            duration_ms=duration_ms
        )

    async def execute_skill(
        self,
        request_data: dict,
        user_id: Optional[str] = None,
        client_ip: Optional[str] = None
    ) -> HTTPResponse:
        """
        执行技能

        POST /api/v1/skills/execute

        请求体：
        {
            "skill_id": "skill_name",
            "params": {...},
            "tenant_id": "public",
            "request_id": "req-xxx",
            "trace_id": "trace-xxx",
            "timeout": 60,
            "control": {...}
        }
        """
        start_time = time.time()
        request_id = request_data.get("request_id", str(uuid.uuid4()))
        trace_id = request_data.get("trace_id") or f"skill-{int(time.time() * 1000)}"
        skill_id = request_data.get("skill_id", "")
        tenant_id = request_data.get("tenant_id", "public")
        
        self._stats["total_requests"] += 1
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name=f"skill.execute.{skill_id}",
                trace_id=trace_id,
                tags={
                    "skill_id": skill_id,
                    "tenant_id": tenant_id,
                    "client_ip": client_ip or ""
                }
            )

        try:
            # 验证必要字段
            if not skill_id:
                return HTTPResponse.bad_request(
                    "skill_id is required",
                    request_id,
                    trace_id
                )

            # 权限检查
            perm_error = await self._check_skill_permission_wrapper(
                skill_id, user_id, request_id, trace_id, tenant_id
            )
            if perm_error:
                return perm_error

            # 构建和验证技能请求
            skill_request, validation_error = await self._build_and_validate_skill_request(
                request_data, request_id, trace_id, tenant_id, skill_id
            )
            if validation_error:
                return validation_error

            # 检查异步模式
            control = skill_request.control
            if control is not None and getattr(control, "async_mode", False):
                return await self.submit_async_skill(skill_request, trace_id)

            # 获取超时时间
            timeout = min(
                request_data.get("timeout", self._config.default_timeout),
                self._config.max_timeout
            )

            # 执行技能
            response, error_response = await self._execute_skill_sync(
                skill_request, timeout, request_id, trace_id
            )
            if error_response:
                return error_response

            duration_ms = (time.time() - start_time) * 1000

            if response.is_success:
                return await self._handle_execution_success(
                    response, request_id, trace_id, duration_ms, 
                    skill_id, tenant_id, user_id, skill_request.task_id
                )
            else:
                return await self._handle_execution_failure(
                    response, request_id, trace_id, duration_ms, skill_id
                )

        except Exception as e:  # pylint: disable=broad-exception-caught
            self._stats["failed_requests"] += 1
            duration_ms = (time.time() - start_time) * 1000
            
            logger.error("Error executing skill: %s", e, exc_info=True)
            
            # 记录错误指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "http_skill_execute_errors_total",
                    1,
                    {"skill_id": skill_id}
                )
            
            return HTTPResponse.internal_error(str(e), request_id, trace_id)
        
        finally:
            if span:
                span.finish()

    async def submit_async_skill(
        self,
        request: SkillRequest,
        trace_id: str = ""
    ) -> HTTPResponse:
        """提交异步技能执行"""
        self._stats["async_tasks_submitted"] += 1
        
        task_id = await self._executor.submit_async(request)
        
        # 审计日志
        if self._monitoring and self._config.enable_audit:
            await self._monitoring.audit.log(
                action="skill.async.submit",
                user_id="anonymous",
                resource_type="skill",
                resource_id=request.skill_id,
                success=True,
                details={
                    "task_id": task_id,
                    "tenant_id": request.tenant_id
                }
            )
        
        return HTTPResponse.accepted(
            {
                "task_id": task_id,
                "status": "pending",
                "skill_id": request.skill_id,
                "submitted_at": datetime.now().isoformat()
            },
            request.request_id,
            trace_id
        )

    async def get_async_task(
        self,
        task_id: str,
        user_id: Optional[str] = None
    ) -> HTTPResponse:
        """
        获取异步任务状态

        GET /api/v1/tasks/{task_id}
        """
        trace_id = f"task-get-{int(time.time() * 1000)}"
        
        # 权限检查
        if self._config.enable_rbac and user_id:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="task",
                action="read",
                resource_id=task_id
            )
            if not has_perm:
                return HTTPResponse.forbidden(
                    f"Permission denied for task: {task_id}",
                    trace_id=trace_id
                )
        
        task_info = await self._executor.get_async_task(task_id)

        if not task_info:
            return HTTPResponse.not_found(f"Task not found: {task_id}", trace_id=trace_id)

        return HTTPResponse.success(task_info.model_dump(), trace_id=trace_id)

    async def cancel_async_task(
        self,
        task_id: str,
        user_id: Optional[str] = None,
        reason: str = ""
    ) -> HTTPResponse:
        """
        取消异步任务

        DELETE /api/v1/tasks/{task_id}
        """
        trace_id = f"task-cancel-{int(time.time() * 1000)}"
        
        # 权限检查
        if self._config.enable_rbac and user_id:
            has_perm = await _check_permission(
                user_id=user_id,
                resource_type="task",
                action="delete",
                resource_id=task_id
            )
            if not has_perm:
                return HTTPResponse.forbidden(
                    f"Permission denied to cancel task: {task_id}",
                    trace_id=trace_id
                )
        
        success = await self._executor.cancel_async_task(task_id)

        # 审计日志
        if self._monitoring and self._config.enable_audit:
            await self._monitoring.audit.log(
                action="skill.async.cancel",
                user_id=user_id or "anonymous",
                resource_type="task",
                resource_id=task_id,
                success=success,
                details={"reason": reason}
            )

        if success:
            return HTTPResponse.success(
                {"cancelled": True, "task_id": task_id},
                trace_id=trace_id
            )
        else:
            return HTTPResponse.bad_request(
                f"Cannot cancel task: {task_id}",
                trace_id=trace_id
            )

    async def _check_batch_permissions(
        self, 
        requests_data: List[dict], 
        user_id: Optional[str], 
        batch_id: str, 
        trace_id: str
    ) -> Optional[HTTPResponse]:
        """批量检查权限"""
        if self._config.enable_rbac and user_id:
            skill_ids = list(set(req.get("skill_id", "") for req in requests_data))
            for skill_id in skill_ids:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="skill",
                    action="execute",
                    resource_id=skill_id
                )
                if not has_perm:
                    self._stats["permission_denied"] += 1
                    return HTTPResponse.forbidden(
                        f"Permission denied for skill: {skill_id}",
                        batch_id,
                        trace_id
                    )
        return None

    def _build_skill_requests(
        self, 
        requests_data: List[dict], 
        tenant_id: str
    ) -> List[SkillRequest]:
        """构建技能请求对象列表"""
        skill_requests = []
        for req_data in requests_data:
            if not req_data.get("skill_id"):
                continue
            skill_requests.append(SkillRequest(
                skill_id=req_data["skill_id"],
                task_id=req_data.get("task_id", str(uuid.uuid4())),
                tenant_id=tenant_id,
                request_id=req_data.get("request_id", str(uuid.uuid4())),
                params=req_data.get("params", {}),
                context=req_data.get("context"),
                control=req_data.get("control")
            ))
        return skill_requests

    async def _execute_parallel(
        self, 
        skill_requests: List[SkillRequest], 
        timeout: float, 
        tenant_id: str
    ) -> Tuple[List[SkillResponse], int, int]:
        """并行执行"""
        async def execute_with_limit(req: SkillRequest) -> SkillResponse:
            async with self._request_semaphore:
                return await self._executor.execute(req)
        
        tasks = [execute_with_limit(req) for req in skill_requests]
        results = await asyncio.wait_for(
            asyncio.gather(*tasks, return_exceptions=True),
            timeout=timeout
        )

        responses = []
        success_count = 0
        fail_count = 0

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                fail_count += 1
                req = skill_requests[i]
                error_response = SkillResponse(
                    skill_id=req.skill_id,
                    task_id=req.task_id,
                    tenant_id=tenant_id,
                    request_id=req.request_id,
                    status="fail",
                    error=SkillErrorInfo.sys_error(str(result))
                )
                responses.append(error_response)
            else:
                responses.append(result)
                if result.is_success:
                    success_count += 1
                else:
                    fail_count += 1
        
        return responses, success_count, fail_count

    async def _execute_sequential(
        self, 
        skill_requests: List[SkillRequest], 
        timeout: float, 
        fail_fast: bool
    ) -> Tuple[List[SkillResponse], int, int]:
        """顺序执行"""
        responses = []
        success_count = 0
        fail_count = 0
        deadline = time.time() + timeout

        for req in skill_requests:
            if time.time() > deadline:
                self._stats["timeouts"] += 1
                break
            
            try:
                remaining_time = deadline - time.time()
                if remaining_time <= 0:
                    break
                    
                async with self._request_semaphore:
                    # Double check time after acquiring semaphore
                    if time.time() > deadline:
                        break
                        
                    response = await asyncio.wait_for(
                        self._executor.execute(req),
                        timeout=remaining_time
                    )
                
                    responses.append(response)
                    if response.is_success:
                        success_count += 1
                    else:
                        fail_count += 1
                        if fail_fast:
                            break

            except asyncio.TimeoutError:
                self._stats["timeouts"] += 1
                fail_count += 1
                error_response = SkillResponse(
                    skill_id=req.skill_id,
                    task_id=req.task_id,
                    tenant_id=req.tenant_id,
                    request_id=req.request_id,
                    status="fail",
                    error=SkillErrorInfo.sys_error("Execution timed out")
                )
                responses.append(error_response)
                if fail_fast:
                    break

            except Exception as e:
                fail_count += 1
                error_response = SkillResponse(
                    skill_id=req.skill_id,
                    task_id=req.task_id,
                    tenant_id=req.tenant_id,
                    request_id=req.request_id,
                    status="fail",
                    error=SkillErrorInfo.sys_error(str(e))
                )
                responses.append(error_response)
                if fail_fast:
                    break

        return responses, success_count, fail_count

    async def batch_execute(
        self,
        request_data: dict,
        user_id: Optional[str] = None,
        client_ip: Optional[str] = None
    ) -> HTTPResponse:
        """
        批量执行技能

        POST /api/v1/skills/batch

        请求体：
        {
            "batch_id": "batch-xxx",
            "tenant_id": "public",
            "requests": [...],
            "parallel": true,
            "fail_fast": false,
            "timeout": 120
        }
        """
        start_time = time.time()
        batch_id = request_data.get("batch_id", str(uuid.uuid4()))
        trace_id = request_data.get("trace_id") or f"batch-{int(time.time() * 1000)}"
        
        self._stats["total_batch_requests"] += 1
        
        # 开始追踪
        span = None
        if self._monitoring and self._config.enable_tracing:
            span = self._monitoring.tracer.start_trace(
                operation_name="skill.batch_execute",
                trace_id=trace_id,
                tags={
                    "batch_id": batch_id,
                    "client_ip": client_ip or ""
                }
            )

        try:
            # 验证请求
            requests_data = request_data.get("requests", [])
            if not requests_data:
                return HTTPResponse.bad_request("requests is required", batch_id, trace_id)
            
            # 检查批量大小限制
            if len(requests_data) > self._config.max_batch_size:
                return HTTPResponse.bad_request(
                    f"Batch size {len(requests_data)} exceeds limit {self._config.max_batch_size}",
                    batch_id,
                    trace_id
                )

            tenant_id = request_data.get("tenant_id", "public")
            parallel = request_data.get("parallel", True)
            fail_fast = request_data.get("fail_fast", False)
            timeout = min(
                request_data.get("timeout", self._config.default_timeout * 2),
                self._config.max_timeout
            )

            # 权限检查（批量检查所有技能）
            perm_error = await self._check_batch_permissions(requests_data, user_id, batch_id, trace_id)
            if perm_error:
                return perm_error

            # 构建请求
            skill_requests = self._build_skill_requests(requests_data, tenant_id)

            if not skill_requests:
                return HTTPResponse.bad_request(
                    "No valid skill requests found",
                    batch_id,
                    trace_id
                )

            # 执行
            # 带超时执行
            try:
                if parallel:
                    responses, success_count, fail_count = await self._execute_parallel(skill_requests, timeout, tenant_id)
                else:
                    responses, success_count, fail_count = await self._execute_sequential(skill_requests, timeout, fail_fast)
                                
            except asyncio.TimeoutError:
                self._stats["timeouts"] += 1
                return HTTPResponse.timeout(
                    f"Batch execution timed out after {timeout}s",
                    batch_id,
                    trace_id
                )

            # 构建响应
            total_time = time.time() - start_time

            batch_response = BatchSkillResponse(
                batch_id=batch_id,
                tenant_id=tenant_id,
                total_count=len(skill_requests),
                success_count=success_count,
                fail_count=fail_count,
                responses=responses,
                total_time=total_time
            )

            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "http_batch_execute_duration_seconds",
                    total_time,
                    {"tenant_id": tenant_id, "parallel": str(parallel)}
                )
                await self._monitoring.metrics.counter_inc(
                    "http_batch_execute_total",
                    1,
                    {"tenant_id": tenant_id, "success": str(fail_count == 0)}
                )
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                await self._monitoring.audit.log(
                    action="skill.batch_execute",
                    user_id=user_id or "anonymous",
                    resource_type="skill",
                    resource_id=batch_id,
                    success=fail_count == 0,
                    details={
                        "tenant_id": tenant_id,
                        "total_count": len(skill_requests),
                        "success_count": success_count,
                        "fail_count": fail_count,
                        "total_time": total_time,
                        "parallel": parallel
                    }
                )
            
            return HTTPResponse.success(
                batch_response.model_dump(),
                batch_id,
                trace_id,
                total_time * 1000
            )

        except Exception as e:
            logger.error("Batch execution failed: %s", e, exc_info=True)
            self._stats["errors"] += 1
            if self._monitoring and span:
                span.finish(status="error", error=str(e))
                
            return HTTPResponse.internal_error(str(e), batch_id, trace_id)
        
        finally:
            if span:
                span.finish()

    async def list_skills(
        self,
        params: dict,
        user_id: Optional[str] = None
    ) -> HTTPResponse:
        """
        列出技能

        GET /api/v1/skills
        """
        trace_id = f"skills-list-{int(time.time() * 1000)}"
        
        try:
            tenant_id = params.get("tenant_id", "public")
            category = params.get("category")
            tags = params.get("tags")
            page = int(params.get("page", 1))
            page_size = min(int(params.get("page_size", 50)), 100)

            if tags and isinstance(tags, str):
                tags = tags.split(",")

            skills = await self._registry.list_skills(
                tenant_id=tenant_id,
                category=category,
                tags=tags
            )

            # 权限过滤
            if self._config.enable_rbac and user_id:
                filtered_skills = []
                for skill in skills:
                    has_perm = await _check_permission(
                        user_id=user_id,
                        resource_type="skill",
                        action="read",
                        resource_id=skill.skill_id
                    )
                    if has_perm:
                        filtered_skills.append(skill)
                skills = filtered_skills
            
            # 分页
            total = len(skills)
            start_idx = (page - 1) * page_size
            end_idx = start_idx + page_size
            paginated_skills = skills[start_idx:end_idx]

            return HTTPResponse.success(
                {
                    "skills": [s.to_dict() for s in paginated_skills],
                    "total": total,
                    "page": page,
                    "page_size": page_size,
                    "total_pages": (total + page_size - 1) // page_size,
                    "has_more": end_idx < total
                },
                trace_id=trace_id
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error listing skills: %s", e, exc_info=True)
            return HTTPResponse.internal_error(str(e), trace_id=trace_id)

    async def get_skill(
        self,
        skill_id: str,
        tenant_id: str = "public",
        user_id: Optional[str] = None
    ) -> HTTPResponse:
        """
        获取技能详情

        GET /api/v1/skills/{skill_id}
        """
        trace_id = f"skill-get-{int(time.time() * 1000)}"
        
        try:
            # 权限检查
            if self._config.enable_rbac and user_id:
                has_perm = await _check_permission(
                    user_id=user_id,
                    resource_type="skill",
                    action="read",
                    resource_id=skill_id
                )
                if not has_perm:
                    return HTTPResponse.forbidden(
                        f"Permission denied for skill: {skill_id}",
                        trace_id=trace_id
                    )
            
            metadata = await self._registry.get_metadata(skill_id, tenant_id)

            if not metadata:
                return HTTPResponse.not_found(
                    f"Skill not found: {skill_id}",
                    trace_id=trace_id
                )

            stats = await self._registry.get_skill_stats(skill_id, tenant_id)

            return HTTPResponse.success(
                {
                "skill": metadata.to_dict(),
                "stats": stats
                },
                trace_id=trace_id
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error getting skill: %s", e, exc_info=True)
            return HTTPResponse.internal_error(str(e), trace_id=trace_id)
    
    def get_stats(self) -> dict:
        """获取处理器统计信息"""
        return dict(self._stats)

    async def get_health(self, detailed: bool = False) -> HTTPResponse:
        """
        健康检查

        GET /api/v1/health
        """
        trace_id = f"health-{int(time.time() * 1000)}"
        
        try:
            runtime_status = await self._runtime.get_status()
            health_state = runtime_status.get("health", {}).get("state", "unknown")
            
            # 基础健康数据
            health_data = {
                "status": health_state,
                "timestamp": datetime.now().isoformat()
            }
            
            # 详细信息
            if detailed:
                health_data["details"] = {
                    "runtime": runtime_status,
                    "handler_stats": self.get_stats()
                }
                
                # 添加监控状态
                if self._monitoring:
                    monitoring_status = await self._monitoring.get_status()
                    health_data["details"]["monitoring"] = monitoring_status

            http_status = 200 if health_state == "healthy" else 503

            return HTTPResponse(
                status=http_status,
                data=health_data,
                trace_id=trace_id
            )

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error getting health: %s", e, exc_info=True)
            return HTTPResponse.service_unavailable(
                f"Health check failed: {str(e)}",
                trace_id=trace_id
            )

    async def get_ready(self) -> HTTPResponse:
        """
        就绪检查

        GET /api/v1/ready
        """
        trace_id = f"ready-{int(time.time() * 1000)}"
        
        try:
            # 检查关键组件是否就绪
            checks = {
                "executor": False,
                "registry": False,
                "runtime": False
            }
            
            # 检查执行器
            try:
                executor_stats = self._executor.get_stats()
                checks["executor"] = executor_stats is not None
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            
            # 检查注册表
            try:
                skills = await self._registry.list_skills(tenant_id="public")
                checks["registry"] = skills is not None
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            
            # 检查运行时
            try:
                status = await self._runtime.get_status()
                checks["runtime"] = status.get("running", False)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
            
            all_ready = all(checks.values())
            http_status = 200 if all_ready else 503
            
            return HTTPResponse(
                status=http_status,
                data={
                    "ready": all_ready,
                    "checks": checks,
                    "timestamp": datetime.now().isoformat()
                },
                trace_id=trace_id
            )
            
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error getting ready status: %s", e, exc_info=True)
            return HTTPResponse.service_unavailable(
                f"Ready check failed: {str(e)}",
                trace_id=trace_id
            )

    async def get_metrics(self, format_type: str = "json") -> HTTPResponse:
        """
        获取指标

        GET /api/v1/metrics
        
        Args:
            format_type: 输出格式 (json/prometheus)
        """
        trace_id = f"metrics-{int(time.time() * 1000)}"
        
        try:
            executor_stats = self._executor.get_stats()
            registry_stats = await self._registry.get_registry_stats()
            runtime_status = await self._runtime.get_status()
            handler_stats = self.get_stats()

            metrics_data = {
                "executor": executor_stats,
                "registry": registry_stats,
                "runtime": runtime_status,
                "handler": handler_stats,
                "timestamp": datetime.now().isoformat(),
                "format": format_type
            }
            
            # 添加监控指标
            if self._monitoring:
                monitoring_stats = self._monitoring.metrics.get_stats()
                metrics_data["monitoring"] = monitoring_stats

            return HTTPResponse.success(metrics_data, trace_id=trace_id)

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error getting metrics: %s", e, exc_info=True)
            return HTTPResponse.internal_error(str(e), trace_id=trace_id)

    def _error_code_to_http_status(self, error: Optional[SkillErrorInfo]) -> int:
        """错误码转HTTP状态码"""
        if error is None:
            return 500

        status_map = {
            ErrorCode.PARAM_ERROR: 400,
            ErrorCode.RES_ERROR: 404,
            ErrorCode.TIMEOUT: 504,
            ErrorCode.BIZ_ERROR: 422,
            ErrorCode.SYS_ERROR: 500,
            ErrorCode.LIMIT_ERROR: 429,
        }
        return status_map.get(error.code, 500)


# ========== 中间件 ==========

class RequestLogger:
    """请求日志中间件"""

    def __init__(self):
        self._request_count = 0

    async def __call__(
        self,
        request_id: str,
        method: str,
        path: str,
        handler: Callable
    ) -> HTTPResponse:
        """处理请求"""
        self._request_count += 1
        start_time = time.time()

        logger.info("[%s] %s %s - Start", request_id, method, path)

        try:
            response = await handler()
            duration = time.time() - start_time
            logger.info(
                "[%s] %s %s - %d (%.3fs)",
                request_id, method, path, response.status, duration
            )
            return response

        except Exception as e:
            duration = time.time() - start_time
            logger.error(
                "[%s] %s %s - Error: %s (%.3fs)",
                request_id, method, path, e, duration
            )
            raise


class TenantValidator:
    """租户验证中间件"""

    def __init__(self, allowed_tenants: Optional[set[str]] = None):
        self._allowed_tenants = allowed_tenants or {"public"}

    def validate(self, tenant_id: str) -> tuple[bool, Optional[str]]:
        """验证租户"""
        if not tenant_id:
            return False, "tenant_id is required"

        if self._allowed_tenants and tenant_id not in self._allowed_tenants:
            return False, f"Tenant not allowed: {tenant_id}"

        return True, None

    def add_tenant(self, tenant_id: str):
        """添加租户"""
        self._allowed_tenants.add(tenant_id)

    def remove_tenant(self, tenant_id: str):
        """移除租户"""
        self._allowed_tenants.discard(tenant_id)


class SignatureValidator:
    """签名验证中间件"""

    def __init__(self, secrets: Optional[dict[str, str]] = None):
        """
        初始化

        Args:
            secrets: 租户ID -> 密钥 映射
        """
        self._secrets = secrets or {}

    def validate(
        self,
        tenant_id: str,
        signature: str,
        timestamp: str,
        body: str
    ) -> tuple[bool, Optional[str]]:
        """验证签名"""
        import hashlib
        import hmac

        if tenant_id not in self._secrets:
            return False, "Unknown tenant"

        secret = self._secrets[tenant_id]

        # 计算预期签名
        message = f"{timestamp}:{body}"
        expected = hmac.new(
            secret.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()

        if not hmac.compare_digest(signature, expected):
            return False, "Invalid signature"

        # 检查时间戳（防止重放攻击）
        try:
            ts = int(timestamp)
            now = int(time.time())
            if abs(now - ts) > 300:  # 5分钟
                return False, "Timestamp expired"
        except ValueError:
            return False, "Invalid timestamp"

        return True, None

    def add_secret(self, tenant_id: str, secret: str):
        """添加密钥"""
        self._secrets[tenant_id] = secret


# ========== 简易HTTP服务器 ==========

class SimpleHTTPServer:
    """
    简易HTTP服务器

    用于独立部署Agent Skills服务
    生产环境建议使用aiohttp或FastAPI
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8080,
        api_handler: Optional[SkillAPIHandler] = None
    ):
        self._host = host
        self._port = port
        self._api_handler = api_handler or SkillAPIHandler()
        self._request_logger = RequestLogger()
        self._server: Optional[asyncio.Server] = None
        self._running = False

        # 路由表
        self._routes: dict[str, dict[str, Callable]] = {
            "GET": {},
            "POST": {},
            "DELETE": {}
        }
        self._setup_routes()

    def _setup_routes(self):
        """设置路由"""
        # 健康检查
        self._routes["GET"]["/api/v1/health"] = self._handle_health

        # 指标
        self._routes["GET"]["/api/v1/metrics"] = self._handle_metrics

        # 技能管理
        self._routes["GET"]["/api/v1/skills"] = self._handle_list_skills
        self._routes["POST"]["/api/v1/skills/execute"] = self._handle_execute
        self._routes["POST"]["/api/v1/skills/batch"] = self._handle_batch

        # 异步任务
        self._routes["GET"]["/api/v1/tasks"] = self._handle_get_task
        self._routes["DELETE"]["/api/v1/tasks"] = self._handle_cancel_task

    async def start(self):
        """启动服务器"""
        if self._running:
            return

        self._running = True
        self._server = await asyncio.start_server(
            self._handle_connection,
            self._host,
            self._port
        )

        logger.info("HTTP server started on %s:%d", self._host, self._port)

    async def stop(self):
        """停止服务器"""
        if not self._running:
            return

        self._running = False
        if self._server:
            self._server.close()
            await self._server.wait_closed()

        logger.info("HTTP server stopped")

    async def _handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter
    ):
        """处理连接"""
        try:
            # 读取请求
            request_line = await reader.readline()
            if not request_line:
                return

            request_line_str = request_line.decode().strip()
            parts = request_line_str.split(" ")
            if len(parts) < 2:
                return

            method = parts[0]
            path = parts[1].split("?")[0]
            query_string = parts[1].split("?")[1] if "?" in parts[1] else ""

            # 读取头部
            headers: dict[str, str] = {}
            while True:
                header_line = await reader.readline()
                if header_line == b"\r\n" or not header_line:
                    break
                header_str = header_line.decode().strip()
                if ":" in header_str:
                    key, value = header_str.split(":", 1)
                    headers[key.strip().lower()] = value.strip()

            # 读取请求体
            content_length = int(headers.get("content-length", 0))
            body = b""
            if content_length > 0:
                body = await reader.read(content_length)

            # 处理请求
            request_id = headers.get("x-request-id", str(uuid.uuid4()))
            response = await self._route_request(
                method, path, query_string, headers, body, request_id
            )

            # 发送响应
            response_body = json.dumps(response.to_dict(), ensure_ascii=False)
            response_bytes = response_body.encode()

            http_response = (
                f"HTTP/1.1 {response.status} OK\r\n"
                f"Content-Type: application/json; charset=utf-8\r\n"
                f"Content-Length: {len(response_bytes)}\r\n"
                f"X-Request-ID: {request_id}\r\n"
                f"\r\n"
            )

            writer.write(http_response.encode())
            writer.write(response_bytes)
            await writer.drain()

        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Error handling connection: %s", e)

        finally:
            writer.close()
            await writer.wait_closed()

    async def _route_request(
        self,
        method: str,
        path: str,
        query_string: str,
        headers: dict,
        body: bytes,
        request_id: str
    ) -> HTTPResponse:
        """路由请求"""
        # 解析查询参数
        params = {}
        if query_string:
            for param in query_string.split("&"):
                if "=" in param:
                    key, value = param.split("=", 1)
                    params[key] = value

        # 解析请求体
        body_data = {}
        if body:
            try:
                body_data = json.loads(body.decode())
            except json.JSONDecodeError:
                return HTTPResponse.bad_request("Invalid JSON body", request_id)

        # 查找处理器
        handler = None
        route_params = {}

        if method in self._routes:
            # 精确匹配
            if path in self._routes[method]:
                handler = self._routes[method][path]
            else:
                # 路径参数匹配
                for route_path, route_handler in self._routes[method].items():
                    if self._match_path(route_path, path, route_params):
                        handler = route_handler
                        break

        if not handler:
            return HTTPResponse.not_found(f"Route not found: {method} {path}", request_id)

        # 合并参数
        all_params = {**params, **route_params, **body_data}

        # 执行处理器
        async def _handler():
            return await handler(all_params, headers, request_id)

        return await self._request_logger(request_id, method, path, _handler)

    def _match_path(
        self,
        route_path: str,
        request_path: str,
        params: dict
    ) -> bool:
        """匹配路径"""
        route_parts = route_path.split("/")
        request_parts = request_path.split("/")

        if len(route_parts) != len(request_parts):
            return False

        for route_part, request_part in zip(route_parts, request_parts):
            if route_part.startswith("{") and route_part.endswith("}"):
                param_name = route_part[1:-1]
                params[param_name] = request_part
            elif route_part != request_part:
                return False

        return True

    # ========== 处理器实现 ==========

    async def _handle_health(
        self,
        params: dict,  # pylint: disable=unused-argument
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """健康检查"""
        return await self._api_handler.get_health()

    async def _handle_metrics(
        self,
        params: dict,  # pylint: disable=unused-argument
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """获取指标"""
        return await self._api_handler.get_metrics()

    async def _handle_list_skills(
        self,
        params: dict,
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """列出技能"""
        return await self._api_handler.list_skills(params)

    async def _handle_execute(
        self,
        params: dict,
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """执行技能"""
        return await self._api_handler.execute_skill(params)

    async def _handle_batch(
        self,
        params: dict,
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """批量执行"""
        return await self._api_handler.batch_execute(params)

    async def _handle_get_task(
        self,
        params: dict,
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """获取异步任务"""
        task_id = params.get("task_id")
        if not task_id:
            return HTTPResponse.bad_request("task_id is required")
        return await self._api_handler.get_async_task(task_id)

    async def _handle_cancel_task(
        self,
        params: dict,
        headers: dict,  # pylint: disable=unused-argument
        request_id: str  # pylint: disable=unused-argument
    ) -> HTTPResponse:
        """取消异步任务"""
        task_id = params.get("task_id")
        if not task_id:
            return HTTPResponse.bad_request("task_id is required")
        return await self._api_handler.cancel_async_task(task_id)


# ========== Aiohttp 服务器 ==========

@dataclass
class AiohttpServerConfig:
    """Aiohttp 服务器配置"""
    host: str = "localhost"
    port: int = 8080
    
    # 功能开关
    enable_auth: bool = False
    enable_rate_limit: bool = False
    enable_cors: bool = True
    enable_monitoring: bool = True
    enable_websocket: bool = True
    
    # 安全
    api_key: Optional[str] = None
    jwt_secret: Optional[str] = None
    allowed_origins: List[str] = field(default_factory=lambda: ["*"])
    
    # 性能
    max_request_size: int = 10 * 1024 * 1024  # 10MB
    request_timeout: float = 60.0
    
    # 限流
    global_rate_limit: float = 100.0
    tenant_rate_limit: float = 50.0


class AiohttpServer:
    """
    基于 aiohttp 的 HTTP 服务器

    提供更完整的 HTTP 功能：
    - RESTful API
    - 中间件支持
    - WebSocket 支持
    - 静态文件服务
    
    生产级特性：
    - 网关集成
    - 监控和追踪
    - 认证和授权
    - 限流和熔断
    - CORS 支持
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8080,
        mcp_server: Any = None,
        gateway: Any = None,
        enable_auth: bool = False,
        enable_rate_limit: bool = False,
        api_key: Optional[str] = None,
        config: Optional[AiohttpServerConfig] = None
    ):
        # 使用配置对象或单独参数
        if config:
            self._config = config
        else:
            self._config = AiohttpServerConfig(
                host=host,
                port=port,
                enable_auth=enable_auth,
                enable_rate_limit=enable_rate_limit,
                api_key=api_key
            )
        
        self._host = self._config.host
        self._port = self._config.port
        self._mcp_server = mcp_server
        self._gateway = gateway
        self._enable_auth = self._config.enable_auth
        self._enable_rate_limit = self._config.enable_rate_limit
        self._api_key = self._config.api_key
        self._app = None
        self._runner = None
        self._site = None
        
        # 监控
        self._monitoring = _get_monitoring()
        
        # 统计
        self._stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "websocket_connections": 0,
            "start_time": None
        }
        
        # API 处理器
        self._api_handler: Optional[SkillAPIHandler] = None
        
        # WebSocket 连接管理
        self._ws_connections: Dict[str, Any] = {}

    async def setup(self):
        """设置服务器"""
        try:
            from aiohttp import web
        except ImportError as e:
            raise ImportError(
                "aiohttp is required for HTTP mode. Install with: pip install aiohttp"
            ) from e

        self._app = web.Application(
            client_max_size=self._config.max_request_size
        )
        
        # 初始化 API 处理器
        self._api_handler = SkillAPIHandler(
            config=HTTPServerConfig(
                enable_monitoring=self._config.enable_monitoring,
                enable_rbac=self._config.enable_auth
            )
        )

        # 设置中间件
        await self._setup_middleware()

        # 设置路由
        self._setup_routes()
        
        self._stats["start_time"] = datetime.now()

        logger.info("Aiohttp server configured on %s:%d", self._host, self._port)

    async def _setup_middleware(self):
        """设置中间件"""
        from aiohttp import web
        
        # 添加 aiohttp 中间件
        @web.middleware
        async def request_tracking_middleware(request, handler):
            """请求追踪中间件"""
            request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
            trace_id = request.headers.get("X-Trace-ID", f"http-{int(time.time() * 1000)}")
            start_time = time.time()
            
            self._stats["total_requests"] += 1
            
            # 开始追踪
            span = None
            if self._monitoring and self._config.enable_monitoring:
                span = self._monitoring.tracer.start_trace(
                    operation_name=f"http.{request.method}.{request.path}",
                    trace_id=trace_id,
                    tags={
                        "method": request.method,
                        "path": request.path,
                        "client_ip": request.remote or ""
                    }
                )
            
            try:
                # 存储到请求中
                request["request_id"] = request_id
                request["trace_id"] = trace_id
                request["start_time"] = start_time
                
                response = await handler(request)
                
                self._stats["successful_requests"] += 1
                
                # 添加响应头
                response.headers["X-Request-ID"] = request_id
                response.headers["X-Trace-ID"] = trace_id
                response.headers["X-Response-Time"] = f"{(time.time() - start_time) * 1000:.2f}ms"
                
                return response
                
            except web.HTTPException:
                self._stats["failed_requests"] += 1
                raise
            except Exception as e:
                self._stats["failed_requests"] += 1
                logger.error("Request error: %s", e, exc_info=True)
                return web.json_response(
                    {"error": str(e), "trace_id": trace_id},
                    status=500
                )
            finally:
                if span:
                    duration_ms = (time.time() - start_time) * 1000
                    span.add_tag("duration_ms", str(duration_ms))
                    span.finish()
                
                # 记录指标
                if self._monitoring and self._config.enable_monitoring:
                    await self._monitoring.metrics.histogram_observe(
                        "http_request_duration_seconds",
                        (time.time() - start_time),
                        {"method": request.method, "path": request.path}
                    )
        
        self._app.middlewares.append(request_tracking_middleware)
        
        # CORS 中间件
        if self._config.enable_cors:
            @web.middleware
            async def cors_middleware(request, handler):
                """CORS 中间件"""
                if request.method == "OPTIONS":
                    response = web.Response()
                else:
                    response = await handler(request)
                
                origin = request.headers.get("Origin", "*")
                if self._config.allowed_origins != ["*"]:
                    if origin not in self._config.allowed_origins:
                        origin = self._config.allowed_origins[0] if self._config.allowed_origins else ""
                
                response.headers["Access-Control-Allow-Origin"] = origin
                response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
                response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization, X-API-Key, X-Request-ID, X-Trace-ID"
                response.headers["Access-Control-Max-Age"] = "3600"
                
                return response
            
            self._app.middlewares.append(cors_middleware)
        
        # 网关中间件
        if self._gateway is not None:
            # 配置认证
            if self._enable_auth:
                try:
                    from mcp.gateway import APIKeyAuthProvider, AuthMiddleware
                    auth_provider = APIKeyAuthProvider()
                    if self._api_key:
                        auth_provider.register_api_key(
                            self._api_key,
                            tenant_id="default",
                            roles=["admin"]
                        )
                    self._gateway.use(AuthMiddleware(auth_provider))
                except ImportError:
                    logger.warning("Gateway auth modules not available")

            # 配置限流
            if self._enable_rate_limit:
                try:
                    from mcp.gateway import (
                        RateLimitMiddleware, MultiLevelRateLimiter, RateLimitConfig
                    )
                    rate_limiter = MultiLevelRateLimiter()
                    rate_limiter.set_global_limit(
                        RateLimitConfig(requests_per_second=self._config.global_rate_limit)
                    )
                    self._gateway.use(RateLimitMiddleware(rate_limiter))
                except ImportError:
                    logger.warning("Gateway rate limit modules not available")

            # 添加日志中间件
            try:
                from mcp.gateway import LoggingMiddleware
                self._gateway.use(LoggingMiddleware())
            except ImportError:
                pass

    def _setup_routes(self):
        """设置路由"""
        # MCP 端点
        self._app.router.add_post("/mcp", self._handle_mcp)
        self._app.router.add_options("/mcp", self._handle_options)

        # 健康与监控端点
        self._app.router.add_get("/health", self._handle_health)
        self._app.router.add_get("/ready", self._handle_ready)
        self._app.router.add_get("/metrics", self._handle_metrics)
        self._app.router.add_get("/stats", self._handle_stats)

        # 技能端点
        self._app.router.add_get("/skills", self._handle_skills)
        self._app.router.add_get("/skills/{skill_id}", self._handle_get_skill)
        self._app.router.add_post("/skills/execute", self._handle_execute_skill)
        self._app.router.add_post("/skills/batch", self._handle_batch_execute)
        
        # 异步任务端点
        self._app.router.add_get("/tasks/{task_id}", self._handle_get_task)
        self._app.router.add_delete("/tasks/{task_id}", self._handle_cancel_task)
        
        # WebSocket 端点
        if self._config.enable_websocket:
            self._app.router.add_get("/ws", self._handle_websocket)

    async def _handle_options(self, request):  # pylint: disable=unused-argument
        """处理 OPTIONS 请求（CORS 预检）"""
        from aiohttp import web
        return web.Response()

    async def _handle_mcp(self, request):
        """处理 MCP 请求"""
        from aiohttp import web
        
        trace_id = request.get("trace_id", "")

        try:
            data = await request.json()
            if self._mcp_server:
                # 添加追踪信息
                if trace_id:
                    data["trace_id"] = trace_id
                
                response = await self._mcp_server.handle_request(data)
                return web.json_response(response)
            return web.json_response(
                {"error": "MCP server not configured", "trace_id": trace_id},
                status=500
            )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("MCP request error: %s", e, exc_info=True)
            return web.json_response(
                {"error": str(e), "trace_id": trace_id},
                status=500
            )

    async def _handle_health(self, request):
        """健康检查"""
        from aiohttp import web
        
        detailed = request.query.get("detailed", "false").lower() == "true"
        
        if self._api_handler:
            response = await self._api_handler.get_health(detailed)
            return web.json_response(response.to_dict(), status=response.status)
        
        # 回退到基础健康检查
        try:
            if self._monitoring:
                health = await self._monitoring.get_status()
                return web.json_response(health)
            return web.json_response({"status": "healthy"})
        except Exception as e:  # pylint: disable=broad-exception-caught
            return web.json_response({"status": "unhealthy", "error": str(e)}, status=503)

    async def _handle_ready(self, request):  # pylint: disable=unused-argument
        """就绪检查"""
        from aiohttp import web
        
        if self._api_handler:
            response = await self._api_handler.get_ready()
            return web.json_response(response.to_dict(), status=response.status)
        
        return web.json_response({"ready": True})

    async def _handle_metrics(self, request):
        """获取指标"""
        from aiohttp import web
        
        format_type = request.query.get("format", "json")
        
        if format_type == "prometheus" and self._monitoring:
            try:
                metrics = await self._monitoring.metrics.export_prometheus()
                return web.Response(text=metrics, content_type="text/plain")
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Error exporting prometheus metrics: %s", e)
        
        if self._api_handler:
            response = await self._api_handler.get_metrics(format_type)
            return web.json_response(response.to_dict())
        
        return web.json_response({"error": "Metrics not available"}, status=500)

    async def _handle_stats(self, request):  # pylint: disable=unused-argument
        """获取服务器统计"""
        from aiohttp import web
        
        stats = dict(self._stats)
        if stats["start_time"]:
            stats["uptime_seconds"] = (datetime.now() - stats["start_time"]).total_seconds()
            stats["start_time"] = stats["start_time"].isoformat()
        
        if self._api_handler:
            stats["handler"] = self._api_handler.get_stats()
        
        return web.json_response(stats)

    async def _handle_skills(self, request):
        """列出技能"""
        from aiohttp import web
        
        params = dict(request.query)
        user_id = request.headers.get("X-User-ID")
        
        if self._api_handler:
            response = await self._api_handler.list_skills(params, user_id)
            return web.json_response(response.to_dict())

        # 回退到基础实现
        registry = get_skill_registry()
        skills = await registry.list_skills()
        return web.json_response({
            "skills": [s.to_dict() for s in skills],
            "count": len(skills)
        })

    async def _handle_get_skill(self, request):
        """获取技能详情"""
        from aiohttp import web
        
        skill_id = request.match_info.get("skill_id")
        tenant_id = request.query.get("tenant_id", "public")
        user_id = request.headers.get("X-User-ID")
        
        if self._api_handler:
            response = await self._api_handler.get_skill(skill_id, tenant_id, user_id)
            return web.json_response(response.to_dict(), status=response.status)
        
        return web.json_response({"error": "Not implemented"}, status=501)

    async def _handle_execute_skill(self, request):
        """执行技能"""
        from aiohttp import web
        
        try:
            data = await request.json()
        except Exception:  # pylint: disable=broad-exception-caught
            return web.json_response(
                {"error": "Invalid JSON body"},
                status=400
            )
        
        # 添加追踪信息
        data["trace_id"] = request.get("trace_id", "")
        user_id = request.headers.get("X-User-ID")
        client_ip = request.remote
        
        if self._api_handler:
            response = await self._api_handler.execute_skill(data, user_id, client_ip)
            return web.json_response(response.to_dict(), status=response.status)

        # 回退到基础实现
        registry = get_skill_registry()
        skill_id = data.get("skill_id")
        params = data.get("params", {})

        result = await registry.execute(skill_id, params)
        return web.json_response(
            result.to_dict() if hasattr(result, 'to_dict') else result
        )

    async def _handle_batch_execute(self, request):
        """批量执行技能"""
        from aiohttp import web
        
        try:
            data = await request.json()
        except Exception:  # pylint: disable=broad-exception-caught
            return web.json_response(
                {"error": "Invalid JSON body"},
                status=400
            )
        
        data["trace_id"] = request.get("trace_id", "")
        user_id = request.headers.get("X-User-ID")
        client_ip = request.remote
        
        if self._api_handler:
            response = await self._api_handler.batch_execute(data, user_id, client_ip)
            return web.json_response(response.to_dict(), status=response.status)
        
        return web.json_response({"error": "Batch execution not available"}, status=501)

    async def _handle_get_task(self, request):
        """获取异步任务状态"""
        from aiohttp import web
        
        task_id = request.match_info.get("task_id")
        user_id = request.headers.get("X-User-ID")
        
        if self._api_handler:
            response = await self._api_handler.get_async_task(task_id, user_id)
            return web.json_response(response.to_dict(), status=response.status)
        
        return web.json_response({"error": "Task management not available"}, status=501)

    async def _handle_cancel_task(self, request):
        """取消异步任务"""
        from aiohttp import web
        
        task_id = request.match_info.get("task_id")
        user_id = request.headers.get("X-User-ID")
        reason = request.query.get("reason", "")
        
        if self._api_handler:
            response = await self._api_handler.cancel_async_task(task_id, user_id, reason)
            return web.json_response(response.to_dict(), status=response.status)
        
        return web.json_response({"error": "Task management not available"}, status=501)

    async def _handle_websocket(self, request):
        """处理 WebSocket 连接"""
        from aiohttp import web, WSMsgType
        
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        
        connection_id = str(uuid.uuid4())
        self._ws_connections[connection_id] = ws
        self._stats["websocket_connections"] += 1
        
        logger.info("WebSocket connection established: %s", connection_id)
        
        try:
            # 发送连接确认
            await ws.send_json({
                "type": "connected",
                "connection_id": connection_id,
                "timestamp": datetime.now().isoformat()
            })
            
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                        await self._handle_ws_message(ws, connection_id, data)
                    except json.JSONDecodeError:
                        await ws.send_json({
                            "type": "error",
                            "message": "Invalid JSON"
                        })
                elif msg.type == WSMsgType.ERROR:
                    logger.error("WebSocket error: %s", ws.exception())
                    break
        finally:
            del self._ws_connections[connection_id]
            self._stats["websocket_connections"] -= 1
            logger.info("WebSocket connection closed: %s", connection_id)
        
        return ws

    async def _handle_ws_message(self, ws, connection_id: str, data: dict):
        """处理 WebSocket 消息"""
        msg_type = data.get("type", "")
        
        if msg_type == "ping":
            await ws.send_json({
                "type": "pong",
                "timestamp": datetime.now().isoformat()
            })
        
        elif msg_type == "subscribe":
            # 订阅事件（如任务状态更新）
            topic = data.get("topic", "")
            await ws.send_json({
                "type": "subscribed",
                "topic": topic,
                "connection_id": connection_id
            })
        
        elif msg_type == "execute_skill":
            # 通过 WebSocket 执行技能
            if self._api_handler:
                response = await self._api_handler.execute_skill(data)
                await ws.send_json({
                    "type": "skill_result",
                    "request_id": data.get("request_id", ""),
                    "result": response.to_dict()
                })
        
        else:
            await ws.send_json({
                "type": "error",
                "message": f"Unknown message type: {msg_type}"
            })

    async def broadcast_message(self, message: dict):
        """向所有 WebSocket 连接广播消息"""
        for ws in self._ws_connections.values():
            try:
                await ws.send_json(message)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Error broadcasting message: %s", e)

    async def start(self):
        """启动服务器"""
        from aiohttp import web

        if self._app is None:
            await self.setup()

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self._host, self._port)
        await self._site.start()

        logger.info("HTTP server started on %s:%d", self._host, self._port)

    async def stop(self):
        """停止服务器"""
        if self._runner:
            await self._runner.cleanup()
            logger.info("HTTP server stopped")


class FullModeServer(AiohttpServer):
    """
    完整模式服务器

    包含所有功能：MCP + HTTP + Agent + DAG 编排
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._orchestrator = None
        self._context_mgr = None

    async def setup(self):
        """设置服务器"""
        await super().setup()

        # 初始化编排引擎
        from agent.orchestrator import get_orchestrator
        self._orchestrator = get_orchestrator()

        # 获取上下文管理器
        from common.context import get_context_manager
        self._context_mgr = get_context_manager()

        # 添加额外路由
        self._setup_full_routes()

    def _setup_full_routes(self):
        """设置完整模式路由"""
        # DAG 端点
        self._app.router.add_get("/dags", self._handle_dags)
        self._app.router.add_post("/dags/execute", self._handle_execute_dag)

        # 会话端点
        self._app.router.add_get("/sessions", self._handle_sessions)
        self._app.router.add_post("/sessions", self._handle_create_session)

    async def _handle_dags(self, request):  # pylint: disable=unused-argument
        """列出 DAG"""
        from aiohttp import web

        dags = self._orchestrator.list_dags()
        return web.json_response({"dags": dags})

    async def _handle_execute_dag(self, request):
        """执行 DAG"""
        from aiohttp import web

        data = await request.json()
        dag_id = data.get("dag_id")
        params = data.get("params", {})

        execution = await self._orchestrator.execute_dag(dag_id, params)
        return web.json_response({
            "execution_id": execution.execution_id,
            "status": execution.status.value,
            "context": execution.context
        })

    async def _handle_sessions(self, request):  # pylint: disable=unused-argument
        """会话管理"""
        from aiohttp import web

        stats = await self._context_mgr.get_stats()
        return web.json_response(stats)

    async def _handle_create_session(self, request):
        """创建会话"""
        from aiohttp import web

        data = await request.json()
        tenant_id = data.get("tenant_id", "default")
        user_id = data.get("user_id")

        session = await self._context_mgr.create_session(tenant_id, user_id)
        return web.json_response(session.to_dict())

    async def stop(self):
        """停止服务器"""
        await super().stop()

        # 清理上下文管理器
        if self._context_mgr:
            await self._context_mgr.stop()


# ========== 启动入口 ==========

async def run_simple_http_server(host: str = "0.0.0.0", port: int = 8080):
    """运行简易 HTTP 服务器（不依赖 aiohttp）"""
    # 初始化运行时
    runtime = await init_runtime()

    # 创建 API 处理器
    api_handler = SkillAPIHandler(runtime=runtime)

    # 创建并启动服务器
    server = SimpleHTTPServer(host, port, api_handler)
    await server.start()

    logger.info("Agent Skills HTTP Server is running")
    logger.info("API endpoints:")
    logger.info("  GET  /api/v1/health       - Health check")
    logger.info("  GET  /api/v1/metrics      - Get metrics")
    logger.info("  GET  /api/v1/skills       - List skills")
    logger.info("  POST /api/v1/skills/execute - Execute skill")
    logger.info("  POST /api/v1/skills/batch   - Batch execute")

    try:
        while True:
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        pass
    finally:
        await server.stop()
        await runtime.stop()


async def create_http_server(
    host: str = "localhost",
    port: int = 8080,
    mcp_server: Any = None,
    gateway: Any = None,
    enable_auth: bool = False,
    enable_rate_limit: bool = False,
    api_key: Optional[str] = None,
    full_mode: bool = False
) -> AiohttpServer:
    """
    创建 HTTP 服务器实例

    Args:
        host: 绑定地址
        port: 绑定端口
        mcp_server: MCP 服务器实例
        gateway: 网关实例
        enable_auth: 是否启用认证
        enable_rate_limit: 是否启用限流
        api_key: API 密钥
        full_mode: 是否启用完整模式

    Returns:
        AiohttpServer 或 FullModeServer 实例
    """
    if full_mode:
        server = FullModeServer(
            host=host,
            port=port,
            mcp_server=mcp_server,
            gateway=gateway,
            enable_auth=enable_auth,
            enable_rate_limit=enable_rate_limit,
            api_key=api_key
        )
    else:
        server = AiohttpServer(
            host=host,
            port=port,
            mcp_server=mcp_server,
            gateway=gateway,
            enable_auth=enable_auth,
            enable_rate_limit=enable_rate_limit,
            api_key=api_key
        )

    await server.setup()
    return server
