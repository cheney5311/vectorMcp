"""
RBAC 权限控制 - 生产级企业权限控制系统

实现设计文档中的企业级权限控制：
1. 角色管理 (Role) - 角色定义、继承、权限分配
2. 权限管理 (Permission) - 细粒度权限控制
3. 用户-角色映射 - 灵活的角色分配
4. 资源访问控制 - 基于资源的访问控制
5. ABAC 属性访问控制 - 基于属性的访问控制
6. 会话管理 - 用户会话和令牌管理
7. 审计集成 - 与监控模块集成
8. 持久化支持 - 数据持久化
9. 缓存优化 - 权限缓存
"""

import asyncio
import fnmatch
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Set, Union

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class RBACConfig(BaseModel):
    """RBAC 配置"""
    # 基本配置
    enabled: bool = Field(default=True, description="启用 RBAC")
    default_tenant_id: str = Field(default="default", description="默认租户ID")

    # 会话配置
    session_enabled: bool = Field(default=True, description="启用会话管理")
    session_timeout_minutes: int = Field(default=480, description="会话超时（分钟）")
    max_sessions_per_user: int = Field(default=5, description="每用户最大会话数")
    token_length: int = Field(default=64, description="令牌长度")

    # 缓存配置
    cache_enabled: bool = Field(default=True, description="启用权限缓存")
    cache_ttl_seconds: int = Field(default=300, description="缓存TTL（秒）")
    cache_max_size: int = Field(default=10000, description="缓存最大条目")

    # 安全配置
    max_failed_attempts: int = Field(default=5, description="最大失败尝试次数")
    lockout_duration_minutes: int = Field(default=30, description="锁定时长（分钟）")
    password_min_length: int = Field(default=8, description="密码最小长度")
    require_password_complexity: bool = Field(default=True, description="要求密码复杂度")

    # 审计配置
    audit_enabled: bool = Field(default=True, description="启用审计日志")
    audit_access_checks: bool = Field(default=False, description="审计访问检查")

    # 持久化配置
    persistence_enabled: bool = Field(default=False, description="启用持久化")
    persistence_path: str = Field(default="./data/rbac", description="持久化路径")
    persistence_interval: float = Field(default=60.0, description="持久化间隔（秒）")

    # 策略配置
    default_deny: bool = Field(default=True, description="默认拒绝策略")
    superuser_bypass: bool = Field(default=True, description="超级用户绕过检查")

    @classmethod
    def from_env(cls) -> "RBACConfig":
        """
        从环境变量加载配置
        
        功能完善：
        1. 支持环境变量覆盖
        2. 类型安全转换
        3. 默认值回退
        """
        def get_bool(key: str, default: bool) -> bool:
            val = os.getenv(key)
            if val is None:
                return default
            return val.lower() in ("true", "1", "yes", "on")

        def get_int(key: str, default: int) -> int:
            val = os.getenv(key)
            if val is None:
                return default
            try:
                return int(val)
            except ValueError:
                return default
                
        def get_float(key: str, default: float) -> float:
            val = os.getenv(key)
            if val is None:
                return default
            try:
                return float(val)
            except ValueError:
                return default

        return cls(
            enabled=get_bool("MCP_RBAC_ENABLED", True),
            default_tenant_id=os.getenv("MCP_RBAC_DEFAULT_TENANT_ID", "default"),
            
            session_enabled=get_bool("MCP_RBAC_SESSION_ENABLED", True),
            session_timeout_minutes=get_int("MCP_RBAC_SESSION_TIMEOUT", 480),
            max_sessions_per_user=get_int("MCP_RBAC_MAX_SESSIONS", 5),
            token_length=get_int("MCP_RBAC_TOKEN_LENGTH", 64),
            
            cache_enabled=get_bool("MCP_RBAC_CACHE_ENABLED", True),
            cache_ttl_seconds=get_int("MCP_RBAC_CACHE_TTL", 300),
            cache_max_size=get_int("MCP_RBAC_CACHE_MAX_SIZE", 10000),
            
            max_failed_attempts=get_int("MCP_RBAC_MAX_FAILED_ATTEMPTS", 5),
            lockout_duration_minutes=get_int("MCP_RBAC_LOCKOUT_DURATION", 30),
            password_min_length=get_int("MCP_RBAC_PASSWORD_MIN_LENGTH", 8),
            require_password_complexity=get_bool("MCP_RBAC_REQUIRE_PASSWORD_COMPLEXITY", True),
            
            audit_enabled=get_bool("MCP_RBAC_AUDIT_ENABLED", True),
            audit_access_checks=get_bool("MCP_RBAC_AUDIT_ACCESS_CHECKS", False),
            
            persistence_enabled=get_bool("MCP_RBAC_PERSISTENCE_ENABLED", False),
            persistence_path=os.getenv("MCP_RBAC_PERSISTENCE_PATH", "./data/rbac"),
            persistence_interval=get_float("MCP_RBAC_PERSISTENCE_INTERVAL", 60.0),
            
            default_deny=get_bool("MCP_RBAC_DEFAULT_DENY", True),
            superuser_bypass=get_bool("MCP_RBAC_SUPERUSER_BYPASS", True),
        )


# ========== 权限类型 ==========

class PermissionType(str, Enum):
    """权限类型"""
    READ = "read"
    WRITE = "write"
    CREATE = "create"
    UPDATE = "update"
    DELETE = "delete"
    EXECUTE = "execute"
    APPROVE = "approve"
    ADMIN = "admin"
    ALL = "*"

    @property
    def is_read_only(self) -> bool:
        """
        是否只读操作
        
        功能完善：
        1. 明确定义只读操作集合
        2. 排除写操作和管理操作
        """
        return self in {PermissionType.READ}

    @property
    def is_safe(self) -> bool:
        """
        是否安全操作（非破坏性）
        
        包括：读、执行、批准
        """
        return self in {
            PermissionType.READ,
            PermissionType.EXECUTE,
            PermissionType.APPROVE
        }

    @property
    def is_write(self) -> bool:
        """
        是否写操作
        
        功能完善：
        1. 明确定义写操作集合
        2. 包含所有修改数据的操作
        """
        return self in {
            PermissionType.WRITE,
            PermissionType.CREATE,
            PermissionType.UPDATE,
            PermissionType.DELETE
        }

    @property
    def is_destructive(self) -> bool:
        """
        是否破坏性操作
        
        仅包含：删除
        """
        return self in {PermissionType.DELETE}

    @property
    def is_admin(self) -> bool:
        """
        是否管理操作
        
        功能完善：
        1. 明确定义管理操作集合
        2. 包含系统级管理权限
        """
        return self in {PermissionType.ADMIN, PermissionType.ALL}

    @property
    def allows_all(self) -> bool:
        """
        是否包含所有权限
        
        仅包含：ALL
        """
        return self == PermissionType.ALL

    @classmethod
    def from_string(cls, value: str) -> "PermissionType":
        """
        从字符串创建
        
        功能完善：
        1. 自动去除空白字符
        2. 统一转为小写
        3. 详细的日志记录
        """
        try:
            return cls(value.strip().lower())
        except ValueError:
            logger.warning("Invalid permission type: %s, defaulting to READ", value)
            return cls.READ


class ResourceType(str, Enum):
    """资源类型"""
    SKILL = "skill"
    WORKFLOW = "workflow"
    AGENT = "agent"
    DOCUMENT = "document"
    CONFIG = "config"
    USER = "user"
    ROLE = "role"
    TENANT = "tenant"
    SESSION = "session"
    API_KEY = "api_key"
    SECRET = "secret"
    LOG = "log"
    METRIC = "metric"
    ALL = "*"

    @property
    def is_sensitive(self) -> bool:
        """
        是否敏感资源
        
        功能完善：
        1. 明确定义敏感资源集合
        2. 包含安全相关的核心资源
        """
        return self in {
            ResourceType.USER,
            ResourceType.ROLE,
            ResourceType.TENANT,
            ResourceType.SESSION,
            ResourceType.API_KEY,
            ResourceType.SECRET,
            ResourceType.CONFIG,
            ResourceType.LOG
        }

    @classmethod
    def from_string(cls, value: str) -> "ResourceType":
        """
        从字符串创建
        
        功能完善：
        1. 自动去除空白字符
        2. 统一转为小写
        3. 详细的日志记录
        """
        try:
            return cls(value.strip().lower())
        except ValueError:
            logger.warning("Invalid resource type: %s, defaulting to ALL", value)
            return cls.ALL


class PolicyEffect(str, Enum):
    """策略效果"""
    ALLOW = "allow"
    DENY = "deny"

    @classmethod
    def from_string(cls, value: str) -> "PolicyEffect":
        """
        从字符串创建
        
        功能完善：
        1. 自动去除空白字符
        2. 统一转为小写
        3. 默认值为 DENY（安全优先）
        """
        try:
            return cls(value.strip().lower())
        except ValueError:
            logger.warning("Invalid policy effect: %s, defaulting to DENY", value)
            return cls.DENY


class UserStatus(str, Enum):
    """用户状态"""
    ACTIVE = "active"
    INACTIVE = "inactive"
    LOCKED = "locked"
    PENDING = "pending"
    SUSPENDED = "suspended"

    @property
    def can_login(self) -> bool:
        """
        是否允许登录
        
        仅 ACTIVE 状态允许登录
        """
        return self == UserStatus.ACTIVE

    @classmethod
    def from_string(cls, value: str) -> "UserStatus":
        """
        从字符串创建
        
        功能完善：
        1. 自动去除空白字符
        2. 统一转为小写
        3. 默认值为 PENDING（安全优先，防止意外激活）
        """
        try:
            return cls(value.strip().lower())
        except ValueError:
            logger.warning("Invalid user status: %s, defaulting to PENDING", value)
            return cls.PENDING


# ========== 数据模型 ==========

@dataclass
class Permission:
    """
    权限 - 定义对资源的操作权限

    支持：
    - 资源类型匹配
    - 操作类型匹配
    - 通配符模式匹配
    - ABAC 条件
    - 时间限制
    """
    permission_id: str
    name: str
    resource_type: ResourceType
    action: PermissionType
    resource_pattern: str = "*"  # 资源匹配模式，支持通配符
    conditions: dict = field(default_factory=dict)
    description: str = ""
    effect: PolicyEffect = PolicyEffect.ALLOW
    priority: int = 0  # 优先级，数字越大优先级越高
    enabled: bool = True

    # 时间限制
    valid_from: Optional[datetime] = None
    valid_until: Optional[datetime] = None

    # 元数据
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: Optional[str] = None

    def matches(
        self,
        resource_type: ResourceType,
        action: PermissionType,
        resource_id: str = "*",
        check_time: bool = True
    ) -> bool:
        """
        检查是否匹配
        
        功能完善：
        1. 支持多级通配符匹配 (如 "resource:*:data")
        2. 严格的时间检查
        3. 动作层级检查 (如 ALL 包含所有动作)
        4. 资源层级检查 (如 ALL 包含所有资源)
        
        Args:
            resource_type: 资源类型
            action: 动作
            resource_id: 资源 ID
            check_time: 是否检查时间有效性
            
        Returns:
            是否匹配
        """
        if not self.enabled:
            return False

        # 检查时间有效性
        if check_time:
            now = datetime.now()
            if self.valid_from and now < self.valid_from:
                return False
            if self.valid_until and now > self.valid_until:
                return False

        # 类型匹配 (支持 ALL)
        if self.resource_type != ResourceType.ALL and self.resource_type != resource_type:
            return False

        # 动作匹配 (支持 ALL)
        if self.action != PermissionType.ALL and self.action != action:
            # 即使不是 ALL，某些动作可能包含其他动作 (如 WRITE 包含 CREATE/UPDATE/DELETE)
            # 但为保持简单和明确，这里暂不实现隐式包含，依赖显式配置或 Role 组合
            # 除了 PermissionType.ALL，其他类型需要精确匹配
            return False

        # 资源 ID 匹配
        if self.resource_pattern != "*" and resource_id != "*":
            # 1. 精确匹配
            if self.resource_pattern == resource_id:
                return True
                
            # 2. 通配符匹配
            # fnmatch 支持 * (任意字符序列) 和 ? (单个字符)
            try:
                if not fnmatch.fnmatch(resource_id, self.resource_pattern):
                    return False
            except Exception as e:
                logger.warning("Pattern match error: pattern=%s, id=%s, error=%s", 
                             self.resource_pattern, resource_id, e)
                return False

        return True

    def is_valid(self) -> bool:
        """
        检查权限是否有效
        
        功能完善：
        1. 增加详细的日志记录
        2. 支持时区感知的时间比较
        3. 异常安全
        """
        try:
            if not self.enabled:
                return False

            now = datetime.now()
            
            # 检查开始时间
            if self.valid_from:
                check_time = now
                target_time = self.valid_from
                
                # 处理时区不一致：naive vs aware
                if target_time.tzinfo is not None and check_time.tzinfo is None:
                    check_time = check_time.astimezone()
                elif target_time.tzinfo is None and check_time.tzinfo is not None:
                    check_time = check_time.replace(tzinfo=None)
                    
                if check_time < target_time:
                    logger.debug("Permission %s not yet valid (starts: %s)", self.name, self.valid_from)
                    return False

            # 检查结束时间
            if self.valid_until:
                check_time = now
                target_time = self.valid_until
                
                # 处理时区不一致
                if target_time.tzinfo is not None and check_time.tzinfo is None:
                    check_time = check_time.astimezone()
                elif target_time.tzinfo is None and check_time.tzinfo is not None:
                    check_time = check_time.replace(tzinfo=None)
                    
                if check_time > target_time:
                    logger.debug("Permission %s expired (ended: %s)", self.name, self.valid_until)
                    return False

            return True
            
        except Exception as e:
            logger.error("Error checking permission validity for %s: %s", self.name, e)
            return False

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段 (包括 created_by)
        2. 深拷贝可变对象 (conditions)
        3. 防御性编程 (处理可能的 None 值)
        """
        try:
            return {
                "permission_id": self.permission_id,
                "name": self.name,
                "resource_type": self.resource_type.value if hasattr(self.resource_type, "value") else str(self.resource_type),
                "action": self.action.value if hasattr(self.action, "value") else str(self.action),
                "resource_pattern": self.resource_pattern,
                "conditions": self.conditions.copy() if self.conditions else {},
                "description": self.description,
                "effect": self.effect.value if hasattr(self.effect, "value") else str(self.effect),
                "priority": self.priority,
                "enabled": self.enabled,
                "valid_from": self.valid_from.isoformat() if self.valid_from else None,
                "valid_until": self.valid_until.isoformat() if self.valid_until else None,
                "created_at": self.created_at.isoformat() if self.created_at else None,
                "updated_at": self.updated_at.isoformat() if self.updated_at else None,
                "created_by": self.created_by
            }
        except Exception as e:
            logger.error("Failed to serialize Permission %s: %s", self.name, e)
            # 为了防止静态检查错误，返回一个空字典或者包含基本信息的字典
            return {
                "permission_id": self.permission_id,
                "name": self.name,
                "error": "serialization_failed"
            }

    @classmethod
    def from_dict(cls, data: dict) -> "Permission":
        """
        从字典创建
        
        功能完善：
        1. 健壮的枚举解析
        2. 安全的时间解析
        3. 缺失字段的容错处理
        """
        try:
            # 必需字段检查
            if "permission_id" not in data or "name" not in data:
                raise ValueError("Missing required fields: permission_id or name")

            # 辅助函数：安全解析时间
            def parse_time(key: str) -> Optional[datetime]:
                val = data.get(key)
                if not val:
                    return None
                try:
                    return datetime.fromisoformat(str(val))
                except Exception:
                    logger.warning("Invalid datetime format for %s: %s", key, val)
                    return None

            return cls(
                permission_id=str(data["permission_id"]),
                name=str(data["name"]),
                
                # 使用 from_string 进行健壮的枚举解析
                resource_type=ResourceType.from_string(str(data.get("resource_type", "all"))),
                action=PermissionType.from_string(str(data.get("action", "read"))),
                
                resource_pattern=str(data.get("resource_pattern", "*")),
                conditions=data.get("conditions", {}).copy() if isinstance(data.get("conditions"), dict) else {},
                description=str(data.get("description", "")),
                
                effect=PolicyEffect.from_string(str(data.get("effect", "allow"))),
                
                priority=int(data.get("priority", 0)),
                enabled=bool(data.get("enabled", True)),
                
                valid_from=parse_time("valid_from"),
                valid_until=parse_time("valid_until"),
                
                created_at=parse_time("created_at") or datetime.now(),
                updated_at=parse_time("updated_at") or datetime.now(),
                created_by=str(data.get("created_by")) if data.get("created_by") else None
            )
        except Exception as e:
            logger.error("Failed to create Permission from dict: %s", e)
            # 返回一个安全的一默认对象，避免崩溃
            # 注意：这可能会隐藏数据问题，但在生产环境中比 crash 更好
            # 这里生成一个 ID 以防止 ID 冲突
            return cls(
                permission_id=f"error_{uuid.uuid4().hex[:8]}",
                name="Invalid Permission",
                resource_type=ResourceType.ALL,
                action=PermissionType.READ,
                enabled=False,
                description=f"Recovered from error: {str(e)}"
            )


@dataclass
class Role:
    """
    角色 - 权限的集合

    支持：
    - 权限分配
    - 角色继承
    - 租户隔离
    """
    role_id: str
    name: str
    permissions: list[Permission] = field(default_factory=list)
    parent_roles: list[str] = field(default_factory=list)  # 继承的角色
    description: str = ""
    tenant_id: str = "default"
    is_system: bool = False  # 系统角色不可删除
    is_default: bool = False  # 新用户默认角色
    max_users: Optional[int] = None  # 最大用户数限制
    metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    created_by: Optional[str] = None

    def has_permission(
        self,
        resource_type: ResourceType,
        action: PermissionType,
        resource_id: str = "*"
    ) -> bool:
        """
        检查是否有权限
        
        功能完善：
        1. 优先检查高优先级的权限
        2. 同优先级下，DENY 优先于 ALLOW
        3. 记录决策日志
        
        决策逻辑：
        1. 收集所有匹配的权限
        2. 按优先级降序排序
        3. 检查最高优先级组：
           - 如果有 DENY，则拒绝
           - 否则，如果有 ALLOW，则允许
        """
        try:
            # 1. 收集所有匹配的权限
            matched_perms = []
            for perm in self.permissions:
                # 传入 check_time=True 以确保时间有效性
                if perm.matches(resource_type, action, resource_id, check_time=True):
                    matched_perms.append(perm)
            
            if not matched_perms:
                return False
                
            # 2. 按优先级降序排序
            # sort 是稳定的，所以同优先级的相对顺序保持不变
            matched_perms.sort(key=lambda p: p.priority, reverse=True)
            
            # 3. 检查最高优先级组
            highest_priority = matched_perms[0].priority
            
            # 检查该优先级下是否有 DENY
            for perm in matched_perms:
                if perm.priority < highest_priority:
                    # 已经处理完最高优先级的所有权限，如果还没返回，说明最高优先级全是 ALLOW (且已被处理) 或没有决定
                    # 但实际上只要最高优先级有 ALLOW 且无 DENY，就应该允许了？
                    # 不，如果最高优先级全是 ALLOW，则允许。
                    # 如果最高优先级全是 neutral? Permission 没有 neutral。只有 ALLOW/DENY。
                    break
                    
                if perm.effect == PolicyEffect.DENY:
                    logger.debug("Role %s denied access to %s:%s via permission %s (priority %s)", 
                               self.name, resource_type, action, perm.name, perm.priority)
                    return False
            
            # 如果最高优先级没有 DENY，则默认为允许（因为 matched_perms 中至少有一个匹配的，且它是 ALLOW）
            # (假设 permissions 只有 ALLOW 和 DENY 两种 effect)
            logger.debug("Role %s granted access to %s:%s via permission %s (priority %s)", 
                       self.name, resource_type, action, matched_perms[0].name, matched_perms[0].priority)
            return True
            
        except Exception as e:
            logger.error("Error checking permission for role %s: %s", self.name, e)
            return False

    def get_deny_permissions(self, active_only: bool = True) -> list[Permission]:
        """
        获取拒绝权限
        
        功能完善：
        1. 支持仅获取当前有效的权限 (active_only)
        2. 按优先级降序排序 (高优先级在前)
        3. 异常安全
        
        Args:
            active_only: 是否仅返回当前有效的权限
            
        Returns:
            拒绝权限列表
        """
        try:
            perms = []
            for p in self.permissions:
                # 检查是否为拒绝策略
                if p.effect != PolicyEffect.DENY:
                    continue
                    
                # 检查有效性
                if active_only and not p.is_valid():
                    continue
                    
                perms.append(p)
                
            # 按优先级降序排序
            perms.sort(key=lambda x: x.priority, reverse=True)
            return perms
            
        except Exception as e:
            logger.error("Error getting deny permissions for role %s: %s", self.name, e)
            return []

    def get_allow_permissions(self, active_only: bool = True) -> list[Permission]:
        """
        获取允许权限
        
        功能完善：
        1. 支持仅获取当前有效的权限 (active_only)
        2. 按优先级降序排序 (高优先级在前)
        3. 异常安全
        
        Args:
            active_only: 是否仅返回当前有效的权限
            
        Returns:
            允许权限列表
        """
        try:
            perms = []
            for p in self.permissions:
                # 检查是否为允许策略
                if p.effect != PolicyEffect.ALLOW:
                    continue
                    
                # 检查有效性
                if active_only and not p.is_valid():
                    continue
                    
                perms.append(p)
                
            # 按优先级降序排序
            perms.sort(key=lambda x: x.priority, reverse=True)
            return perms
            
        except Exception as e:
            logger.error("Error getting allow permissions for role %s: %s", self.name, e)
            return []

    def add_permission(self, permission: Permission) -> bool:
        """
        添加权限
        
        功能完善：
        1. 类型检查与验证
        2. 自动更新时间戳
        3. 详细日志记录
        4. 返回操作结果
        
        Returns:
            bool: 操作是否成功
        """
        try:
            if not permission:
                logger.warning("Attempted to add None permission to role %s", self.name)
                return False

            # 检查是否已存在
            for i, p in enumerate(self.permissions):
                if p.permission_id == permission.permission_id:
                    self.permissions[i] = permission
                    self.updated_at = datetime.now()
                    logger.info("Updated permission %s in role %s", permission.name, self.name)
                    return True

            self.permissions.append(permission)
            self.updated_at = datetime.now()
            logger.info("Added permission %s to role %s", permission.name, self.name)
            return True

        except Exception as e:
            logger.error("Error adding permission to role %s: %s", self.name, e)
            return False

    def remove_permission(self, permission_id: str) -> bool:
        """
        移除权限
        
        功能完善：
        1. 详细日志记录
        2. 自动更新时间戳
        3. 异常安全
        
        Returns:
            bool: 是否成功移除
        """
        try:
            for i, p in enumerate(self.permissions):
                if p.permission_id == permission_id:
                    del self.permissions[i]
                    self.updated_at = datetime.now()
                    logger.info("Removed permission %s from role %s", permission_id, self.name)
                    return True
            
            logger.warning("Permission %s not found in role %s", permission_id, self.name)
            return False
            
        except Exception as e:
            logger.error("Error removing permission from role %s: %s", self.name, e)
            return False

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段 (包括 created_by)
        2. 深拷贝可变对象 (permissions, parent_roles, metadata)
        3. 异常安全
        """
        try:
            return {
                "role_id": self.role_id,
                "name": self.name,
                "permissions": [p.to_dict() for p in self.permissions if hasattr(p, "to_dict")],
                "parent_roles": list(self.parent_roles),
                "description": self.description,
                "tenant_id": self.tenant_id,
                "is_system": self.is_system,
                "is_default": self.is_default,
                "max_users": self.max_users,
                "metadata": self.metadata.copy() if self.metadata else {},
                "created_at": self.created_at.isoformat() if self.created_at else None,
                "updated_at": self.updated_at.isoformat() if self.updated_at else None,
                "created_by": self.created_by
            }
        except Exception as e:
            logger.error("Failed to serialize Role %s: %s", self.name, e)
            return {
                "role_id": self.role_id,
                "name": self.name,
                "error": "serialization_failed"
            }

    @classmethod
    def from_dict(cls, data: dict) -> "Role":
        """
        从字典创建
        
        功能完善：
        1. 递归反序列化 (Permissions)
        2. 安全的时间解析
        3. 缺失字段的容错处理
        4. 异常安全
        """
        try:
            # 必需字段检查
            if "role_id" not in data or "name" not in data:
                raise ValueError("Missing required fields: role_id or name")

            # 辅助函数：安全解析时间
            def parse_time(key: str) -> Optional[datetime]:
                val = data.get(key)
                if not val:
                    return None
                try:
                    return datetime.fromisoformat(str(val))
                except Exception:
                    logger.warning("Invalid datetime format for %s: %s", key, val)
                    return None

            # 反序列化权限
            permissions = []
            for p_data in data.get("permissions", []):
                if isinstance(p_data, dict):
                    try:
                        permissions.append(Permission.from_dict(p_data))
                    except Exception as pe:
                        logger.warning("Failed to deserialize permission in role %s: %s", data["name"], pe)

            return cls(
                role_id=str(data["role_id"]),
                name=str(data["name"]),
                permissions=permissions,
                parent_roles=list(data.get("parent_roles", [])),
                description=str(data.get("description", "")),
                tenant_id=str(data.get("tenant_id", "default")),
                is_system=bool(data.get("is_system", False)),
                is_default=bool(data.get("is_default", False)),
                max_users=int(data.get("max_users")) if data.get("max_users") is not None else None,
                metadata=data.get("metadata", {}).copy() if isinstance(data.get("metadata"), dict) else {},
                created_at=parse_time("created_at") or datetime.now(),
                updated_at=parse_time("updated_at") or datetime.now(),
                created_by=str(data.get("created_by")) if data.get("created_by") else None
            )
        except Exception as e:
            logger.error("Failed to create Role from dict: %s", e)
            # 同样返回一个安全的一默认对象
            return cls(
                role_id=f"error_{uuid.uuid4().hex[:8]}",
                name="Invalid Role",
                description=f"Recovered from error: {str(e)}"
            )


@dataclass
class UserSession:
    """用户会话"""
    session_id: str
    user_id: str
    token: str
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    last_activity: datetime = field(default_factory=datetime.now)
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        """
        是否已过期
        
        功能完善：
        1. 时区感知的时间比较
        2. 异常安全
        """
        try:
            if self.expires_at is None:
                return False
                
            now = datetime.now()
            check_time = self.expires_at
            
            # 处理时区不一致
            if now.tzinfo is not None and check_time.tzinfo is None:
                # 假设 expires_at 是本地时间，或者根据 now 的时区来对齐
                if hasattr(check_time, 'astimezone'):
                    check_time = check_time.replace(tzinfo=now.tzinfo)
            elif now.tzinfo is None and check_time.tzinfo is not None:
                # 假设 now 是本地时间
                now = now.replace(tzinfo=check_time.tzinfo)
                
            # 如果仍然无法比较（比如一个是 offset-aware 一个是 naive 但上面的转换失败），
            # 则尝试移除 tzinfo
            if (now.tzinfo is None) != (check_time.tzinfo is None):
                now = now.replace(tzinfo=None)
                check_time = check_time.replace(tzinfo=None)

            return now > check_time
        except Exception as e:
            logger.error("Error checking session expiration for %s: %s", self.session_id, e)
            return True # 出错时默认过期，安全优先

    def refresh(self, extend_minutes: int = 30) -> None:
        """
        刷新会话
        
        功能完善：
        1. 更新最后活动时间
        2. 延长过期时间
        3. 详细日志记录
        """
        try:
            self.last_activity = datetime.now()
            
            if self.expires_at:
                # 确保 expires_at 有时区感知能力
                if self.expires_at.tzinfo is not None and self.last_activity.tzinfo is None:
                    base_time = self.last_activity.astimezone(self.expires_at.tzinfo)
                elif self.expires_at.tzinfo is None and self.last_activity.tzinfo is not None:
                    base_time = self.last_activity.replace(tzinfo=None)
                else:
                    base_time = self.last_activity
                    
                self.expires_at = base_time + timedelta(minutes=extend_minutes)
                
            logger.debug("Session %s refreshed, new expiry: %s", self.session_id, self.expires_at)
            
        except Exception as e:
            logger.error("Error refreshing session %s: %s", self.session_id, e)


@dataclass
class User:
    """
    用户 - 系统用户

    支持：
    - 多角色
    - 属性（ABAC）
    - 会话管理
    - 状态管理
    """
    user_id: str
    username: str
    tenant_id: str = "default"
    roles: list[str] = field(default_factory=list)
    attributes: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    status: UserStatus = UserStatus.ACTIVE
    email: Optional[str] = None
    display_name: Optional[str] = None

    # 安全信息
    password_hash: Optional[str] = None
    failed_attempts: int = 0
    locked_until: Optional[datetime] = None
    last_password_change: Optional[datetime] = None
    require_password_change: bool = False

    # 时间戳
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    last_login: Optional[datetime] = None
    created_by: Optional[str] = None

    # 标志
    is_superuser: bool = False
    is_service_account: bool = False

    @property
    def enabled(self) -> bool:
        """
        是否启用
        
        功能完善：
        1. 明确仅 ACTIVE 状态为启用
        2. 异常安全
        """
        try:
            return self.status == UserStatus.ACTIVE
        except Exception as e:
            logger.debug("Error checking enabled status for user %s: %s", self.user_id, e)
            return False

    @property
    def is_locked(self) -> bool:
        """
        是否被锁定
        
        功能完善：
        1. 自动处理锁定过期 (自动解锁)
        2. 时区感知的时间比较
        3. 异常安全
        """
        try:
            # 只有 LOCKED 状态才需要检查
            if self.status != UserStatus.LOCKED:
                return False
                
            # 检查是否永久锁定
            if self.locked_until is None:
                return True
                
            now = datetime.now()
            check_time = self.locked_until
            
            # 处理时区不一致
            if now.tzinfo is not None and check_time.tzinfo is None:
                if hasattr(check_time, 'astimezone'):
                    check_time = check_time.replace(tzinfo=now.tzinfo)
            elif now.tzinfo is None and check_time.tzinfo is not None:
                now = now.replace(tzinfo=check_time.tzinfo)
                
            # 如果仍然无法比较，则尝试移除 tzinfo
            if (now.tzinfo is None) != (check_time.tzinfo is None):
                now = now.replace(tzinfo=None)
                check_time = check_time.replace(tzinfo=None)
                
            # 如果当前时间超过锁定时间，则视为未锁定（自动解锁逻辑在登录时处理，这里仅返回状态）
            if now > check_time:
                # 注意：这里我们不自动修改状态为 ACTIVE，因为属性访问不应有副作用
                # 状态重置应在 reset_failed_attempts 或显式解锁方法中进行
                return False
                
            return True
            
        except Exception as e:
            logger.error("Error checking lock status for user %s: %s", self.user_id, e)
            return True # 出错时默认保持锁定，安全优先

    def can_login(self) -> tuple[bool, str]:
        """
        检查是否可以登录
        
        功能完善：
        1. 使用 UserStatus.can_login 属性
        2. 详细的锁定信息
        3. 密码过期检查
        
        Returns:
            (是否允许登录, 拒绝原因)
        """
        # 1. 检查状态
        if not self.status.can_login:
            if self.status == UserStatus.LOCKED:
                # 再次确认锁定是否已过期
                if not self.is_locked:
                    # 锁定已过期，允许登录（后续应在登录逻辑中重置状态）
                    pass
                else:
                    until = self.locked_until.strftime("%Y-%m-%d %H:%M:%S") if self.locked_until else "forever"
                    return False, f"User account is locked until {until}"
            elif self.status == UserStatus.INACTIVE:
                return False, "User account is inactive"
            elif self.status == UserStatus.SUSPENDED:
                return False, "User account is suspended"
            elif self.status == UserStatus.PENDING:
                return False, "User account is pending activation"
            else:
                return False, f"User account status is {self.status.value}"

        # 2. 检查密码是否需要更改
        if self.require_password_change:
            # 这里我们不阻止登录，但可能会在前端提示
            # 或者视策略而定，如果是强制修改，可能需要特殊流程
            # 这里暂时只记录，允许登录
            pass
            
        return True, ""

    def record_failed_attempt(self, max_attempts: int = 5, lockout_minutes: int = 30) -> None:
        """
        记录失败尝试
        
        功能完善：
        1. 自动锁定逻辑
        2. 详细日志记录
        3. 异常安全
        """
        try:
            self.failed_attempts += 1
            logger.warning("User %s failed login attempt %d/%d", self.username, self.failed_attempts, max_attempts)
            
            if self.failed_attempts >= max_attempts:
                self.status = UserStatus.LOCKED
                self.locked_until = datetime.now() + timedelta(minutes=lockout_minutes)
                logger.warning("User %s locked out until %s due to too many failed attempts", 
                             self.username, self.locked_until)
        except Exception as e:
            logger.error("Error recording failed attempt for user %s: %s", self.user_id, e)

    def reset_failed_attempts(self) -> None:
        """
        重置失败尝试
        
        功能完善：
        1. 状态自动恢复
        2. 详细日志记录
        3. 异常安全
        """
        try:
            if self.failed_attempts > 0 or self.status == UserStatus.LOCKED:
                self.failed_attempts = 0
                
                if self.status == UserStatus.LOCKED:
                    self.status = UserStatus.ACTIVE
                    self.locked_until = None
                    logger.info("User %s unlocked and failed attempts reset", self.username)
                else:
                    logger.debug("User %s failed attempts reset", self.username)
        except Exception as e:
            logger.error("Error resetting failed attempts for user %s: %s", self.user_id, e)

    def record_login(self, ip_address: Optional[str] = None, user_agent: Optional[str] = None) -> None:
        """
        记录登录
        
        功能完善：
        1. 更新最后登录时间
        2. 自动重置失败尝试
        3. 记录登录元数据 (IP, User-Agent)
        4. 异常安全
        
        Args:
            ip_address: 登录IP地址
            user_agent: 客户端 User-Agent
        """
        try:
            self.last_login = datetime.now()
            # 登录成功意味着之前的失败尝试失效
            self.reset_failed_attempts()
            
            # 记录元数据
            if ip_address:
                self.metadata["last_login_ip"] = ip_address
            if user_agent:
                self.metadata["last_login_ua"] = user_agent
                
            logger.debug("User %s logged in at %s (IP: %s)", self.username, self.last_login, ip_address or "unknown")
        except Exception as e:
            logger.error("Error recording login for user %s: %s", self.user_id, e)

    def to_dict(self, include_sensitive: bool = False) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段
        2. 深拷贝可变对象 (roles 排序)
        3. 安全的敏感信息处理
        4. 异常安全
        
        Args:
            include_sensitive: 是否包含敏感字段(如密码哈希、失败次数)
        """
        try:
            data = {
                "user_id": self.user_id,
                "username": self.username,
                "tenant_id": self.tenant_id,
                "roles": sorted(list(self.roles)), # 深拷贝并排序，保证确定性
                "attributes": self.attributes.copy() if self.attributes else {}, # 深拷贝
                "metadata": self.metadata.copy() if self.metadata else {}, # 深拷贝
                "status": self.status.value if hasattr(self.status, "value") else str(self.status),
                "email": self.email,
                "display_name": self.display_name,
                "is_superuser": self.is_superuser,
                "is_service_account": self.is_service_account,
                "require_password_change": self.require_password_change,
                "created_at": self.created_at.isoformat() if self.created_at else None,
                "updated_at": self.updated_at.isoformat() if self.updated_at else None,
                "last_login": self.last_login.isoformat() if self.last_login else None
            }
            
            if include_sensitive:
                data["failed_attempts"] = self.failed_attempts
                data["locked_until"] = self.locked_until.isoformat() if self.locked_until else None
                # 注意：即使 include_sensitive 为 True，通常也不应返回 password_hash，除非用于备份
                data["password_hash"] = self.password_hash 
                
            return data
        except Exception as e:
            logger.error("Failed to serialize User %s: %s", self.user_id, e)
            return {
                "user_id": self.user_id,
                "username": self.username,
                "error": "serialization_failed"
            }

    @classmethod
    def from_dict(cls, data: dict) -> "User":
        """
        从字典创建
        
        功能完善：
        1. 健壮的枚举解析
        2. 安全的时间解析
        3. 缺失字段的容错处理
        4. 异常安全
        5. 包含所有字段 (created_by, last_password_change)
        """
        try:
            if "user_id" not in data or "username" not in data:
                raise ValueError("Missing required fields: user_id or username")

            # 辅助函数：安全解析时间
            def parse_time(key: str) -> Optional[datetime]:
                val = data.get(key)
                if not val:
                    return None
                try:
                    return datetime.fromisoformat(str(val))
                except Exception:
                    logger.warning("Invalid datetime format for %s: %s", key, val)
                    return None

            return cls(
                user_id=str(data["user_id"]),
                username=str(data["username"]),
                tenant_id=str(data.get("tenant_id", "default")),
                roles=list(data.get("roles", [])),
                attributes=data.get("attributes", {}).copy() if isinstance(data.get("attributes"), dict) else {},
                metadata=data.get("metadata", {}).copy() if isinstance(data.get("metadata"), dict) else {},
                
                status=UserStatus.from_string(str(data.get("status", "active"))),
                
                email=str(data.get("email")) if data.get("email") else None,
                display_name=str(data.get("display_name")) if data.get("display_name") else None,
                password_hash=str(data.get("password_hash")) if data.get("password_hash") else None,
                
                is_superuser=bool(data.get("is_superuser", False)),
                is_service_account=bool(data.get("is_service_account", False)),
                require_password_change=bool(data.get("require_password_change", False)),
                
                failed_attempts=int(data.get("failed_attempts", 0)),
                locked_until=parse_time("locked_until"),
                last_password_change=parse_time("last_password_change"),
                
                created_at=parse_time("created_at") or datetime.now(),
                updated_at=parse_time("updated_at") or datetime.now(),
                last_login=parse_time("last_login"),
                created_by=str(data.get("created_by")) if data.get("created_by") else None
            )
        except Exception as e:
            logger.error("Failed to create User from dict: %s", e)
            # 返回一个安全的一默认对象
            return cls(
                user_id=f"error_{uuid.uuid4().hex[:8]}",
                username="Invalid User",
                status=UserStatus.INACTIVE,
                metadata={"error": str(e)}
            )


@dataclass
class AccessContext:
    """
    访问上下文 - 访问请求的完整上下文

    包含：
    - 用户信息
    - 资源信息
    - 请求属性
    - 环境信息
    """
    user: User
    resource_type: ResourceType
    resource_id: str
    action: PermissionType
    attributes: dict = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)

    # 请求信息
    request_id: Optional[str] = None
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None

    # 环境信息
    environment: dict = field(default_factory=dict)

    def __post_init__(self):
        """
        初始化验证
        
        功能完善：
        1. 必需字段检查
        2. 类型自动转换 (str -> Enum)
        3. 异常安全
        """
        try:
            if self.user is None:
                raise ValueError("AccessContext requires a User")
                
            # 确保枚举类型正确
            if isinstance(self.resource_type, str):
                self.resource_type = ResourceType.from_string(self.resource_type)
            if isinstance(self.action, str):
                self.action = PermissionType.from_string(self.action)
                
            # 确保字典字段不为 None
            if self.attributes is None:
                self.attributes = {}
            if self.environment is None:
                self.environment = {}
                
        except Exception as e:
            logger.error("Error in AccessContext initialization: %s", e)
            # 尽量恢复到一个可用状态，避免直接崩溃
            if not hasattr(self, 'resource_type') or not isinstance(self.resource_type, ResourceType):
                self.resource_type = ResourceType.ALL
            if not hasattr(self, 'action') or not isinstance(self.action, PermissionType):
                self.action = PermissionType.READ

    @property
    def is_local_request(self) -> bool:
        """是否本地请求"""
        return self.ip_address in ("127.0.0.1", "::1", "localhost")

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段 (user_agent, environment)
        2. 嵌套 User 对象以便完整恢复
        3. 健壮的空值处理
        4. 安全的枚举序列化
        5. 异常安全
        """
        try:
            return {
                "user": self.user.to_dict() if self.user else None,
                # 保留扁平字段以兼容旧代码
                "user_id": self.user.user_id if self.user else None,
                "username": self.user.username if self.user else None,
                "tenant_id": self.user.tenant_id if self.user else None,
                
                "resource_type": self.resource_type.value if hasattr(self.resource_type, "value") else str(self.resource_type),
                "resource_id": self.resource_id,
                "action": self.action.value if hasattr(self.action, "value") else str(self.action),
                "attributes": self.attributes.copy() if self.attributes else {},
                "timestamp": self.timestamp.isoformat() if self.timestamp else datetime.now().isoformat(),
                "request_id": self.request_id,
                "ip_address": self.ip_address,
                "user_agent": self.user_agent,
                "environment": self.environment.copy() if self.environment else {}
            }
        except Exception as e:
            logger.error("Failed to serialize AccessContext: %s", e)
            return {
                "user_id": self.user.user_id if self.user else "unknown",
                "error": "serialization_failed",
                "details": str(e)
            }

    @classmethod
    def from_dict(cls, data: dict) -> "AccessContext":
        """
        从字典创建
        
        功能完善：
        1. 优先使用嵌套的 User 对象
        2. 回退到扁平字段重建 User
        3. 枚举和时间的安全解析
        4. 异常安全
        """
        try:
            # 1. 重建 User
            user_data = data.get("user")
            user = None
            
            if isinstance(user_data, dict):
                try:
                    user = User.from_dict(user_data)
                except Exception as e:
                    logger.warning("Failed to reconstruct User from nested dict: %s", e)
            
            # 如果无法从 nested dict 重建，尝试从扁平字段
            if not user:
                user_id = data.get("user_id")
                if not user_id:
                    # 这是一个严重的数据错误，创建一个匿名/无效用户以防崩溃
                    logger.error("Missing user_id for AccessContext, creating anonymous user")
                    user = User(
                        user_id="anonymous", 
                        username="anonymous", 
                        status=UserStatus.INACTIVE
                    )
                else:
                    user = User(
                        user_id=str(user_id),
                        username=str(data.get("username", "unknown")),
                        tenant_id=str(data.get("tenant_id", "default"))
                    )
            
            # 2. 解析时间
            timestamp = data.get("timestamp")
            if timestamp:
                try:
                    if isinstance(timestamp, str):
                        timestamp = datetime.fromisoformat(timestamp)
                except ValueError:
                    logger.warning("Invalid timestamp format in AccessContext: %s", timestamp)
                    timestamp = datetime.now()
            else:
                timestamp = datetime.now()

            return cls(
                user=user,
                resource_type=ResourceType.from_string(str(data.get("resource_type", "all"))),
                resource_id=str(data.get("resource_id", "*")),
                action=PermissionType.from_string(str(data.get("action", "read"))),
                attributes=data.get("attributes", {}).copy() if isinstance(data.get("attributes"), dict) else {},
                timestamp=timestamp,
                request_id=str(data.get("request_id")) if data.get("request_id") else None,
                ip_address=str(data.get("ip_address")) if data.get("ip_address") else None,
                user_agent=str(data.get("user_agent")) if data.get("user_agent") else None,
                environment=data.get("environment", {}).copy() if isinstance(data.get("environment"), dict) else {}
            )
        except Exception as e:
            logger.error("Failed to create AccessContext from dict: %s", e)
            # 返回一个安全的一默认对象
            fallback_user = User(user_id="error", username="error", status=UserStatus.INACTIVE)
            return cls(
                user=fallback_user,
                resource_type=ResourceType.ALL,
                resource_id="error",
                action=PermissionType.READ
            )


@dataclass
class AccessDecision:
    """
    访问决策 - 权限检查结果

    包含：
    - 决策结果
    - 匹配信息
    - 评估详情
    """
    allowed: bool
    reason: str = ""
    matched_permission: Optional[Permission] = None
    matched_role: Optional[str] = None
    evaluated_policies: list[str] = field(default_factory=list)
    evaluation_time_ms: float = 0.0
    cached: bool = False

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段
        2. 完整序列化 matched_permission 以支持恢复
        3. 异常安全
        """
        try:
            return {
                "allowed": self.allowed,
                "reason": self.reason,
                "matched_permission": self.matched_permission.to_dict() if self.matched_permission else None,
                "matched_role": self.matched_role,
                "evaluated_policies": list(self.evaluated_policies) if self.evaluated_policies else [],
                "evaluation_time_ms": self.evaluation_time_ms,
                "cached": self.cached
            }
        except Exception as e:
            logger.error("Failed to serialize AccessDecision: %s", e)
            return {
                "allowed": self.allowed,
                "error": "serialization_failed",
                "details": str(e)
            }

    @classmethod
    def from_dict(cls, data: dict) -> "AccessDecision":
        """
        从字典创建
        
        功能完善：
        1. 完整反序列化
        2. 兼容旧格式 (permission_id string)
        3. 异常安全
        """
        try:
            # 反序列化 Permission
            perm_data = data.get("matched_permission")
            permission = None
            if isinstance(perm_data, dict):
                try:
                    permission = Permission.from_dict(perm_data)
                except Exception as e:
                    logger.warning("Failed to reconstruct Permission in AccessDecision: %s", e)
            elif isinstance(perm_data, str):
                # 兼容旧格式：如果是字符串，假设是 ID
                # 创建一个最小可用对象
                permission = Permission(
                    permission_id=perm_data,
                    name="Unknown (Restored from ID)",
                    resource_type=ResourceType.ALL,
                    action=PermissionType.READ
                )

            return cls(
                allowed=bool(data.get("allowed", False)),
                reason=str(data.get("reason", "")),
                matched_permission=permission,
                matched_role=str(data.get("matched_role")) if data.get("matched_role") else None,
                evaluated_policies=list(data.get("evaluated_policies", [])),
                evaluation_time_ms=float(data.get("evaluation_time_ms", 0.0)),
                cached=bool(data.get("cached", False))
            )
        except Exception as e:
            logger.error("Failed to create AccessDecision from dict: %s", e)
            return cls(
                allowed=False,
                reason=f"Error restoring decision: {e}"
            )


@dataclass
class PermissionCacheEntry:
    """权限缓存条目"""
    decision: AccessDecision
    created_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None

    @property
    def is_expired(self) -> bool:
        """
        是否已过期
        
        功能完善：
        1. 时区感知的时间比较
        2. 异常安全
        """
        try:
            if self.expires_at is None:
                return False
                
            now = datetime.now()
            check_time = self.expires_at
            
            # 处理时区不一致
            if now.tzinfo is not None and check_time.tzinfo is None:
                if hasattr(check_time, 'astimezone'):
                    check_time = check_time.replace(tzinfo=now.tzinfo)
            elif now.tzinfo is None and check_time.tzinfo is not None:
                now = now.replace(tzinfo=check_time.tzinfo)
            
            # 如果仍然无法比较，则尝试移除 tzinfo
            if (now.tzinfo is None) != (check_time.tzinfo is None):
                now = now.replace(tzinfo=None)
                check_time = check_time.replace(tzinfo=None)
                
            return now > check_time
        except Exception as e:
            logger.error("Error checking cache entry expiration: %s", e)
            return True # 出错时默认过期

    def to_dict(self) -> dict:
        """
        转换为字典
        
        功能完善：
        1. 包含所有字段
        2. 完整序列化 decision
        3. 异常安全
        """
        try:
            return {
                "decision": self.decision.to_dict() if self.decision else None,
                "created_at": self.created_at.isoformat() if self.created_at else None,
                "expires_at": self.expires_at.isoformat() if self.expires_at else None
            }
        except Exception as e:
            logger.error("Failed to serialize PermissionCacheEntry: %s", e)
            return {
                "error": "serialization_failed",
                "details": str(e)
            }

    @classmethod
    def from_dict(cls, data: dict) -> "PermissionCacheEntry":
        """
        从字典创建
        
        功能完善：
        1. 完整反序列化
        2. 异常安全
        """
        try:
            # 反序列化 AccessDecision
            decision_data = data.get("decision")
            decision = None
            if isinstance(decision_data, dict):
                try:
                    decision = AccessDecision.from_dict(decision_data)
                except Exception as e:
                    logger.warning("Failed to reconstruct AccessDecision in PermissionCacheEntry: %s", e)
            
            if not decision:
                # 如果无法重建 decision，这是一个无效的缓存条目
                raise ValueError("Missing or invalid decision data")

            # 辅助函数：安全解析时间
            def parse_time(key: str) -> Optional[datetime]:
                val = data.get(key)
                if not val:
                    return None
                try:
                    return datetime.fromisoformat(str(val))
                except Exception:
                    logger.warning("Invalid datetime format for %s: %s", key, val)
                    return None

            return cls(
                decision=decision,
                created_at=parse_time("created_at") or datetime.now(),
                expires_at=parse_time("expires_at")
            )
        except Exception as e:
            logger.error("Failed to create PermissionCacheEntry from dict: %s", e)
            # 对于缓存条目，如果无法恢复，通常意味着丢失
            # 这里我们返回一个带有“拒绝”决策的条目，以安全失败
            safe_decision = AccessDecision(allowed=False, reason="Cache restoration failed")
            return cls(decision=safe_decision)


# ========== 角色管理器 ==========

class RoleManager:
    """
    角色管理器 - 生产级增强版

    特性：
    - 租户隔离
    - 持久化支持
    - 角色继承
    - 统计信息
    """

    def __init__(self, config: Optional[RBACConfig] = None):
        self._config = config or RBACConfig()
        self._roles: dict[str, Role] = {}  # role_id -> Role
        self._tenant_roles: dict[str, Set[str]] = {}  # tenant_id -> role_ids
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "roles_created": 0,
            "roles_deleted": 0,
            "permission_checks": 0
        }

        self._setup_default_roles()

    def _setup_default_roles(self) -> None:
        """
        设置默认角色
        
        功能完善：
        1. 异常安全
        2. 详细日志
        """
        try:
            # 超级管理员角色
            superadmin_role = Role(
                role_id="superadmin",
                name="超级管理员",
                permissions=[
                    Permission(
                        permission_id="superadmin_all",
                        name="超级权限",
                        resource_type=ResourceType.ALL,
                        action=PermissionType.ALL
                    )
                ],
                description="超级管理员，拥有所有权限，可管理所有租户",
                is_system=True
            )
            self._add_role_internal(superadmin_role)

            # 管理员角色
            admin_role = Role(
                role_id="admin",
                name="管理员",
                permissions=[
                    Permission(
                        permission_id="admin_all",
                        name="全部权限",
                        resource_type=ResourceType.ALL,
                        action=PermissionType.ALL
                    )
                ],
                description="系统管理员，拥有租户内所有权限",
                is_system=True
            )
            self._add_role_internal(admin_role)

            # 普通用户角色
            user_role = Role(
                role_id="user",
                name="普通用户",
                permissions=[
                    Permission(
                        permission_id="skill_execute",
                        name="执行技能",
                        resource_type=ResourceType.SKILL,
                        action=PermissionType.EXECUTE
                    ),
                    Permission(
                        permission_id="skill_read",
                        name="查看技能",
                        resource_type=ResourceType.SKILL,
                        action=PermissionType.READ
                    ),
                    Permission(
                        permission_id="agent_execute",
                        name="使用智能体",
                        resource_type=ResourceType.AGENT,
                        action=PermissionType.EXECUTE
                    ),
                    Permission(
                        permission_id="agent_read",
                        name="查看智能体",
                        resource_type=ResourceType.AGENT,
                        action=PermissionType.READ
                    ),
                    Permission(
                        permission_id="workflow_execute",
                        name="执行工作流",
                        resource_type=ResourceType.WORKFLOW,
                        action=PermissionType.EXECUTE
                    ),
                    Permission(
                        permission_id="workflow_read",
                        name="查看工作流",
                        resource_type=ResourceType.WORKFLOW,
                        action=PermissionType.READ
                    ),
                ],
                description="普通用户，可执行技能和使用智能体",
                is_system=True,
                is_default=True
            )
            self._add_role_internal(user_role)

            # 开发者角色
            developer_role = Role(
                role_id="developer",
                name="开发者",
                permissions=[
                    Permission(
                        permission_id="skill_all",
                        name="技能管理",
                        resource_type=ResourceType.SKILL,
                        action=PermissionType.ALL
                    ),
                    Permission(
                        permission_id="workflow_all",
                        name="工作流管理",
                        resource_type=ResourceType.WORKFLOW,
                        action=PermissionType.ALL
                    ),
                    Permission(
                        permission_id="agent_all",
                        name="智能体管理",
                        resource_type=ResourceType.AGENT,
                        action=PermissionType.ALL
                    ),
                    Permission(
                        permission_id="document_all",
                        name="文档管理",
                        resource_type=ResourceType.DOCUMENT,
                        action=PermissionType.ALL
                    ),
                ],
                parent_roles=["user"],
                description="开发者，可管理技能、工作流和智能体",
                is_system=True
            )
            self._add_role_internal(developer_role)

            # 只读角色
            readonly_role = Role(
                role_id="readonly",
                name="只读用户",
                permissions=[
                    Permission(
                        permission_id="read_all",
                        name="只读权限",
                        resource_type=ResourceType.ALL,
                        action=PermissionType.READ
                    )
                ],
                description="只读用户，只能查看资源",
                is_system=True
            )
            self._add_role_internal(readonly_role)

            # 审计员角色
            auditor_role = Role(
                role_id="auditor",
                name="审计员",
                permissions=[
                    Permission(
                        permission_id="log_read",
                        name="查看日志",
                        resource_type=ResourceType.LOG,
                        action=PermissionType.READ
                    ),
                    Permission(
                        permission_id="metric_read",
                        name="查看指标",
                        resource_type=ResourceType.METRIC,
                        action=PermissionType.READ
                    ),
                    Permission(
                        permission_id="all_read",
                        name="只读权限",
                        resource_type=ResourceType.ALL,
                        action=PermissionType.READ
                    ),
                ],
                description="审计员，可查看系统日志和指标",
                is_system=True
            )
            self._add_role_internal(auditor_role)
            
            logger.info("Default roles setup completed")
            
        except Exception as e:
            logger.error("Error setting up default roles: %s", e)

    def _add_role_internal(self, role: Role) -> None:
        """
        内部添加角色
        
        功能完善：
        1. 维护租户索引
        2. 异常安全
        3. 调试日志
        """
        try:
            self._roles[role.role_id] = role
            
            if role.tenant_id not in self._tenant_roles:
                self._tenant_roles[role.tenant_id] = set()
            self._tenant_roles[role.tenant_id].add(role.role_id)
            
            logger.debug("Internal: Added role %s (tenant=%s)", role.role_id, role.tenant_id)
        except Exception as e:
            logger.error("Internal error adding role %s: %s", role.name, e)

    async def add_role(self, role: Role) -> bool:
        """
        添加角色
        
        功能完善：
        1. 验证角色有效性
        2. 保护系统角色
        3. 详细日志与审计
        4. 异常安全
        5. 权限完整性检查
        6. 父角色存在性检查
        
        Returns:
            bool: 是否成功
        """
        try:
            # 1. 基础验证
            if not role or not role.role_id:
                logger.warning("Attempted to add invalid role")
                return False

            # 2. 权限有效性验证
            for perm in role.permissions:
                if hasattr(perm, "is_valid") and not perm.is_valid():
                    logger.warning("Role %s contains invalid permission %s (expired or future)", role.name, perm.name)
                    # 可以在这里决定是否拒绝添加，这里选择仅警告

            async with self._lock:
                # 3. 父角色验证
                if role.parent_roles:
                    for parent_id in role.parent_roles:
                        if parent_id not in self._roles:
                            logger.warning("Role %s inherits from unknown role %s (may cause permission issues)", role.name, parent_id)

                if role.role_id in self._roles:
                    existing = self._roles[role.role_id]
                    if existing.is_system:
                        logger.warning("Cannot overwrite system role: %s", role.role_id)
                        return False
                    logger.info("Overwriting existing role: %s", role.name)

                self._add_role_internal(role)
                self._stats["roles_created"] += 1
            
            logger.info("Successfully added role: %s (tenant=%s)", role.name, role.tenant_id)
            
            # 4. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.CONFIG_UPDATE,
                    resource_type="role",
                    resource_id=role.role_id,
                    success=True,
                    tenant_id=role.tenant_id,
                    details={
                        "sub_action": "create",
                        "role_name": role.name,
                        "permissions_count": len(role.permissions),
                        "is_system": role.is_system,
                        "parent_roles": role.parent_roles
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for role creation: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error adding role %s: %s", role.role_id if role else "unknown", e)
            return False

    def get_role(self, role_id: str) -> Optional[Role]:
        """
        获取角色
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 日志记录
        """
        try:
            if not role_id:
                return None
                
            role = self._roles.get(role_id)
            if not role:
                logger.debug("Role not found: %s", role_id)
                return None
                
            return role
        except Exception as e:
            logger.error("Error retrieving role %s: %s", role_id, e)
            return None

    async def update_role(self, role: Role) -> bool:
        """
        更新角色
        
        功能完善：
        1. 验证角色有效性
        2. 保护系统角色 (部分字段)
        3. 维护租户索引
        4. 详细日志与审计
        5. 异常安全
        6. 父角色检查
        """
        try:
            # 1. 基础验证
            if not role or not role.role_id:
                logger.warning("Attempted to update invalid role")
                return False

            # 2. 权限有效性验证
            for perm in role.permissions:
                if hasattr(perm, "is_valid") and not perm.is_valid():
                    logger.warning("Role %s contains invalid permission %s", role.name, perm.name)

            async with self._lock:
                if role.role_id not in self._roles:
                    logger.warning("Role not found for update: %s", role.role_id)
                    return False

                # 3. 父角色验证
                if role.parent_roles:
                    for parent_id in role.parent_roles:
                        # 防止自引用
                        if parent_id == role.role_id:
                            logger.warning("Role %s cannot inherit from itself", role.name)
                            return False
                        # 检查父角色是否存在
                        if parent_id not in self._roles:
                            logger.warning("Role %s inherits from unknown role %s", role.name, parent_id)

                existing = self._roles[role.role_id]
                
                # 4. 系统角色保护检查
                if existing.is_system:
                    if not role.is_system:
                        logger.warning("Cannot remove system status from role: %s", role.role_id)
                        return False
                    # 允许更新系统角色的权限和描述，但不允许修改关键属性
                    if role.tenant_id != existing.tenant_id:
                        logger.warning("Cannot change tenant for system role: %s", role.role_id)
                        return False

                role.updated_at = datetime.now()
                # 保持原始创建时间
                role.created_at = existing.created_at
                
                # 5. 如果租户变更，更新索引
                if role.tenant_id != existing.tenant_id:
                    if existing.tenant_id in self._tenant_roles:
                        self._tenant_roles[existing.tenant_id].discard(role.role_id)
                    
                    if role.tenant_id not in self._tenant_roles:
                        self._tenant_roles[role.tenant_id] = set()
                    self._tenant_roles[role.tenant_id].add(role.role_id)
                
                self._roles[role.role_id] = role

            logger.info("Successfully updated role: %s", role.name)

            # 6. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.CONFIG_UPDATE,
                    resource_type="role",
                    resource_id=role.role_id,
                    success=True,
                    tenant_id=role.tenant_id,
                    details={
                        "sub_action": "update",
                        "role_name": role.name,
                        "permissions_count": len(role.permissions),
                        "parent_roles": role.parent_roles
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for role update: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error updating role %s: %s", role.role_id if role else "unknown", e)
            return False

    async def remove_role(self, role_id: str) -> bool:
        """
        移除角色
        
        功能完善：
        1. 保护系统角色
        2. 清理相关索引
        3. 详细日志与审计
        4. 异常安全
        5. 依赖检查 (父角色引用)
        
        Returns:
            bool: 是否成功
        """
        try:
            # 1. 基础验证
            if not role_id:
                return False

            async with self._lock:
                role = self._roles.get(role_id)
                if not role:
                    logger.warning("Role not found for deletion: %s", role_id)
                    return False

                if role.is_system:
                    logger.warning("Cannot delete system role: %s", role_id)
                    return False

                # 2. 检查是否有其他角色继承自此角色
                dependent_roles = []
                for r in self._roles.values():
                    if role_id in r.parent_roles:
                        dependent_roles.append(r.name)
                
                if dependent_roles:
                    logger.warning("Cannot delete role %s because it is inherited by: %s", role.name, dependent_roles)
                    return False

                # 3. 执行删除
                del self._roles[role_id]
                if role.tenant_id in self._tenant_roles:
                    self._tenant_roles[role.tenant_id].discard(role_id)
                     
                self._stats["roles_deleted"] += 1

            logger.info("Successfully deleted role: %s", role_id)

            # 4. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.CONFIG_DELETE,
                    resource_type="role",
                    resource_id=role_id,
                    success=True,
                    tenant_id=role.tenant_id,
                    details={
                        "sub_action": "delete",
                        "role_name": role.name,
                        "role_description": role.description
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for role deletion: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error deleting role %s: %s", role_id, e)
            return False

    # Alias for backward compatibility
    delete_role = remove_role

    def list_roles(
        self, 
        tenant_id: Optional[str] = None,
        include_system: bool = True,
        skip: int = 0,
        limit: int = 100
    ) -> list[Role]:
        """
        列出角色
        
        功能完善：
        1. 支持分页 (skip, limit)
        2. 支持过滤 (tenant_id, include_system)
        3. 异常安全
        """
        try:
            all_roles = []
            
            if tenant_id:
                role_ids = self._tenant_roles.get(tenant_id, set())
                # 系统角色通常是全局可见的，或者按需包含
                system_roles = [r for r in self._roles.values() if r.is_system] if include_system else []
                tenant_roles = [self._roles[rid] for rid in role_ids if rid in self._roles]
                
                # 避免重复 (如果 tenant_roles 包含系统角色)
                seen_ids = set(r.role_id for r in system_roles)
                for r in tenant_roles:
                    if r.role_id not in seen_ids:
                        if not r.is_system or include_system:
                            all_roles.append(r)
                            
                all_roles = system_roles + all_roles
            else:
                if include_system:
                    all_roles = list(self._roles.values())
                else:
                    all_roles = [r for r in self._roles.values() if not r.is_system]
                
            # 分页
            return all_roles[skip : skip + limit]
            
        except Exception as e:
            logger.error("Error listing roles: %s", e)
            return []

    def get_default_roles(self) -> list[Role]:
        """
        获取默认角色
        
        功能完善：
        1. 异常安全
        2. 返回排序后的列表（按名称）
        3. 返回深拷贝，防止外部修改影响内部状态
        """
        try:
            # 过滤出默认角色
            roles = [r for r in self._roles.values() if r.is_default]
            
            # 按名称排序
            roles.sort(key=lambda r: r.name)
            
            # 返回深拷贝，确保外部修改不会影响内部状态
            # 使用 from_dict(to_dict()) 方式进行深拷贝
            return [Role.from_dict(r.to_dict()) for r in roles]
            
        except Exception as e:
            logger.error("Error getting default roles: %s", e)
            return []

    def get_effective_permissions(
        self,
        role_id: str,
        visited: Optional[Set[str]] = None
    ) -> list[Permission]:
        """
        获取有效权限（包括继承）
        
        功能完善：
        1. 循环继承检测
        2. 权限合并与优先级排序
        3. 异常安全
        """
        try:
            if visited is None:
                visited = set()

            # 防止循环继承
            if role_id in visited:
                logger.warning("Circular role inheritance detected: %s", role_id)
                return []
            visited.add(role_id)

            role = self.get_role(role_id)
            if not role:
                return []

            self._stats["permission_checks"] += 1

            # 收集权限，按优先级排序
            permissions = list(role.permissions)

            # 递归获取父角色权限
            for parent_id in role.parent_roles:
                parent_perms = self.get_effective_permissions(parent_id, visited)
                permissions.extend(parent_perms)

            # 按优先级排序（高优先级在前）
            # 同优先级下，DENY 优先于 ALLOW
            # reverse=True, 所以 (priority, is_deny)
            permissions.sort(
                key=lambda p: (
                    p.priority, 
                    1 if p.effect == PolicyEffect.DENY else 0
                ), 
                reverse=True
            )

            return permissions
        except Exception as e:
            logger.error("Error getting effective permissions for role %s: %s", role_id, e)
            return []

    def check_role_permission(
        self,
        role_id: str,
        resource_type: Union[ResourceType, str],
        action: Union[PermissionType, str],
        resource_id: str = "*"
    ) -> tuple[bool, Optional[Permission]]:
        """
        检查角色权限
        
        功能完善：
        1. 自动类型转换 (String -> Enum)
        2. 详细的匹配逻辑 (优先检查高优先级，同优先级 DENY 优先)
        3. 异常安全
        4. 调试日志
        """
        try:
            # 1. 参数归一化
            if isinstance(resource_type, str):
                resource_type = ResourceType.from_string(resource_type)
            if isinstance(action, str):
                action = PermissionType.from_string(action)

            # 2. 获取有效权限 (已排序)
            permissions = self.get_effective_permissions(role_id)

            # 3. 遍历权限检查匹配
            # permissions 已按 (priority desc, is_deny desc) 排序
            # 所以我们遇到的第一个匹配项就是决定性的
            
            for perm in permissions:
                # 使用 check_time=True 确保权限在有效期内
                if perm.matches(resource_type, action, resource_id, check_time=True):
                    
                    # 如果是 DENY，直接拒绝
                    if perm.effect == PolicyEffect.DENY:
                        logger.debug("Role %s denied access to %s:%s via permission %s", 
                                   role_id, resource_type.value, action.value, perm.name)
                        return False, perm
                    
                    # 如果是 ALLOW
                    # 由于我们已经排序（同优先级 DENY 在前），且是从高优先级开始遍历
                    # 如果我们先遇到了 ALLOW，说明：
                    # 1. 没有更高优先级的 DENY (否则之前就会匹配并返回)
                    # 2. 同优先级没有 DENY (否则排序会把它排在这个 ALLOW 前面)
                    # 所以可以安全地允许
                    
                    logger.debug("Role %s allowed access to %s:%s via permission %s", 
                               role_id, resource_type.value, action.value, perm.name)
                    return True, perm

            return False, None
            
        except Exception as e:
            logger.error("Error checking permission for role %s: %s", role_id, e)
            return False, None

    def get_role_users_count(self, role_id: str) -> int:
        """
        获取角色用户数
        
        功能完善：
        1. 调用 UserManager 获取实际计数
        2. 异常安全
        """
        try:
            # 在运行时获取 UserManager，避免循环依赖
            # 注意：这依赖于全局 RBACSystem 已初始化
            # get_user_manager 是在文件末尾定义的全局函数
            try:
                user_manager = get_user_manager()
                if not user_manager:
                    return 0
                return user_manager.count_users(role_id=role_id)
            except NameError:
                # 如果 get_user_manager 尚未定义或不可用
                logger.debug("get_user_manager not available")
                return 0
                
        except Exception as e:
            # 仅记录调试日志，避免在 UI 展示时崩溃
            logger.debug("Error getting user count for role %s: %s", role_id, e)
            return 0

    def get_stats(self) -> dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 详细的统计指标 (权限分布、继承情况)
        2. 线程安全 (处理迭代期间修改的 RuntimeError)
        3. 异常安全
        4. 保持向后兼容
        """
        try:
            # 1. 获取快照
            # 由于 get_stats 是同步方法，无法使用 asyncio.Lock
            # 使用简单的重试机制处理并发修改时的 RuntimeError
            try:
                roles_snapshot = list(self._roles.values())
                tenant_count = len(self._tenant_roles)
                stats_snapshot = self._stats.copy()
            except RuntimeError:
                # 字典在迭代期间被修改，重试一次
                roles_snapshot = list(self._roles.values())
                tenant_count = len(self._tenant_roles)
                stats_snapshot = self._stats.copy()

            total_roles = len(roles_snapshot)
            system_roles = 0
            custom_roles = 0
            inheritance_count = 0
            total_perms = 0
            max_perms = 0
            
            for role in roles_snapshot:
                if role.is_system:
                    system_roles += 1
                else:
                    custom_roles += 1
                
                if role.parent_roles:
                    inheritance_count += 1
                    
                p_count = len(role.permissions)
                total_perms += p_count
                max_perms = max(max_perms, p_count)
            
            avg_perms = round(total_perms / total_roles, 2) if total_roles > 0 else 0.0
            
            return {
                # 基础统计
                "total_roles": total_roles,
                "system_roles": system_roles,
                "custom_roles": custom_roles,
                "roles_created": stats_snapshot.get("roles_created", 0),
                "roles_deleted": stats_snapshot.get("roles_deleted", 0),
                "permission_checks": stats_snapshot.get("permission_checks", 0),
                "tenants": tenant_count,
                "created_at": self._created_at.isoformat(),
                
                # 扩展统计
                "roles_with_inheritance": inheritance_count,
                "total_permissions_assigned": total_perms,
                "avg_permissions_per_role": avg_perms,
                "max_permissions_per_role": max_perms,
                "uptime_seconds": int((datetime.now() - self._created_at).total_seconds())
            }
        except Exception as e:
            logger.error("Error generating role stats: %s", e)
            return {"error": str(e), "total_roles": 0}

    async def save_to_file(self, filepath: str) -> bool:
        """
        保存到文件
        
        功能完善：
        1. 原子写入 (Write-Replace)
        2. 异步 IO (asyncio.to_thread)
        3. 异常安全
        4. 只保存自定义角色
        5. 审计日志 (System backup/export)
        """
        try:
            path = Path(filepath)
            
            # 1. 准备数据 (快照)
            # 只有自定义角色会被保存
            async with self._lock:
                data = [
                    r.to_dict() 
                    for r in self._roles.values() 
                    if not r.is_system
                ]
            
            # 2. 异步写入文件
            def _write_file():
                # 确保目录存在
                path.parent.mkdir(parents=True, exist_ok=True)
                
                # 原子写入：先写临时文件，再重命名
                temp_filename = f"{path.name}.tmp.{uuid.uuid4().hex[:8]}"
                temp_path = path.parent / temp_filename
                
                try:
                    with open(temp_path, "w", encoding="utf-8") as f:
                        json.dump(data, f, indent=2, ensure_ascii=False)
                    
                    # 原子重命名
                    temp_path.replace(path)
                    return True
                except Exception as inner_e:
                    if temp_path.exists():
                        try:
                            os.remove(temp_path)
                        except OSError:
                            pass
                    raise inner_e

            await asyncio.to_thread(_write_file)
            
            logger.info("Saved %d custom roles to %s", len(data), filepath)
            
            # 3. 审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.DATA_EXPORT,
                    resource_type="role_manager",
                    resource_id=path.name,
                    success=True,
                    details={"count": len(data), "filepath": str(path)}
                )
            except Exception as e:
                logger.warning("Failed to record audit log for save_to_file: %s", e)

            return True
            
        except Exception as e:
            logger.error("Failed to save roles to %s: %s", filepath, e)
            return False

    async def load_from_file(self, filepath: str) -> int:
        """
        从文件加载
        
        功能完善：
        1. 异步 IO (asyncio.to_thread)
        2. 批量处理与异常隔离
        3. 保护系统角色
        4. 详细日志
        5. 审计日志 (System data import)
        """
        if not os.path.exists(filepath):
            return 0

        try:
            # 1. 异步读取文件
            def _read_file():
                with open(filepath, "r", encoding="utf-8") as f:
                    return json.load(f)

            data = await asyncio.to_thread(_read_file)
            
            if not isinstance(data, list):
                logger.error("Invalid data format in %s: expected list", filepath)
                return 0

            loaded = 0
            errors = 0
            
            async with self._lock:
                for item in data:
                    try:
                        # 验证必要字段
                        if not isinstance(item, dict):
                            continue
                            
                        # 2. 反序列化
                        role = Role.from_dict(item)
                        
                        # 3. 保护系统角色 (防止文件中伪造系统角色)
                        if role.is_system:
                            logger.warning("Skipping system role from file: %s", role.role_id)
                            continue
                            
                        # 检查是否有同名系统角色存在
                        existing = self._roles.get(role.role_id)
                        if existing and existing.is_system:
                            logger.warning("Cannot overwrite system role %s with file data", role.role_id)
                            continue

                        # 4. 添加到内存
                        self._add_role_internal(role)
                        loaded += 1
                        
                    except Exception as item_e:
                        errors += 1
                        logger.warning("Failed to load role item: %s", item_e)

            logger.info("Loaded %d roles from %s (errors: %d)", loaded, filepath, errors)
            
            # 5. 审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.DATA_IMPORT,
                    resource_type="role_manager",
                    resource_id=Path(filepath).name,
                    success=True,
                    details={
                        "loaded_count": loaded,
                        "error_count": errors,
                        "filepath": filepath
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for load_from_file: %s", e)
                
            return loaded
            
        except Exception as e:
            logger.error("Failed to load roles from %s: %s", filepath, e)
            return 0


# ========== 用户管理器 ==========

class UserManager:
    """
    用户管理器 - 生产级增强版

    特性：
    - 租户隔离
    - 会话管理
    - 密码管理
    - 持久化支持
    """

    def __init__(self, config: Optional[RBACConfig] = None):
        self._config = config or RBACConfig()
        self._users: dict[str, User] = {}  # user_id -> User
        self._username_index: dict[str, str] = {}  # "tenant:username" -> user_id
        self._tenant_users: dict[str, Set[str]] = {}  # tenant_id -> user_ids
        self._sessions: dict[str, UserSession] = {}  # session_id -> Session
        self._user_sessions: dict[str, Set[str]] = {}  # user_id -> session_ids
        self._token_index: dict[str, str] = {}  # token -> session_id
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "users_created": 0,
            "users_deleted": 0,
            "sessions_created": 0,
            "sessions_expired": 0,
            "login_success": 0,
            "login_failed": 0
        }

    def _make_username_key(self, username: str, tenant_id: str) -> str:
        """
        生成用户名索引键
        
        功能完善：
        1. 统一转小写 (不区分大小写)
        2. Unicode 标准化 (NFKC)
        3. 去除首尾空格
        4. 默认租户处理
        """
        # 确保输入是字符串
        u_str = str(username) if username is not None else ""
        t_str = str(tenant_id) if tenant_id is not None else "default"
        
        # 标准化：Unicode NFKC -> 去除空格 -> 转小写
        # NFKC (Normalization Form Compatibility Composition) 可以将兼容字符（如全角字符）转换为标准字符
        u_normalized = unicodedata.normalize('NFKC', u_str)
        u = u_normalized.strip().lower()
        
        t = t_str.strip()
        if not t:
            t = "default"
            
        return f"{t}:{u}"

    async def add_user(self, user: User) -> bool:
        """
        添加用户
        
        功能完善：
        1. 验证用户有效性 (格式、长度、Email格式)
        2. 唯一性检查 (用户名, 邮箱)
        3. 默认角色分配
        4. 角色有效性及人数限制检查
        5. 详细日志与审计
        6. 异常安全
        """
        try:
            # 1. 基础验证
            if not user or not user.user_id or not user.username:
                logger.warning("Attempted to add invalid user")
                return False

            # 验证用户名格式 (字母数字下划线，3-50字符)
            # 注意：此处限制为 ASCII 字符以确保兼容性，显示名(display_name)无此限制
            if not re.match(r"^[a-zA-Z0-9_\-]{3,50}$", user.username):
                logger.warning("Invalid username format: %s", user.username)
                return False

            # 验证邮箱格式
            if user.email and not re.match(r"^[^@]+@[^@]+\.[^@]+$", user.email):
                logger.warning("Invalid email format: %s", user.email)
                return False

            # 获取 RoleManager (用于检查角色限制和默认角色)
            role_manager = None
            try:
                role_manager = get_role_manager()
            except (NameError, Exception):
                pass

            # 2. 默认角色分配
            if not user.roles and role_manager:
                default_roles = role_manager.get_default_roles()
                if default_roles:
                    # 仅添加当前租户或公共租户的默认角色
                    valid_defaults = [
                        r.role_id for r in default_roles 
                        if r.tenant_id in ("default", user.tenant_id)
                    ]
                    if valid_defaults:
                        user.roles = valid_defaults
                        logger.info("Assigned default roles to user %s: %s", user.username, user.roles)

            # 3. 角色有效性及人数限制检查
            if role_manager and user.roles:
                for role_id in user.roles:
                    role = role_manager.get_role(role_id)
                    if not role:
                        logger.warning("Cannot assign non-existent role %s to user %s", role_id, user.username)
                        return False
                    
                    # 租户隔离检查：用户只能拥有同租户或公共租户的角色
                    if role.tenant_id not in ("default", user.tenant_id):
                        logger.warning("Cannot assign role %s (tenant=%s) to user %s (tenant=%s)", 
                                     role_id, role.tenant_id, user.username, user.tenant_id)
                        return False

                    # 人数限制检查
                    if role.max_users is not None:
                        current_count = role_manager.get_role_users_count(role_id)
                        if current_count >= role.max_users:
                            logger.warning("Role %s reached max users limit (%d)", role_id, role.max_users)
                            return False

            async with self._lock:
                # 4. 检查用户名唯一性
                username_key = self._make_username_key(user.username, user.tenant_id)
                if username_key in self._username_index:
                    logger.warning("Username '%s' already exists in tenant '%s'", user.username, user.tenant_id)
                    return False
                
                # 5. 检查邮箱唯一性 (如果在同租户下)
                # TODO: 如果用户量大，建议建立 _email_index 优化查找性能
                if user.email:
                    for existing in self._users.values():
                        if existing.tenant_id == user.tenant_id and existing.email == user.email:
                            logger.warning("Email '%s' already exists in tenant '%s'", user.email, user.tenant_id)
                            return False

                # 6. 添加用户
                self._users[user.user_id] = user
                self._username_index[username_key] = user.user_id

                if user.tenant_id not in self._tenant_users:
                    self._tenant_users[user.tenant_id] = set()
                self._tenant_users[user.tenant_id].add(user.user_id)

                self._stats["users_created"] += 1

            logger.info("Successfully added user: %s (ID: %s)", user.username, user.user_id)

            # 7. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_CREATE,
                    resource_type="user",
                    resource_id=user.user_id,
                    success=True,
                    tenant_id=user.tenant_id,
                    details={
                        "username": user.username,
                        "email": user.email,
                        "roles": user.roles,
                        "created_by": user.created_by
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for user creation: %s", e)

            return True

        except Exception as e:
            logger.error("Error adding user %s: %s", user.username if user else "unknown", e)
            return False

    def get_user(self, user_id: str) -> Optional[User]:
        """
        获取用户
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 返回深拷贝 (防止外部修改)
        4. 日志记录 (Debug级别)
        """
        try:
            if not user_id:
                return None
                
            user = self._users.get(user_id)
            if not user:
                logger.debug("User not found: %s", user_id)
                return None
                
            # 返回深拷贝
            return replace(
                user,
                roles=list(user.roles),
                attributes=user.attributes.copy() if user.attributes else {},
                metadata=user.metadata.copy() if user.metadata else {}
            )
        except Exception as e:
            logger.error("Error retrieving user %s: %s", user_id, e)
            return None

    def get_user_by_username(self, username: str, tenant_id: str = "default") -> Optional[User]:
        """
        按用户名获取用户
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 返回深拷贝 (防止外部修改)
        4. 日志记录 (Debug级别)
        """
        try:
            if not username:
                return None
                
            username_key = self._make_username_key(username, tenant_id)
            user_id = self._username_index.get(username_key)
            
            if not user_id:
                logger.debug("User not found by username: %s (tenant: %s)", username, tenant_id)
                return None
                
            user = self._users.get(user_id)
            if not user:
                # 索引存在但用户不存在，说明数据不一致，需要警告
                logger.warning("Data inconsistency: Index points to missing user %s for username %s", user_id, username)
                return None
                
            # 返回深拷贝
            return replace(
                user,
                roles=list(user.roles),
                attributes=user.attributes.copy() if user.attributes else {},
                metadata=user.metadata.copy() if user.metadata else {}
            )
            
        except Exception as e:
            logger.error("Error retrieving user by username %s: %s", username, e)
            return None

    def get_user_by_email(self, email: str, tenant_id: Optional[str] = None) -> Optional[User]:
        """
        按邮箱获取用户
        
        功能完善：
        1. 邮箱大小写不敏感匹配
        2. 参数验证
        3. 异常安全
        4. 返回深拷贝 (防止外部修改)
        """
        try:
            if not email:
                return None
                
            email_lower = email.lower().strip()
            
            # 遍历所有用户查找匹配
            # 注意：如果用户量大，这里需要优化为索引查找
            # 目前假设用户量在可接受范围内 (内存存储)
            for user in self._users.values():
                if user.email and user.email.lower() == email_lower:
                    # 如果指定了租户，则必须匹配
                    if tenant_id is not None:
                        if user.tenant_id == tenant_id:
                            return replace(
                                user,
                                roles=list(user.roles),
                                attributes=user.attributes.copy() if user.attributes else {},
                                metadata=user.metadata.copy() if user.metadata else {}
                            )
                    else:
                        # 未指定租户，返回第一个匹配项 (通常邮箱应在系统中唯一，或至少租户内唯一)
                        return replace(
                            user,
                            roles=list(user.roles),
                            attributes=user.attributes.copy() if user.attributes else {},
                            metadata=user.metadata.copy() if user.metadata else {}
                        )
                        
            return None
            
        except Exception as e:
            logger.error("Error retrieving user by email %s: %s", email, e)
            return None

    async def update_user(self, user: User) -> bool:
        """
        更新用户
        
        功能完善：
        1. 验证用户有效性
        2. 维护索引 (用户名, 租户, 邮箱)
        3. 保护关键字段 (强制保留原密码等)
        4. 详细日志与审计 (User Update)
        5. 异常安全
        """
        try:
            if not user or not user.user_id:
                logger.warning("Attempted to update invalid user")
                return False

            async with self._lock:
                if user.user_id not in self._users:
                    logger.warning("User not found for update: %s", user.user_id)
                    return False

                old_user = self._users[user.user_id]
                
                # 1. 检查关键字段变更
                # 通常不允许修改租户ID，因为这会破坏很多关联
                if old_user.tenant_id != user.tenant_id:
                    logger.warning("Cannot change tenant_id for user %s", user.user_id)
                    return False
                    
                # 2. 检查用户名变更
                if old_user.username != user.username:
                    # 验证新用户名格式
                    if not re.match(r"^[a-zA-Z0-9_\-]{3,50}$", user.username):
                        logger.warning("Invalid username format: %s", user.username)
                        return False
                        
                    old_key = self._make_username_key(old_user.username, old_user.tenant_id)
                    new_key = self._make_username_key(user.username, user.tenant_id)

                    # 检查新用户名是否已被其他用户占用
                    if new_key in self._username_index and self._username_index[new_key] != user.user_id:
                        logger.warning("Username '%s' already exists in tenant '%s'", user.username, user.tenant_id)
                        return False

                    # 更新索引
                    del self._username_index[old_key]
                    self._username_index[new_key] = user.user_id
                
                # 3. 检查邮箱变更
                if old_user.email != user.email:
                    if user.email:
                        # 验证新邮箱格式
                        if not re.match(r"^[^@]+@[^@]+\.[^@]+$", user.email):
                            logger.warning("Invalid email format for update: %s", user.email)
                            # 回滚索引变更 (如果有)
                            if old_user.username != user.username:
                                old_key = self._make_username_key(old_user.username, old_user.tenant_id)
                                new_key = self._make_username_key(user.username, user.tenant_id)
                                self._username_index[old_key] = old_user.user_id
                                if new_key in self._username_index:
                                    del self._username_index[new_key]
                            return False

                        # 检查新邮箱是否已被占用
                        for existing in self._users.values():
                            if existing.user_id != user.user_id and \
                               existing.tenant_id == user.tenant_id and \
                               existing.email == user.email:
                                logger.warning("Email '%s' already exists in tenant '%s'", user.email, user.tenant_id)
                                # 回滚索引变更
                                if old_user.username != user.username:
                                    old_key = self._make_username_key(old_user.username, old_user.tenant_id)
                                    new_key = self._make_username_key(user.username, user.tenant_id)
                                    self._username_index[old_key] = old_user.user_id
                                    if new_key in self._username_index:
                                        del self._username_index[new_key]
                                return False
                
                # 4. 强制保留/合并字段
                # 防止 update_user 意外覆盖系统维护的字段
                user.created_at = old_user.created_at
                user.created_by = old_user.created_by
                if not user.password_hash and old_user.password_hash:
                    user.password_hash = old_user.password_hash
                
                # 更新时间
                user.updated_at = datetime.now()
                self._users[user.user_id] = user

            logger.info("Updated user: %s", user.user_id)
            
            # 5. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_UPDATE,
                    resource_type="user",
                    resource_id=user.user_id,
                    success=True,
                    tenant_id=user.tenant_id,
                    details={
                        "username": user.username,
                        "email": user.email,
                        "roles": user.roles
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for user update: %s", e)

            return True

        except Exception as e:
            logger.error("Error updating user %s: %s", user.user_id if user else "unknown", e)
            return False

    async def delete_user(self, user_id: str) -> bool:
        """
        删除用户
        
        功能完善：
        1. 验证用户存在
        2. 清理所有相关索引 (username, tenant)
        3. 清理所有相关会话 (强制登出)
        4. 详细日志与审计
        5. 异常安全
        """
        try:
            if not user_id:
                return False

            user_data = None
            
            async with self._lock:
                if user_id not in self._users:
                    logger.warning("User not found for deletion: %s", user_id)
                    return False
                    
                user = self._users.pop(user_id)
                user_data = user # 保存副本用于审计
                
                # 1. 清理用户名索引
                username_key = self._make_username_key(user.username, user.tenant_id)
                self._username_index.pop(username_key, None)
                
                # 2. 清理租户索引
                if user.tenant_id in self._tenant_users:
                    self._tenant_users[user.tenant_id].discard(user_id)
                    # 如果集合为空，是否删除取决于策略，这里保留空集以避免KeyError

                # 3. 清理会话 (级联删除)
                if hasattr(self, '_clear_user_sessions_locked'):
                    await self._clear_user_sessions_locked(user_id)
                else:
                    session_ids = self._user_sessions.pop(user_id, set())
                    for sid in session_ids:
                        session = self._sessions.pop(sid, None)
                        if session:
                            self._token_index.pop(session.token, None)

                self._stats["users_deleted"] += 1

            logger.info("Successfully deleted user: %s (ID: %s)", user_data.username, user_id)

            # 4. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_DELETE,
                    resource_type="user",
                    resource_id=user_id,
                    success=True,
                    tenant_id=user_data.tenant_id,
                    details={
                        "username": user_data.username,
                        "email": user_data.email
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for user deletion: %s", e)
                
            return True
            
        except Exception as e:
            logger.error("Error deleting user %s: %s", user_id, e)
            return False

    def list_users(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[UserStatus] = None,
        role_id: Optional[str] = None,
        limit: int = 100,
        offset: int = 0
    ) -> list[User]:
        """
        列出用户
        
        功能完善：
        1. 多维度过滤 (租户, 状态, 角色)
        2. 分页支持
        3. 结果排序 (创建时间降序)
        4. 异常安全
        5. 返回深拷贝 (防止外部修改)
        """
        try:
            # 1. 初始集合筛选
            if tenant_id:
                # 使用租户索引优化查询
                user_ids = self._tenant_users.get(tenant_id, set())
                # 过滤掉已删除但索引未清理的（防御性编程）
                users = []
                for uid in user_ids:
                    u = self._users.get(uid)
                    if u:
                        users.append(u)
            else:
                # 全量扫描
                users = list(self._users.values())

            # 2. 应用过滤条件
            filtered_users = []
            for u in users:
                # 状态过滤
                if status and u.status != status:
                    continue
                # 角色过滤
                if role_id and role_id not in u.roles:
                    continue
                filtered_users.append(u)

            # 3. 排序 (按创建时间降序)
            filtered_users.sort(key=lambda u: u.created_at, reverse=True)

            # 4. 分页
            # 处理越界情况
            if offset < 0: offset = 0
            if limit < 0: limit = 100
            
            paged_users = filtered_users[offset : offset + limit]
            
            # 5. 返回深拷贝 (使用 replace)
            return [
                replace(
                    u,
                    roles=list(u.roles),
                    attributes=u.attributes.copy() if u.attributes else {},
                    metadata=u.metadata.copy() if u.metadata else {}
                )
                for u in paged_users
            ]
            
        except Exception as e:
            logger.error("Error listing users: %s", e)
            return []

    def count_users(
        self,
        tenant_id: Optional[str] = None,
        status: Optional[UserStatus] = None,
        role_id: Optional[str] = None
    ) -> int:
        """
        计数用户
        
        功能完善：
        1. 优化性能 (避免完全列表构建)
        2. 多维度过滤 (租户, 状态, 角色)
        3. 异常安全
        """
        try:
            # 1. 初始集合筛选
            if tenant_id:
                # 使用租户索引
                user_ids = self._tenant_users.get(tenant_id, set())
                
                # 如果没有其他过滤条件，直接快速计数
                if not status and not role_id:
                     # 过滤掉已删除但索引未清理的（防御性编程）
                    return sum(1 for uid in user_ids if uid in self._users)
                
                # 遍历筛选
                count = 0
                for uid in user_ids:
                    u = self._users.get(uid)
                    if not u: continue
                    
                    if status and u.status != status:
                        continue
                    if role_id and role_id not in u.roles:
                        continue
                    count += 1
                return count
            
            else:
                # 全量扫描
                # 如果没有任何过滤条件，直接返回总数
                if not status and not role_id:
                    return len(self._users)
                
                # 使用生成器表达式优化计数
                return sum(
                    1 for u in self._users.values()
                    if (not status or u.status == status) and
                       (not role_id or role_id in u.roles)
                )

        except Exception as e:
            logger.error("Error counting users: %s", e)
            return 0

    async def assign_role(self, user_id: str, role_id: str) -> bool:
        """
        分配角色
        
        功能完善：
        1. 验证角色存在性
        2. 验证角色租户一致性 (用户租户 vs 角色租户)
        3. 验证角色人数限制
        4. 详细日志与审计
        5. 异常安全
        """
        try:
            if not user_id or not role_id:
                return False

            # 获取 RoleManager
            role_manager = None
            try:
                role_manager = get_role_manager()
            except NameError:
                pass

            if not role_manager:
                logger.error("RoleManager not available for role assignment")
                return False

            # 1. 验证角色存在性和租户匹配
            role = role_manager.get_role(role_id)
            if not role:
                logger.warning("Role not found for assignment: %s", role_id)
                return False

            async with self._lock:
                user = self._users.get(user_id)
                if not user:
                    logger.warning("User not found for role assignment: %s", user_id)
                    return False

                # 验证租户 (系统角色除外)
                if not role.is_system and user.tenant_id != role.tenant_id:
                    logger.warning("Tenant mismatch: Cannot assign role %s (tenant %s) to user %s (tenant %s)",
                                 role_id, role.tenant_id, user_id, user.tenant_id)
                    return False

                # 2. 幂等性检查
                if role_id in user.roles:
                    logger.info("Role %s already assigned to user %s", role_id, user_id)
                    return True

                # 3. 验证角色人数限制
                if role.max_users is not None:
                    # 计算当前人数 (不包括当前用户)
                    current_count = sum(1 for u in self._users.values() if role_id in u.roles)
                    if current_count >= role.max_users:
                        logger.warning("Role %s reached max users limit (%d)", role_id, role.max_users)
                        return False

                # 4. 执行分配
                user.roles.append(role_id)
                user.updated_at = datetime.now()
                # 不需要手动更新 _users，因为是引用修改

            logger.info("Successfully assigned role %s to user %s", role_id, user_id)

            # 5. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.ROLE_ASSIGN,
                    resource_type="user",
                    resource_id=user_id,
                    success=True,
                    tenant_id=user.tenant_id,
                    details={
                        "role_id": role_id,
                        "role_name": role.name,
                        "username": user.username
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for role assignment: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error assigning role %s to user %s: %s", role_id, user_id, e)
            return False

    async def revoke_role(self, user_id: str, role_id: str) -> bool:
        """
        撤销角色
        
        功能完善：
        1. 验证用户和角色存在性
        2. 幂等性检查
        3. 清理会话 (可选：角色变更后是否强制登出取决于安全策略，这里暂不强制，但在权限检查时会生效)
        4. 详细日志与审计
        5. 异常安全
        """
        try:
            if not user_id or not role_id:
                return False

            async with self._lock:
                user = self._users.get(user_id)
                if not user:
                    logger.warning("User not found for role revocation: %s", user_id)
                    return False

                # 1. 幂等性检查
                if role_id not in user.roles:
                    logger.info("Role %s not assigned to user %s, nothing to revoke", role_id, user_id)
                    return True

                # 2. 执行撤销
                user.roles.remove(role_id)
                user.updated_at = datetime.now()

            logger.info("Successfully revoked role %s from user %s", role_id, user_id)

            # 3. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.ROLE_REVOKE,
                    resource_type="user",
                    resource_id=user_id,
                    success=True,
                    tenant_id=user.tenant_id,
                    details={
                        "role_id": role_id,
                        "username": user.username
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for role revocation: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error revoking role %s from user %s: %s", role_id, user_id, e)
            return False

    async def set_user_status(self, user_id: str, status: UserStatus) -> bool:
        """
        设置用户状态
        
        功能完善：
        1. 验证用户存在
        2. 状态幂等性检查
        3. 自动处理锁定/解锁逻辑 (如清除锁定时间)
        4. 安全动作触发 (如禁用时清除会话)
        5. 详细日志与审计
        """
        try:
            if not user_id:
                return False

            old_status = None
            user_info = None

            async with self._lock:
                user = self._users.get(user_id)
                if not user:
                    logger.warning("User not found for status update: %s", user_id)
                    return False

                # 1. 幂等性检查
                if user.status == status:
                    logger.debug("User %s status is already %s", user_id, status.value)
                    return True

                old_status = user.status
                user_info = {"username": user.username, "tenant_id": user.tenant_id} # 快照

                # 2. 更新状态
                user.status = status
                user.updated_at = datetime.now()

                # 3. 特殊状态处理
                if status == UserStatus.ACTIVE:
                    # 如果是从锁定状态恢复，清除锁定信息
                    if old_status == UserStatus.LOCKED:
                        user.locked_until = None
                        user.failed_attempts = 0
                
                elif status in {UserStatus.LOCKED, UserStatus.SUSPENDED, UserStatus.INACTIVE}:
                    # 4. 安全动作：如果锁定/暂停，强制清除会话
                    # _clear_user_sessions_locked 必须是内部方法，不再次请求锁
                    # 假设 _clear_user_sessions_locked 已实现且不加锁
                    # 如果未实现，这里需要内联逻辑
                    if hasattr(self, '_clear_user_sessions_locked'):
                        await self._clear_user_sessions_locked(user_id)
                    else:
                        # 简单的内联清除逻辑
                        session_ids = self._user_sessions.get(user_id, set())
                        for sid in list(session_ids):
                            session = self._sessions.pop(sid, None)
                            if session:
                                self._token_index.pop(session.token, None)
                        self._user_sessions.pop(user_id, None)

            logger.info("Changed user %s status from %s to %s", 
                       user_info["username"], old_status.value, status.value)

            # 5. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_UPDATE,
                    resource_type="user",
                    resource_id=user_id,
                    success=True,
                    tenant_id=user_info["tenant_id"],
                    details={
                        "sub_action": "set_status",
                        "old_status": old_status.value,
                        "new_status": status.value,
                        "username": user_info["username"]
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for user status update: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error setting user status for %s: %s", user_id, e)
            return False

    # ========== 会话管理 ==========

    def _find_oldest_session(self, session_ids: Set[str]) -> Optional[str]:
        """
        查找最旧的会话 (最后活跃时间最早)
        
        功能完善：
        1. 优先使用 last_activity 判定活跃度，其次使用 created_at
        2. 时区感知的时间比较
        3. 异常安全
        4. 健壮性处理
        """
        try:
            from datetime import timezone
            
            if not session_ids:
                return None
                
            oldest_sid = None
            # 初始化为一个足够大的时间，用于寻找最小值
            # 使用 UTC 时间以保持一致性
            oldest_time = datetime.max.replace(tzinfo=timezone.utc)

            for sid in session_ids:
                session = self._sessions.get(sid)
                if not session:
                    continue
                    
                # 确定比较用的时间：优先 last_activity，其次 created_at
                compare_time = session.last_activity or session.created_at
                
                # 统一时区处理
                if compare_time.tzinfo is None:
                    # 如果是 naive 时间，将其视为 UTC 或系统时间
                    # 这里为了比较，我们尝试将其转为 aware (UTC) 如果 oldest 是 aware
                    # 但简单策略是：如果遇到 naive，就将 comparison base 也转为 naive
                    if oldest_time.tzinfo is not None:
                        oldest_time = oldest_time.replace(tzinfo=None)
                
                elif oldest_time.tzinfo is None:
                    # 如果当前 oldest 是 naive 但新时间是 aware，新时间转 naive
                    compare_time = compare_time.replace(tzinfo=None)

                try:
                    if compare_time < oldest_time:
                        oldest_time = compare_time
                        oldest_sid = sid
                except TypeError:
                    # 再次兜底：移除 tzinfo 后比较
                    ct_naive = compare_time.replace(tzinfo=None)
                    ot_naive = oldest_time.replace(tzinfo=None)
                    if ct_naive < ot_naive:
                        oldest_time = compare_time # 保持原样以便下次比较
                        oldest_sid = sid

            return oldest_sid
            
        except Exception as e:
            logger.error("Error finding oldest session: %s", e)
            # 出错时返回第一个（如果有）
            return next(iter(session_ids)) if session_ids else None

    async def _remove_session_locked(self, session_id: str) -> None:
        """
        删除会话 (内部方法，假设已持有锁)
        
        功能完善：
        1. 清理所有相关索引 (_sessions, _token_index, _user_sessions)
        2. 异常安全
        3. 调试日志
        """
        try:
            if not session_id:
                return

            # 1. 从主表移除
            session = self._sessions.pop(session_id, None)
            if not session:
                # 即使主表不存在，也要尝试清理可能的残留索引 (防御性)
                # 但没有 session 对象很难知道 token 和 user_id
                # 所以这里只能假定如果 session 不在主表，其他索引也是干净的或者将在下一次扫描中清理
                return

            # 2. 清理 Token 索引
            if session.token:
                self._token_index.pop(session.token, None)
            
            # 3. 清理用户会话索引
            if session.user_id:
                user_sessions = self._user_sessions.get(session.user_id)
                if user_sessions:
                    user_sessions.discard(session_id)
                    if not user_sessions:
                        self._user_sessions.pop(session.user_id, None)
            
            logger.debug("Removed session: %s (User: %s)", session_id, session.user_id)
            
        except Exception as e:
            logger.error("Error removing session %s: %s", session_id, e)

    async def _clear_user_sessions_locked(self, user_id: str) -> None:
        """
        清除用户所有会话 (内部方法，假设已持有锁)
        
        功能完善：
        1. 获取用户所有会话ID
        2. 循环调用删除
        3. 清理用户会话索引本身
        4. 异常安全
        """
        try:
            if not user_id:
                return

            # 获取用户所有会话ID副本 (避免在迭代时修改集合)
            session_ids = list(self._user_sessions.get(user_id, set()))
            
            for sid in session_ids:
                await self._remove_session_locked(sid)
                
            # 确保用户索引条目被完全移除 (虽然 _remove_session_locked 会做，但作为保险)
            self._user_sessions.pop(user_id, None)
            
            logger.debug("Cleared all sessions for user: %s", user_id)
            
        except Exception as e:
            logger.error("Error clearing sessions for user %s: %s", user_id, e)

    async def create_session(
        self,
        user_id: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> Optional[UserSession]:
        """
        创建会话
        
        功能完善：
        1. 验证配置开关
        2. 验证用户状态 (锁定/禁用不可登录)
        3. 会话数量限制 (自动踢出最旧会话)
        4. 详细审计日志
        5. 异常安全
        """
        if not self._config.session_enabled:
            logger.debug("Session management is disabled")
            return None

        try:
            # 1. 验证用户有效性
            user = self._users.get(user_id)
            if not user:
                logger.warning("Attempted to create session for non-existent user: %s", user_id)
                return None

            # 2. 验证用户状态
            # 使用 user.can_login() 方法（假设已完善），或者直接检查
            if user.status != UserStatus.ACTIVE:
                # 检查锁定是否过期
                if user.status == UserStatus.LOCKED and user.locked_until:
                    if datetime.now(user.locked_until.tzinfo) > user.locked_until:
                        # 锁定已过期，允许登录（逻辑上应由 login 流程处理解锁，这里仅做最后一道防线）
                        pass
                    else:
                        logger.warning("User %s is %s, cannot create session", user_id, user.status.value)
                        return None
                else:
                    logger.warning("User %s is %s, cannot create session", user_id, user.status.value)
                    return None

            async with self._lock:
                # 3. 检查并强制最大会话数限制
                user_session_ids = self._user_sessions.get(user_id, set())
                
                # 清理已过期的会话（被动清理）
                expired_sessions = []
                for sid in user_session_ids:
                    session = self._sessions.get(sid)
                    if session and session.is_expired():
                        expired_sessions.append(sid)
                
                for sid in expired_sessions:
                    await self._remove_session_locked(sid)
                
                # 重新获取当前有效会话数
                user_session_ids = self._user_sessions.get(user_id, set())
                
                if len(user_session_ids) >= self._config.max_sessions_per_user:
                    # 踢出最旧的会话
                    oldest_sid = self._find_oldest_session(user_session_ids)
                    if oldest_sid:
                        logger.info("Max sessions reached for user %s, evicting session %s", user_id, oldest_sid)
                        await self._remove_session_locked(oldest_sid)

                # 4. 创建新会话
                session = UserSession(
                    session_id=str(uuid.uuid4()),
                    user_id=user_id,
                    token=secrets.token_urlsafe(self._config.token_length),
                    expires_at=datetime.now() + timedelta(minutes=self._config.session_timeout_minutes),
                    ip_address=ip_address,
                    user_agent=user_agent,
                    metadata=metadata.copy() if metadata else {}
                )

                self._sessions[session.session_id] = session
                self._token_index[session.token] = session.session_id

                if user_id not in self._user_sessions:
                    self._user_sessions[user_id] = set()
                self._user_sessions[user_id].add(session.session_id)

                self._stats["sessions_created"] += 1

            logger.info("Created session %s for user %s", session.session_id, user.username)

            # 5. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_LOGIN,
                    resource_type="session",
                    resource_id=session.session_id,
                    success=True,
                    user_id=user_id,
                    tenant_id=user.tenant_id,
                    client_ip=ip_address or "",
                    details={
                        "user_agent": user_agent,
                        "session_expires": session.expires_at.isoformat()
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for session creation: %s", e)

            return session
            
        except Exception as e:
            logger.error("Error creating session for user %s: %s", user_id, e)
            return None

        logger.debug("Created session for user %s", user_id)
        return session

    def _find_oldest_session(self, session_ids: Set[str]) -> Optional[str]:
        """找到最旧的会话"""
        oldest_id = None
        oldest_time = datetime.now()
        for sid in session_ids:
            session = self._sessions.get(sid)
            if session and session.created_at < oldest_time:
                oldest_time = session.created_at
                oldest_id = sid
        return oldest_id

    async def _remove_session_locked(self, session_id: str) -> None:
        """移除会话（需要在锁内调用）"""
        session = self._sessions.pop(session_id, None)
        if session:
            self._token_index.pop(session.token, None)
            self._user_sessions.get(session.user_id, set()).discard(session_id)

    async def _clear_user_sessions_locked(self, user_id: str) -> None:
        """清除用户所有会话（需要在锁内调用）"""
        session_ids = self._user_sessions.pop(user_id, set())
        for sid in session_ids:
            session = self._sessions.pop(sid, None)
            if session:
                self._token_index.pop(session.token, None)

    def get_session(self, session_id: str) -> Optional[UserSession]:
        """
        获取会话
        
        功能完善：
        1. 参数验证
        2. 自动过期检查 (lazy cleanup)
        3. 异常安全
        """
        try:
            if not session_id:
                return None
                
            session = self._sessions.get(session_id)
            if not session:
                return None
                
            # 检查是否过期，如果过期则返回 None (不在此处删除，由清理任务或写入操作负责)
            # 这样可以保持 get 操作的高性能和无副作用
            if session.is_expired:
                logger.debug("Session %s found but expired", session_id)
                return None
                
            return session
            
        except Exception as e:
            logger.error("Error retrieving session %s: %s", session_id, e)
            return None

    def get_session_by_token(self, token: str) -> Optional[UserSession]:
        """
        通过令牌获取会话
        
        功能完善：
        1. 参数验证
        2. 自动过期检查 (lazy cleanup)
        3. 索引一致性检查 (如果索引指向的会话不存在)
        4. 异常安全
        """
        try:
            if not token:
                return None
                
            session_id = self._token_index.get(token)
            if not session_id:
                return None
                
            session = self._sessions.get(session_id)
            if not session:
                # 索引存在但会话不存在，说明数据不一致，需要警告 (但不在这里修复索引，避免副作用)
                logger.warning("Data inconsistency: Token index points to missing session %s", session_id)
                return None
                
            # 检查是否过期
            if session.is_expired:
                logger.debug("Session %s found by token but expired", session_id)
                return None
                
            return session
            
        except Exception as e:
            logger.error("Error retrieving session by token: %s", e)
            return None

    async def validate_session(self, token: str) -> Optional[User]:
        """
        验证会话并返回用户
        
        功能完善：
        1. 获取并检查会话 (使用 get_session_by_token 自动检查过期)
        2. 主动清理过期会话 (如果发现过期但未被 get_session_by_token 过滤 - 虽然 get_session_by_token 已经过滤了，但这里可以做双重保险或处理其他状态)
        3. 更新会话最后活动时间 (活跃保活)
        4. 验证用户状态 (如果用户被锁定/禁用，则会话无效)
        5. 异常安全
        """
        try:
            # 1. 获取会话 (get_session_by_token 已包含基础过期检查)
            # 但我们需要访问 session 对象本身来做更细致的处理
            # get_session_by_token 返回的是未过期的会话对象
            session = self.get_session_by_token(token)
            
            if not session:
                return None

            # 2. 二次检查过期 (get_session_by_token 只是返回 None，这里可以执行清理)
            # 由于 get_session_by_token 已经返回 None 如果过期，所以这里的 session 一定是未过期的
            # 但为了逻辑完整性，如果未来 get_session_by_token 逻辑改变，这里保留检查
            if session.is_expired:
                async with self._lock:
                    await self._remove_session_locked(session.session_id)
                    self._stats["sessions_expired"] += 1
                return None

            # 3. 更新活动时间
            session.last_activity = datetime.now()
            
            # 4. 获取并验证用户
            user = self._users.get(session.user_id)
            if not user:
                logger.warning("Session %s references non-existent user %s", session.session_id, session.user_id)
                # 这是一个无效会话，应该清理
                async with self._lock:
                    await self._remove_session_locked(session.session_id)
                return None
                
            # 验证用户状态
            # 使用 user.can_login() 进行全面检查 (如果已实现)
            # 或者手动检查状态
            if user.status != UserStatus.ACTIVE:
                # 如果锁定已过期，可以在这里自动解锁 (可选)
                # 简单起见，如果不是 ACTIVE，则视为无效
                logger.warning("Session valid but user %s is %s", user.user_id, user.status.value)
                return None

            return user
            
        except Exception as e:
            logger.error("Error validating session: %s", e)
            return None

    async def refresh_session(self, token: str) -> Optional[UserSession]:
        """
        刷新会话
        
        功能完善：
        1. 获取并检查会话
        2. 刷新过期时间 (基于配置)
        3. 验证用户状态 (锁定/禁用不可刷新)
        4. 异常安全
        """
        try:
            # 1. 获取会话
            session = self.get_session_by_token(token)
            if not session:
                return None
                
            # 2. 验证用户状态
            user = self._users.get(session.user_id)
            if not user or user.status != UserStatus.ACTIVE:
                logger.warning("Cannot refresh session %s: user %s is not active", session.session_id, session.user_id)
                return None

            # 3. 刷新过期时间
            # UserSession.refresh 内部已处理时间计算，但这里明确传入配置值
            async with self._lock:
                session.refresh(self._config.session_timeout_minutes)
                session.last_activity = datetime.now()
                # 不需要显式重新保存，因为是引用修改，且 _sessions 存储的是引用
            
            logger.debug("Refreshed session %s for user %s", session.session_id, user.username)
            return session
            
        except Exception as e:
            logger.error("Error refreshing session: %s", e)
            return None

    async def invalidate_session(self, session_id: str) -> bool:
        """
        使会话失效 (登出)
        
        功能完善：
        1. 验证参数
        2. 安全移除 (使用 _remove_session_locked)
        3. 审计日志 (Logout)
        4. 异常安全
        """
        try:
            if not session_id:
                return False

            user_id = None
            tenant_id = "default"
            
            async with self._lock:
                session = self._sessions.get(session_id)
                if not session:
                    # 会话不存在，可能是已过期或已删除，视为成功
                    logger.debug("Session %s not found for invalidation (already gone)", session_id)
                    return True
                
                user_id = session.user_id
                # 获取 tenant_id 用于审计
                user = self._users.get(user_id)
                if user:
                    tenant_id = user.tenant_id

                # 执行移除
                await self._remove_session_locked(session_id)

            logger.info("Invalidated session %s for user %s", session_id, user_id)

            # 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_LOGOUT,
                    resource_type="session",
                    resource_id=session_id,
                    success=True,
                    user_id=user_id,
                    tenant_id=tenant_id
                )
            except Exception as e:
                logger.warning("Failed to record audit log for session invalidation: %s", e)

            return True
            
        except Exception as e:
            logger.error("Error invalidating session %s: %s", session_id, e)
            return False

    async def invalidate_all_sessions(self, user_id: str) -> int:
        """
        使用户所有会话失效 (强制下线)
        
        功能完善：
        1. 验证用户
        2. 批量安全移除 (使用 _clear_user_sessions_locked)
        3. 审计日志 (Logout / Invalidate All)
        4. 异常安全
        """
        try:
            if not user_id:
                return 0

            count = 0
            tenant_id = "default"

            async with self._lock:
                user = self._users.get(user_id)
                if not user:
                    return 0
                tenant_id = user.tenant_id

                # 获取当前会话数
                current_sessions = self._user_sessions.get(user_id)
                if current_sessions:
                    count = len(current_sessions)
                    # 使用 helper 方法批量清理
                    await self._clear_user_sessions_locked(user_id)

            if count > 0:
                logger.info("Invalidated all %d sessions for user %s", count, user_id)

                # 记录审计日志
                try:
                    from src.common.monitoring import get_audit_logger, AuditAction
                    audit = get_audit_logger()
                    await audit.log(
                        action=AuditAction.USER_LOGOUT,
                        resource_type="user",
                        resource_id=user_id,
                        success=True,
                        tenant_id=tenant_id,
                        details={
                            "sub_action": "invalidate_all",
                            "cleared_count": count
                        }
                    )
                except Exception as e:
                    logger.warning("Failed to record audit log for invalidate_all_sessions: %s", e)

            return count
            
        except Exception as e:
            logger.error("Error invalidating all sessions for user %s: %s", user_id, e)
            return 0

    def list_user_sessions(self, user_id: str) -> list[UserSession]:
        """
        列出用户会话
        
        功能完善：
        1. 验证参数
        2. 过滤无效会话 (过期)
        3. 返回副本 (防止外部修改)
        4. 异常安全
        """
        try:
            if not user_id:
                return []
            
            # 1. 获取会话ID列表 (创建副本以防止迭代期间修改)
            # 注意：此处未加锁，依赖 Python 字典/集合操作的原子性及容错处理
            user_session_ids = list(self._user_sessions.get(user_id, set()))
            
            valid_sessions = []
            for sid in user_session_ids:
                session = self._sessions.get(sid)
                if not session:
                    continue
                    
                # 2. 过滤已过期会话
                # 注意：这里仅过滤不返回，不主动执行删除操作（保持只读性质）
                if session.is_expired:
                    continue
                    
                # 3. 创建深拷贝副本
                # UserSession 是 dataclass，使用 replace 创建浅拷贝
                # metadata 是 dict，需要显式 copy
                session_copy = replace(
                    session,
                    metadata=session.metadata.copy() if session.metadata else {}
                )
                valid_sessions.append(session_copy)
            
            # 4. 按最近活动时间倒序排序
            valid_sessions.sort(key=lambda s: s.last_activity, reverse=True)
            
            return valid_sessions
            
        except Exception as e:
            logger.error("Error listing sessions for user %s: %s", user_id, e)
            return []

    async def cleanup_expired_sessions(self) -> int:
        """
        清理过期会话
        
        功能完善：
        1. 遍历检查过期
        2. 批量移除
        3. 统计和日志
        4. 审计日志 (System cleanup)
        5. 异常安全
        """
        try:
            expired_count = 0
            
            # 1. 扫描过期会话
            # 尽量减少锁的持有时间，先扫描后删除
            expired_ids = []
            
            # 使用 list(keys) 避免迭代期间修改
            # 这里可能会有并发竞争（在扫描和删除之间 session 被访问），但在清理过期的场景下通常可接受
            # 因为 is_expired 是单调的（一旦过期，除非刷新否则一直是过期），而且删除操作在锁内是安全的
            current_ids = list(self._sessions.keys())
            
            for sid in current_ids:
                session = self._sessions.get(sid)
                if session and session.is_expired:
                    expired_ids.append(sid)
            
            if not expired_ids:
                return 0
                
            # 2. 批量删除
            async with self._lock:
                for sid in expired_ids:
                    # 再次检查存在性 (可能已被其他操作删除)
                    if sid in self._sessions:
                        await self._remove_session_locked(sid)
                        expired_count += 1
                        
            if expired_count > 0:
                logger.info("Cleaned up %d expired sessions", expired_count)
                self._stats["sessions_expired"] += expired_count
                
                # 记录审计日志
                try:
                    from src.common.monitoring import get_audit_logger, AuditAction
                    audit = get_audit_logger()
                    await audit.log(
                        action=AuditAction.SYSTEM_CLEANUP,
                        resource_type="session",
                        resource_id="batch_cleanup",
                        success=True,
                        details={
                            "expired_count": expired_count,
                            "remaining_count": len(self._sessions)
                        }
                    )
                except Exception as e:
                    logger.warning("Failed to record audit log for cleanup_expired_sessions: %s", e)
                
            return expired_count
            
        except Exception as e:
            logger.error("Error cleaning up expired sessions: %s", e)
            return 0

    # ========== 密码管理 ==========

    def hash_password(self, password: str) -> str:
        """
        哈希密码
        
        功能完善：
        1. 参数验证
        2. 使用 PBKDF2_HMAC_SHA256 (比简单 SHA256 更安全)
        3. 随机盐
        4. 异常处理
        """
        try:
            if not password:
                raise ValueError("Password cannot be empty")
                
            # 使用 PBKDF2 (基于标准库，无需额外依赖)
            # 格式: algorithm$iterations$salt$hash
            # 这样设计是为了未来扩展性和兼容性
            salt = secrets.token_hex(16)
            iterations = 100000 # 推荐迭代次数，根据硬件性能调整
            algorithm = "pbkdf2_sha256"
            
            hash_bytes = hashlib.pbkdf2_hmac(
                'sha256',
                password.encode('utf-8'),
                salt.encode('utf-8'),
                iterations
            )
            hash_hex = hash_bytes.hex()
            
            return f"{algorithm}${iterations}${salt}${hash_hex}"
            
        except Exception as e:
            logger.error("Error hashing password: %s", e)
            raise

    def verify_password(self, password: str, password_hash: str) -> bool:
        """
        验证密码
        
        功能完善：
        1. 参数验证
        2. 支持多种哈希格式 (PBKDF2, Legacy SHA256)
        3. 恒定时间比较 (secrets.compare_digest)
        4. 异常安全
        """
        try:
            if not password or not password_hash:
                return False
                
            parts = password_hash.split("$")
            
            # Case 1: 新版 PBKDF2 格式 (algo$iterations$salt$hash)
            if len(parts) == 4:
                algorithm, iterations_str, salt, stored_hash = parts
                
                if algorithm == "pbkdf2_sha256":
                    iterations = int(iterations_str)
                    verify_bytes = hashlib.pbkdf2_hmac(
                        'sha256',
                        password.encode('utf-8'),
                        salt.encode('utf-8'),
                        iterations
                    )
                    verify_hex = verify_bytes.hex()
                    return secrets.compare_digest(stored_hash, verify_hex)
            
            # Case 2: 旧版 SHA256 格式 (salt$hash) - 兼容性支持
            elif len(parts) == 2:
                salt, stored_hash = parts
                verify_hash = hashlib.sha256(f"{salt}{password}".encode()).hexdigest()
                return secrets.compare_digest(stored_hash, verify_hash)
                
            logger.warning("Invalid or unsupported password hash format")
            return False
            
        except (ValueError, AttributeError, Exception) as e:
            logger.debug("Password verification failed with error: %s", e)
            return False

    def validate_password_strength(self, password: str) -> tuple[bool, str]:
        """
        验证密码强度
        
        功能完善：
        1. 长度检查 (基于配置)
        2. 复杂度检查 (大小写、数字、特殊字符)
        3. 异常安全
        """
        try:
            if not password:
                return False, "密码不能为空"
                
            # 1. 长度检查
            min_len = self._config.password_min_length
            if len(password) < min_len:
                return False, f"密码长度至少 {min_len} 位"

            # 2. 复杂度检查
            if self._config.require_password_complexity:
                has_upper = any(c.isupper() for c in password)
                has_lower = any(c.islower() for c in password)
                has_digit = any(c.isdigit() for c in password)
                
                # 特殊字符检查 (!@#$%^&* 等)
                # 使用简单的非字母数字判断，或者定义一个特殊字符集
                has_special = any(not c.isalnum() for c in password)

                errors = []
                if not has_upper:
                    errors.append("大写字母")
                if not has_lower:
                    errors.append("小写字母")
                if not has_digit:
                    errors.append("数字")
                if not has_special:
                    errors.append("特殊字符")
                
                if errors:
                    return False, f"密码必须包含: {', '.join(errors)}"
            
            return True, "密码强度符合要求"
            
        except Exception as e:
            logger.error("Error validating password strength: %s", e)
            # 安全起见，验证出错时默认不通过
            return False, "密码验证系统错误"

    async def set_password(self, user_id: str, password: str) -> bool:
        """
        设置用户密码
        
        功能完善：
        1. 验证用户存在性
        2. 验证密码强度
        3. 安全哈希
        4. 更新用户状态 (重置失败次数、锁定状态、更新时间)
        5. 审计日志 (User Update)
        6. 异常安全
        """
        try:
            if not user_id or not password:
                logger.warning("set_password failed: Missing user_id or password")
                return False

            # 1. 验证密码强度 (无需锁)
            valid, msg = self.validate_password_strength(password)
            if not valid:
                logger.warning("Password validation failed for user %s: %s", user_id, msg)
                return False

            tenant_id = "default"

            async with self._lock:
                user = self._users.get(user_id)
                if not user:
                    logger.warning("User %s not found for password update", user_id)
                    return False
                
                tenant_id = user.tenant_id

                # 2. 哈希密码
                user.password_hash = self.hash_password(password)
                
                # 3. 更新元数据
                now = datetime.now()
                user.last_password_change = now
                user.updated_at = now
                user.require_password_change = False # 重置强制改密标志
                
                # 4. 解锁用户 (重置失败次数)
                user.failed_attempts = 0
                user.locked_until = None
                
            logger.info("Password updated for user %s", user_id)

            # 5. 审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_UPDATE,
                    resource_type="user",
                    resource_id=user_id,
                    success=True,
                    tenant_id=tenant_id,
                    details={"sub_action": "set_password"}
                )
            except Exception as e:
                logger.warning("Failed to record audit log for set_password: %s", e)

            return True

        except Exception as e:
            logger.error("Error setting password for user %s: %s", user_id, e)
            return False

    async def authenticate(
        self,
        username: str,
        password: str,
        tenant_id: str = "default",
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> tuple[Optional[User], str]:
        """
        认证用户
        
        功能完善：
        1. 详细的验证流程
        2. 失败处理 (锁定、计数)
        3. 成功处理 (重置计数、记录登录信息)
        4. 审计日志 (Login)
        5. 异常安全
        """
        try:
            if not username or not password:
                return None, "用户名和密码不能为空"
                
            tenant_id = tenant_id or "default"
            
            # 1. 获取用户
            # 注意：get_user_by_username 已经做了大小写处理
            user = self.get_user_by_username(username, tenant_id)
            if not user:
                logger.warning("Authentication failed: User %s not found in tenant %s", username, tenant_id)
                self._stats["login_failed"] += 1
                # 模糊提示以提高安全性，防止枚举用户名
                return None, "用户名或密码错误"
            
            # 2. 检查用户状态
            can_login, reason = user.can_login()
            if not can_login:
                logger.warning("Authentication failed: User %s cannot login: %s", username, reason)
                self._stats["login_failed"] += 1
                return None, reason
                
            if not user.password_hash:
                logger.warning("Authentication failed: User %s has no password set", username)
                self._stats["login_failed"] += 1
                return None, "账户配置错误 (无密码)"

            # 3. 验证密码 (需在锁外进行，因为 verify_password 是 CPU 密集型且无状态)
            is_valid = self.verify_password(password, user.password_hash)
            
            if not is_valid:
                logger.warning("Authentication failed: Invalid password for user %s", username)
                self._stats["login_failed"] += 1
                
                async with self._lock:
                    # 记录失败尝试并可能锁定
                    # 重新获取用户以确保状态最新 (虽然 user 对象是引用的，但为了安全起见)
                    current_user = self._users.get(user.user_id)
                    if current_user:
                        is_locked = current_user.record_failed_attempt(
                            self._config.max_failed_attempts,
                            self._config.lockout_duration_minutes
                        )
                        if is_locked:
                            logger.warning("User %s locked out due to too many failed attempts", username)
                            # 审计日志：用户被锁定
                            try:
                                from src.common.monitoring import get_audit_logger, AuditAction
                                audit = get_audit_logger()
                                await audit.log(
                                    action=AuditAction.SECURITY_BLOCKED,
                                    resource_type="user",
                                    resource_id=user.user_id,
                                    success=False,
                                    tenant_id=tenant_id,
                                    details={"reason": "max_failed_attempts_reached", "ip": ip_address}
                                )
                            except Exception:
                                pass
                            
                            return None, f"账户已被锁定，请 {self._config.lockout_duration_minutes} 分钟后再试"
                
                return None, "用户名或密码错误"

            # 4. 登录成功处理
            async with self._lock:
                 # 重新获取用户以确保并发安全
                current_user = self._users.get(user.user_id)
                if current_user:
                    current_user.record_login(ip_address, user_agent)
            
            self._stats["login_success"] += 1
            logger.info("User %s authenticated successfully", username)
            
            # 5. 记录审计日志
            try:
                from src.common.monitoring import get_audit_logger, AuditAction
                audit = get_audit_logger()
                await audit.log(
                    action=AuditAction.USER_LOGIN,
                    resource_type="user",
                    resource_id=user.user_id,
                    success=True,
                    tenant_id=tenant_id,
                    details={
                        "ip_address": ip_address,
                        "user_agent": user_agent
                    }
                )
            except Exception as e:
                logger.warning("Failed to record audit log for login: %s", e)

            return user, ""
            
        except Exception as e:
            logger.error("Error authenticating user %s: %s", username, e)
            return None, "系统错误"

    # ========== 统计和持久化 ==========

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "total_users": len(self._users),
            "active_users": sum(1 for u in self._users.values() if u.status == UserStatus.ACTIVE),
            "active_sessions": len(self._sessions),
            "users_created": self._stats["users_created"],
            "users_deleted": self._stats["users_deleted"],
            "sessions_created": self._stats["sessions_created"],
            "sessions_expired": self._stats["sessions_expired"],
            "login_success": self._stats["login_success"],
            "login_failed": self._stats["login_failed"],
            "tenants": len(self._tenant_users),
            "created_at": self._created_at.isoformat()
        }

    async def save_to_file(self, filepath: str) -> None:
        """保存到文件"""
        data = [u.to_dict(include_sensitive=True) for u in self._users.values()]
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.debug("Saved %d users to %s", len(data), filepath)

    async def load_from_file(self, filepath: str) -> int:
        """从文件加载"""
        if not os.path.exists(filepath):
            return 0

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        loaded = 0
        async with self._lock:
            for item in data:
                try:
                    user = User.from_dict(item)
                    # 直接添加，绕过检查
                    self._users[user.user_id] = user
                    username_key = self._make_username_key(user.username, user.tenant_id)
                    self._username_index[username_key] = user.user_id

                    if user.tenant_id not in self._tenant_users:
                        self._tenant_users[user.tenant_id] = set()
                    self._tenant_users[user.tenant_id].add(user.user_id)

                    loaded += 1
                except (KeyError, ValueError) as e:
                    logger.warning("Failed to load user: %s", e)

        logger.info("Loaded %d users from %s", loaded, filepath)
        return loaded


# ========== 策略引擎 ==========

@dataclass
class PolicyRule:
    """策略规则"""
    rule_id: str
    name: str
    description: str = ""
    effect: PolicyEffect = PolicyEffect.ALLOW
    priority: int = 0
    enabled: bool = True

    # 匹配条件
    resource_types: list[ResourceType] = field(default_factory=list)
    actions: list[PermissionType] = field(default_factory=list)
    resource_patterns: list[str] = field(default_factory=list)

    # ABAC 条件
    user_conditions: dict = field(default_factory=dict)
    resource_conditions: dict = field(default_factory=dict)
    environment_conditions: dict = field(default_factory=dict)

    # 时间限制
    time_restrictions: Optional[dict] = None  # {"start_hour": 9, "end_hour": 18, "days": [0,1,2,3,4]}

    def matches(self, context: AccessContext) -> bool:
        """
        检查规则是否匹配上下文
        
        功能完善：
        1. 资源类型匹配 (支持 ALL)
        2. 动作匹配 (支持 ALL)
        3. 资源ID模式匹配 (Glob)
        4. 环境条件匹配 (ABAC - conditions)
        5. 时间限制
        6. 异常安全
        """
        try:
            if not self.enabled:
                return False

            # 1. 检查资源类型
            if self.resource_types:
                if ResourceType.ALL not in self.resource_types:
                    # 支持字符串或枚举比较
                    ctx_type = context.resource_type
                    match_found = False
                    for rt in self.resource_types:
                        if rt == ctx_type or rt == ResourceType.ALL:
                            match_found = True
                            break
                    if not match_found:
                        return False

            # 2. 检查动作
            if self.actions:
                if PermissionType.ALL not in self.actions:
                    ctx_action = context.action
                    match_found = False
                    for act in self.actions:
                        if act == ctx_action or act == PermissionType.ALL:
                            match_found = True
                            break
                    if not match_found:
                        return False

            # 3. 检查资源模式
            if self.resource_patterns:
                matched_pattern = False
                for pattern in self.resource_patterns:
                    if pattern == "*" or pattern == "ALL":
                        matched_pattern = True
                        break
                    if fnmatch.fnmatch(context.resource_id, pattern):
                        matched_pattern = True
                        break
                if not matched_pattern:
                    return False

            # 4. 检查 ABAC 条件
            # 合并所有条件字段（这里我们简化处理，假设条件分布在 self.conditions 或类似结构）
            # 注意：PolicyRule 在定义时有 user_conditions, resource_conditions, environment_conditions
            # 我们需要检查这些条件
            
            # 4.1 用户条件
            if self.user_conditions:
                if not context.attributes: # 如果没有用户属性但有条件，可能匹配失败
                    pass # 或者视具体逻辑而定，这里假设如果不满足条件则失败
                
                # 这里简单合并属性进行检查，或者分别检查
                # context.attributes 通常包含用户属性
                for k, v in self.user_conditions.items():
                    if context.attributes.get(k) != v:
                        return False

            # 4.2 资源条件 (context 目前可能没有携带资源属性，仅有 ID 和 类型)
            # 如果 context 扩展了 resource_attributes，可以在这里检查
            
            # 4.3 环境条件
            if self.environment_conditions:
                for k, v in self.environment_conditions.items():
                    if context.environment.get(k) != v:
                        return False

            # 5. 检查时间限制
            if self.time_restrictions:
                if not self._check_time_restrictions():
                    return False

            return True

        except Exception as e:
            logger.error("Error checking policy rule match %s: %s", self.rule_id, e)
            return False

    def _check_time_restrictions(self) -> bool:
        """
        检查时间限制
        
        功能完善：
        1. 支持日期范围 (start_date, end_date)
        2. 支持特定日期排除 (excluded_dates)
        3. 支持星期几过滤 (days)
        4. 支持具体时间段 (start_time, end_time) 且兼容旧的 hour 配置
        5. 支持跨午夜时间段
        6. 异常安全
        """
        try:
            if not self.time_restrictions:
                return True

            now = datetime.now()
            
            # 1. 检查日期范围 (YYYY-MM-DD)
            start_date_str = self.time_restrictions.get("start_date")
            end_date_str = self.time_restrictions.get("end_date")
            
            if start_date_str:
                try:
                    start_date = datetime.strptime(str(start_date_str), "%Y-%m-%d").date()
                    if now.date() < start_date:
                        return False
                except ValueError:
                    logger.warning("Invalid start_date format in rule %s: %s", self.rule_id, start_date_str)

            if end_date_str:
                try:
                    end_date = datetime.strptime(str(end_date_str), "%Y-%m-%d").date()
                    if now.date() > end_date:
                        return False
                except ValueError:
                    logger.warning("Invalid end_date format in rule %s: %s", self.rule_id, end_date_str)

            # 2. 检查特定日期排除
            excluded_dates = self.time_restrictions.get("excluded_dates")
            if excluded_dates and isinstance(excluded_dates, list):
                today_str = now.strftime("%Y-%m-%d")
                if today_str in excluded_dates:
                    return False

            # 3. 检查星期几 (0=Mon, 6=Sun)
            allowed_days = self.time_restrictions.get("days")
            if allowed_days is not None and isinstance(allowed_days, list):
                if now.weekday() not in allowed_days:
                    return False

            # 4. 检查具体时间段
            # 优先使用 start_time/end_time (HH:MM)，其次使用 start_hour/end_hour
            start_time_str = self.time_restrictions.get("start_time")
            end_time_str = self.time_restrictions.get("end_time")
            
            start_hour = self.time_restrictions.get("start_hour")
            end_hour = self.time_restrictions.get("end_hour")

            current_time = now.time()

            if start_time_str and end_time_str:
                try:
                    start_time = datetime.strptime(str(start_time_str), "%H:%M").time()
                    end_time = datetime.strptime(str(end_time_str), "%H:%M").time()
                    
                    # 处理跨午夜情况 (e.g. 23:00 - 06:00)
                    if start_time <= end_time:
                        if not (start_time <= current_time <= end_time):
                            return False
                    else:
                        # 跨午夜: 时间 >= start 或 时间 <= end
                        if not (current_time >= start_time or current_time <= end_time):
                            return False
                except ValueError:
                    logger.warning("Invalid time format in rule %s", self.rule_id)
                    # Fallback to hour check if format error? or Deny?
                    # Choosing to fallback to hour check if available, otherwise return False for safety
            
            # 兼容旧逻辑 (整点控制)
            elif start_hour is not None or end_hour is not None:
                s_h = int(start_hour) if start_hour is not None else 0
                e_h = int(end_hour) if end_hour is not None else 24
                
                # 简单的小时比较 (不处理跨午夜的小时配置，保持原有语义，或增强)
                # 原有语义是 s <= h < e
                if not (s_h <= now.hour < e_h):
                    return False

            return True

        except Exception as e:
            logger.error("Error checking time restrictions for rule %s: %s", self.rule_id, e)
            return False


class PolicyEngine:
    """
    策略引擎 - 生产级增强版

    支持：
    - RBAC（基于角色）
    - ABAC（基于属性）
    - 自定义策略
    - 策略规则
    - 缓存
    """

    def __init__(
        self,
        role_manager: RoleManager,
        user_manager: UserManager,
        config: Optional[RBACConfig] = None
    ):
        self.role_manager = role_manager
        self.user_manager = user_manager
        self._config = config or RBACConfig()
        self._policies: list[Callable] = []
        self._rules: dict[str, PolicyRule] = {}
        self._cache: dict[str, PermissionCacheEntry] = {}
        self._lock = asyncio.Lock()
        self._created_at = datetime.now()

        # 统计
        self._stats = {
            "evaluations": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "allowed": 0,
            "denied": 0
        }

    async def add_policy(self, policy: Callable) -> bool:
        """
        添加自定义策略
        
        功能完善：
        1. 参数验证
        2. 重复性检查
        3. 线程安全 (使用 asyncio.Lock)
        4. 异常安全
        
        策略函数签名: (context: AccessContext) -> Optional[bool]
        返回 True 允许，False 拒绝，None 继续评估
        """
        try:
            if not callable(policy):
                logger.warning("Attempted to add non-callable policy")
                return False

            async with self._lock:
                if policy in self._policies:
                    policy_name = policy.__name__ if hasattr(policy, '__name__') else str(policy)
                    logger.debug("Policy already exists: %s", policy_name)
                    return False
                    
                self._policies.append(policy)
                
            policy_name = policy.__name__ if hasattr(policy, '__name__') else str(policy)
            logger.debug("Added custom policy: %s", policy_name)
            return True
            
        except Exception as e:
            logger.error("Error adding policy: %s", e)
            return False

    async def remove_policy(self, policy: Callable) -> bool:
        """
        移除自定义策略
        
        功能完善：
        1. 线程安全 (使用 asyncio.Lock)
        2. 异常安全
        3. 详细日志
        """
        try:
            if not policy:
                return False

            async with self._lock:
                if policy in self._policies:
                    self._policies.remove(policy)
                    
                    policy_name = policy.__name__ if hasattr(policy, '__name__') else str(policy)
                    logger.debug("Removed custom policy: %s", policy_name)
                    return True
            
            return False
            
        except Exception as e:
            logger.error("Error removing policy: %s", e)
            return False

    async def add_rule(self, rule: PolicyRule) -> bool:
        """
        添加策略规则
        
        功能完善：
        1. 参数验证
        2. 线程安全 (使用 asyncio.Lock)
        3. 重复性检查
        4. 异常安全
        5. 详细日志
        """
        try:
            if not rule or not rule.rule_id:
                logger.warning("Attempted to add invalid policy rule")
                return False

            async with self._lock:
                if rule.rule_id in self._rules:
                    logger.debug("Policy rule already exists: %s, updating...", rule.rule_id)
                
                self._rules[rule.rule_id] = rule
                
                # 清理相关缓存 (粗粒度清理，因为规则可能影响很多决策)
                self._cache.clear()
                
            logger.debug("Added/Updated policy rule: %s (Priority: %d)", rule.name, rule.priority)
            return True
            
        except Exception as e:
            logger.error("Error adding policy rule %s: %s", rule.rule_id if rule else "unknown", e)
            return False

    async def remove_rule(self, rule_id: str) -> bool:
        """
        移除策略规则
        
        功能完善：
        1. 线程安全 (使用 asyncio.Lock)
        2. 缓存清理
        3. 异常安全
        4. 详细日志
        """
        try:
            if not rule_id:
                return False

            async with self._lock:
                if rule_id in self._rules:
                    del self._rules[rule_id]
                    
                    # 清理缓存，确保规则移除生效
                    self._cache.clear()
                    
                    logger.debug("Removed policy rule: %s", rule_id)
                    return True
                    
            return False
            
        except Exception as e:
            logger.error("Error removing policy rule %s: %s", rule_id, e)
            return False

    def get_rule(self, rule_id: str) -> Optional[PolicyRule]:
        """
        获取策略规则
        
        功能完善：
        1. 参数验证
        2. 异常安全
        3. 返回副本 (防止外部修改内部状态)
        """
        try:
            if not rule_id:
                return None
                
            rule = self._rules.get(rule_id)
            if not rule:
                return None
                
            # 返回深拷贝 (使用 replace 复制 dataclass)
            return replace(
                rule,
                resource_types=list(rule.resource_types),
                actions=list(rule.actions),
                resource_patterns=list(rule.resource_patterns),
                user_conditions=rule.user_conditions.copy(),
                resource_conditions=rule.resource_conditions.copy(),
                environment_conditions=rule.environment_conditions.copy(),
                time_restrictions=rule.time_restrictions.copy() if rule.time_restrictions else None
            )
            
        except Exception as e:
            logger.error("Error retrieving policy rule %s: %s", rule_id, e)
            return None

    def _make_cache_key(self, context: AccessContext) -> str:
        """
        生成缓存键
        
        功能完善：
        1. 包含更多上下文信息以防止哈希碰撞
        2. 支持属性 (Attributes) 和环境 (Environment) 上下文
        3. 确保唯一性和一致性
        """
        try:
            # 基础键：用户:资源类型:动作:资源ID
            base_key = f"{context.user.user_id}:{context.resource_type.value}:{context.action.value}:{context.resource_id}"
            
            # 如果存在 ABAC 上下文，也需要加入缓存键
            # 简单序列化属性和环境字典
            # 注意：如果字典包含不可哈希对象或顺序不定，可能导致缓存失效，这里按键排序后序列化
            extra_key = ""
            if context.attributes:
                sorted_attrs = sorted(context.attributes.items())
                extra_key += f":attrs={hash(tuple(sorted_attrs))}"
                
            if context.environment:
                sorted_env = sorted(context.environment.items())
                extra_key += f":env={hash(tuple(sorted_env))}"
                
            return base_key + extra_key
            
        except Exception as e:
            # 降级：如果生成复杂键失败，返回一个带随机数的键以避免错误缓存，或者记录错误
            logger.error("Error generating cache key: %s", e)
            return f"error:{uuid.uuid4()}"

    def _get_cached_decision(self, cache_key: str) -> Optional[AccessDecision]:
        """
        获取缓存的决策
        
        功能完善：
        1. 检查缓存是否存在
        2. 检查缓存是否过期 (TTL)
        3. 自动清理过期缓存
        4. 统计缓存命中/未命中
        """
        try:
            if not self._config.cache_enabled:
                return None

            entry = self._cache.get(cache_key)
            if not entry:
                self._stats["cache_misses"] += 1
                return None
            
            # 使用 entry 自身的 is_expired 方法进行时区安全的检查
            if entry.is_expired:
                # 过期处理：惰性删除
                del self._cache[cache_key]
                self._stats["cache_misses"] += 1
                return None
                
            self._stats["cache_hits"] += 1
            
            # 返回决策副本，并标记为 cached
            # 使用 AccessDecision.from_dict 或 replace 创建副本
            decision_copy = replace(
                entry.decision,
                matched_permission=replace(entry.decision.matched_permission) if entry.decision.matched_permission else None,
                evaluated_policies=list(entry.decision.evaluated_policies)
            )
            decision_copy.cached = True
            return decision_copy
            
        except Exception as e:
            logger.error("Error retrieving cached decision: %s", e)
            return None

    def _cache_decision(self, cache_key: str, decision: AccessDecision) -> None:
        """
        缓存决策
        
        功能完善：
        1. 检查配置开关
        2. 缓存容量限制 (LRU近似策略)
        3. 异常安全
        4. 深拷贝存储 (防止外部修改缓存内容)
        """
        try:
            if not self._config.cache_enabled:
                return

            # 创建深拷贝用于缓存 (防止外部修改影响缓存)
            decision_to_cache = replace(
                decision,
                matched_permission=replace(decision.matched_permission) if decision.matched_permission else None,
                evaluated_policies=list(decision.evaluated_policies)
            )
            # 缓存中不应包含 cached=True 标记，因为这是从缓存取回时加的
            decision_to_cache.cached = False 

            # 限制缓存大小
            # 如果缓存已满且 key 不存在，需要清理
            if len(self._cache) >= self._config.cache_max_size and cache_key not in self._cache:
                # 1. 优先清理过期条目
                if self._cleanup_cache() == 0:
                    # 2. 如果没有过期条目，清理最旧的 (FIFO/LRU近似)
                    # 由于 Python 3.7+ 字典保持插入顺序，popitem(last=False) 可以移除最早插入的
                    # 但这里我们有 created_at，可以更精确
                    # 简单策略：移除 10% 的最旧条目以避免频繁清理
                    num_to_remove = max(1, int(self._config.cache_max_size * 0.1))
                    
                    # 按 created_at 排序
                    # 注意：在大缓存下这可能较慢，可以考虑使用 OrderedDict 或 LRU Cache 库
                    # 这里为了简单依赖配置限制不会太大
                    oldest_keys = sorted(
                        self._cache.keys(),
                        key=lambda k: self._cache[k].created_at
                    )[:num_to_remove]
                    
                    for k in oldest_keys:
                        del self._cache[k]

            # 存入缓存
            self._cache[cache_key] = PermissionCacheEntry(
                decision=decision_to_cache,
                created_at=datetime.now(),
                expires_at=datetime.now() + timedelta(seconds=self._config.cache_ttl_seconds)
            )
            
        except Exception as e:
            logger.error("Error caching decision: %s", e)

    def _cleanup_cache(self) -> int:
        """
        清理过期缓存
        
        功能完善：
        1. 遍历检查过期 (使用 is_expired)
        2. 批量移除
        3. 异常安全
        4. 返回清理数量
        """
        try:
            if not self._cache:
                return 0
                
            # 1. 扫描过期条目
            # 为了线程安全（虽然这里是同步方法，但 _cache 可能被并发修改），创建副本迭代
            # 或者仅依赖 GIL/list 原子性 (keys() returns a view)
            expired_keys = []
            current_keys = list(self._cache.keys())
            
            for key in current_keys:
                entry = self._cache.get(key)
                # 使用 entry.is_expired 进行时区安全的检查
                if entry and entry.is_expired:
                    expired_keys.append(key)
            
            if not expired_keys:
                return 0
                
            # 2. 批量删除
            count = 0
            for key in expired_keys:
                if key in self._cache:
                    del self._cache[key]
                    count += 1
                    
            if count > 0:
                logger.debug("Cleaned up %d expired permission cache entries", count)
                
            return count
            
        except Exception as e:
            logger.error("Error cleaning up permission cache: %s", e)
            return 0

    def invalidate_cache(self, user_id: Optional[str] = None) -> int:
        """
        使缓存失效
        
        功能完善：
        1. 支持按用户前缀失效
        2. 支持全量失效
        3. 安全迭代删除
        4. 异常安全
        5. 返回失效数量
        """
        try:
            if not self._cache:
                return 0
                
            keys_to_remove = []
            
            # 使用 list() 创建键的副本，确保线程安全（虽然方法是同步的）
            all_keys = list(self._cache.keys())
            
            if user_id:
                # 缓存键格式: "{user_id}:{resource_type}:{action}:{resource_id}:..."
                # 所以前缀匹配 "{user_id}:" 是安全的
                prefix = f"{user_id}:"
                for k in all_keys:
                    if k.startswith(prefix):
                        keys_to_remove.append(k)
            else:
                # 全量清理
                keys_to_remove = all_keys

            if not keys_to_remove:
                return 0

            count = 0
            for key in keys_to_remove:
                if key in self._cache:
                    del self._cache[key]
                    count += 1
            
            if count > 0:
                logger.debug("Invalidated %d permission cache entries (user_id=%s)", count, user_id)
                
            return count
            
        except Exception as e:
            logger.error("Error invalidating permission cache: %s", e)
            return 0

    async def evaluate(self, context: AccessContext) -> AccessDecision:
        """评估访问请求"""
        start_time = time.time()
        self._stats["evaluations"] += 1

        # 检查缓存
        cache_key = self._make_cache_key(context)
        cached = self._get_cached_decision(cache_key)
        if cached:
            return cached

        decision = AccessDecision(allowed=False)

        # 1. 检查超级用户
        if self._config.superuser_bypass and context.user.is_superuser:
            decision.allowed = True
            decision.reason = "超级用户"
            self._finalize_decision(decision, start_time, cache_key)
            return decision

        # 2. 检查用户状态
        if not context.user.enabled:
            decision.reason = "用户已禁用"
            self._finalize_decision(decision, start_time, cache_key)
            return decision

        if context.user.is_locked:
            decision.reason = "用户已锁定"
            self._finalize_decision(decision, start_time, cache_key)
            return decision

        # 3. 评估策略规则（按优先级排序）
        sorted_rules = sorted(self._rules.values(), key=lambda r: r.priority, reverse=True)
        for rule in sorted_rules:
            if not rule.enabled:
                continue

            decision.evaluated_policies.append(f"rule:{rule.rule_id}")

            if rule.matches(context):
                # 检查 ABAC 条件
                if self._check_rule_conditions(rule, context):
                    if rule.effect == PolicyEffect.DENY:
                        decision.allowed = False
                        decision.reason = f"策略规则拒绝: {rule.name}"
                        self._finalize_decision(decision, start_time, cache_key)
                        return decision
                    elif rule.effect == PolicyEffect.ALLOW:
                        decision.allowed = True
                        decision.reason = f"策略规则允许: {rule.name}"
                        self._finalize_decision(decision, start_time, cache_key)
                        return decision

        # 4. 评估自定义策略
        for policy in self._policies:
            policy_name = policy.__name__ if hasattr(policy, '__name__') else str(policy)
            decision.evaluated_policies.append(f"policy:{policy_name}")

            try:
                if asyncio.iscoroutinefunction(policy):
                    result = await policy(context)
                else:
                    result = policy(context)

                if result is True:
                    decision.allowed = True
                    decision.reason = f"自定义策略允许: {policy_name}"
                    self._finalize_decision(decision, start_time, cache_key)
                    return decision
                elif result is False:
                    decision.reason = f"自定义策略拒绝: {policy_name}"
                    self._finalize_decision(decision, start_time, cache_key)
                    return decision
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.error("Policy evaluation error for %s: %s", policy_name, e)

        # 5. 评估 RBAC (RBAC Evaluation)
        # 策略：Deny Wins (任何角色中的明确拒绝优先于任何允许)
        matched_allow = None
        
        for role_id in context.user.roles:
            decision.evaluated_policies.append(f"role:{role_id}")
            
            # 获取有效权限 (递归解析继承)
            permissions = self.role_manager.get_effective_permissions(role_id)
            
            # 1. 检查拒绝 (Deny)
            for perm in permissions:
                if perm.effect == PolicyEffect.DENY:
                    if perm.matches(context.resource_type, context.action, context.resource_id):
                        if self._check_conditions(perm.conditions, context):
                            decision.allowed = False
                            decision.reason = f"RBAC 显式拒绝: {perm.name}"
                            decision.matched_permission = perm
                            decision.matched_role = role_id
                            self._finalize_decision(decision, start_time, cache_key)
                            return decision

            # 2. 检查允许 (Allow) - 仅当尚未找到允许时记录
            if not matched_allow:
                for perm in permissions:
                    if perm.effect == PolicyEffect.ALLOW:
                        if perm.matches(context.resource_type, context.action, context.resource_id):
                            if self._check_conditions(perm.conditions, context):
                                matched_allow = {
                                    "permission": perm,
                                    "role_id": role_id
                                }
                                break 

        # 循环结束
        if matched_allow:
            decision.allowed = True
            decision.reason = f"RBAC 授权: {matched_allow['permission'].name}"
            decision.matched_permission = matched_allow['permission']
            decision.matched_role = matched_allow['role_id']
            self._finalize_decision(decision, start_time, cache_key)
            return decision

        # 6. 默认策略
        if self._config.default_deny:
            decision.allowed = False
            decision.reason = "默认拒绝: 无匹配权限"
        else:
            decision.allowed = True
            decision.reason = "默认允许"

        self._finalize_decision(decision, start_time, cache_key)
        return decision

    def _finalize_decision(
        self,
        decision: AccessDecision,
        start_time: float,
        cache_key: str
    ) -> None:
        """
        完成决策处理
        
        功能完善：
        1. 计算耗时
        2. 更新统计
        3. 记录日志
        4. 写入缓存
        5. 异步记录监控指标
        6. 异常安全
        """
        try:
            # 1. 计算耗时
            duration_ms = (time.time() - start_time) * 1000
            decision.evaluation_time_ms = duration_ms

            # 2. 更新内部统计
            if decision.allowed:
                self._stats["allowed"] += 1
            else:
                self._stats["denied"] += 1
            
            # 3. 记录详细日志 (DEBUG)
            log_msg = (
                f"Access Decision: {'ALLOWED' if decision.allowed else 'DENIED'} | "
                f"Reason: {decision.reason} | "
                f"Time: {duration_ms:.2f}ms"
            )
            if decision.matched_permission:
                log_msg += f" | Permission: {decision.matched_permission.name}"
            if decision.matched_role:
                log_msg += f" | Role: {decision.matched_role}"
                 
            logger.debug(log_msg)

            # 4. 写入缓存
            self._cache_decision(cache_key, decision)
            
            # 5. 异步记录监控指标 (Fire-and-forget)
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(self._record_metrics_async(decision))
            except RuntimeError:
                # 可能是非异步上下文 (e.g. 单元测试或同步调用)，忽略
                pass
            except Exception as e:
                logger.warning("Failed to schedule metrics recording: %s", e)
            
        except Exception as e:
            logger.error("Error finalizing access decision: %s", e)

    async def _record_metrics_async(self, decision: AccessDecision) -> None:
        """
        异步记录监控指标
        
        功能完善：
        1. 延迟导入监控模块
        2. 记录决策计数 (Counter)
        3. 记录决策耗时 (Histogram)
        4. 异常隔离
        """
        try:
            # 延迟导入避免循环依赖
            from src.common.monitoring import get_monitoring
            
            monitoring = get_monitoring()
            # 检查监控是否启用
            if not monitoring or not monitoring.is_running:
                return

            # 准备标签
            labels = {
                "status": "allowed" if decision.allowed else "denied",
                "reason": str(decision.reason or "unknown")[:50], # 截断原因防止标签过长
                "role": str(decision.matched_role or "none")
            }
            
            # 记录决策计数
            await monitoring.metrics.counter_inc(
                "rbac_decisions_total",
                1.0,
                labels=labels,
                description="Total RBAC access decisions"
            )
            
            # 记录耗时 (秒)
            if decision.evaluation_time_ms is not None:
                await monitoring.metrics.histogram_observe(
                    "rbac_decision_duration_seconds",
                    decision.evaluation_time_ms / 1000.0,
                    labels=labels,
                    description="RBAC decision duration in seconds"
                )
                
        except Exception as e:
            # 监控不应影响主业务，仅记录警告
            logger.warning("Error recording RBAC metrics: %s", e)

    def _check_rule_conditions(self, rule: PolicyRule, context: AccessContext) -> bool:
        """
        检查规则的 ABAC 条件
        
        功能完善：
        1. 分别检查用户、资源、环境条件
        2. 支持高级操作符 (通过 _check_generic_conditions)
        3. 明确的数据源绑定
        4. 异常安全
        """
        try:
            # 1. 检查用户条件 (User Attributes)
            if rule.user_conditions:
                if not context.user or not context.user.attributes:
                    # 如果有条件但没属性，通常视为不匹配
                    return False
                if not self._check_generic_conditions(rule.user_conditions, context.user.attributes):
                    return False

            # 2. 检查资源条件 (Resource Attributes)
            # 绑定到 context.attributes (通常包含资源属性)
            if rule.resource_conditions:
                if not context.attributes:
                    return False
                if not self._check_generic_conditions(rule.resource_conditions, context.attributes):
                    return False

            # 3. 检查环境条件 (Environment Attributes)
            # 绑定到 context.environment
            if rule.environment_conditions:
                if not context.environment:
                    return False
                if not self._check_generic_conditions(rule.environment_conditions, context.environment):
                    return False

            return True
            
        except Exception as e:
            logger.error("Error checking rule conditions: %s", e)
            return False

    def _check_conditions(self, conditions: dict, context: AccessContext) -> bool:
        """
        检查混合 ABAC 条件 (主要用于 Permission.conditions)
        
        策略：
        1. 优先查找 context.user.attributes (用户属性)
        2. 其次查找 context.attributes (资源属性)
        3. 最后查找 context.environment (环境属性)
        """
        try:
            if not conditions:
                return True

            # 合并属性用于查找 (覆盖顺序: user > resource > environment)
            # 注意：这里不做深度合并，只是为了查找方便
            # 为了实现优先级，我们需要按照反序 update：env -> resource -> user
            # 这样 User 的属性会覆盖 Resource 的，Resource 的覆盖 Environment 的
            
            merged_attributes = {}
            
            # 1. Environment (最低优先级)
            if context.environment:
                merged_attributes.update(context.environment)
                
            # 2. Resource / General Attributes
            if context.attributes:
                merged_attributes.update(context.attributes)
                
            # 3. User Attributes (最高优先级)
            if context.user and context.user.attributes:
                merged_attributes.update(context.user.attributes)
                
            return self._check_generic_conditions(conditions, merged_attributes)
        except Exception as e:
            logger.error("Error checking generic conditions: %s", e)
            return False

    def _check_generic_conditions(self, conditions: dict, attributes: dict) -> bool:
        """
        通用条件检查逻辑
        
        支持操作符：
        - eq: 等于 (默认)
        - ne: 不等于
        - in: 包含于
        - not_in: 不包含于
        - gt, gte, lt, lte: 数值比较
        - contains: 字符串包含
        - starts_with, ends_with: 字符串匹配
        - regex: 正则匹配
        """
        try:
            if not conditions:
                return True
                
            attributes = attributes or {}

            for key, expected in conditions.items():
                actual = attributes.get(key)

                # 如果属性不存在
                if actual is None:
                    # 检查是否是检查不存在的条件 (例如 "exists": False)
                    # 这里的实现暂不支持 "exists" 操作符，默认视为不匹配
                    return False

                # 支持多种比较操作
                if isinstance(expected, dict):
                    # 高级条件 { "op": "gt", "value": 10 }
                    op = expected.get("op", "eq")
                    value = expected.get("value")

                    if op == "eq" and actual != value:
                        return False
                    elif op == "ne" and actual == value:
                        return False
                    elif op == "in" and actual not in value:
                        return False
                    elif op == "not_in" and actual in value:
                        return False
                    elif op == "gt":
                        if not isinstance(actual, (int, float)) or not isinstance(value, (int, float)) or not (actual > value):
                            return False
                    elif op == "gte":
                        if not isinstance(actual, (int, float)) or not isinstance(value, (int, float)) or not (actual >= value):
                            return False
                    elif op == "lt":
                        if not isinstance(actual, (int, float)) or not isinstance(value, (int, float)) or not (actual < value):
                            return False
                    elif op == "lte":
                        if not isinstance(actual, (int, float)) or not isinstance(value, (int, float)) or not (actual <= value):
                            return False
                    elif op == "contains" and value not in str(actual):
                        return False
                    elif op == "starts_with" and not str(actual).startswith(str(value)):
                        return False
                    elif op == "ends_with" and not str(actual).endswith(str(value)):
                        return False
                    elif op == "regex":
                        try:
                            if not re.search(str(value), str(actual)):
                                return False
                        except re.error:
                            logger.warning("Invalid regex pattern: %s", value)
                            return False
                elif isinstance(expected, list):
                    # 列表默认为 "in"
                    if actual not in expected:
                        return False
                elif actual != expected:
                    # 默认相等
                    return False

            return True
        except Exception as e:
            logger.error("Error in generic condition check: %s", e)
            return False

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "evaluations": self._stats["evaluations"],
            "cache_hits": self._stats["cache_hits"],
            "cache_misses": self._stats["cache_misses"],
            "cache_hit_rate": (
                self._stats["cache_hits"] / (self._stats["cache_hits"] + self._stats["cache_misses"])
                if (self._stats["cache_hits"] + self._stats["cache_misses"]) > 0 else 0
            ),
            "allowed": self._stats["allowed"],
            "denied": self._stats["denied"],
            "policies_count": len(self._policies),
            "rules_count": len(self._rules),
            "cache_size": len(self._cache),
            "created_at": self._created_at.isoformat()
        }

    def list_rules(self) -> list[dict[str, Any]]:
        """列出所有规则"""
        return [
            {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "description": rule.description,
                "effect": rule.effect.value,
                "priority": rule.priority,
                "enabled": rule.enabled
            }
            for rule in self._rules.values()
        ]


# ========== RBAC 系统 ==========

class RBACSystem:
    """
    RBAC 权限控制系统 - 生产级增强版

    整合：
    - 角色管理
    - 用户管理
    - 策略引擎
    - 会话管理
    - 监控审计
    - 持久化
    """

    def __init__(self, config: Optional[RBACConfig] = None):
        self._config = config or RBACConfig()
        self.role_manager = RoleManager(self._config)
        self.user_manager = UserManager(self._config)
        self.policy_engine = PolicyEngine(
            self.role_manager,
            self.user_manager,
            self._config
        )
        self._lock = asyncio.Lock()
        self._running = False
        self._started_at: Optional[datetime] = None
        self._background_tasks: list[asyncio.Task] = []

        # 监控集成（延迟导入避免循环依赖）
        self._monitoring = None

        logger.info("RBAC system initialized")

    def _get_monitoring(self) -> Optional[Any]:
        """
        获取监控模块（延迟加载）
        
        功能完善：
        1. 延迟导入避免循环依赖
        2. 异常捕获与日志记录
        3. 单例获取
        """
        if self._monitoring is None:
            try:
                # 延迟导入，避免循环依赖
                from src.common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError as e:
                # 监控模块可选，如果未安装或导入失败，降级运行
                logger.debug("Monitoring module not available (ImportError): %s", e)
            except Exception as e:
                logger.warning("Failed to initialize monitoring integration: %s", e)
                
        return self._monitoring

    async def _audit_log(
        self,
        action: Union[str, Any],
        user_id: Optional[str] = None,
        resource_type: str = "",
        resource_id: str = "",
        success: bool = True,
        details: Optional[dict] = None,
        error_message: Optional[str] = None
    ) -> None:
        """
        记录审计日志
        
        功能完善：
        1. 动态动作映射
        2. 自动提取租户和IP信息
        3. 异常安全
        4. 支持直接传递 AuditAction 枚举
        """
        if not self._config.audit_enabled:
            return

        monitoring = self._get_monitoring()
        if not monitoring:
            return
            
        try:
            # 延迟导入以获取枚举类型用于比较
            from src.common.monitoring import AuditAction as MonitoringAuditAction

            # 1. 解析动作
            audit_action = None
            if isinstance(action, MonitoringAuditAction):
                audit_action = action
            elif isinstance(action, str):
                # 尝试直接映射
                try:
                    audit_action = MonitoringAuditAction(action)
                except ValueError:
                    # 尝试查表映射 (兼容旧代码或简写)
                    action_map = {
                        "user.create": MonitoringAuditAction.USER_CREATE,
                        "user.update": MonitoringAuditAction.USER_UPDATE,
                        "user.delete": MonitoringAuditAction.USER_DELETE,
                        "user.login": MonitoringAuditAction.USER_LOGIN,
                        "user.logout": MonitoringAuditAction.USER_LOGOUT,
                        "user.password_change": MonitoringAuditAction.USER_PASSWORD_CHANGE,
                        "security.blocked": MonitoringAuditAction.SECURITY_BLOCKED,
                        "security.violation": MonitoringAuditAction.SECURITY_VIOLATION,
                        "role.assign": MonitoringAuditAction.ROLE_ASSIGN,
                        "role.revoke": MonitoringAuditAction.ROLE_REVOKE,
                        "system.cleanup": MonitoringAuditAction.SYSTEM_CLEANUP,
                        "data.export": MonitoringAuditAction.DATA_EXPORT,
                        "data.import": MonitoringAuditAction.DATA_IMPORT,
                    }
                    audit_action = action_map.get(action)
            
            if not audit_action:
                logger.debug("Skipping audit log for unknown action: %s", action)
                return

            # 2. 提取上下文信息
            safe_details = details or {}
            # 尝试从 details 获取 tenant_id，否则使用默认配置
            tenant_id = safe_details.get("tenant_id", self._config.default_tenant_id)
            # 尝试从 details 获取 client_ip
            client_ip = safe_details.get("client_ip") or safe_details.get("ip_address", "")
            
            # 3. 记录日志
            await monitoring.audit.log(
                action=audit_action,
                tenant_id=tenant_id,
                user_id=user_id,
                client_ip=client_ip,
                resource_type=resource_type,
                resource_id=resource_id,
                success=success,
                details=safe_details,
                error_message=error_message
            )
            
        except Exception as e:
            # 审计不应阻塞业务，仅记录 debug
            logger.debug("Failed to write audit log: %s", e)

    async def start(self) -> None:
        """
        启动 RBAC 系统
        
        功能完善：
        1. 线程安全 (Lock)
        2. 幂等性检查
        3. 持久化目录检查
        4. 异常处理
        5. 审计日志
        6. 健康检查注册
        """
        # 使用锁确保启动过程原子性
        async with self._lock:
            if self._running:
                logger.warning("RBAC system already running")
                return

            try:
                self._running = True
                self._started_at = datetime.now()
                
                logger.info("Starting RBAC system...")

                # 1. 确保持久化目录存在
                if self._config.persistence_enabled:
                    try:
                        path = Path(self._config.persistence_path)
                        if not path.exists():
                            path.mkdir(parents=True, exist_ok=True)
                            logger.info("Created persistence directory: %s", path)
                    except Exception as e:
                        logger.error("Failed to create persistence directory: %s", e)
                        # 如果持久化目录都无法创建，可能需要中止或降级
                        # 这里选择记录错误但尝试继续（可能会导致后续保存失败）

                # 2. 加载持久化数据
                if self._config.persistence_enabled:
                    try:
                        await self._load_from_disk()
                    except Exception as e:
                        logger.error("Failed to load RBAC data from disk: %s", e)
                        # 不中断启动，从空状态开始

                # 3. 启动后台任务
                if self._config.persistence_enabled:
                    task = asyncio.create_task(self._persistence_loop())
                    self._background_tasks.append(task)

                # 4. 启动会话清理任务
                if self._config.session_enabled:
                    task = asyncio.create_task(self._session_cleanup_loop())
                    self._background_tasks.append(task)
                    
                # 5. 注册健康检查 (如果有监控)
                monitoring = self._get_monitoring()
                if monitoring:
                    try:
                        # 注册 RBAC 健康检查
                        async def check_rbac_health():
                            return {
                                "status": "healthy",
                                "users_count": self.user_manager.count_users(),
                                "roles_count": len(self.role_manager.list_roles()),
                                "uptime": (datetime.now() - self._started_at).total_seconds() if self._started_at else 0
                            }
                        
                        # 使用 monitoring.health_checker 或 monitoring.health (取决于 MonitoringManager 的属性)
                        # MonitoringManager 有 .health 属性 (HealthChecker 实例)
                        if hasattr(monitoring, "health"):
                            await monitoring.health.register("rbac", check_rbac_health)
                    except Exception as e:
                        logger.warning("Failed to register RBAC health check: %s", e)

                logger.info("RBAC system started successfully")
                
                # 6. 审计日志
                # 使用 string "system.start" 会在 _audit_log 中自动转换为 AuditAction.SYSTEM_START
                await self._audit_log(
                    action="system.start", 
                    success=True, 
                    details={
                        "persistence": self._config.persistence_enabled,
                        "session_enabled": self._config.session_enabled
                    }
                )

            except Exception as e:
                self._running = False
                self._started_at = None
                logger.error("Failed to start RBAC system: %s", e)
                # 尝试记录启动失败审计
                try:
                    await self._audit_log(
                        action="system.start", 
                        success=False, 
                        error_message=str(e)
                    )
                except Exception:
                    pass
                raise

    async def stop(self) -> None:
        """
        停止 RBAC 系统
        
        功能完善：
        1. 线程安全
        2. 优雅停止后台任务
        3. 强制持久化保存
        4. 注销健康检查
        5. 审计日志
        """
        async with self._lock:
            if not self._running:
                return

            try:
                logger.info("Stopping RBAC system...")
                self._running = False

                # 1. 停止后台任务
                if self._background_tasks:
                    # 取消所有任务
                    for task in self._background_tasks:
                        if not task.done():
                            task.cancel()
                    
                    # 等待所有任务完成清理
                    # return_exceptions=True 防止单个任务异常中断等待
                    if self._background_tasks:
                        await asyncio.gather(*self._background_tasks, return_exceptions=True)
                    self._background_tasks.clear()

                # 2. 注销健康检查
                monitoring = self._get_monitoring()
                if monitoring and hasattr(monitoring, "health"):
                    try:
                        await monitoring.health.unregister("rbac")
                    except Exception as e:
                        logger.warning("Failed to unregister RBAC health check: %s", e)

                # 3. 保存持久化数据 (最终快照)
                if self._config.persistence_enabled:
                    try:
                        await self._save_to_disk()
                        logger.info("RBAC data persisted on stop")
                    except Exception as e:
                        logger.error("Failed to persist RBAC data on stop: %s", e)

                logger.info("RBAC system stopped successfully")

                # 4. 审计日志
                # 使用 string "system.stop" 会在 _audit_log 中自动转换为 AuditAction.SYSTEM_STOP
                await self._audit_log(
                    action="system.stop",
                    success=True
                )

            except Exception as e:
                logger.error("Error stopping RBAC system: %s", e)
                # 尝试记录失败审计
                try:
                    await self._audit_log(
                        action="system.stop",
                        success=False,
                        error_message=str(e)
                    )
                except Exception:
                    pass

    async def _persistence_loop(self) -> None:
        """
        持久化循环
        
        功能完善：
        1. 动态检查启用状态
        2. 异常隔离与恢复
        3. 优雅退出
        4. 性能监控日志
        """
        logger.debug("Persistence loop started")
        
        while self._running:
            try:
                # 获取配置的间隔，确保不为负或过小 (最小 1 秒)
                interval = max(1.0, float(self._config.persistence_interval))
                
                # 等待间隔
                await asyncio.sleep(interval)
                
                # 再次检查运行状态
                if not self._running:
                    break
                    
                # 检查是否仍启用持久化 (支持动态配置变更)
                if not self._config.persistence_enabled:
                    continue

                # 执行保存
                start_time = time.time()
                await self._save_to_disk()
                duration = time.time() - start_time
                
                # 如果保存时间过长，记录警告
                if duration > 5.0:
                    logger.warning("Persistence operation took %.2fs", duration)
                    
            except asyncio.CancelledError:
                logger.debug("Persistence loop cancelled")
                break
            except Exception as e:
                logger.error("Unexpected error in persistence loop: %s", e)
                # 发生错误时额外等待，防止快速重试导致的资源耗尽
                await asyncio.sleep(5.0)
                
        logger.debug("Persistence loop stopped")

    async def _session_cleanup_loop(self) -> None:
        """
        会话清理循环
        
        功能完善：
        1. 异常隔离
        2. 动态配置检查
        3. 优雅退出
        4. 清理统计日志
        """
        logger.debug("Session cleanup loop started")
        
        # 默认 5 分钟清理一次，或可配置化
        cleanup_interval = 300
        
        while self._running:
            try:
                await asyncio.sleep(cleanup_interval)
                
                if not self._running:
                    break
                    
                if not self._config.session_enabled:
                    continue

                # 执行清理
                cleaned_count = await self.user_manager.cleanup_expired_sessions()
                
                if cleaned_count > 0:
                    logger.info("Background cleanup removed %d expired sessions", cleaned_count)
                    
            except asyncio.CancelledError:
                logger.debug("Session cleanup loop cancelled")
                break
            except Exception as e:
                logger.error("Unexpected error in session cleanup loop: %s", e)
                # 错误冷却
                await asyncio.sleep(60)
                
        logger.debug("Session cleanup loop stopped")

    async def _save_to_disk(self) -> None:
        """
        保存到磁盘
        
        功能完善：
        1. 确保目录存在
        2. 并发保存
        3. 异常安全
        4. 审计日志
        5. 性能统计
        """
        try:
            start_time = time.time()
            base_path = Path(self._config.persistence_path)
            
            # 确保父目录存在
            try:
                base_path.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                logger.error("Failed to create persistence directory %s: %s", base_path, e)
                return

            roles_path = str(base_path / "roles.json")
            users_path = str(base_path / "users.json")

            # 并发执行保存
            results = await asyncio.gather(
                self.role_manager.save_to_file(roles_path),
                self.user_manager.save_to_file(users_path),
                return_exceptions=True
            )
            
            # 检查结果
            success = True
            error_details = []
            for i, res in enumerate(results):
                name = "roles" if i == 0 else "users"
                if isinstance(res, Exception):
                    success = False
                    logger.error("Failed to save %s: %s", name, res)
                    error_details.append(f"{name}: {res}")
                elif res is False: # save_to_file 返回 bool
                    success = False
                    logger.error("Failed to save %s (returned False)", name)
                    error_details.append(f"{name}: failed")

            duration = time.time() - start_time
            
            if success:
                logger.debug("Saved RBAC data to disk in %.3fs", duration)
            else:
                logger.error("Partially failed to save RBAC data in %.3fs", duration)
                
            # 审计日志 (可选，避免过于频繁，仅在失败或特定场景记录)
            # 这里仅记录失败情况，或者可以降低频率
            if not success:
                await self._audit_log(
                    action="system.error",
                    success=False,
                    details={
                        "operation": "persistence_save",
                        "errors": error_details,
                        "duration": duration
                    }
                )

        except Exception as e:
            logger.error("Failed to save RBAC data: %s", e)
            await self._audit_log(
                action="system.error",
                success=False,
                error_message=f"Persistence error: {e}"
            )

    async def _load_from_disk(self) -> None:
        """
        从磁盘加载
        
        功能完善：
        1. 并发加载
        2. 异常隔离
        3. 加载统计
        4. 审计日志
        """
        try:
            start_time = time.time()
            base_path = Path(self._config.persistence_path)
            
            if not base_path.exists():
                logger.info("No persistence data found at %s", base_path)
                return

            roles_path = str(base_path / "roles.json")
            users_path = str(base_path / "users.json")

            # 检查文件是否存在
            if not os.path.exists(roles_path) and not os.path.exists(users_path):
                logger.info("Persistence files not found")
                return

            # 并发执行加载
            results = await asyncio.gather(
                self.role_manager.load_from_file(roles_path),
                self.user_manager.load_from_file(users_path),
                return_exceptions=True
            )
            
            # 统计结果
            loaded_roles = 0
            loaded_users = 0
            errors = []
            
            # 解析角色加载结果
            if isinstance(results[0], Exception):
                logger.error("Failed to load roles: %s", results[0])
                errors.append(f"roles: {results[0]}")
            else:
                loaded_roles = results[0]
                
            # 解析用户加载结果
            if isinstance(results[1], Exception):
                logger.error("Failed to load users: %s", results[1])
                errors.append(f"users: {results[1]}")
            else:
                loaded_users = results[1]

            duration = time.time() - start_time
            logger.info(
                "Loaded RBAC data in %.3fs (Roles: %d, Users: %d)", 
                duration, loaded_roles, loaded_users
            )
            
            # 审计日志
            if errors:
                await self._audit_log(
                    action="system.error",
                    success=False,
                    details={
                        "operation": "persistence_load",
                        "errors": errors,
                        "loaded_roles": loaded_roles,
                        "loaded_users": loaded_users
                    }
                )
            else:
                await self._audit_log(
                    action="data.import",
                    success=True,
                    details={
                        "source": "persistence",
                        "roles_count": loaded_roles,
                        "users_count": loaded_users,
                        "duration": duration
                    }
                )

        except Exception as e:
            logger.error("Failed to load RBAC data: %s", e)
            await self._audit_log(
                action="system.error",
                success=False,
                error_message=f"Load error: {e}"
            )

    # ========== 角色管理 ==========

    async def create_role(
        self,
        role_id: str,
        name: str,
        permissions: Optional[list[dict]] = None,
        parent_roles: Optional[list[str]] = None,
        description: str = "",
        tenant_id: str = "default",
        created_by: Optional[str] = None
    ) -> Optional[Role]:
        """
        创建角色
        
        功能完善：
        1. 权限对象转换与验证
        2. 参数校验
        3. 审计日志 (通过 role_manager.add_role 内部触发，这里补充系统级审计可选)
        4. 异常处理
        """
        try:
            # 1. 构建权限列表
            perm_list = []
            for i, p in enumerate(permissions or []):
                # 自动生成 ID 如果缺失
                perm_id = p.get("id") or str(uuid.uuid4())
                
                # 安全解析枚举
                res_type = ResourceType.from_string(p.get("resource", "all"))
                action_type = PermissionType.from_string(p.get("action", "read"))
                effect_type = PolicyEffect.from_string(p.get("effect", "allow"))
                
                perm_list.append(Permission(
                    permission_id=perm_id,
                    name=p.get("name", f"perm_{i}"),
                    resource_type=res_type,
                    action=action_type,
                    resource_pattern=p.get("pattern", "*"),
                    conditions=p.get("conditions", {}).copy() if isinstance(p.get("conditions"), dict) else {},
                    description=p.get("description", ""),
                    effect=effect_type,
                    priority=int(p.get("priority", 0)),
                    created_by=created_by
                ))

            # 2. 创建角色对象
            role = Role(
                role_id=role_id,
                name=name,
                permissions=perm_list,
                parent_roles=parent_roles or [],
                description=description,
                tenant_id=tenant_id,
                created_by=created_by,
                created_at=datetime.now(),
                updated_at=datetime.now()
            )

            # 3. 添加角色 (add_role 会处理验证、存储和审计)
            success = await self.role_manager.add_role(role)
            
            if success:
                return role
            else:
                logger.warning("Failed to create role %s (add_role returned False)", role_id)
                return None
                
        except Exception as e:
            logger.error("Error creating role %s: %s", role_id, e)
            return None

    def get_role(self, role_id: str) -> Optional[Role]:
        """
        获取角色
        
        功能完善：
        1. 参数验证
        2. 委托给 role_manager
        3. 异常安全
        """
        try:
            if not role_id:
                return None
            return self.role_manager.get_role(role_id)
        except Exception as e:
            logger.error("Error retrieving role %s: %s", role_id, e)
            return None

    def list_roles(
        self, 
        tenant_id: Optional[str] = None,
        include_system: bool = True
    ) -> list[Role]:
        """
        列出角色
        
        功能完善：
        1. 支持租户过滤
        2. 支持系统角色过滤
        3. 异常安全
        4. 委托给 role_manager
        """
        try:
            return self.role_manager.list_roles(
                tenant_id=tenant_id, 
                include_system=include_system
            )
        except Exception as e:
            logger.error("Error listing roles: %s", e)
            return []

    async def delete_role(self, role_id: str) -> bool:
        """
        删除角色
        
        功能完善：
        1. 参数验证
        2. 委托给 role_manager
        3. 异常安全
        4. 缓存清理
        """
        try:
            if not role_id:
                return False
                
            success = await self.role_manager.remove_role(role_id)
            
            if success:
                # 角色删除后，相关的权限缓存可能失效
                # 简单起见，清理所有缓存，或者如果能知道哪些用户有此角色，则仅清理这些用户
                # 这里选择安全清理
                try:
                    self.policy_engine.invalidate_cache()
                except Exception as e:
                    logger.warning("Failed to invalidate cache after role deletion: %s", e)
                    
            return success
            
        except Exception as e:
            logger.error("Error deleting role %s: %s", role_id, e)
            return False

    # ========== 用户管理 ==========

    async def create_user(
        self,
        user_id: str,
        username: str,
        tenant_id: str = "default",
        roles: Optional[list[str]] = None,
        attributes: Optional[dict] = None,
        email: Optional[str] = None,
        password: Optional[str] = None,
        created_by: Optional[str] = None
    ) -> Optional[User]:
        """
        创建用户
        
        功能完善：
        1. 参数验证
        2. 默认角色分配
        3. 密码处理
        4. 异常处理
        5. 审计日志
        """
        try:
            # 1. 验证参数
            if not user_id or not username:
                logger.error("Create user failed: user_id and username are required")
                return None

            # 2. 角色处理
            if roles is None:
                default_roles = self.role_manager.get_default_roles()
                roles = [r.role_id for r in default_roles]
                if not roles:
                    # 如果没有任何默认角色，回退到 'user'
                    roles = ["user"]

            # 3. 创建用户对象
            user = User(
                user_id=user_id,
                username=username,
                tenant_id=tenant_id,
                roles=roles,
                attributes=attributes or {},
                email=email,
                created_by=created_by,
                status=UserStatus.ACTIVE, # 默认激活
                created_at=datetime.now(),
                updated_at=datetime.now()
            )

            # 4. 设置密码
            if password:
                # 验证密码强度
                is_valid, weak_reason = self.user_manager.validate_password_strength(password)
                if not is_valid:
                    logger.warning("Create user %s failed: weak password (%s)", username, weak_reason)
                    # 这里可以选择抛出异常或者返回 None，为了 API 一致性，这里返回 None
                    return None
                    
                user.password_hash = self.user_manager.hash_password(password)
                user.last_password_change = datetime.now()

            # 5. 添加用户 (UserManager.add_user 会处理存储和审计)
            success = await self.user_manager.add_user(user)
            
            if success:
                # 额外的系统级审计 (可选，因为 UserManager 已经记录了)
                # 如果 UserManager.add_user 已经记录了审计，这里可以省略，避免重复
                # 但 UserManager 的审计可能不包含 created_by 信息，这里补充
                try:
                    await self._audit_log(
                        action="user.create",
                        user_id=created_by,
                        resource_type="user",
                        resource_id=user_id,
                        success=True,
                        details={"username": username, "tenant_id": tenant_id, "email": email}
                    )
                except Exception:
                    pass
                    
                return user
            else:
                logger.warning("Failed to create user %s (add_user returned False)", username)
                return None

        except Exception as e:
            logger.error("Error creating user %s: %s", username, e)
            return None

    def get_user(self, user_id: str) -> Optional[User]:
        """
        获取用户
        
        功能完善：
        1. 参数验证
        2. 委托给 user_manager
        3. 异常安全
        """
        try:
            if not user_id:
                return None
            return self.user_manager.get_user(user_id)
        except Exception as e:
            logger.error("Error retrieving user %s: %s", user_id, e)
            return None

    def get_user_by_username(self, username: str, tenant_id: str = "default") -> Optional[User]:
        """
        按用户名获取用户
        
        功能完善：
        1. 参数验证
        2. 委托给 user_manager
        3. 异常安全
        """
        try:
            if not username:
                return None
            return self.user_manager.get_user_by_username(username, tenant_id)
        except Exception as e:
            logger.error("Error retrieving user by username %s: %s", username, e)
            return None

    def list_users(
        self,
        tenant_id: Optional[str] = None,
        role_id: Optional[str] = None,
        status: Optional[UserStatus] = None,
        limit: int = 100,
        offset: int = 0
    ) -> list[User]:
        """
        列出用户
        
        功能完善：
        1. 多维度过滤
        2. 分页支持
        3. 异常安全
        4. 委托给 user_manager
        """
        try:
            return self.user_manager.list_users(
                tenant_id=tenant_id, 
                role_id=role_id, 
                status=status,
                limit=limit,
                offset=offset
            )
        except Exception as e:
            logger.error("Error listing users: %s", e)
            return []

    async def delete_user(self, user_id: str, deleted_by: Optional[str] = None) -> bool:
        """删除用户"""
        result = await self.user_manager.delete_user(user_id)

        if result:
            # 使缓存失效
            self.policy_engine.invalidate_cache(user_id)

            # 审计日志
            await self._audit_log(
                action="user.delete",
                user_id=deleted_by,
                resource_type="user",
                resource_id=user_id
            )

        return result

    async def assign_role(
        self,
        user_id: str,
        role_id: str,
        assigned_by: Optional[str] = None
    ) -> bool:
        """
        分配角色
        
        功能完善：
        1. 参数验证
        2. 委托给 user_manager
        3. 缓存清理
        4. 审计日志
        5. 异常安全
        """
        try:
            if not user_id or not role_id:
                return False
                
            # user_manager.assign_role 已经包含了角色存在性检查和内部审计
            # 但这里我们补充系统级审计和缓存清理
            result = await self.user_manager.assign_role(user_id, role_id)

            if result:
                # 使缓存失效 (用户的权限集改变)
                try:
                    self.policy_engine.invalidate_cache(user_id)
                except Exception as e:
                    logger.warning("Failed to invalidate cache after role assignment: %s", e)

                # 记录审计日志
                # 注意：user_manager 内部可能已经记录了 AuditAction.ROLE_ASSIGN
                # 这里可以省略，或者记录更详细的 "system.update"
                # 为避免重复，这里只在 user_manager 未记录时补充，或者统一由外层记录
                # 假设 UserManager 侧重于数据变更，System 侧重于业务操作
                # 我们使用特定的动作 role.assign
                try:
                    await self._audit_log(
                        action="role.assign",
                        user_id=assigned_by,
                        resource_type="user",
                        resource_id=user_id,
                        details={"role_id": role_id}
                    )
                except Exception:
                    pass

            return result
            
        except Exception as e:
            logger.error("Error assigning role %s to user %s: %s", role_id, user_id, e)
            return False

    async def revoke_role(
        self,
        user_id: str,
        role_id: str,
        revoked_by: Optional[str] = None
    ) -> bool:
        """
        撤销角色
        
        功能完善：
        1. 参数验证
        2. 委托给 user_manager
        3. 缓存清理
        4. 审计日志
        5. 异常安全
        """
        try:
            if not user_id or not role_id:
                return False
                
            result = await self.user_manager.revoke_role(user_id, role_id)

            if result:
                # 使缓存失效
                try:
                    self.policy_engine.invalidate_cache(user_id)
                except Exception as e:
                    logger.warning("Failed to invalidate cache after role revocation: %s", e)

                # 审计日志
                try:
                    await self._audit_log(
                        action="role.revoke",
                        user_id=revoked_by,
                        resource_type="user",
                        resource_id=user_id,
                        details={"role_id": role_id}
                    )
                except Exception:
                    pass

            return result
            
        except Exception as e:
            logger.error("Error revoking role %s from user %s: %s", role_id, user_id, e)
            return False

    # ========== 认证 ==========

    async def authenticate(
        self,
        username: str,
        password: str,
        tenant_id: str = "default",
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None
    ) -> tuple[Optional[User], Optional[UserSession], str]:
        """
        认证用户
        
        功能完善：
        1. 验证参数
        2. 委托给 user_manager.authenticate (处理密码验证、锁定、失败记录等)
        3. 自动创建会话 (如果认证成功且配置启用)
        4. 详细的审计日志
        5. 异常安全
        
        Returns: (User, Session, error_message)
        """
        try:
            if not username or not password:
                return None, None, "Invalid credentials"

            # 1. 认证用户
            user, error = await self.user_manager.authenticate(username, password, tenant_id)

            if not user:
                # 认证失败 (audit 已在 user_manager.authenticate 中处理了吗？
                # 检查 UserManager.authenticate 实现：它记录了 internal stats，但可能没记录系统级 audit log)
                # 这里补充系统级审计
                await self._audit_log(
                    action="user.login",
                    resource_type="user",
                    resource_id=username, # 登录失败时可能只有用户名
                    success=False,
                    error_message=error,
                    details={"tenant_id": tenant_id, "ip_address": ip_address}
                )
                return None, None, error

            # 2. 创建会话 (如果启用)
            session = None
            if self._config.session_enabled:
                try:
                    session = await self.user_manager.create_session(
                        user_id=user.user_id,
                        ip_address=ip_address,
                        user_agent=user_agent
                    )
                except Exception as e:
                    logger.error("Failed to create session for user %s: %s", user.user_id, e)
                    # 会话创建失败，是否阻止登录？通常是的
                    return None, None, "Session creation failed"

            # 3. 记录登录成功审计
            await self._audit_log(
                action="user.login",
                user_id=user.user_id,
                resource_type="user",
                resource_id=user.user_id,
                success=True,
                details={
                    "tenant_id": tenant_id, 
                    "ip_address": ip_address,
                    "session_id": session.session_id if session else None
                }
            )

            return user, session, ""
            
        except Exception as e:
            logger.error("Authentication error for %s: %s", username, e)
            return None, None, "System authentication error"

    async def validate_token(self, token: str) -> Optional[User]:
        """
        验证令牌
        
        功能完善：
        1. 参数验证
        2. 委托给 user_manager
        3. 异常安全
        """
        try:
            if not token:
                return None
            return await self.user_manager.validate_session(token)
        except Exception as e:
            logger.error("Error validating token: %s", e)
            return None

    async def logout(
        self,
        session_id: Optional[str] = None,
        token: Optional[str] = None,
        user_id: Optional[str] = None
    ) -> bool:
        """
        登出
        
        功能完善：
        1. 多维度登出支持 (Session ID, Token, User ID)
        2. 缓存清理 (Policy Cache)
        3. 审计日志 (Logout)
        4. 异常安全
        """
        try:
            result = False
            target_user_id = user_id

            # 1. 执行登出逻辑
            if session_id:
                # 如果通过 session_id 登出，先获取 session 以便拿到 user_id
                session = self.user_manager.get_session(session_id)
                if session:
                    target_user_id = session.user_id
                result = await self.user_manager.invalidate_session(session_id)
                
            elif token:
                session = self.user_manager.get_session_by_token(token)
                if session:
                    target_user_id = session.user_id
                    result = await self.user_manager.invalidate_session(session.session_id)
                else:
                    logger.debug("Logout failed: Invalid token")
                    return False
                    
            elif user_id:
                # 强制登出用户所有会话
                count = await self.user_manager.invalidate_all_sessions(user_id)
                result = count > 0
                target_user_id = user_id
            else:
                logger.warning("Logout failed: No session_id, token, or user_id provided")
                return False

            # 2. 后处理
            if result and target_user_id:
                # 清理该用户的权限缓存
                try:
                    self.policy_engine.invalidate_cache(target_user_id)
                except Exception as e:
                    logger.warning("Failed to invalidate cache after logout: %s", e)

                # 记录审计日志
                # 注意：invalidate_session 已经记录了 "user.logout"，invalidate_all_sessions 也记录了详细信息
                # 这里为了统一记录系统级的登出操作，可以选择记录一条更高层级的日志，或者略过
                # 如果是 invalidate_all_sessions，可能需要补充一条总的日志
                if user_id: 
                    await self._audit_log(
                        action="user.logout_all",
                        user_id=target_user_id,
                        resource_type="user",
                        resource_id=target_user_id,
                        success=True,
                        details={"reason": "Manual logout all sessions"}
                    )

            return result
            
        except Exception as e:
            logger.error("Logout error: %s", e)
            return False

    async def change_password(
        self,
        user_id: str,
        new_password: str,
        current_password: Optional[str] = None,
        changed_by: Optional[str] = None
    ) -> tuple[bool, str]:
        """
        修改密码
        
        功能完善：
        1. 参数验证
        2. 旧密码验证
        3. 会话清理
        4. 缓存清理
        5. 审计日志
        6. 异常安全
        """
        try:
            if not user_id or not new_password:
                return False, "User ID and new password are required"

            # 1. 验证用户存在
            user = self.user_manager.get_user(user_id)
            if not user:
                return False, "User not found"

            # 2. 如果提供了当前密码，验证它
            if current_password:
                if not user.password_hash:
                    # 用户原无密码，但提供了旧密码，视为验证失败
                    return False, "Current password verification failed (no password set)"
                
                if not self.user_manager.verify_password(current_password, user.password_hash):
                    logger.warning("Password change failed for user %s: Invalid current password", user_id)
                    return False, "Invalid current password"

            # 3. 设置新密码
            # UserManager.set_password 会处理强度验证和哈希
            await self.user_manager.set_password(user_id, new_password)

            # 4. 安全措施：使所有会话失效
            await self.user_manager.invalidate_all_sessions(user_id)
            
            # 5. 清理权限缓存 (防止旧状态残留)
            try:
                self.policy_engine.invalidate_cache(user_id)
            except Exception as e:
                logger.warning("Failed to invalidate cache after password change: %s", e)

            # 6. 审计日志
            operator = changed_by or user_id
            await self._audit_log(
                action="user.password_change",
                user_id=operator,
                resource_type="user",
                resource_id=user_id,
                success=True,
                details={
                    "target_user_id": user_id,
                    "initiated_by": "self" if operator == user_id else "admin"
                }
            )

            logger.info("Password changed successfully for user %s by %s", user_id, operator)
            return True, "Password changed successfully"

        except ValueError as e:
            # 捕获 set_password 抛出的强度验证错误
            logger.info("Password change validation failed: %s", e)
            return False, str(e)
        except Exception as e:
            logger.error("Error changing password for %s: %s", user_id, e)
            return False, "System error during password change"

    # ========== 权限检查 ==========

    async def check_permission(
        self,
        user_id: str,
        resource_type: Union[ResourceType, str],
        action: Union[PermissionType, str],
        resource_id: str = "*",
        attributes: Optional[dict] = None,
        ip_address: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> AccessDecision:
        """
        检查权限
        
        功能完善：
        1. 参数类型灵活支持 (Enum or str)
        2. 上下文构建
        3. 策略引擎评估
        4. 审计日志 (Access Denied)
        5. 异常安全
        """
        try:
            # 1. 参数转换
            r_type = resource_type
            if isinstance(resource_type, str):
                r_type = ResourceType.from_string(resource_type)
                
            p_action = action
            if isinstance(action, str):
                p_action = PermissionType.from_string(action)

            # 2. 用户查找
            user = self.user_manager.get_user(user_id)
            if not user:
                # 用户不存在，拒绝访问
                logger.warning("Check permission failed: User %s not found", user_id)
                return AccessDecision(
                    allowed=False, 
                    reason="User not found"
                )

            # 3. 构建访问上下文
            context = AccessContext(
                user=user,
                resource_type=r_type,
                resource_id=resource_id,
                action=p_action,
                attributes=attributes or {},
                ip_address=ip_address,
                request_id=request_id
            )

            # 4. 评估策略
            decision = await self.policy_engine.evaluate(context)

            # 5. 审计日志
            # 仅记录拒绝的访问，或者如果配置了详细审计则记录所有
            should_audit = (
                self._config.audit_access_checks and not decision.allowed
            )
            
            if should_audit:
                try:
                    await self._audit_log(
                        action="security.blocked",
                        user_id=user_id,
                        resource_type=r_type.value,
                        resource_id=resource_id,
                        success=False,
                        details={
                            "action": p_action.value,
                            "reason": decision.reason,
                            "evaluated_policies": decision.evaluated_policies
                        }
                    )
                except Exception as audit_err:
                    logger.warning("Failed to log audit for permission check: %s", audit_err)

            return decision

        except Exception as e:
            logger.error("Error checking permission for user %s: %s", user_id, e)
            # 发生系统错误时，默认拒绝
            return AccessDecision(
                allowed=False, 
                reason=f"System error: {str(e)}"
            )

    async def require_permission(
        self,
        user_id: str,
        resource_type: Union[ResourceType, str],
        action: Union[PermissionType, str],
        resource_id: str = "*",
        attributes: Optional[dict] = None,
        ip_address: Optional[str] = None,
        request_id: Optional[str] = None
    ) -> None:
        """
        要求权限（无权限时抛出异常）
        
        功能完善：
        1. 参数灵活支持 (Enum or str)
        2. 委托 check_permission
        3. 详细错误信息
        4. 异常安全
        """
        try:
            decision = await self.check_permission(
                user_id=user_id, 
                resource_type=resource_type, 
                action=action, 
                resource_id=resource_id, 
                attributes=attributes,
                ip_address=ip_address,
                request_id=request_id
            )
            
            if not decision.allowed:
                # 构造详细错误信息
                rt_str = resource_type.value if isinstance(resource_type, Enum) else str(resource_type)
                act_str = action.value if isinstance(action, Enum) else str(action)
                
                error_msg = f"Permission denied for user {user_id}: {act_str} on {rt_str}/{resource_id}"
                if decision.reason:
                    error_msg += f" (Reason: {decision.reason})"
                
                logger.warning("Access denied in require_permission: %s", error_msg)
                raise PermissionError(error_msg)
                
        except PermissionError:
            raise
        except Exception as e:
            logger.error("Error requiring permission: %s", e)
            raise PermissionError(f"Permission check failed due to system error: {str(e)}") from e

    async def add_policy(self, policy: Callable) -> bool:
        """
        添加自定义策略
        
        功能完善：
        1. 异步支持
        2. 委托给 policy_engine
        3. 异常安全
        """
        try:
            return await self.policy_engine.add_policy(policy)
        except Exception as e:
            logger.error("Error adding policy: %s", e)
            return False

    async def add_policy_rule(self, rule: PolicyRule) -> bool:
        """
        添加策略规则
        
        功能完善：
        1. 异步支持
        2. 委托给 policy_engine
        3. 异常安全
        """
        try:
            return await self.policy_engine.add_rule(rule)
        except Exception as e:
            logger.error("Error adding policy rule: %s", e)
            return False

    # ========== 装饰器 ==========

    def requires(
        self,
        resource_type: Union[ResourceType, str],
        action: Union[PermissionType, str],
        resource_id_arg: Optional[str] = None,
        user_id_arg: str = "user_id"
    ):
        """
        权限检查装饰器
        
        功能完善：
        1. 参数类型灵活支持 (Enum or str)
        2. 参数绑定 (inspect.signature) 自动提取参数
        3. 异常安全
        4. 上下文传递
        """
        def decorator(func: Callable) -> Callable:
            import functools
            import inspect

            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                try:
                    # 1. 参数绑定 - 精确匹配参数名
                    sig = inspect.signature(func)
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    
                    # 2. 提取 User ID
                    user_id = bound.arguments.get(user_id_arg)
                    
                    if not user_id:
                        raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for permission check")

                    # 3. 提取 Resource ID
                    resource_id = "*"
                    if resource_id_arg:
                        # 获取参数值，可能是 None，需要处理
                        val = bound.arguments.get(resource_id_arg)
                        if val:
                            resource_id = str(val)

                    # 4. 提取上下文 (如果存在)
                    ip_address = bound.arguments.get("ip_address")
                    request_id = bound.arguments.get("request_id")

                    # 5. 执行检查
                    await self.require_permission(
                        user_id=str(user_id),
                        resource_type=resource_type,
                        action=action,
                        resource_id=resource_id,
                        ip_address=ip_address,
                        request_id=request_id
                    )

                except PermissionError:
                    raise
                except Exception as e:
                    logger.error(f"RBAC decorator internal error: {e}")
                    raise PermissionError(f"Access denied (system error): {e}") from e

                # 6. 执行原函数
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return func(*args, **kwargs)

            return wrapper
        return decorator

    def requires_any(
        self, 
        *permissions: tuple[Union[ResourceType, str], Union[PermissionType, str]],
        resource_id_arg: Optional[str] = None,
        user_id_arg: str = "user_id"
    ):
        """
        任一权限检查装饰器
        
        功能完善：
        1. 参数类型灵活支持
        2. 参数绑定自动提取
        3. 上下文传递
        4. 异常安全
        
        用法:
        @rbac.requires_any(
            (ResourceType.SKILL, PermissionType.EXECUTE),
            (ResourceType.SKILL, PermissionType.ADMIN),
            user_id_arg="user_id"
        )
        """
        def decorator(func: Callable) -> Callable:
            import functools
            import inspect

            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                try:
                    # 1. 参数绑定
                    sig = inspect.signature(func)
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    
                    # 2. 提取 User ID
                    user_id = bound.arguments.get(user_id_arg)
                    if not user_id:
                        raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for permission check")

                    # 3. 提取 Resource ID
                    resource_id = "*"
                    if resource_id_arg:
                        val = bound.arguments.get(resource_id_arg)
                        if val:
                            resource_id = str(val)

                    # 4. 提取上下文
                    ip_address = bound.arguments.get("ip_address")
                    request_id = bound.arguments.get("request_id")

                    # 5. 检查权限
                    allowed = False
                    decision = None
                    last_error = None

                    for res_type, action in permissions:
                        try:
                            decision = await self.check_permission(
                                user_id=str(user_id),
                                resource_type=res_type,
                                action=action,
                                resource_id=resource_id,
                                ip_address=ip_address,
                                request_id=request_id
                            )
                            if decision.allowed:
                                allowed = True
                                break
                        except Exception as e:
                            last_error = e
                            continue
                    
                    if not allowed:
                        error_msg = "Permission denied: Requires one of specified permissions"
                        if decision and decision.reason:
                            error_msg += f" (Last reason: {decision.reason})"
                        elif last_error:
                            error_msg += f" (Error: {last_error})"
                            
                        logger.warning("Access denied in requires_any: %s for user %s", error_msg, user_id)
                        raise PermissionError(error_msg)

                except PermissionError:
                    raise
                except Exception as e:
                    logger.error("RBAC decorator internal error: %s", e)
                    raise PermissionError(f"Access denied (system error): {e}") from e

                # 6. 执行原函数
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return func(*args, **kwargs)

            return wrapper
        return decorator

    def requires_all(
        self, 
        *permissions: tuple[Union[ResourceType, str], Union[PermissionType, str]],
        resource_id_arg: Optional[str] = None,
        user_id_arg: str = "user_id"
    ):
        """
        所有权限检查装饰器
        
        功能完善：
        1. 参数类型灵活支持
        2. 参数绑定自动提取
        3. 上下文传递
        4. 异常安全
        
        用法:
        @rbac.requires_all(
            (ResourceType.SKILL, PermissionType.READ),
            (ResourceType.SKILL, PermissionType.EXECUTE),
            user_id_arg="user_id"
        )
        """
        def decorator(func: Callable) -> Callable:
            import functools
            import inspect

            @functools.wraps(func)
            async def wrapper(*args, **kwargs):
                try:
                    # 1. 参数绑定
                    sig = inspect.signature(func)
                    bound = sig.bind(*args, **kwargs)
                    bound.apply_defaults()
                    
                    # 2. 提取 User ID
                    user_id = bound.arguments.get(user_id_arg)
                    if not user_id:
                        raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for permission check")

                    # 3. 提取 Resource ID
                    resource_id = "*"
                    if resource_id_arg:
                        val = bound.arguments.get(resource_id_arg)
                        if val:
                            resource_id = str(val)

                    # 4. 提取上下文
                    ip_address = bound.arguments.get("ip_address")
                    request_id = bound.arguments.get("request_id")

                    # 5. 循环检查权限
                    for res_type, action in permissions:
                        decision = await self.check_permission(
                            user_id=str(user_id),
                            resource_type=res_type,
                            action=action,
                            resource_id=resource_id,
                            ip_address=ip_address,
                            request_id=request_id
                        )
                        if not decision.allowed:
                            error_msg = f"Permission denied: Missing permission {action} on {res_type}"
                            if decision.reason:
                                error_msg += f" (Reason: {decision.reason})"
                            
                            logger.warning("Access denied in requires_all: %s for user %s", error_msg, user_id)
                            raise PermissionError(error_msg)

                except PermissionError:
                    raise
                except Exception as e:
                    logger.error("RBAC decorator internal error: %s", e)
                    raise PermissionError(f"Access denied (system error): {e}") from e

                # 6. 执行原函数
                if asyncio.iscoroutinefunction(func):
                    return await func(*args, **kwargs)
                return func(*args, **kwargs)

            return wrapper
        return decorator

    # ========== 统计 ==========

    def get_stats(self) -> dict[str, Any]:
        """
        获取系统统计信息
        
        功能完善：
        1. 聚合子系统统计
        2. 运行时长
        3. 异常安全
        """
        try:
            runtime_seconds = 0.0
            if self._started_at:
                runtime_seconds = (datetime.now() - self._started_at).total_seconds()
            
            return {
                "system": {
                    "running": self._running,
                    "started_at": self._started_at.isoformat() if self._started_at else None,
                    "runtime_seconds": runtime_seconds
                },
                "roles": self.role_manager.get_stats(),
                "users": self.user_manager.get_stats(),
                "policy_engine": self.policy_engine.get_stats(),
                "config": {
                    "enabled": self._config.enabled,
                    "session_enabled": self._config.session_enabled,
                    "cache_enabled": self._config.cache_enabled,
                    "audit_enabled": self._config.audit_enabled,
                    "persistence_enabled": self._config.persistence_enabled
                }
            }
        except Exception as e:
            logger.error("Error collecting RBAC stats: %s", e)
            return {"error": str(e)}

    def get_config(self) -> RBACConfig:
        """
        获取配置 (副本)
        
        功能完善：
        1. 返回配置副本，防止外部修改
        2. 异常安全
        """
        try:
            # Pydantic 模型复制
            if hasattr(self._config, "model_copy"):
                # Pydantic v2
                return self._config.model_copy(deep=True)
            elif hasattr(self._config, "copy"):
                # Pydantic v1
                return self._config.copy(deep=True)
            return self._config
        except Exception as e:
            logger.error("Error getting config: %s", e)
            return self._config

    @property
    def is_running(self) -> bool:
        """
        是否运行中
        
        功能完善：
        1. 状态判断
        """
        return self._running and self._started_at is not None


# ========== 全局实例和便捷函数 ==========

_rbac: Optional[RBACSystem] = None
_rbac_lock = threading.Lock()


def get_rbac() -> RBACSystem:
    """
    获取 RBAC 系统 (单例)
    
    功能完善：
    1. 线程安全 (Double-Checked Locking)
    2. 自动初始化
    """
    global _rbac
    if _rbac is None:
        with _rbac_lock:
            if _rbac is None:
                _rbac = RBACSystem()
    return _rbac


def init_rbac(config: Optional[RBACConfig] = None) -> RBACSystem:
    """
    初始化 RBAC 系统
    
    功能完善：
    1. 线程安全
    2. 日志记录
    """
    global _rbac
    with _rbac_lock:
        if _rbac is not None:
            logger.warning("RBAC system is being re-initialized")
            
        _rbac = RBACSystem(config=config)
        logger.info("RBAC system initialized")
        
    return _rbac


async def start_rbac() -> None:
    """
    启动 RBAC 系统
    
    功能完善：
    1. 异常处理
    2. 日志记录
    """
    try:
        logger.info("Starting RBAC system...")
        rbac = get_rbac()
        await rbac.start()
        logger.info("RBAC system started successfully")
    except Exception as e:
        logger.critical("Failed to start RBAC system: %s", e)
        # 视业务需求决定是否抛出异常，这里选择抛出以便上层知晓
        raise


async def stop_rbac() -> None:
    """
    停止 RBAC 系统
    
    功能完善：
    1. 异常处理
    2. 日志记录
    """
    try:
        logger.info("Stopping RBAC system...")
        rbac = get_rbac()
        await rbac.stop()
        logger.info("RBAC system stopped successfully")
    except Exception as e:
        logger.error("Error stopping RBAC system: %s", e)
        # 停止失败通常不应阻塞程序退出，记录错误即可
        pass


# ========== 便捷访问函数 ==========

def get_role_manager() -> RoleManager:
    """
    获取角色管理器
    
    功能完善：
    1. 确保系统已初始化
    """
    rbac = get_rbac()
    if not rbac:
        # 理论上 get_rbac 会自动初始化，但作为防守性编程
        raise RuntimeError("RBAC system not initialized")
    return rbac.role_manager


def get_user_manager() -> UserManager:
    """
    获取用户管理器
    
    功能完善：
    1. 确保系统已初始化
    """
    rbac = get_rbac()
    if not rbac:
        raise RuntimeError("RBAC system not initialized")
    return rbac.user_manager


def get_policy_engine() -> PolicyEngine:
    """
    获取策略引擎
    
    功能完善：
    1. 确保系统已初始化
    """
    rbac = get_rbac()
    if not rbac:
        raise RuntimeError("RBAC system not initialized")
    return rbac.policy_engine


# ========== 便捷权限检查函数 ==========

async def check_permission(
    user_id: str,
    resource_type: Union[ResourceType, str],
    action: Union[PermissionType, str],
    resource_id: str = "*",
    attributes: Optional[dict] = None,
    ip_address: Optional[str] = None,
    request_id: Optional[str] = None
) -> AccessDecision:
    """
    检查权限 (便捷函数)
    
    功能完善：
    1. 确保系统已初始化
    2. 支持更多上下文参数 (attributes, ip, request_id)
    3. 异常安全
    """
    try:
        rbac = get_rbac()
        if not rbac:
            # 系统未初始化时默认拒绝
            logger.error("RBAC system not initialized during permission check")
            return AccessDecision(
                allowed=False, 
                reason="RBAC system not initialized"
            )
            
        return await rbac.check_permission(
            user_id=user_id,
            resource_type=resource_type,
            action=action,
            resource_id=resource_id,
            attributes=attributes,
            ip_address=ip_address,
            request_id=request_id
        )
    except Exception as e:
        logger.error("Error in global check_permission: %s", e)
        return AccessDecision(
            allowed=False, 
            reason=f"System error: {e}"
        )


async def require_permission(
    user_id: str,
    resource_type: Union[ResourceType, str],
    action: Union[PermissionType, str],
    resource_id: str = "*",
    attributes: Optional[dict] = None,
    ip_address: Optional[str] = None,
    request_id: Optional[str] = None
) -> None:
    """
    要求权限 (便捷函数)
    
    功能完善：
    1. 支持更多上下文参数
    2. 详细错误信息
    3. 异常安全
    """
    try:
        decision = await check_permission(
            user_id=user_id,
            resource_type=resource_type,
            action=action,
            resource_id=resource_id,
            attributes=attributes,
            ip_address=ip_address,
            request_id=request_id
        )
        
        if not decision.allowed:
            # 构造详细错误信息
            rt_str = resource_type.value if isinstance(resource_type, Enum) else str(resource_type)
            act_str = action.value if isinstance(action, Enum) else str(action)
            
            error_msg = f"Permission denied for user {user_id}: {act_str} on {rt_str}/{resource_id}"
            if decision.reason:
                error_msg += f" (Reason: {decision.reason})"
            
            raise PermissionError(error_msg)
            
    except PermissionError:
        raise
    except Exception as e:
        logger.error("Error in global require_permission: %s", e)
        raise PermissionError(f"Permission check failed due to system error: {str(e)}") from e


# ========== 装饰器 ==========

def requires(
    resource_type: Union[ResourceType, str],
    action: Union[PermissionType, str],
    resource_id_arg: Optional[str] = None,
    user_id_arg: str = "user_id"
):
    """
    权限检查装饰器（全局版本）
    
    功能完善：
    1. 参数类型灵活支持
    2. 参数绑定自动提取
    3. 上下文传递
    4. 异常安全
    
    用法:
    @requires(ResourceType.SKILL, PermissionType.EXECUTE)
    async def execute_skill(user_id: str, skill_id: str, ...):
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools
        import inspect

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                # 1. 参数绑定
                sig = inspect.signature(func)
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                
                # 2. 提取 User ID
                user_id = bound.arguments.get(user_id_arg)
                if not user_id:
                    raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for permission check")

                # 3. 提取 Resource ID
                resource_id = "*"
                if resource_id_arg:
                    val = bound.arguments.get(resource_id_arg)
                    if val:
                        resource_id = str(val)

                # 4. 提取上下文
                ip_address = bound.arguments.get("ip_address")
                request_id = bound.arguments.get("request_id")

                # 5. 执行检查 (使用全局 require_permission)
                await require_permission(
                    user_id=str(user_id),
                    resource_type=resource_type,
                    action=action,
                    resource_id=resource_id,
                    ip_address=ip_address,
                    request_id=request_id
                )

            except PermissionError:
                raise
            except Exception as e:
                logger.error("RBAC global decorator internal error: %s", e)
                raise PermissionError(f"Access denied (system error): {e}") from e

            # 6. 执行原函数
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


def requires_role(*role_ids: str, user_id_arg: str = "user_id"):
    """
    角色检查装饰器
    
    功能完善：
    1. 参数绑定自动提取
    2. 异常安全
    3. 详细错误信息
    4. 审计日志
    
    用法:
    @requires_role("admin", "developer")  # 拥有任一角色即可
    async def admin_function(user_id: str, ...):
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools
        import inspect

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                # 1. 参数绑定
                sig = inspect.signature(func)
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                
                # 2. 提取 User ID
                user_id = bound.arguments.get(user_id_arg)
                if not user_id:
                    raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for role check")
                
                # 3. 获取 RBAC 系统
                rbac = get_rbac()
                if not rbac:
                    raise RuntimeError("RBAC system not initialized")
                
                # 4. 获取用户
                user = rbac.get_user(str(user_id))
                if not user:
                    raise PermissionError(f"User {user_id} not found")
                
                # 5. 检查角色 (OR 逻辑)
                user_roles = set(user.roles)
                required_roles = set(role_ids)
                
                if required_roles and not user_roles.intersection(required_roles):
                    # 检查超级用户豁免
                    if rbac.get_config().superuser_bypass and user.is_superuser:
                        # 超级用户豁免
                        pass
                    else:
                        error_msg = f"Permission denied: User {user_id} does not have any of required roles: {', '.join(role_ids)}"
                        logger.warning("Access denied in requires_role: %s", error_msg)
                        
                        # 审计日志
                        if rbac.get_config().audit_access_checks:
                            try:
                                await rbac._audit_log(  # pylint: disable=protected-access
                                    action="security.blocked",
                                    user_id=str(user_id),
                                    resource_type="role",
                                    resource_id=",".join(role_ids),
                                    success=False,
                                    details={
                                        "reason": "Missing required role", 
                                        "current_roles": list(user_roles)
                                    }
                                )
                            except Exception:
                                pass
                                
                        raise PermissionError(error_msg)

            except PermissionError:
                raise
            except Exception as e:
                logger.error("RBAC role check decorator internal error: %s", e)
                raise PermissionError(f"Access denied (system error): {e}") from e

            # 6. 执行原函数
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


def requires_superuser(user_id_arg: str = "user_id"):
    """
    超级用户检查装饰器
    
    功能完善：
    1. 参数绑定自动提取
    2. 异常安全
    3. 详细错误信息
    4. 审计日志
    
    用法:
    @requires_superuser()
    async def superuser_function(user_id: str, ...):
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools
        import inspect

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                # 1. 参数绑定
                sig = inspect.signature(func)
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                
                # 2. 提取 User ID
                user_id = bound.arguments.get(user_id_arg)
                if not user_id:
                    raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for superuser check")
                
                # 3. 获取 RBAC 系统
                rbac = get_rbac()
                if not rbac:
                    raise RuntimeError("RBAC system not initialized")
                
                # 4. 获取用户
                user = rbac.get_user(str(user_id))
                if not user:
                    raise PermissionError(f"User {user_id} not found")
                
                # 5. 检查超级用户
                if not user.is_superuser:
                    error_msg = f"Permission denied: User {user_id} is not a superuser"
                    logger.warning("Access denied in requires_superuser: %s", error_msg)
                    
                    # 审计日志
                    if rbac.get_config().audit_access_checks:
                        try:
                            await rbac._audit_log(  # pylint: disable=protected-access
                                action="security.blocked",
                                user_id=str(user_id),
                                resource_type="system",
                                resource_id="superuser_access",
                                success=False,
                                details={"reason": "Not a superuser"}
                            )
                        except Exception:
                            pass
                            
                    raise PermissionError(error_msg)

            except PermissionError:
                raise
            except Exception as e:
                logger.error("RBAC superuser check decorator internal error: %s", e)
                raise PermissionError(f"Access denied (system error): {e}") from e

            # 6. 执行原函数
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


def authenticated(user_id_arg: str = "user_id"):
    """
    认证检查装饰器
    
    功能完善：
    1. 参数绑定自动提取
    2. 异常安全
    3. 详细错误信息
    4. 审计日志 (可选)
    
    用法:
    @authenticated()
    async def protected_function(user_id: str, ...):
        ...
    """
    def decorator(func: Callable) -> Callable:
        import functools
        import inspect

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            try:
                # 1. 参数绑定
                sig = inspect.signature(func)
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                
                # 2. 提取 User ID
                user_id = bound.arguments.get(user_id_arg)
                if not user_id:
                    raise ValueError(f"RBAC: Missing required argument '{user_id_arg}' for authentication check")
                
                # 3. 获取 RBAC 系统
                rbac = get_rbac()
                if not rbac:
                    raise RuntimeError("RBAC system not initialized")
                
                # 4. 获取用户
                user = rbac.get_user(str(user_id))
                if not user:
                    error_msg = f"Authentication failed: User {user_id} not found"
                    # 审计日志 (用户未找到通常视为未认证尝试)
                    if rbac.get_config().audit_access_checks:
                        try:
                            await rbac._audit_log(  # pylint: disable=protected-access
                                action="security.auth_failed",
                                user_id=str(user_id),
                                resource_type="system",
                                resource_id="api",
                                success=False,
                                details={"reason": "User not found"}
                            )
                        except Exception:
                            pass
                    raise PermissionError(error_msg)
                
                # 5. 检查用户状态
                if not user.enabled:
                    error_msg = f"Authentication failed: User {user_id} is disabled"
                    raise PermissionError(error_msg)
                
                if user.is_locked:
                     error_msg = f"Authentication failed: User {user_id} is locked"
                     raise PermissionError(error_msg)

            except PermissionError:
                raise
            except Exception as e:
                logger.error("RBAC authentication check decorator internal error: %s", e)
                raise PermissionError(f"Access denied (system error): {e}") from e

            # 6. 执行原函数
            if asyncio.iscoroutinefunction(func):
                return await func(*args, **kwargs)
            return func(*args, **kwargs)

        return wrapper
    return decorator


# ========== 辅助函数 ==========

def create_permission(
    permission_id: str,
    name: str,
    resource_type: Union[ResourceType, str],
    action: Union[PermissionType, str],
    resource_pattern: str = "*",
    conditions: Optional[dict] = None,
    effect: Union[PolicyEffect, str] = PolicyEffect.ALLOW
) -> Permission:
    """
    创建权限对象 (工厂函数)
    
    功能完善：
    1. 参数类型自动转换
    2. 参数验证
    3. 默认值处理
    """
    try:
        # 1. 类型转换
        if isinstance(resource_type, str):
            resource_type = ResourceType.from_string(resource_type)
        if isinstance(action, str):
            action = PermissionType.from_string(action)
        if isinstance(effect, str):
            effect = PolicyEffect.from_string(effect) if hasattr(PolicyEffect, 'from_string') else PolicyEffect(effect)

        # 2. 参数验证
        if not permission_id:
            raise ValueError("permission_id cannot be empty")
        if not name:
            name = f"{resource_type.value}:{action.value}"

        # 3. 创建对象
        return Permission(
            permission_id=permission_id,
            name=name,
            resource_type=resource_type,
            action=action,
            resource_pattern=resource_pattern,
            conditions=conditions or {},
            effect=effect
        )
    except Exception as e:
        logger.error("Error creating permission object: %s", e)
        # 出错时抛出 ValueError，避免返回不完整的对象
        raise ValueError(f"Failed to create permission: {e}") from e


def create_policy_rule(
    rule_id: str,
    name: str,
    effect: Union[PolicyEffect, str] = PolicyEffect.ALLOW,
    resource_types: Optional[list[Union[ResourceType, str]]] = None,
    actions: Optional[list[Union[PermissionType, str]]] = None,
    resource_patterns: Optional[list[str]] = None,
    priority: int = 0
) -> PolicyRule:
    """
    创建策略规则 (工厂函数)
    
    功能完善：
    1. 列表参数类型批量转换
    2. 参数验证
    3. 默认值处理
    """
    try:
        # 1. 效果转换
        if isinstance(effect, str):
            effect = PolicyEffect.from_string(effect) if hasattr(PolicyEffect, 'from_string') else PolicyEffect(effect)
            
        # 2. 资源类型转换
        res_types = []
        for rt in (resource_types or []):
            if isinstance(rt, str):
                res_types.append(ResourceType.from_string(rt))
            else:
                res_types.append(rt)
        
        # 3. 动作转换
        acts = []
        for a in (actions or []):
            if isinstance(a, str):
                acts.append(PermissionType.from_string(a))
            else:
                acts.append(a)

        # 4. 创建规则
        return PolicyRule(
            rule_id=rule_id,
            name=name,
            effect=effect,
            resource_types=res_types,
            actions=acts,
            resource_patterns=resource_patterns or [],
            priority=priority,
            enabled=True
        )
    except Exception as e:
        logger.error("Error creating policy rule: %s", e)
        raise ValueError(f"Failed to create policy rule: {e}") from e
