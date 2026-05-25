"""
上下文管理模块 - 生产级上下文管理

支持三层上下文：
1. 全局上下文 - 全租户共享，长期存储
2. 会话上下文 - 单用户会话，短期存储
3. 技能上下文 - 单次技能执行，任务完成后销毁

生产级特性：
- 监控与链路追踪集成
- 安全护栏和权限控制
- 持久化支持 (内存/Redis/文件)
- 会话生命周期管理
- 审计日志
- 健康检查
- 并发控制和速率限制
"""

import asyncio
import hashlib
import json
import logging
import os
import time
import uuid
from abc import ABC, abstractmethod
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class ContextConfig(BaseModel):
    """上下文管理配置"""
    # 会话配置
    session_ttl_seconds: int = Field(default=3600, description="会话超时时间(秒)")
    max_sessions_per_tenant: int = Field(default=1000, description="每租户最大会话数")
    max_conversation_history: int = Field(default=100, description="最大对话历史条数")
    
    # 技能上下文配置
    skill_ttl_seconds: int = Field(default=300, description="技能上下文超时时间(秒)")
    max_intermediate_results: int = Field(default=50, description="最大中间结果数")
    
    # 全局上下文配置
    global_cache_ttl_seconds: int = Field(default=86400, description="全局缓存超时时间(秒)")
    max_global_entries: int = Field(default=10000, description="最大全局条目数")
    
    # 清理配置
    cleanup_interval_seconds: int = Field(default=60, description="清理间隔(秒)")
    cleanup_batch_size: int = Field(default=100, description="每次清理批量大小")
    
    # 持久化配置
    enable_persistence: bool = Field(default=False, description="启用持久化")
    persistence_type: str = Field(default="memory", description="持久化类型: memory, file, redis")
    persistence_path: str = Field(default="./data/context", description="持久化路径")
    auto_save_interval: int = Field(default=300, description="自动保存间隔(秒)")
    
    # 监控配置
    enable_monitoring: bool = Field(default=True, description="启用监控")
    enable_audit: bool = Field(default=True, description="启用审计日志")
    
    # 安全配置
    enable_rbac: bool = Field(default=False, description="启用RBAC权限控制")
    enable_guardrails: bool = Field(default=True, description="启用安全护栏")
    max_value_size: int = Field(default=1048576, description="最大值大小(字节)")
    
    # 并发配置
    max_concurrent_operations: int = Field(default=100, description="最大并发操作数")
    operation_timeout: float = Field(default=30.0, description="操作超时时间(秒)")


class ContextType(Enum):
    """上下文类型"""
    GLOBAL = "global"      # 全局上下文
    SESSION = "session"    # 会话上下文
    SKILL = "skill"        # 技能上下文
    WORKFLOW = "workflow"  # 工作流上下文
    AGENT = "agent"        # 智能体上下文


class ContextPriority(Enum):
    """上下文优先级"""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


class SessionStatus(Enum):
    """会话状态"""
    ACTIVE = "active"
    IDLE = "idle"
    PAUSED = "paused"
    EXPIRED = "expired"
    TERMINATED = "terminated"


class SkillStatus(Enum):
    """技能执行状态"""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    RETRYING = "retrying"


@dataclass
class ContextEntry:
    """上下文条目"""
    key: str
    value: Any
    context_type: ContextType
    tenant_id: str = "default"
    session_id: Optional[str] = None
    task_id: Optional[str] = None
    user_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    metadata: dict = field(default_factory=dict)
    # 增强字段
    priority: ContextPriority = ContextPriority.NORMAL
    version: int = 1
    access_count: int = 0
    last_accessed_at: Optional[datetime] = None
    tags: list[str] = field(default_factory=list)
    source: str = "api"  # api, system, migration
    checksum: Optional[str] = None

    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    def touch(self) -> None:
        """更新访问时间"""
        self.access_count += 1
        self.last_accessed_at = datetime.now()

    def update_value(self, new_value: Any) -> None:
        """更新值"""
        self.value = new_value
        self.updated_at = datetime.now()
        self.version += 1
        self._update_checksum()

    def _update_checksum(self) -> None:
        """更新校验和"""
        try:
            value_str = json.dumps(self.value, sort_keys=True, default=str)
            self.checksum = hashlib.md5(value_str.encode()).hexdigest()
        except (TypeError, ValueError):
            self.checksum = None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "key": self.key,
            "value": self.value,
            "context_type": self.context_type.value,
            "tenant_id": self.tenant_id,
            "session_id": self.session_id,
            "task_id": self.task_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "metadata": self.metadata,
            "priority": self.priority.value,
            "version": self.version,
            "access_count": self.access_count,
            "last_accessed_at": self.last_accessed_at.isoformat() if self.last_accessed_at else None,
            "tags": self.tags,
            "source": self.source,
            "checksum": self.checksum
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ContextEntry":
        """从字典创建"""
        return cls(
            key=data["key"],
            value=data["value"],
            context_type=ContextType(data["context_type"]),
            tenant_id=data.get("tenant_id", "default"),
            session_id=data.get("session_id"),
            task_id=data.get("task_id"),
            user_id=data.get("user_id"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(),
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
            metadata=data.get("metadata", {}),
            priority=ContextPriority(data.get("priority", 1)),
            version=data.get("version", 1),
            access_count=data.get("access_count", 0),
            last_accessed_at=datetime.fromisoformat(data["last_accessed_at"]) if data.get("last_accessed_at") else None,
            tags=data.get("tags", []),
            source=data.get("source", "api"),
            checksum=data.get("checksum")
        )


class ContextStorage(ABC):
    """上下文存储抽象基类"""

    @abstractmethod
    async def get(self, key: str, tenant_id: str = "default") -> Optional[ContextEntry]:
        """获取上下文"""

    @abstractmethod
    async def set(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        ttl: Optional[int] = None,
        context_type: ContextType = ContextType.SESSION,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        priority: ContextPriority = ContextPriority.NORMAL,
        tags: Optional[list[str]] = None,
        source: str = "api"
    ) -> ContextEntry:
        """设置上下文"""

    @abstractmethod
    async def delete(self, key: str, tenant_id: str = "default") -> bool:
        """删除上下文"""

    @abstractmethod
    async def exists(self, key: str, tenant_id: str = "default") -> bool:
        """检查是否存在"""

    @abstractmethod
    async def clear_expired(self) -> int:
        """清理过期数据"""

    @abstractmethod
    async def list_keys(
        self,
        tenant_id: str = "default",
        pattern: Optional[str] = None,
        context_type: Optional[ContextType] = None,
        limit: int = 100
    ) -> list[str]:
        """列出键"""

    @abstractmethod
    async def get_stats(self) -> dict:
        """获取统计信息"""

    @abstractmethod
    async def save_to_disk(self, path: str) -> bool:
        """保存到磁盘"""

    @abstractmethod
    async def load_from_disk(self, path: str) -> bool:
        """从磁盘加载"""


class InMemoryContextStorage(ContextStorage):
    """
    内存上下文存储（用于开发/测试）

    生产环境建议替换为 Redis 实现
    """

    def __init__(self, max_entries: int = 10000):
        self._storage: dict[str, ContextEntry] = {}
        self._lock = asyncio.Lock()
        self._max_entries = max_entries
        self._stats = {
            "gets": 0,
            "sets": 0,
            "deletes": 0,
            "hits": 0,
            "misses": 0,
            "expirations": 0
        }

    def _make_key(self, key: str, tenant_id: str) -> str:
        """生成存储键"""
        return f"{tenant_id}:{key}"

    async def get(self, key: str, tenant_id: str = "default") -> Optional[ContextEntry]:
        """获取上下文"""
        storage_key = self._make_key(key, tenant_id)
        self._stats["gets"] += 1
        
        async with self._lock:
            entry = self._storage.get(storage_key)
            if entry is None:
                self._stats["misses"] += 1
                return None
            
            if entry.is_expired():
                del self._storage[storage_key]
                self._stats["expirations"] += 1
                self._stats["misses"] += 1
                return None
            
            # 更新访问信息
            entry.touch()
            self._stats["hits"] += 1
            return entry

    async def set(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        ttl: Optional[int] = None,
        context_type: ContextType = ContextType.SESSION,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        priority: ContextPriority = ContextPriority.NORMAL,
        tags: Optional[list[str]] = None,
        source: str = "api"
    ) -> ContextEntry:
        """设置上下文"""
        storage_key = self._make_key(key, tenant_id)
        expires_at = None
        if ttl:
            expires_at = datetime.now() + timedelta(seconds=ttl)

        entry = ContextEntry(
            key=key,
            value=value,
            context_type=context_type,
            tenant_id=tenant_id,
            session_id=session_id,
            task_id=task_id,
            user_id=user_id,
            expires_at=expires_at,
            metadata=metadata or {},
            priority=priority,
            tags=tags or [],
            source=source
        )
        # 计算校验和
        try:
            value_str = json.dumps(entry.value, sort_keys=True, default=str)
            entry.checksum = hashlib.md5(value_str.encode()).hexdigest()
        except (TypeError, ValueError):
            entry.checksum = None

        async with self._lock:
            # 检查容量限制
            if len(self._storage) >= self._max_entries and storage_key not in self._storage:
                await self._evict_entries(1)
            
            self._storage[storage_key] = entry
            self._stats["sets"] += 1

        return entry

    async def _evict_entries(self, count: int) -> int:
        """驱逐条目（基于优先级和访问时间）"""
        if not self._storage:
            return 0
        
        # 按优先级和最后访问时间排序
        entries = list(self._storage.items())
        entries.sort(
            key=lambda x: (
                x[1].priority.value,
                x[1].last_accessed_at or x[1].created_at
            )
        )
        
        evicted = 0
        for key, _ in entries[:count]:
            del self._storage[key]
            evicted += 1
        
        return evicted

    async def delete(self, key: str, tenant_id: str = "default") -> bool:
        """删除上下文"""
        storage_key = self._make_key(key, tenant_id)
        async with self._lock:
            if storage_key in self._storage:
                del self._storage[storage_key]
                self._stats["deletes"] += 1
                return True
            return False

    async def exists(self, key: str, tenant_id: str = "default") -> bool:
        """检查是否存在"""
        entry = await self.get(key, tenant_id)
        return entry is not None

    async def clear_expired(self) -> int:
        """清理过期数据"""
        count = 0
        async with self._lock:
            expired_keys = [
                k for k, v in self._storage.items()
                if v.is_expired()
            ]
            for key in expired_keys:
                del self._storage[key]
                count += 1
                self._stats["expirations"] += 1
        return count

    async def clear_by_session(self, session_id: str) -> int:
        """清理指定会话的数据"""
        count = 0
        async with self._lock:
            keys_to_delete = [
                k for k, v in self._storage.items()
                if v.session_id == session_id
            ]
            for key in keys_to_delete:
                del self._storage[key]
                count += 1
        return count

    async def clear_by_task(self, task_id: str) -> int:
        """清理指定任务的数据"""
        count = 0
        async with self._lock:
            keys_to_delete = [
                k for k, v in self._storage.items()
                if v.task_id == task_id
            ]
            for key in keys_to_delete:
                del self._storage[key]
                count += 1
        return count

    async def clear_by_tenant(self, tenant_id: str) -> int:
        """清理指定租户的数据"""
        count = 0
        async with self._lock:
            keys_to_delete = [
                k for k, v in self._storage.items()
                if v.tenant_id == tenant_id
            ]
            for key in keys_to_delete:
                del self._storage[key]
                count += 1
        return count

    async def list_keys(
        self,
        tenant_id: str = "default",
        pattern: Optional[str] = None,
        context_type: Optional[ContextType] = None,
        limit: int = 100
    ) -> list[str]:
        """列出键"""
        import fnmatch
        
        async with self._lock:
            keys = []
            for _, entry in self._storage.items():
                # 租户过滤
                if entry.tenant_id != tenant_id:
                    continue
                
                # 类型过滤
                if context_type and entry.context_type != context_type:
                    continue
                
                # 模式匹配
                if pattern and not fnmatch.fnmatch(entry.key, pattern):
                    continue
                
                keys.append(entry.key)
                
                if len(keys) >= limit:
                    break
            
            return keys

    async def get_stats(self) -> dict:
        """获取统计信息"""
        async with self._lock:
            total = len(self._storage)
            by_type = {}
            by_tenant = {}
            
            for entry in self._storage.values():
                # 按类型统计
                type_name = entry.context_type.value
                by_type[type_name] = by_type.get(type_name, 0) + 1
                
                # 按租户统计
                by_tenant[entry.tenant_id] = by_tenant.get(entry.tenant_id, 0) + 1
            
            return {
                "total_entries": total,
                "max_entries": self._max_entries,
                "usage_percent": (total / self._max_entries * 100) if self._max_entries > 0 else 0,
                "by_type": by_type,
                "by_tenant": by_tenant,
                "operations": self._stats.copy(),
                "hit_rate": (
                    self._stats["hits"] / (self._stats["hits"] + self._stats["misses"]) * 100
                    if (self._stats["hits"] + self._stats["misses"]) > 0 else 0
                )
            }

    async def save_to_disk(self, path: str) -> bool:
        """保存到磁盘"""
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            
            async with self._lock:
                data = {
                    "version": "1.0",
                    "timestamp": datetime.now().isoformat(),
                    "entries": {k: v.to_dict() for k, v in self._storage.items()},
                    "stats": self._stats.copy()
                }
            
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, default=str)
            
            logger.info("Context storage saved to %s (%d entries)", path, len(data["entries"]))
            return True
            
        except Exception as e:
            logger.error("Failed to save context storage: %s", e)
            return False

    async def load_from_disk(self, path: str) -> bool:
        """从磁盘加载"""
        try:
            if not os.path.exists(path):
                logger.warning("Context storage file not found: %s", path)
                return False
            
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            async with self._lock:
                self._storage.clear()
                for key, entry_data in data.get("entries", {}).items():
                    try:
                        entry = ContextEntry.from_dict(entry_data)
                        if not entry.is_expired():
                            self._storage[key] = entry
                    except Exception as e:
                        logger.warning("Failed to load entry %s: %s", key, e)
            
            logger.info("Context storage loaded from %s (%d entries)", path, len(self._storage))
            return True
            
        except Exception as e:
            logger.error("Failed to load context storage: %s", e)
            return False


class FileContextStorage(ContextStorage):
    """
    文件持久化上下文存储
    
    每次写入都会持久化到文件
    """

    def __init__(self, path: str, max_entries: int = 10000):
        self._base_path = Path(path)
        self._base_path.mkdir(parents=True, exist_ok=True)
        self._memory_storage = InMemoryContextStorage(max_entries)
        self._lock = asyncio.Lock()

    def _get_file_path(self, tenant_id: str) -> Path:
        """获取租户文件路径"""
        return self._base_path / f"{tenant_id}.json"

    async def get(self, key: str, tenant_id: str = "default") -> Optional[ContextEntry]:
        """获取上下文"""
        return await self._memory_storage.get(key, tenant_id)

    async def set(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        ttl: Optional[int] = None,
        context_type: ContextType = ContextType.SESSION,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        priority: ContextPriority = ContextPriority.NORMAL,
        tags: Optional[list[str]] = None,
        source: str = "api"
    ) -> ContextEntry:
        """设置上下文"""
        entry = await self._memory_storage.set(
            key=key,
            value=value,
            tenant_id=tenant_id,
            ttl=ttl,
            context_type=context_type,
            session_id=session_id,
            task_id=task_id,
            user_id=user_id,
            metadata=metadata,
            priority=priority,
            tags=tags,
            source=source
        )
        
        # 异步持久化
        asyncio.create_task(self._persist_tenant(tenant_id))
        
        return entry

    async def _persist_tenant(self, tenant_id: str) -> None:
        """持久化租户数据"""
        async with self._lock:
            file_path = self._get_file_path(tenant_id)
            await self._memory_storage.save_to_disk(str(file_path))

    async def delete(self, key: str, tenant_id: str = "default") -> bool:
        """删除上下文"""
        result = await self._memory_storage.delete(key, tenant_id)
        if result:
            asyncio.create_task(self._persist_tenant(tenant_id))
        return result

    async def exists(self, key: str, tenant_id: str = "default") -> bool:
        """检查是否存在"""
        return await self._memory_storage.exists(key, tenant_id)

    async def clear_expired(self) -> int:
        """清理过期数据"""
        return await self._memory_storage.clear_expired()

    async def list_keys(
        self,
        tenant_id: str = "default",
        pattern: Optional[str] = None,
        context_type: Optional[ContextType] = None,
        limit: int = 100
    ) -> list[str]:
        """列出键"""
        return await self._memory_storage.list_keys(tenant_id, pattern, context_type, limit)

    async def get_stats(self) -> dict:
        """获取统计信息"""
        stats = await self._memory_storage.get_stats()
        stats["storage_type"] = "file"
        stats["base_path"] = str(self._base_path)
        return stats

    async def save_to_disk(self, path: str) -> bool:
        """保存到磁盘"""
        return await self._memory_storage.save_to_disk(path)

    async def load_from_disk(self, path: str) -> bool:
        """从磁盘加载"""
        return await self._memory_storage.load_from_disk(path)


@dataclass
class SessionContext:
    """会话上下文 - 增强版"""
    session_id: str
    tenant_id: str = "default"
    user_id: Optional[str] = None
    agent_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    last_active_at: datetime = field(default_factory=datetime.now)
    expires_at: Optional[datetime] = None
    metadata: dict = field(default_factory=dict)
    conversation_history: list = field(default_factory=list)
    task_progress: dict = field(default_factory=dict)
    variables: dict = field(default_factory=dict)
    # 增强字段
    status: SessionStatus = SessionStatus.ACTIVE
    max_history: int = 100
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    locale: str = "zh-CN"
    timezone: str = "Asia/Shanghai"
    tags: list[str] = field(default_factory=list)
    permissions: list[str] = field(default_factory=list)
    # 统计信息
    message_count: int = 0
    skill_invocations: int = 0
    errors_count: int = 0
    # 限流
    rate_limit_tokens: int = 100
    rate_limit_reset_at: Optional[datetime] = None

    def __post_init__(self):
        """初始化后处理"""
        if self.expires_at is None:
            # 默认1小时过期
            self.expires_at = datetime.now() + timedelta(hours=1)

    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.expires_at is None:
            return False
        return datetime.now() > self.expires_at

    def is_active(self) -> bool:
        """检查是否活跃"""
        return self.status == SessionStatus.ACTIVE and not self.is_expired()

    def touch(self) -> None:
        """更新活跃时间"""
        self.last_active_at = datetime.now()
        if self.status == SessionStatus.IDLE:
            self.status = SessionStatus.ACTIVE

    def pause(self) -> None:
        """暂停会话"""
        self.status = SessionStatus.PAUSED
        self.last_active_at = datetime.now()

    def resume(self) -> None:
        """恢复会话"""
        if self.status == SessionStatus.PAUSED:
            self.status = SessionStatus.ACTIVE
            self.last_active_at = datetime.now()

    def terminate(self) -> None:
        """终止会话"""
        self.status = SessionStatus.TERMINATED
        self.last_active_at = datetime.now()

    def extend_ttl(self, seconds: int) -> None:
        """延长过期时间"""
        self.expires_at = datetime.now() + timedelta(seconds=seconds)
        self.touch()

    def add_message(self, role: str, content: str, metadata: Optional[dict] = None) -> dict:
        """添加对话消息"""
        message = {
            "id": str(uuid.uuid4())[:8],
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
            "metadata": metadata or {}
        }
        
        self.conversation_history.append(message)
        self.message_count += 1
        self.touch()
        
        # 限制历史长度
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
        
        return message

    def get_recent_messages(self, count: int = 10) -> list:
        """获取最近的消息"""
        return self.conversation_history[-count:]

    def get_messages_by_role(self, role: str) -> list:
        """按角色获取消息"""
        return [m for m in self.conversation_history if m.get("role") == role]

    def clear_history(self) -> int:
        """清空对话历史"""
        count = len(self.conversation_history)
        self.conversation_history = []
        return count

    def set_variable(self, key: str, value: Any) -> None:
        """设置变量"""
        self.variables[key] = value
        self.touch()

    def get_variable(self, key: str, default: Any = None) -> Any:
        """获取变量"""
        return self.variables.get(key, default)

    def delete_variable(self, key: str) -> bool:
        """删除变量"""
        if key in self.variables:
            del self.variables[key]
            self.touch()
            return True
        return False

    def update_task_progress(self, task_id: str, progress: float, status: str = "running") -> None:
        """更新任务进度"""
        self.task_progress[task_id] = {
            "progress": min(1.0, max(0.0, progress)),
            "status": status,
            "updated_at": datetime.now().isoformat()
        }
        self.touch()

    def complete_task(self, task_id: str, result: Any = None) -> None:
        """完成任务"""
        self.task_progress[task_id] = {
            "progress": 1.0,
            "status": "completed",
            "result": result,
            "updated_at": datetime.now().isoformat()
        }
        self.skill_invocations += 1
        self.touch()

    def fail_task(self, task_id: str, error: str) -> None:
        """任务失败"""
        self.task_progress[task_id] = {
            "progress": self.task_progress.get(task_id, {}).get("progress", 0),
            "status": "failed",
            "error": error,
            "updated_at": datetime.now().isoformat()
        }
        self.errors_count += 1
        self.touch()

    def check_rate_limit(self, cost: int = 1) -> bool:
        """检查速率限制"""
        now = datetime.now()
        
        # 重置令牌
        if self.rate_limit_reset_at is None or now > self.rate_limit_reset_at:
            self.rate_limit_tokens = 100
            self.rate_limit_reset_at = now + timedelta(minutes=1)
        
        if self.rate_limit_tokens >= cost:
            self.rate_limit_tokens -= cost
            return True
        return False

    def has_permission(self, permission: str) -> bool:
        """检查权限"""
        if "*" in self.permissions:
            return True
        return permission in self.permissions

    def add_tag(self, tag: str) -> None:
        """添加标签"""
        if tag not in self.tags:
            self.tags.append(tag)

    def remove_tag(self, tag: str) -> bool:
        """移除标签"""
        if tag in self.tags:
            self.tags.remove(tag)
            return True
        return False

    def get_summary(self) -> dict:
        """获取会话摘要"""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "status": self.status.value,
            "message_count": self.message_count,
            "skill_invocations": self.skill_invocations,
            "errors_count": self.errors_count,
            "created_at": self.created_at.isoformat(),
            "last_active_at": self.last_active_at.isoformat(),
            "is_expired": self.is_expired(),
            "active_tasks": len([t for t in self.task_progress.values() if t.get("status") == "running"])
        }

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "agent_id": self.agent_id,
            "created_at": self.created_at.isoformat(),
            "last_active_at": self.last_active_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "metadata": self.metadata,
            "conversation_history": self.conversation_history,
            "task_progress": self.task_progress,
            "variables": self.variables,
            "status": self.status.value,
            "max_history": self.max_history,
            "client_ip": self.client_ip,
            "user_agent": self.user_agent,
            "locale": self.locale,
            "timezone": self.timezone,
            "tags": self.tags,
            "permissions": self.permissions,
            "message_count": self.message_count,
            "skill_invocations": self.skill_invocations,
            "errors_count": self.errors_count
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SessionContext":
        """从字典创建"""
        return cls(
            session_id=data["session_id"],
            tenant_id=data.get("tenant_id", "default"),
            user_id=data.get("user_id"),
            agent_id=data.get("agent_id"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            last_active_at=datetime.fromisoformat(data["last_active_at"]) if data.get("last_active_at") else datetime.now(),
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
            metadata=data.get("metadata", {}),
            conversation_history=data.get("conversation_history", []),
            task_progress=data.get("task_progress", {}),
            variables=data.get("variables", {}),
            status=SessionStatus(data.get("status", "active")),
            max_history=data.get("max_history", 100),
            client_ip=data.get("client_ip"),
            user_agent=data.get("user_agent"),
            locale=data.get("locale", "zh-CN"),
            timezone=data.get("timezone", "Asia/Shanghai"),
            tags=data.get("tags", []),
            permissions=data.get("permissions", []),
            message_count=data.get("message_count", 0),
            skill_invocations=data.get("skill_invocations", 0),
            errors_count=data.get("errors_count", 0)
        )


@dataclass
class SkillContext:
    """技能执行上下文 - 增强版"""
    task_id: str
    skill_id: str
    session_id: Optional[str] = None
    tenant_id: str = "default"
    user_id: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    input_params: dict = field(default_factory=dict)
    intermediate_results: list = field(default_factory=list)
    output_result: Any = None
    status: SkillStatus = SkillStatus.PENDING
    error_message: Optional[str] = None
    error_type: Optional[str] = None
    execution_time: float = 0.0
    metadata: dict = field(default_factory=dict)
    # 增强字段
    parent_task_id: Optional[str] = None
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    priority: ContextPriority = ContextPriority.NORMAL
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_count: int = 0
    retry_delay: float = 1.0
    last_retry_at: Optional[datetime] = None
    tags: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    # 资源使用
    memory_used_bytes: int = 0
    cpu_time_seconds: float = 0.0
    # 回调
    on_complete: Optional[str] = None  # 回调函数名
    on_error: Optional[str] = None

    def start(self) -> None:
        """开始执行"""
        self.started_at = datetime.now()
        self.status = SkillStatus.RUNNING

    def complete(self, result: Any = None) -> None:
        """完成执行"""
        self.completed_at = datetime.now()
        self.status = SkillStatus.COMPLETED
        self.output_result = result
        if self.started_at:
            self.execution_time = (self.completed_at - self.started_at).total_seconds()

    def fail(self, error: str, error_type: Optional[str] = None) -> None:
        """执行失败"""
        self.completed_at = datetime.now()
        self.status = SkillStatus.FAILED
        self.error_message = error
        self.error_type = error_type
        if self.started_at:
            self.execution_time = (self.completed_at - self.started_at).total_seconds()

    def timeout(self) -> None:
        """执行超时"""
        self.completed_at = datetime.now()
        self.status = SkillStatus.TIMEOUT
        self.error_message = f"Execution timed out after {self.timeout_seconds}s"
        if self.started_at:
            self.execution_time = (self.completed_at - self.started_at).total_seconds()

    def cancel(self) -> None:
        """取消执行"""
        self.completed_at = datetime.now()
        self.status = SkillStatus.CANCELLED
        if self.started_at:
            self.execution_time = (self.completed_at - self.started_at).total_seconds()

    def pause(self) -> None:
        """暂停执行"""
        if self.status == SkillStatus.RUNNING:
            self.status = SkillStatus.PAUSED

    def resume(self) -> None:
        """恢复执行"""
        if self.status == SkillStatus.PAUSED:
            self.status = SkillStatus.RUNNING

    def should_retry(self) -> bool:
        """检查是否应该重试"""
        if self.status not in [SkillStatus.FAILED, SkillStatus.TIMEOUT]:
            return False
        return self.retry_count < self.max_retries

    def prepare_retry(self) -> bool:
        """准备重试"""
        if not self.should_retry():
            return False
        
        self.retry_count += 1
        self.last_retry_at = datetime.now()
        self.status = SkillStatus.RETRYING
        self.error_message = None
        self.error_type = None
        self.started_at = None
        self.completed_at = None
        return True

    def get_retry_delay(self) -> float:
        """获取重试延迟（指数退避）"""
        return self.retry_delay * (2 ** (self.retry_count - 1))

    def is_terminal(self) -> bool:
        """检查是否处于终态"""
        return self.status in [
            SkillStatus.COMPLETED,
            SkillStatus.FAILED,
            SkillStatus.TIMEOUT,
            SkillStatus.CANCELLED
        ]

    def is_running(self) -> bool:
        """检查是否正在运行"""
        return self.status in [SkillStatus.RUNNING, SkillStatus.RETRYING]

    def check_timeout(self) -> bool:
        """检查是否超时"""
        if self.started_at is None:
            return False
        elapsed = (datetime.now() - self.started_at).total_seconds()
        return elapsed > self.timeout_seconds

    def add_intermediate_result(
        self,
        step: str,
        result: Any,
        duration_ms: Optional[float] = None,
        metadata: Optional[dict] = None
    ) -> dict:
        """添加中间结果"""
        entry = {
            "step": step,
            "result": result,
            "timestamp": datetime.now().isoformat(),
            "duration_ms": duration_ms,
            "metadata": metadata or {}
        }
        self.intermediate_results.append(entry)
        return entry

    def get_last_result(self) -> Optional[dict]:
        """获取最后一个中间结果"""
        if self.intermediate_results:
            return self.intermediate_results[-1]
        return None

    def set_status(self, status: SkillStatus, error: Optional[str] = None) -> None:
        """设置状态"""
        self.status = status
        if error:
            self.error_message = error

    def get_duration(self) -> float:
        """获取执行时长"""
        if self.execution_time > 0:
            return self.execution_time
        
        if self.started_at:
            end = self.completed_at or datetime.now()
            return (end - self.started_at).total_seconds()
        
        return 0.0

    def get_summary(self) -> dict:
        """获取执行摘要"""
        return {
            "task_id": self.task_id,
            "skill_id": self.skill_id,
            "status": self.status.value,
            "duration_seconds": self.get_duration(),
            "retry_count": self.retry_count,
            "intermediate_steps": len(self.intermediate_results),
            "has_error": self.error_message is not None
        }

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "task_id": self.task_id,
            "skill_id": self.skill_id,
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "input_params": self.input_params,
            "intermediate_results": self.intermediate_results,
            "output_result": self.output_result,
            "status": self.status.value,
            "error_message": self.error_message,
            "error_type": self.error_type,
            "execution_time": self.execution_time,
            "metadata": self.metadata,
            "parent_task_id": self.parent_task_id,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "priority": self.priority.value,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "retry_count": self.retry_count,
            "retry_delay": self.retry_delay,
            "last_retry_at": self.last_retry_at.isoformat() if self.last_retry_at else None,
            "tags": self.tags,
            "dependencies": self.dependencies,
            "memory_used_bytes": self.memory_used_bytes,
            "cpu_time_seconds": self.cpu_time_seconds
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SkillContext":
        """从字典创建"""
        return cls(
            task_id=data["task_id"],
            skill_id=data["skill_id"],
            session_id=data.get("session_id"),
            tenant_id=data.get("tenant_id", "default"),
            user_id=data.get("user_id"),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            started_at=datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None,
            completed_at=datetime.fromisoformat(data["completed_at"]) if data.get("completed_at") else None,
            input_params=data.get("input_params", {}),
            intermediate_results=data.get("intermediate_results", []),
            output_result=data.get("output_result"),
            status=SkillStatus(data.get("status", "pending")),
            error_message=data.get("error_message"),
            error_type=data.get("error_type"),
            execution_time=data.get("execution_time", 0.0),
            metadata=data.get("metadata", {}),
            parent_task_id=data.get("parent_task_id"),
            trace_id=data.get("trace_id"),
            span_id=data.get("span_id"),
            priority=ContextPriority(data.get("priority", 1)),
            timeout_seconds=data.get("timeout_seconds", 60.0),
            max_retries=data.get("max_retries", 3),
            retry_count=data.get("retry_count", 0),
            retry_delay=data.get("retry_delay", 1.0),
            last_retry_at=datetime.fromisoformat(data["last_retry_at"]) if data.get("last_retry_at") else None,
            tags=data.get("tags", []),
            dependencies=data.get("dependencies", []),
            memory_used_bytes=data.get("memory_used_bytes", 0),
            cpu_time_seconds=data.get("cpu_time_seconds", 0.0)
        )


class ContextManager:
    """
    上下文管理器 - 统一管理三层上下文（生产级增强版）

    提供：
    - 全局上下文管理（配置、词典等）
    - 会话上下文管理（对话历史、任务进度）
    - 技能上下文管理（执行状态、中间结果）
    
    生产级特性：
    - 监控与链路追踪集成
    - RBAC 权限控制
    - 审计日志
    - 健康检查
    - 持久化支持
    - 并发控制
    """

    def __init__(
        self,
        config: Optional[ContextConfig] = None,
        storage: Optional[ContextStorage] = None
    ):
        self._config = config or ContextConfig()
        
        # 初始化存储
        if storage:
            self._storage = storage
        elif self._config.persistence_type == "file":
            self._storage = FileContextStorage(
                self._config.persistence_path,
                self._config.max_global_entries
            )
        else:
            self._storage = InMemoryContextStorage(self._config.max_global_entries)
        
        # 会话和技能上下文
        self._sessions: dict[str, SessionContext] = {}
        self._skill_contexts: dict[str, SkillContext] = {}
        
        # 并发控制
        self._lock = asyncio.Lock()
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._semaphore = asyncio.Semaphore(self._config.max_concurrent_operations)
        
        # 后台任务
        self._cleanup_task: Optional[asyncio.Task] = None
        self._persist_task: Optional[asyncio.Task] = None
        self._running = False
        
        # 监控集成
        self._monitoring: Optional[Any] = None
        if self._config.enable_monitoring:
            try:
                from common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError:
                logger.warning("Monitoring module not available")
        
        # 统计信息
        self._stats = {
            "sessions_created": 0,
            "sessions_expired": 0,
            "sessions_terminated": 0,
            "skills_created": 0,
            "skills_completed": 0,
            "skills_failed": 0,
            "skills_timeout": 0,
            "global_sets": 0,
            "global_gets": 0,
            "errors": 0
        }
        
        # 事件回调
        self._callbacks: dict[str, list[Callable]] = {
            "session_created": [],
            "session_expired": [],
            "session_terminated": [],
            "skill_started": [],
            "skill_completed": [],
            "skill_failed": [],
            "context_changed": []
        }
        
        logger.info(
            "Context manager initialized (storage=%s, monitoring=%s)",
            self._config.persistence_type,
            self._config.enable_monitoring
        )

    @property
    def config(self) -> ContextConfig:
        """获取配置"""
        return self._config

    async def start(self) -> None:
        """启动上下文管理器"""
        if self._running:
            return
        
        self._running = True
        
        # 加载持久化数据
        if self._config.enable_persistence:
            await self._load_persisted_data()
        
        # 启动清理任务
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        
        # 启动持久化任务
        if self._config.enable_persistence:
            self._persist_task = asyncio.create_task(self._persist_loop())
        
        # 注册健康检查
        if self._monitoring:
            self._monitoring.health.register("context_manager", self._health_check_func)
        
        # 记录审计日志
        if self._monitoring and self._config.enable_audit:
            from common.monitoring import AuditAction
            await self._monitoring.audit.log(
                action=AuditAction.SYSTEM_START,
                resource_type="context_manager",
                details={"config": self._config.model_dump()}
            )
        
        logger.info("Context manager started")

    async def stop(self) -> None:
        """停止上下文管理器"""
        if not self._running:
            return
        
        self._running = False
        
        # 停止后台任务
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            self._cleanup_task = None
        
        if self._persist_task:
            self._persist_task.cancel()
            try:
                await self._persist_task
            except asyncio.CancelledError:
                pass
            self._persist_task = None
        
        # 最终持久化
        if self._config.enable_persistence:
            await self._persist_data()
        
        # 记录审计日志
        if self._monitoring and self._config.enable_audit:
            from common.monitoring import AuditAction
            await self._monitoring.audit.log(
                action=AuditAction.SYSTEM_STOP,
                resource_type="context_manager",
                details={"stats": self._stats.copy()}
            )
        
        logger.info("Context manager stopped")

    async def _cleanup_loop(self) -> None:
        """定期清理过期数据"""
        while self._running:
            try:
                await asyncio.sleep(self._config.cleanup_interval_seconds)
                
                # 清理过期上下文条目
                expired_count = await self._storage.clear_expired()
                if expired_count > 0:
                    logger.info("Cleaned up %d expired context entries", expired_count)
                
                # 清理过期会话
                await self._cleanup_sessions()
                
                # 清理过期技能上下文
                await self._cleanup_skill_contexts()
                
                # 更新指标
                if self._monitoring:
                    await self._monitoring.metrics.gauge_set(
                        "context_active_sessions",
                        len(self._sessions),
                        description="Active sessions count"
                    )
                    await self._monitoring.metrics.gauge_set(
                        "context_active_skills",
                        len(self._skill_contexts),
                        description="Active skill contexts count"
                    )
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in cleanup loop: %s", e)
                self._stats["errors"] += 1

    async def _persist_loop(self) -> None:
        """定期持久化数据"""
        while self._running:
            try:
                await asyncio.sleep(self._config.auto_save_interval)
                await self._persist_data()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Error in persist loop: %s", e)

    async def _persist_data(self) -> None:
        """持久化数据"""
        if not self._config.enable_persistence:
            return
        
        try:
            # 保存上下文存储
            storage_path = os.path.join(self._config.persistence_path, "context_storage.json")
            await self._storage.save_to_disk(storage_path)
            
            # 保存会话
            sessions_path = os.path.join(self._config.persistence_path, "sessions.json")
            Path(sessions_path).parent.mkdir(parents=True, exist_ok=True)
            
            async with self._lock:
                sessions_data = {
                    sid: session.to_dict()
                    for sid, session in self._sessions.items()
                    if not session.is_expired()
                }
            
            with open(sessions_path, "w", encoding="utf-8") as f:
                json.dump(sessions_data, f, indent=2, default=str)
            
            logger.debug("Persisted %d sessions", len(sessions_data))
            
        except Exception as e:
            logger.error("Failed to persist data: %s", e)

    async def _load_persisted_data(self) -> None:
        """加载持久化数据"""
        try:
            # 加载上下文存储
            storage_path = os.path.join(self._config.persistence_path, "context_storage.json")
            if os.path.exists(storage_path):
                await self._storage.load_from_disk(storage_path)
            
            # 加载会话
            sessions_path = os.path.join(self._config.persistence_path, "sessions.json")
            if os.path.exists(sessions_path):
                with open(sessions_path, "r", encoding="utf-8") as f:
                    sessions_data = json.load(f)
                
                async with self._lock:
                    for sid, session_data in sessions_data.items():
                        try:
                            session = SessionContext.from_dict(session_data)
                            if not session.is_expired():
                                self._sessions[sid] = session
                        except Exception as e:
                            logger.warning("Failed to load session %s: %s", sid, e)
                
                logger.info("Loaded %d sessions", len(self._sessions))
                
        except Exception as e:
            logger.error("Failed to load persisted data: %s", e)

    async def _cleanup_sessions(self) -> None:
        """清理过期会话"""
        now = datetime.now()
        expired_sessions = []
        
        async with self._lock:
            for sid, session in list(self._sessions.items()):
                # 检查过期
                if session.is_expired():
                    expired_sessions.append(sid)
                    continue
                
                # 检查空闲超时
                idle_seconds = (now - session.last_active_at).total_seconds()
                if idle_seconds > self._config.session_ttl_seconds:
                    session.status = SessionStatus.EXPIRED
                    expired_sessions.append(sid)
            
            for sid in expired_sessions:
                session = self._sessions.pop(sid, None)
                if session:
                    self._stats["sessions_expired"] += 1
                    await self._emit_event("session_expired", session)
                    logger.info("Cleaned up expired session: %s", sid)

    async def _cleanup_skill_contexts(self) -> None:
        """清理过期技能上下文"""
        now = datetime.now()
        expired_skills = []
        
        async with self._lock:
            for task_id, ctx in list(self._skill_contexts.items()):
                # 检查已完成且超过保留时间
                if ctx.is_terminal():
                    completed_at = ctx.completed_at or now
                    if (now - completed_at).total_seconds() > self._config.skill_ttl_seconds:
                        expired_skills.append(task_id)
            
            for task_id in expired_skills:
                del self._skill_contexts[task_id]

    def _health_check_func(self):
        """健康检查函数"""
        from common.monitoring import HealthCheck, HealthStatus
        
        # 检查会话数量
        session_count = len(self._sessions)
        max_sessions = self._config.max_sessions_per_tenant * 10  # 假设最多10个租户
        
        if session_count > max_sessions * 0.9:
            return HealthCheck(
                name="context_manager",
                status=HealthStatus.DEGRADED,
                message=f"High session count: {session_count}/{max_sessions}",
                details={"session_count": session_count, "threshold": max_sessions}
            )
        
        # 检查错误率
        total_ops = sum([
            self._stats["sessions_created"],
            self._stats["skills_created"],
            self._stats["global_sets"]
        ])
        
        if total_ops > 0:
            error_rate = self._stats["errors"] / total_ops
            if error_rate > 0.1:
                return HealthCheck(
                    name="context_manager",
                    status=HealthStatus.UNHEALTHY,
                    message=f"High error rate: {error_rate:.2%}",
                    details={"error_rate": error_rate, "errors": self._stats["errors"]}
                )
        
        return HealthCheck(
            name="context_manager",
            status=HealthStatus.HEALTHY,
            message="Context manager is healthy",
            details={
                "sessions": session_count,
                "skills": len(self._skill_contexts),
                "stats": self._stats.copy()
            }
        )

    async def _emit_event(self, event: str, data: Any) -> None:
        """触发事件"""
        for callback in self._callbacks.get(event, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    await callback(data)
                else:
                    callback(data)
            except Exception as e:
                logger.error("Event callback error (%s): %s", event, e)

    def on(self, event: str, callback: Callable) -> None:
        """注册事件回调"""
        if event not in self._callbacks:
            self._callbacks[event] = []
        self._callbacks[event].append(callback)

    def off(self, event: str, callback: Callable) -> bool:
        """移除事件回调"""
        if event in self._callbacks and callback in self._callbacks[event]:
            self._callbacks[event].remove(callback)
            return True
        return False

    @asynccontextmanager
    async def _trace_operation(self, operation: str, **tags):
        """追踪操作上下文管理器"""
        span = None
        start_time = time.time()
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"context.{operation}")
            for key, value in tags.items():
                span.add_tag(key, str(value))
        
        try:
            yield span
            
            if self._monitoring:
                await self._monitoring.tracer.finish_span(span, "ok")
                duration = time.time() - start_time
                await self._monitoring.metrics.histogram_observe(
                    "context_operation_duration_seconds",
                    duration,
                    labels={"operation": operation}
                )
                
        except Exception as e:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            raise

    async def _get_session_lock(self, session_id: str) -> asyncio.Lock:
        """获取会话锁"""
        async with self._lock:
            if session_id not in self._session_locks:
                self._session_locks[session_id] = asyncio.Lock()
            return self._session_locks[session_id]

    # ========== 全局上下文操作 ==========

    async def set_global(
        self,
        key: str,
        value: Any,
        tenant_id: str = "default",
        ttl: Optional[int] = None,
        metadata: Optional[dict] = None,
        tags: Optional[list[str]] = None,
        user_id: Optional[str] = None
    ) -> ContextEntry:
        """设置全局上下文"""
        async with self._semaphore:
            async with self._trace_operation("set_global", key=key, tenant_id=tenant_id):
                # 检查值大小
                if self._config.enable_guardrails:
                    value_size = len(json.dumps(value, default=str).encode())
                    if value_size > self._config.max_value_size:
                        raise ValueError(f"Value size {value_size} exceeds limit {self._config.max_value_size}")
                
                entry = await self._storage.set(
                    key=f"global:{key}",
                    value=value,
                    tenant_id=tenant_id,
                    ttl=ttl or self._config.global_cache_ttl_seconds,
                    context_type=ContextType.GLOBAL,
                    metadata=metadata,
                    tags=tags,
                    user_id=user_id,
                    source="api"
                )
                
                self._stats["global_sets"] += 1
                
                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    from common.monitoring import AuditAction
                    await self._monitoring.audit.log(
                        action=AuditAction.CONFIG_UPDATE,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        resource_type="global_context",
                        resource_id=key,
                        details={"operation": "set", "ttl": ttl}
                    )
                
                await self._emit_event("context_changed", {"type": "global", "key": key, "action": "set"})
                logger.debug("Set global context: %s (tenant=%s)", key, tenant_id)
                
                return entry

    async def get_global(
        self,
        key: str,
        tenant_id: str = "default",
        default: Any = None
    ) -> Any:
        """获取全局上下文"""
        async with self._trace_operation("get_global", key=key, tenant_id=tenant_id):
            entry = await self._storage.get(f"global:{key}", tenant_id)
            self._stats["global_gets"] += 1
            return entry.value if entry else default

    async def get_global_entry(
        self,
        key: str,
        tenant_id: str = "default"
    ) -> Optional[ContextEntry]:
        """获取全局上下文条目"""
        return await self._storage.get(f"global:{key}", tenant_id)

    async def delete_global(
        self,
        key: str,
        tenant_id: str = "default",
        user_id: Optional[str] = None
    ) -> bool:
        """删除全局上下文"""
        async with self._trace_operation("delete_global", key=key, tenant_id=tenant_id):
            result = await self._storage.delete(f"global:{key}", tenant_id)
            
            if result and self._monitoring and self._config.enable_audit:
                from common.monitoring import AuditAction
                await self._monitoring.audit.log(
                    action=AuditAction.CONFIG_UPDATE,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    resource_type="global_context",
                    resource_id=key,
                    details={"operation": "delete"}
                )
            
            await self._emit_event("context_changed", {"type": "global", "key": key, "action": "delete"})
            return result

    async def list_global_keys(
        self,
        tenant_id: str = "default",
        pattern: Optional[str] = None,
        limit: int = 100
    ) -> list[str]:
        """列出全局上下文键"""
        keys = await self._storage.list_keys(
            tenant_id=tenant_id,
            pattern=f"global:{pattern or '*'}",
            context_type=ContextType.GLOBAL,
            limit=limit
        )
        return [k.replace("global:", "") for k in keys]

    async def get_global_batch(
        self,
        keys: list[str],
        tenant_id: str = "default"
    ) -> dict[str, Any]:
        """批量获取全局上下文"""
        result = {}
        for key in keys:
            value = await self.get_global(key, tenant_id)
            if value is not None:
                result[key] = value
        return result

    async def set_global_batch(
        self,
        items: dict[str, Any],
        tenant_id: str = "default",
        ttl: Optional[int] = None
    ) -> int:
        """批量设置全局上下文"""
        count = 0
        for key, value in items.items():
            await self.set_global(key, value, tenant_id, ttl)
            count += 1
        return count

    # ========== 会话上下文操作 ==========

    async def create_session(
        self,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        ttl_seconds: Optional[int] = None,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        locale: str = "zh-CN",
        timezone: str = "Asia/Shanghai",
        tags: Optional[list[str]] = None,
        permissions: Optional[list[str]] = None
    ) -> SessionContext:
        """创建会话"""
        async with self._semaphore:
            async with self._trace_operation("create_session", tenant_id=tenant_id, user_id=user_id):
                # 检查租户会话数量限制
                tenant_sessions = sum(
                    1 for s in self._sessions.values()
                    if s.tenant_id == tenant_id and s.is_active()
                )
                if tenant_sessions >= self._config.max_sessions_per_tenant:
                    raise ValueError(f"Tenant {tenant_id} reached max sessions limit: {self._config.max_sessions_per_tenant}")
                
                session_id = str(uuid.uuid4())
                ttl = ttl_seconds or self._config.session_ttl_seconds
                
                session = SessionContext(
                    session_id=session_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    agent_id=agent_id,
                    metadata=metadata or {},
                    expires_at=datetime.now() + timedelta(seconds=ttl),
                    max_history=self._config.max_conversation_history,
                    client_ip=client_ip,
                    user_agent=user_agent,
                    locale=locale,
                    timezone=timezone,
                    tags=tags or [],
                    permissions=permissions or []
                )
                
                async with self._lock:
                    self._sessions[session_id] = session
                
                self._stats["sessions_created"] += 1
                
                # 指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "context_sessions_created_total",
                        labels={"tenant_id": tenant_id}
                    )
                
                # 审计日志
                if self._monitoring and self._config.enable_audit:
                    from common.monitoring import AuditAction
                    await self._monitoring.audit.log(
                        action=AuditAction.USER_LOGIN,
                        tenant_id=tenant_id,
                        user_id=user_id,
                        client_ip=client_ip or "",
                        resource_type="session",
                        resource_id=session_id,
                        details={"ttl_seconds": ttl, "locale": locale}
                    )
                
                await self._emit_event("session_created", session)
                logger.info("Created session: %s (tenant=%s, user=%s)", session_id, tenant_id, user_id)
                
                return session

    async def get_session(self, session_id: str) -> Optional[SessionContext]:
        """获取会话"""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session and session.is_expired():
                session.status = SessionStatus.EXPIRED
                return None
            return session

    async def get_session_safe(self, session_id: str) -> SessionContext:
        """获取会话（如果不存在则抛出异常）"""
        session = await self.get_session(session_id)
        if session is None:
            raise ValueError(f"Session not found or expired: {session_id}")
        return session

    async def update_session(self, session: SessionContext) -> None:
        """更新会话"""
        session.touch()
        async with self._lock:
            self._sessions[session.session_id] = session
        
        await self._emit_event("context_changed", {
            "type": "session",
            "session_id": session.session_id,
            "action": "update"
        })

    async def delete_session(
        self,
        session_id: str,
        user_id: Optional[str] = None,
        reason: str = "manual"
    ) -> bool:
        """删除会话"""
        async with self._trace_operation("delete_session", session_id=session_id):
            async with self._lock:
                session = self._sessions.pop(session_id, None)
                if session is None:
                    return False
                
                # 清理关联的技能上下文
                skill_ids = [
                    tid for tid, ctx in self._skill_contexts.items()
                    if ctx.session_id == session_id
                ]
                for tid in skill_ids:
                    del self._skill_contexts[tid]
                
                # 清理会话锁
                self._session_locks.pop(session_id, None)
            
            self._stats["sessions_terminated"] += 1
            
            # 审计日志
            if self._monitoring and self._config.enable_audit:
                from common.monitoring import AuditAction
                await self._monitoring.audit.log(
                    action=AuditAction.USER_LOGOUT,
                    tenant_id=session.tenant_id,
                    user_id=user_id or session.user_id,
                    resource_type="session",
                    resource_id=session_id,
                    details={
                        "reason": reason,
                        "duration_seconds": (datetime.now() - session.created_at).total_seconds(),
                        "message_count": session.message_count
                    }
                )
            
            await self._emit_event("session_terminated", session)
            logger.info("Deleted session: %s (reason=%s)", session_id, reason)
            
            return True

    async def get_or_create_session(
        self,
        session_id: Optional[str] = None,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        **kwargs
    ) -> SessionContext:
        """获取或创建会话"""
        if session_id:
            session = await self.get_session(session_id)
            if session:
                session.touch()
                return session
        return await self.create_session(tenant_id, user_id, **kwargs)

    async def list_sessions(
        self,
        tenant_id: Optional[str] = None,
        user_id: Optional[str] = None,
        status: Optional[SessionStatus] = None,
        limit: int = 100
    ) -> list[SessionContext]:
        """列出会话"""
        async with self._lock:
            sessions = list(self._sessions.values())
        
        # 过滤
        if tenant_id:
            sessions = [s for s in sessions if s.tenant_id == tenant_id]
        if user_id:
            sessions = [s for s in sessions if s.user_id == user_id]
        if status:
            sessions = [s for s in sessions if s.status == status]
        
        # 排序（最近活跃的在前）
        sessions.sort(key=lambda s: s.last_active_at, reverse=True)
        
        return sessions[:limit]

    async def get_session_count(
        self,
        tenant_id: Optional[str] = None,
        active_only: bool = True
    ) -> int:
        """获取会话数量"""
        async with self._lock:
            if tenant_id:
                sessions = [s for s in self._sessions.values() if s.tenant_id == tenant_id]
            else:
                sessions = list(self._sessions.values())
            
            if active_only:
                sessions = [s for s in sessions if s.is_active()]
            
            return len(sessions)

    async def extend_session(
        self,
        session_id: str,
        ttl_seconds: Optional[int] = None
    ) -> bool:
        """延长会话有效期"""
        session = await self.get_session(session_id)
        if session:
            session.extend_ttl(ttl_seconds or self._config.session_ttl_seconds)
            await self.update_session(session)
            return True
        return False

    async def pause_session(self, session_id: str) -> bool:
        """暂停会话"""
        session = await self.get_session(session_id)
        if session and session.status == SessionStatus.ACTIVE:
            session.pause()
            await self.update_session(session)
            return True
        return False

    async def resume_session(self, session_id: str) -> bool:
        """恢复会话"""
        session = await self.get_session(session_id)
        if session and session.status == SessionStatus.PAUSED:
            session.resume()
            await self.update_session(session)
            return True
        return False

    async def terminate_session(
        self,
        session_id: str,
        reason: str = "terminated"
    ) -> bool:
        """终止会话"""
        session = await self.get_session(session_id)
        if session:
            session.terminate()
            await self.update_session(session)
            return await self.delete_session(session_id, reason=reason)
        return False

    async def cleanup_user_sessions(
        self,
        user_id: str,
        tenant_id: str = "default",
        keep_count: int = 1
    ) -> int:
        """清理用户的旧会话"""
        sessions = await self.list_sessions(tenant_id=tenant_id, user_id=user_id)
        
        if len(sessions) <= keep_count:
            return 0
        
        # 保留最近的 keep_count 个会话
        to_delete = sessions[keep_count:]
        
        deleted = 0
        for session in to_delete:
            if await self.delete_session(session.session_id, reason="cleanup"):
                deleted += 1
        
        return deleted

    # ========== 技能上下文操作 ==========

    async def create_skill_context(
        self,
        skill_id: str,
        input_params: dict,
        session_id: Optional[str] = None,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        parent_task_id: Optional[str] = None,
        priority: ContextPriority = ContextPriority.NORMAL,
        timeout_seconds: Optional[float] = None,
        max_retries: int = 3,
        tags: Optional[list[str]] = None,
        dependencies: Optional[list[str]] = None
    ) -> SkillContext:
        """创建技能执行上下文"""
        async with self._semaphore:
            async with self._trace_operation("create_skill_context", skill_id=skill_id):
                task_id = str(uuid.uuid4())
                
                # 创建追踪 span
                trace_id = None
                span_id = None
                if self._monitoring:
                    span = self._monitoring.tracer.start_trace(f"skill.{skill_id}")
                    trace_id = span.trace_id
                    span_id = span.span_id
                
                ctx = SkillContext(
                    task_id=task_id,
                    skill_id=skill_id,
                    session_id=session_id,
                    tenant_id=tenant_id,
                    user_id=user_id,
                    input_params=input_params,
                    metadata=metadata or {},
                    parent_task_id=parent_task_id,
                    trace_id=trace_id,
                    span_id=span_id,
                    priority=priority,
                    timeout_seconds=timeout_seconds or self._config.operation_timeout,
                    max_retries=max_retries,
                    tags=tags or [],
                    dependencies=dependencies or []
                )
                
                async with self._lock:
                    self._skill_contexts[task_id] = ctx
                
                self._stats["skills_created"] += 1
                
                # 指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "context_skills_created_total",
                        labels={"skill_id": skill_id, "tenant_id": tenant_id}
                    )
                
                await self._emit_event("skill_started", ctx)
                logger.debug("Created skill context: %s for skill: %s", task_id, skill_id)
                
                return ctx

    async def get_skill_context(self, task_id: str) -> Optional[SkillContext]:
        """获取技能上下文"""
        async with self._lock:
            return self._skill_contexts.get(task_id)

    async def get_skill_context_safe(self, task_id: str) -> SkillContext:
        """获取技能上下文（如果不存在则抛出异常）"""
        ctx = await self.get_skill_context(task_id)
        if ctx is None:
            raise ValueError(f"Skill context not found: {task_id}")
        return ctx

    async def update_skill_context(self, ctx: SkillContext) -> None:
        """更新技能上下文"""
        async with self._lock:
            self._skill_contexts[ctx.task_id] = ctx

    async def start_skill(self, task_id: str) -> Optional[SkillContext]:
        """开始技能执行"""
        ctx = await self.get_skill_context(task_id)
        if ctx:
            ctx.start()
            await self.update_skill_context(ctx)
        return ctx

    async def complete_skill(
        self,
        task_id: str,
        result: Any = None
    ) -> Optional[SkillContext]:
        """完成技能执行"""
        async with self._trace_operation("complete_skill", task_id=task_id):
            ctx = await self.get_skill_context(task_id)
            if ctx is None:
                return None
            
            ctx.complete(result)
            await self.update_skill_context(ctx)
            
            self._stats["skills_completed"] += 1
            
            # 指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "context_skills_completed_total",
                    labels={"skill_id": ctx.skill_id, "tenant_id": ctx.tenant_id}
                )
                await self._monitoring.metrics.histogram_observe(
                    "context_skill_duration_seconds",
                    ctx.execution_time,
                    labels={"skill_id": ctx.skill_id}
                )
                
                # 完成追踪
                if ctx.trace_id:
                    span = self._monitoring.tracer.start_trace(ctx.skill_id, ctx.trace_id)
                    span.span_id = ctx.span_id or span.span_id
                    await self._monitoring.tracer.finish_span(span, "ok")
            
            # 更新会话统计
            if ctx.session_id:
                session = await self.get_session(ctx.session_id)
                if session:
                    session.complete_task(task_id, result)
                    await self.update_session(session)
            
            await self._emit_event("skill_completed", ctx)
            logger.debug("Skill completed: %s (duration=%.2fs)", task_id, ctx.execution_time)
            
            return ctx

    async def fail_skill(
        self,
        task_id: str,
        error: str,
        error_type: Optional[str] = None
    ) -> Optional[SkillContext]:
        """技能执行失败"""
        async with self._trace_operation("fail_skill", task_id=task_id):
            ctx = await self.get_skill_context(task_id)
            if ctx is None:
                return None
            
            ctx.fail(error, error_type)
            await self.update_skill_context(ctx)
            
            self._stats["skills_failed"] += 1
            
            # 指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "context_skills_failed_total",
                    labels={
                        "skill_id": ctx.skill_id,
                        "tenant_id": ctx.tenant_id,
                        "error_type": error_type or "unknown"
                    }
                )
                
                # 完成追踪（错误状态）
                if ctx.trace_id:
                    span = self._monitoring.tracer.start_trace(ctx.skill_id, ctx.trace_id)
                    span.span_id = ctx.span_id or span.span_id
                    await self._monitoring.tracer.finish_span(span, "error", error)
            
            # 更新会话统计
            if ctx.session_id:
                session = await self.get_session(ctx.session_id)
                if session:
                    session.fail_task(task_id, error)
                    await self.update_session(session)
            
            await self._emit_event("skill_failed", ctx)
            logger.warning("Skill failed: %s (error=%s)", task_id, error)
            
            return ctx

    async def timeout_skill(self, task_id: str) -> Optional[SkillContext]:
        """技能执行超时"""
        ctx = await self.get_skill_context(task_id)
        if ctx is None:
            return None
        
        ctx.timeout()
        await self.update_skill_context(ctx)
        
        self._stats["skills_timeout"] += 1
        
        # 指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "context_skills_timeout_total",
                labels={"skill_id": ctx.skill_id, "tenant_id": ctx.tenant_id}
            )
        
        await self._emit_event("skill_failed", ctx)
        logger.warning("Skill timeout: %s", task_id)
        
        return ctx

    async def cancel_skill(self, task_id: str) -> Optional[SkillContext]:
        """取消技能执行"""
        ctx = await self.get_skill_context(task_id)
        if ctx is None:
            return None
        
        ctx.cancel()
        await self.update_skill_context(ctx)
        
        logger.info("Skill cancelled: %s", task_id)
        return ctx

    async def retry_skill(self, task_id: str) -> Optional[SkillContext]:
        """重试技能执行"""
        ctx = await self.get_skill_context(task_id)
        if ctx is None:
            return None
        
        if not ctx.prepare_retry():
            logger.warning("Skill %s cannot be retried (max retries reached)", task_id)
            return None
        
        await self.update_skill_context(ctx)
        logger.info("Skill scheduled for retry: %s (attempt %d)", task_id, ctx.retry_count)
        
        return ctx

    async def add_skill_result(
        self,
        task_id: str,
        step: str,
        result: Any,
        duration_ms: Optional[float] = None
    ) -> Optional[dict]:
        """添加技能中间结果"""
        ctx = await self.get_skill_context(task_id)
        if ctx is None:
            return None
        
        entry = ctx.add_intermediate_result(step, result, duration_ms)
        await self.update_skill_context(ctx)
        
        return entry

    async def complete_skill_context(
        self,
        task_id: str,
        status: str = "success",
        error: Optional[str] = None,
        _execution_time: float = 0.0  # 保留参数以兼容旧接口
    ) -> None:
        """完成技能上下文（兼容旧接口）"""
        if status == "success":
            await self.complete_skill(task_id)
        else:
            await self.fail_skill(task_id, error or "Unknown error")

    async def cleanup_skill_context(self, task_id: str) -> bool:
        """清理技能上下文"""
        async with self._lock:
            if task_id in self._skill_contexts:
                del self._skill_contexts[task_id]
                return True
            return False

    async def list_skill_contexts(
        self,
        session_id: Optional[str] = None,
        skill_id: Optional[str] = None,
        status: Optional[SkillStatus] = None,
        tenant_id: Optional[str] = None,
        limit: int = 100
    ) -> list[SkillContext]:
        """列出技能上下文"""
        async with self._lock:
            contexts = list(self._skill_contexts.values())
        
        # 过滤
        if session_id:
            contexts = [c for c in contexts if c.session_id == session_id]
        if skill_id:
            contexts = [c for c in contexts if c.skill_id == skill_id]
        if status:
            contexts = [c for c in contexts if c.status == status]
        if tenant_id:
            contexts = [c for c in contexts if c.tenant_id == tenant_id]
        
        # 排序（最近创建的在前）
        contexts.sort(key=lambda c: c.created_at, reverse=True)
        
        return contexts[:limit]

    async def get_running_skills(
        self,
        session_id: Optional[str] = None
    ) -> list[SkillContext]:
        """获取正在运行的技能"""
        return await self.list_skill_contexts(
            session_id=session_id,
            status=SkillStatus.RUNNING
        )

    async def check_skill_timeouts(self) -> list[SkillContext]:
        """检查并处理超时的技能"""
        timed_out = []
        
        async with self._lock:
            for ctx in self._skill_contexts.values():
                if ctx.is_running() and ctx.check_timeout():
                    timed_out.append(ctx)
        
        for ctx in timed_out:
            await self.timeout_skill(ctx.task_id)
        
        return timed_out

    # ========== 快捷方法 ==========

    async def set_session_variable(
        self,
        session_id: str,
        key: str,
        value: Any
    ) -> bool:
        """设置会话变量"""
        session = await self.get_session(session_id)
        if session:
            session.set_variable(key, value)
            await self.update_session(session)
            return True
        return False

    async def get_session_variable(
        self,
        session_id: str,
        key: str,
        default: Any = None
    ) -> Any:
        """获取会话变量"""
        session = await self.get_session(session_id)
        if session:
            return session.get_variable(key, default)
        return default

    async def delete_session_variable(
        self,
        session_id: str,
        key: str
    ) -> bool:
        """删除会话变量"""
        session = await self.get_session(session_id)
        if session and session.delete_variable(key):
            await self.update_session(session)
            return True
        return False

    async def set_session_variables(
        self,
        session_id: str,
        variables: dict[str, Any]
    ) -> bool:
        """批量设置会话变量"""
        session = await self.get_session(session_id)
        if session:
            for key, value in variables.items():
                session.set_variable(key, value)
            await self.update_session(session)
            return True
        return False

    async def add_conversation_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[dict] = None
    ) -> Optional[dict]:
        """添加对话消息"""
        session = await self.get_session(session_id)
        if session:
            message = session.add_message(role, content, metadata)
            await self.update_session(session)
            return message
        return None

    async def get_conversation_history(
        self,
        session_id: str,
        count: int = 10
    ) -> list:
        """获取对话历史"""
        session = await self.get_session(session_id)
        if session:
            return session.get_recent_messages(count)
        return []

    async def clear_conversation_history(self, session_id: str) -> int:
        """清空对话历史"""
        session = await self.get_session(session_id)
        if session:
            count = session.clear_history()
            await self.update_session(session)
            return count
        return 0

    async def update_task_progress(
        self,
        session_id: str,
        task_id: str,
        progress: float,
        status: str = "running"
    ) -> bool:
        """更新任务进度"""
        session = await self.get_session(session_id)
        if session:
            session.update_task_progress(task_id, progress, status)
            await self.update_session(session)
            return True
        return False

    async def check_session_rate_limit(
        self,
        session_id: str,
        cost: int = 1
    ) -> bool:
        """检查会话速率限制"""
        session = await self.get_session(session_id)
        if session:
            return session.check_rate_limit(cost)
        return False

    async def add_session_tag(self, session_id: str, tag: str) -> bool:
        """添加会话标签"""
        session = await self.get_session(session_id)
        if session:
            session.add_tag(tag)
            await self.update_session(session)
            return True
        return False

    async def remove_session_tag(self, session_id: str, tag: str) -> bool:
        """移除会话标签"""
        session = await self.get_session(session_id)
        if session and session.remove_tag(tag):
            await self.update_session(session)
            return True
        return False

    # ========== 上下文继承 ==========

    async def inherit_context(
        self,
        source_session_id: str,
        target_session_id: str,
        include_variables: bool = True,
        include_history: bool = False,
        variable_filter: Optional[list[str]] = None
    ) -> bool:
        """从源会话继承上下文到目标会话"""
        source = await self.get_session(source_session_id)
        target = await self.get_session(target_session_id)
        
        if not source or not target:
            return False
        
        if include_variables:
            for key, value in source.variables.items():
                if variable_filter is None or key in variable_filter:
                    target.set_variable(key, value)
        
        if include_history:
            target.conversation_history = source.conversation_history.copy()
            target.message_count = source.message_count
        
        await self.update_session(target)
        return True

    # ========== 统计信息 ==========

    async def get_stats(self) -> dict:
        """获取统计信息"""
        async with self._lock:
            storage_stats = await self._storage.get_stats()
            
            return {
                "active_sessions": len(self._sessions),
                "active_skill_contexts": len(self._skill_contexts),
                "sessions_by_tenant": self._count_by_tenant(),
                "sessions_by_status": self._count_sessions_by_status(),
                "skills_by_status": self._count_skills_by_status(),
                "skills_by_skill_id": self._count_skills_by_skill_id(),
                "storage": storage_stats,
                "operations": self._stats.copy(),
                "config": {
                    "session_ttl_seconds": self._config.session_ttl_seconds,
                    "skill_ttl_seconds": self._config.skill_ttl_seconds,
                    "persistence_enabled": self._config.enable_persistence,
                    "monitoring_enabled": self._config.enable_monitoring
                }
            }

    def _count_by_tenant(self) -> dict:
        """按租户统计会话"""
        counts: dict[str, int] = {}
        for session in self._sessions.values():
            tid = session.tenant_id
            counts[tid] = counts.get(tid, 0) + 1
        return counts

    def _count_sessions_by_status(self) -> dict:
        """按状态统计会话"""
        counts: dict[str, int] = {}
        for session in self._sessions.values():
            status = session.status.value
            counts[status] = counts.get(status, 0) + 1
        return counts

    def _count_skills_by_status(self) -> dict:
        """按状态统计技能"""
        counts: dict[str, int] = {}
        for ctx in self._skill_contexts.values():
            status = ctx.status.value
            counts[status] = counts.get(status, 0) + 1
        return counts

    def _count_skills_by_skill_id(self) -> dict:
        """按技能ID统计"""
        counts: dict[str, int] = {}
        for ctx in self._skill_contexts.values():
            counts[ctx.skill_id] = counts.get(ctx.skill_id, 0) + 1
        return counts

    async def health_check(self) -> dict:
        """健康检查"""
        try:
            # 检查存储
            storage_stats = await self._storage.get_stats()
            storage_healthy = storage_stats.get("total_entries", 0) >= 0
            
            # 检查会话数量
            session_count = len(self._sessions)
            session_healthy = session_count < self._config.max_sessions_per_tenant * 10
            
            # 检查错误率
            total_ops = self._stats["sessions_created"] + self._stats["skills_created"]
            error_rate = self._stats["errors"] / max(total_ops, 1)
            error_healthy = error_rate < 0.1
            
            overall_healthy = storage_healthy and session_healthy and error_healthy
            
            return {
                "healthy": overall_healthy,
                "status": "healthy" if overall_healthy else "degraded",
                "checks": {
                    "storage": {"healthy": storage_healthy, "details": storage_stats},
                    "sessions": {
                        "healthy": session_healthy,
                        "count": session_count,
                        "limit": self._config.max_sessions_per_tenant * 10
                    },
                    "errors": {
                        "healthy": error_healthy,
                        "error_rate": error_rate,
                        "total_errors": self._stats["errors"]
                    }
                },
                "running": self._running,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {
                "healthy": False,
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

    async def reset_stats(self) -> None:
        """重置统计信息"""
        self._stats = {
            "sessions_created": 0,
            "sessions_expired": 0,
            "sessions_terminated": 0,
            "skills_created": 0,
            "skills_completed": 0,
            "skills_failed": 0,
            "skills_timeout": 0,
            "global_sets": 0,
            "global_gets": 0,
            "errors": 0
        }

    async def export_data(self) -> dict:
        """导出所有数据"""
        async with self._lock:
            return {
                "version": "1.0",
                "timestamp": datetime.now().isoformat(),
                "sessions": {
                    sid: session.to_dict()
                    for sid, session in self._sessions.items()
                },
                "skill_contexts": {
                    tid: ctx.to_dict()
                    for tid, ctx in self._skill_contexts.items()
                },
                "stats": self._stats.copy()
            }

    async def import_data(
        self,
        data: dict,
        clear_existing: bool = False
    ) -> dict:
        """导入数据"""
        if clear_existing:
            async with self._lock:
                self._sessions.clear()
                self._skill_contexts.clear()
        
        imported = {"sessions": 0, "skill_contexts": 0}
        
        # 导入会话
        for sid, session_data in data.get("sessions", {}).items():
            try:
                session = SessionContext.from_dict(session_data)
                if not session.is_expired():
                    async with self._lock:
                        self._sessions[sid] = session
                    imported["sessions"] += 1
            except Exception as e:
                logger.warning("Failed to import session %s: %s", sid, e)
        
        # 导入技能上下文
        for tid, ctx_data in data.get("skill_contexts", {}).items():
            try:
                ctx = SkillContext.from_dict(ctx_data)
                async with self._lock:
                    self._skill_contexts[tid] = ctx
                imported["skill_contexts"] += 1
            except Exception as e:
                logger.warning("Failed to import skill context %s: %s", tid, e)
        
        logger.info("Imported %d sessions and %d skill contexts",
                   imported["sessions"], imported["skill_contexts"])
        
        return imported


# ========== 全局实例和便捷函数 ==========

_context_manager: Optional[ContextManager] = None


def get_context_manager() -> ContextManager:
    """获取上下文管理器"""
    global _context_manager  # pylint: disable=global-statement
    if _context_manager is None:
        _context_manager = ContextManager()
    return _context_manager


def init_context_manager(
    config: Optional[ContextConfig] = None,
    storage: Optional[ContextStorage] = None
) -> ContextManager:
    """初始化上下文管理器"""
    global _context_manager  # pylint: disable=global-statement
    _context_manager = ContextManager(config=config, storage=storage)
    return _context_manager


async def start_context_manager() -> None:
    """启动上下文管理器"""
    manager = get_context_manager()
    await manager.start()


async def stop_context_manager() -> None:
    """停止上下文管理器"""
    manager = get_context_manager()
    await manager.stop()


# ========== 全局上下文便捷函数 ==========

async def set_global_context(
    key: str,
    value: Any,
    tenant_id: str = "default",
    ttl: Optional[int] = None
) -> ContextEntry:
    """设置全局上下文"""
    return await get_context_manager().set_global(key, value, tenant_id, ttl)


async def get_global_context(
    key: str,
    tenant_id: str = "default",
    default: Any = None
) -> Any:
    """获取全局上下文"""
    return await get_context_manager().get_global(key, tenant_id, default)


async def delete_global_context(
    key: str,
    tenant_id: str = "default"
) -> bool:
    """删除全局上下文"""
    return await get_context_manager().delete_global(key, tenant_id)


# ========== 会话便捷函数 ==========

async def create_session(
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    **kwargs
) -> SessionContext:
    """创建会话"""
    return await get_context_manager().create_session(tenant_id, user_id, **kwargs)


async def get_session(session_id: str) -> Optional[SessionContext]:
    """获取会话"""
    return await get_context_manager().get_session(session_id)


async def delete_session(session_id: str) -> bool:
    """删除会话"""
    return await get_context_manager().delete_session(session_id)


async def get_or_create_session(
    session_id: Optional[str] = None,
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    **kwargs
) -> SessionContext:
    """获取或创建会话"""
    return await get_context_manager().get_or_create_session(
        session_id, tenant_id, user_id, **kwargs
    )


async def add_message(
    session_id: str,
    role: str,
    content: str,
    metadata: Optional[dict] = None
) -> Optional[dict]:
    """添加对话消息"""
    return await get_context_manager().add_conversation_message(
        session_id, role, content, metadata
    )


async def get_messages(
    session_id: str,
    count: int = 10
) -> list:
    """获取对话历史"""
    return await get_context_manager().get_conversation_history(session_id, count)


# ========== 技能上下文便捷函数 ==========

async def create_skill_context(
    skill_id: str,
    input_params: dict,
    session_id: Optional[str] = None,
    tenant_id: str = "default",
    **kwargs
) -> SkillContext:
    """创建技能执行上下文"""
    return await get_context_manager().create_skill_context(
        skill_id, input_params, session_id, tenant_id, **kwargs
    )


async def get_skill_context(task_id: str) -> Optional[SkillContext]:
    """获取技能上下文"""
    return await get_context_manager().get_skill_context(task_id)


async def complete_skill(task_id: str, result: Any = None) -> Optional[SkillContext]:
    """完成技能执行"""
    return await get_context_manager().complete_skill(task_id, result)


async def fail_skill(
    task_id: str,
    error: str,
    error_type: Optional[str] = None
) -> Optional[SkillContext]:
    """技能执行失败"""
    return await get_context_manager().fail_skill(task_id, error, error_type)


# ========== 统计和健康检查 ==========

async def get_context_stats() -> dict:
    """获取统计信息"""
    return await get_context_manager().get_stats()


async def context_health_check() -> dict:
    """健康检查"""
    return await get_context_manager().health_check()


# ========== 上下文装饰器 ==========

def with_session(
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    create_if_missing: bool = True
):
    """
    会话上下文装饰器
    
    用法：
        @with_session(tenant_id="my_tenant")
        async def my_function(session: SessionContext, ...):
            ...
    """
    def decorator(func):
        async def wrapper(*args, **kwargs):
            session_id = kwargs.pop("session_id", None)
            
            if create_if_missing:
                session = await get_or_create_session(session_id, tenant_id, user_id)
            else:
                session = await get_session(session_id) if session_id else None
                if session is None:
                    raise ValueError("Session not found and create_if_missing=False")
            
            return await func(session, *args, **kwargs)
        return wrapper
    return decorator


def with_skill_context(
    skill_id: str,
    timeout_seconds: float = 60.0,
    max_retries: int = 3
):
    """
    技能上下文装饰器
    
    用法：
        @with_skill_context(skill_id="my_skill", timeout_seconds=30.0)
        async def my_skill_function(ctx: SkillContext, ...):
            ...
    """
    def decorator(func):
        async def wrapper(*args, **kwargs):
            session_id = kwargs.pop("session_id", None)
            input_params = kwargs.pop("input_params", {})
            
            ctx = await create_skill_context(
                skill_id=skill_id,
                input_params=input_params,
                session_id=session_id,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries
            )
            
            manager = get_context_manager()
            await manager.start_skill(ctx.task_id)
            
            try:
                result = await asyncio.wait_for(
                    func(ctx, *args, **kwargs),
                    timeout=timeout_seconds
                )
                await complete_skill(ctx.task_id, result)
                return result
                
            except asyncio.TimeoutError:
                await manager.timeout_skill(ctx.task_id)
                raise
            except Exception as e:
                await fail_skill(ctx.task_id, str(e), type(e).__name__)
                raise
        
        return wrapper
    return decorator


@asynccontextmanager
async def session_scope(
    tenant_id: str = "default",
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    auto_cleanup: bool = False,
    **kwargs
):
    """
    会话作用域上下文管理器
    
    用法：
        async with session_scope(tenant_id="my_tenant") as session:
            await add_message(session.session_id, "user", "Hello")
            ...
    """
    session = await get_or_create_session(session_id, tenant_id, user_id, **kwargs)
    
    try:
        yield session
    finally:
        if auto_cleanup:
            await delete_session(session.session_id)


@asynccontextmanager
async def skill_scope(
    skill_id: str,
    input_params: dict,
    session_id: Optional[str] = None,
    tenant_id: str = "default",
    timeout_seconds: float = 60.0,
    **kwargs
):
    """
    技能执行作用域上下文管理器
    
    用法：
        async with skill_scope("my_skill", {"param": "value"}) as ctx:
            # 执行技能逻辑
            ctx.add_intermediate_result("step1", result1)
            ...
    """
    ctx = await create_skill_context(
        skill_id=skill_id,
        input_params=input_params,
        session_id=session_id,
        tenant_id=tenant_id,
        timeout_seconds=timeout_seconds,
        **kwargs
    )
    
    manager = get_context_manager()
    await manager.start_skill(ctx.task_id)
    
    try:
        yield ctx
        await complete_skill(ctx.task_id, ctx.output_result)
    except asyncio.TimeoutError:
        await manager.timeout_skill(ctx.task_id)
        raise
    except Exception as e:
        await fail_skill(ctx.task_id, str(e), type(e).__name__)
        raise
