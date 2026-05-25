"""
记忆系统 - 三层记忆架构

实现智能体的记忆管理：
1. 工作记忆 (Working Memory): 当前任务上下文，容量有限
2. 情景记忆 (Episodic Memory): 历史对话和执行记录，支持检索
3. 语义记忆 (Semantic Memory): 长期知识存储，向量索引

生产级增强：
- 监控集成：追踪和指标
- 持久化：支持保存和加载
- TTL管理：自动过期清理
- 记忆整合：自动从工作记忆迁移到长期记忆
- 优先级：基于重要性的淘汰策略
- 健康检查：监控记忆系统状态
"""

import asyncio
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 记忆配置 ==========

@dataclass
class MemoryConfig:
    """记忆系统配置"""
    # 工作记忆
    working_capacity: int = 20
    working_ttl_seconds: int = 3600  # 1小时
    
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
    auto_save_interval: int = 300  # 5分钟
    
    # 整合
    enable_consolidation: bool = True
    consolidation_interval: int = 600  # 10分钟
    consolidation_threshold: int = 10  # 工作记忆达到阈值时触发
    
    # 监控
    enable_monitoring: bool = True
    
    @classmethod
    def from_env(cls) -> "MemoryConfig":
        """从环境变量加载配置"""
        return cls(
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
        )


# ========== 记忆类型 ==========

class MemoryType(str, Enum):
    """记忆类型"""
    WORKING = "working"     # 工作记忆
    EPISODIC = "episodic"   # 情景记忆
    SEMANTIC = "semantic"   # 语义记忆


class MemoryItem(BaseModel):
    """记忆条目"""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    type: MemoryType
    content: Any
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
    # 时间信息
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    accessed_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    expires_at: Optional[str] = None
    
    # 关联信息
    session_id: Optional[str] = None
    task_id: Optional[str] = None
    agent_id: Optional[str] = None
    
    # 重要性和相关性
    importance: float = 0.5
    relevance_score: float = 0.0
    access_count: int = 0
    embedding: Optional[List[float]] = None
    
    # 来源追踪
    source: str = "user"  # user, agent, system, consolidation
    parent_id: Optional[str] = None  # 用于追踪整合来源
    
    # 标签
    tags: List[str] = Field(default_factory=list)
    
    async def touch(self, monitoring: Optional[Any] = None):
        """更新访问时间和计数"""
        self.accessed_at = datetime.now().isoformat()
        self.access_count += 1
        
        # 生产环境增强：记录监控指标
        if monitoring and MONITORING_AVAILABLE:
            try:
                # 记录访问指标
                await monitoring.metrics.counter_inc(
                    "memory_item_access_total",
                    1,
                    labels={
                        "type": self.type.value,
                        "source": self.source,
                        "has_embedding": str(self.embedding is not None)
                    }
                )
            except Exception as e:
                # 避免监控错误影响业务
                logger.warning("Failed to record memory access metric: %s", e)
    
    def is_expired(self) -> bool:
        """检查是否过期"""
        if self.expires_at is None:
            return False
        
        try:
            # 尝试解析 ISO 格式日期
            expire_time = datetime.fromisoformat(self.expires_at)
            
            # 处理时区：如果 expire_time 是 naive 的而 now 是 aware 的，或者反过来
            now = datetime.now()
            
            # 统一转为无时区比较 (假设 expires_at 存储的是本地时间或 UTC)
            if expire_time.tzinfo is not None and now.tzinfo is None:
                # expire_time 有时区，now 无时区
                # 将 expire_time 转为 naive (本地时间)
                expire_time = expire_time.astimezone().replace(tzinfo=None)
            elif expire_time.tzinfo is None and now.tzinfo is not None:
                # now 有时区，expire_time 无时区
                now = now.replace(tzinfo=None)
                
            return now > expire_time
            
        except Exception as e:
            # 解析失败时记录日志，并视为不过期（保守策略，避免误删）
            logger.warning("Error checking expiration for item %s: %s", self.id, e)
            return False
    
    def set_ttl(self, seconds: int):
        """
        设置过期时间
        
        Args:
            seconds: 存活时间（秒）。如果 <= 0，则移除过期时间（永不过期）。
        """
        if seconds <= 0:
            self.expires_at = None
        else:
            self.expires_at = (datetime.now() + timedelta(seconds=seconds)).isoformat()
    
    def get_age_seconds(self) -> float:
        """
        获取记忆存在时间（秒）
        
        Returns:
            存在时长（秒）。如果发生错误或时间在未来，返回 0.0。
        """
        try:
            created = datetime.fromisoformat(self.created_at)
            now = datetime.now()
            
            # 统一时区处理：如果一个有时区一个没有，将有时区的转为本地时间并移除时区信息
            if created.tzinfo is not None and now.tzinfo is None:
                created = created.astimezone().replace(tzinfo=None)
            elif created.tzinfo is None and now.tzinfo is not None:
                now = now.replace(tzinfo=None)
                
            delta = (now - created).total_seconds()
            return max(0.0, delta)
            
        except Exception as e:
            logger.warning("Error calculating age for item %s: %s", self.id, e)
            return 0.0
    
    def get_recency_score(self, half_life: float = 3600.0) -> float:
        """
        获取新近度分数（越近越高）
        
        Args:
            half_life: 半衰期（秒），默认 3600
            
        Returns:
            分数 (0.0 - 1.0)
        """
        age = self.get_age_seconds()
        
        if half_life <= 0:
            return 0.0
            
        try:
            # 限制指数范围防止计算问题
            if age > half_life * 20:  # 超过20个半衰期，分数极低
                return 0.0
                
            return 2 ** (-age / half_life)
        except Exception as e:
            logger.warning("Error calculating recency score for item %s: %s", self.id, e)
            return 0.0
    
    def get_priority_score(
        self,
        importance_weight: float = 0.4,
        recency_weight: float = 0.4,
        frequency_weight: float = 0.2,
        half_life: float = 3600.0
    ) -> float:
        """
        计算优先级分数
        
        Args:
            importance_weight: 重要性权重
            recency_weight: 新近度权重
            frequency_weight: 访问频率权重
            half_life: 新近度半衰期（秒）
            
        Returns:
            优先级分数 (0.0 - 1.0)
        """
        try:
            recency = self.get_recency_score(half_life)
            
            # 归一化访问频率 (饱和处理)
            # 假设 10 次访问达到饱和
            frequency = min(1.0, self.access_count / 10.0)
            
            # 加权求和
            total_weight = importance_weight + recency_weight + frequency_weight
            if total_weight <= 0:
                return 0.0
                
            score = (
                self.importance * importance_weight +
                recency * recency_weight +
                frequency * frequency_weight
            ) / total_weight
            
            return min(1.0, max(0.0, score))
            
        except Exception as e:
            logger.warning("Error calculating priority score for item %s: %s", self.id, e)
            return 0.0
    
    def to_dict(self, include_embedding: bool = False) -> dict:
        """
        转换为字典
        
        Args:
            include_embedding: 是否包含 embedding 字段，默认为 False
            
        Returns:
            字典表示
        """
        exclude = set()
        if not include_embedding:
            exclude.add('embedding')
            
        return self.model_dump(exclude=exclude)
    
    def to_json(self, include_embedding: bool = False) -> str:
        """
        转换为JSON字符串
        
        Args:
            include_embedding: 是否包含 embedding 字段，默认为 False
            
        Returns:
            JSON 字符串
        """
        return json.dumps(self.to_dict(include_embedding=include_embedding), ensure_ascii=False)
    
    @classmethod
    def from_dict(cls, data: dict) -> "MemoryItem":
        """
        从字典创建 MemoryItem 实例
        
        Args:
            data: 字典数据
            
        Returns:
            MemoryItem 实例
            
        Raises:
            ValueError: 数据无效时抛出
        """
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict, got {type(data)}")
            
        try:
            return cls(**data)
        except Exception as e:
            item_id = data.get("id", "unknown")
            item_type = data.get("type", "unknown")
            logger.error(
                "Failed to deserialize MemoryItem (id=%s, type=%s): %s", 
                item_id, item_type, e
            )
            raise ValueError(f"Invalid memory item data (id={item_id}): {e}") from e


# ========== 工作记忆 ==========

class WorkingMemory:
    """
    工作记忆
    
    特点：
    - 容量有限（优先级淘汰）
    - 存储当前任务上下文
    - 快速读写
    - TTL自动过期
    
    生产级增强：
    - 监控集成
    - 优先级淘汰
    - 自动过期清理
    - 批量操作
    """
    
    def __init__(
        self,
        capacity: int = 20,
        ttl_seconds: int = 3600,
        enable_monitoring: bool = True
    ):
        """
        初始化
        
        Args:
            capacity: 最大容量
            ttl_seconds: 记忆存活时间（秒）
            enable_monitoring: 是否启用监控
        """
        self._capacity = capacity
        self._ttl_seconds = ttl_seconds
        self._items: OrderedDict[str, MemoryItem] = OrderedDict()
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_added": 0,
            "total_retrieved": 0,
            "total_evicted": 0,
            "total_expired": 0
        }
    
    async def add(
        self,
        content: Any,
        metadata: Optional[dict] = None,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        importance: float = 0.5,
        source: str = "user",
        tags: Optional[List[str]] = None
    ) -> str:
        """添加记忆"""
        async with self._lock:
            # 先清理过期项
            await self._cleanup_expired_internal()
            
            item = MemoryItem(
                type=MemoryType.WORKING,
                content=content,
                metadata=metadata or {},
                task_id=task_id,
                session_id=session_id,
                importance=importance,
                source=source,
                tags=tags or []
            )
            
            # 设置TTL
            if self._ttl_seconds > 0:
                item.set_ttl(self._ttl_seconds)
            
            # 优先级淘汰
            while len(self._items) >= self._capacity:
                await self._evict_lowest_priority()
            
            self._items[item.id] = item
            self._stats["total_added"] += 1
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
                await self._monitoring.metrics.counter_inc(
                    "working_memory_add_total",
                    labels={"source": source}
                )
            
            return item.id

    async def add_item(self, item: MemoryItem) -> str:
        """
        添加完整的记忆项
        
        Args:
            item: MemoryItem 实例
            
        Returns:
            记忆项 ID
        """
        async with self._lock:
            # 先清理过期项
            await self._cleanup_expired_internal()
            
            # 优先级淘汰 (如果已存在且是更新，则不计入容量限制，或者是覆盖)
            if item.id not in self._items:
                while len(self._items) >= self._capacity:
                    await self._evict_lowest_priority()
            
            # 设置TTL (如果 item 没有设置，且默认有 TTL)
            if self._ttl_seconds > 0 and not item.expires_at:
                item.set_ttl(self._ttl_seconds)
                
            is_new = item.id not in self._items
            self._items[item.id] = item
            
            # 如果是新添加
            if is_new:
                self._stats["total_added"] += 1
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "working_memory_add_total",
                        labels={"source": "direct"}
                    )
            
            # 记录大小指标
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
            
            return item.id
    
    async def _evict_lowest_priority(self):
        """淘汰最低优先级的项"""
        if not self._items:
            return
        
        # 找到优先级最低的项
        lowest_id = None
        lowest_score = float('inf')
        
        for item_id, item in self._items.items():
            # 使用默认权重计算优先级
            score = item.get_priority_score()
            
            # 如果分数相同，倾向于淘汰更旧的（items是OrderedDict，按插入顺序）
            # 或者淘汰访问次数更少的
            if score < lowest_score:
                lowest_score = score
                lowest_id = item_id
            elif score == lowest_score:
                # 相同分数下，淘汰 accessed_at 更早的
                current_lowest = self._items[lowest_id]
                if item.accessed_at < current_lowest.accessed_at:
                    lowest_id = item_id
        
        if lowest_id:
            del self._items[lowest_id]
            self._stats["total_evicted"] += 1
            
            # 记录淘汰指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_eviction_total"
                )
                await self._monitoring.metrics.histogram_observe(
                    "working_memory_evicted_priority_score",
                    lowest_score
                )
    
    async def _cleanup_expired_internal(self):
        """清理过期项（内部方法，不获取锁）"""
        expired = [
            item_id for item_id, item in self._items.items()
            if item.is_expired()
        ]
        
        if not expired:
            return
            
        for item_id in expired:
            del self._items[item_id]
            self._stats["total_expired"] += 1
            
        # 记录过期指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "working_memory_expired_total",
                value=len(expired)
            )
    
    async def get(self, item_id: str) -> Optional[MemoryItem]:
        """获取记忆"""
        async with self._lock:
            item = self._items.get(item_id)
            if item:
                if item.is_expired():
                    del self._items[item_id]
                    self._stats["total_expired"] += 1
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "working_memory_expired_total"
                        )
                    return None
                
                await item.touch(self._monitoring)
                self._items.move_to_end(item_id)
                self._stats["total_retrieved"] += 1
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "working_memory_hit_total"
                    )
                return item
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_miss_total"
                )
            return None
    
    async def get_recent(self, limit: int = 10) -> List[MemoryItem]:
        """获取最近的记忆"""
        async with self._lock:
            await self._cleanup_expired_internal()
            # OrderedDict.values() 是按插入顺序的，我们需要按 accessed_at 排序
            # 或者如果 _items 维护了 LRU 顺序，那么最近使用的是在最后
            # 假设 _items 是 LRU (最近使用的在最后)，则取最后 limit 个并反转
            items = list(self._items.values())
            return items[-limit:][::-1]
    
    async def get_by_task(self, task_id: str) -> List[MemoryItem]:
        """获取任务相关记忆"""
        async with self._lock:
            await self._cleanup_expired_internal()
            items = [
                item for item in self._items.values()
                if item.task_id == task_id
            ]
            
            # 更新访问时间
            for item in items:
                await item.touch(self._monitoring)
                
            return items
    
    async def get_by_session(self, session_id: str) -> List[MemoryItem]:
        """获取会话相关记忆"""
        async with self._lock:
            await self._cleanup_expired_internal()
            items = [
                item for item in self._items.values()
                if item.session_id == session_id
            ]
            
            # 更新访问时间
            for item in items:
                await item.touch(self._monitoring)
                
            return items
    
    async def get_by_tags(self, tags: List[str]) -> List[MemoryItem]:
        """获取标签匹配的记忆"""
        async with self._lock:
            await self._cleanup_expired_internal()
            results = []
            tags_set = set(tags)
            
            for item in self._items.values():
                if tags_set.intersection(set(item.tags)):
                    await item.touch(self._monitoring)
                    results.append(item)
                    
            return results
    
    async def get_by_importance(self, min_importance: float = 0.5) -> List[MemoryItem]:
        """获取高重要性记忆"""
        async with self._lock:
            await self._cleanup_expired_internal()
            items = [
                item for item in self._items.values()
                if item.importance >= min_importance
            ]
            
            # 更新访问时间
            for item in items:
                await item.touch(self._monitoring)
                
            return items
    
    async def search(
        self,
        query: str,
        limit: int = 10
    ) -> List[MemoryItem]:
        """
        搜索工作记忆 (简单的文本匹配)
        
        Args:
            query: 查询字符串
            limit: 返回结果数量
            
        Returns:
            记忆项列表
        """
        async with self._lock:
            await self._cleanup_expired_internal()
            query_lower = query.lower()
            results = []
            
            for item in self._items.values():
                content_str = str(item.content).lower()
                if query_lower in content_str:
                    results.append(item)
                    
            # 简单排序：重要性
            results.sort(key=lambda x: x.importance, reverse=True)
            
            final_results = results[:limit]
            
            # 更新访问时间
            for item in final_results:
                await item.touch(self._monitoring)
                
            return final_results

    async def update(self, item_id: str, **kwargs) -> bool:
        """更新记忆"""
        async with self._lock:
            item = self._items.get(item_id)
            if not item:
                return False
            
            for key, value in kwargs.items():
                if hasattr(item, key):
                    setattr(item, key, value)
            
            await item.touch(self._monitoring)
            self._items.move_to_end(item_id)
            
            # 记录更新指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_update_total"
                )
            
            return True
    
    async def remove(self, item_id: str) -> bool:
        """删除记忆"""
        async with self._lock:
            if item_id in self._items:
                del self._items[item_id]
                
                # 记录删除指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "working_memory_remove_total"
                    )
                    await self._monitoring.metrics.gauge_set(
                        "working_memory_size",
                        len(self._items)
                    )
                
                return True
            return False
    
    async def clear(self):
        """清空工作记忆"""
        async with self._lock:
            count = len(self._items)
            self._items.clear()
            
            # 记录清空指标
            if self._monitoring and count > 0:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_clear_total",
                    value=count  # 可选：记录清除的条目数
                )
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    0
                )
    
    async def clear_task(self, task_id: str) -> int:
        """清空任务相关记忆"""
        async with self._lock:
            to_remove = [
                key for key, item in self._items.items()
                if item.task_id == task_id
            ]
            
            count = len(to_remove)
            if count == 0:
                return 0
                
            for key in to_remove:
                del self._items[key]
                
            # 记录清理指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_task_clear_total",
                    value=count
                )
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
                
            return count
    
    async def clear_session(self, session_id: str) -> int:
        """清空会话相关记忆"""
        async with self._lock:
            to_remove = [
                key for key, item in self._items.items()
                if item.session_id == session_id
            ]
            
            count = len(to_remove)
            if count == 0:
                return 0
                
            for key in to_remove:
                del self._items[key]
                
            # 记录清理指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "working_memory_session_clear_total",
                    value=count
                )
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
                
            return count
    
    async def cleanup_expired(self) -> int:
        """清理过期记忆"""
        async with self._lock:
            initial_count = len(self._items)
            await self._cleanup_expired_internal()
            removed_count = initial_count - len(self._items)
            
            if removed_count > 0 and self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
            
            return removed_count
    
    async def get_all(self) -> List[MemoryItem]:
        """获取所有记忆（用于持久化）"""
        async with self._lock:
            await self._cleanup_expired_internal()
            
            # 返回副本防止外部修改内部状态
            # 使用列表切片或推导式创建浅拷贝
            return list(self._items.values())
    
    async def load(self, items: List[MemoryItem]):
        """加载记忆（从持久化恢复）"""
        async with self._lock:
            # 清空现有记忆，还是合并？
            # 这里的逻辑是合并，保留现有未过期的，添加新的有效的
            
            loaded_count = 0
            for item in items:
                # 检查是否过期
                if item.is_expired():
                    continue
                    
                # 检查容量
                if len(self._items) >= self._capacity:
                    # 如果已满，尝试淘汰
                    await self._evict_lowest_priority()
                    # 如果淘汰后仍然满（理论上_evict会腾出空间，除非capacity=0），则跳过
                    if len(self._items) >= self._capacity:
                        logger.warning("Working memory full during load, skipping item %s", item.id)
                        continue

                self._items[item.id] = item
                loaded_count += 1
            
            # 更新监控指标
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "working_memory_size",
                    len(self._items)
                )
                await self._monitoring.metrics.counter_inc(
                    "working_memory_loaded_total",
                    value=loaded_count
                )
    
    @property
    def size(self) -> int:
        """当前大小"""
        return len(self._items)
        
    @property
    def capacity(self) -> int:
        """最大容量"""
        return self._capacity
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典，包含：
            - 基础计数 (added, retrieved, evicted, expired)
            - 容量信息 (current_size, capacity, utilization)
            - 存活信息 (min_age, max_age, avg_age)
        """
        stats = self._stats.copy()
        current_size = len(self._items)
        
        # 容量指标
        stats.update({
            "current_size": current_size,
            "capacity": self._capacity,
            "utilization": round(current_size / self._capacity, 4) if self._capacity > 0 else 0.0
        })
        
        # 存活指标 (基于存在时间)
        if current_size > 0:
            try:
                ages = [item.get_age_seconds() for item in self._items.values()]
                stats["min_age_seconds"] = min(ages)
                stats["max_age_seconds"] = max(ages)
                stats["avg_age_seconds"] = round(sum(ages) / current_size, 2)
            except Exception as e:
                logger.warning("Error calculating age stats: %s", e)
                stats["min_age_seconds"] = 0.0
                stats["max_age_seconds"] = 0.0
                stats["avg_age_seconds"] = 0.0
        else:
            stats["min_age_seconds"] = 0.0
            stats["max_age_seconds"] = 0.0
            stats["avg_age_seconds"] = 0.0
            
        return stats


# ========== 情景记忆 ==========

@dataclass
class Conversation:
    """对话记录"""
    session_id: str
    messages: List[dict] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)
    
    # 生产级增强
    agent_id: Optional[str] = None
    user_id: Optional[str] = None
    title: str = ""
    tags: List[str] = field(default_factory=list)
    summary: Optional[str] = None
    message_count: int = 0
    
    def add_message(self, role: str, content: str, **kwargs):
        """
        添加消息到会话
        
        Args:
            role: 角色 (user, assistant, system 等)
            content: 消息内容
            **kwargs: 其他元数据 (如 token_count, tool_calls 等)
        """
        timestamp = datetime.now().isoformat()
        
        message = {
            "role": role,
            "content": content,
            "timestamp": timestamp,
            **kwargs
        }
        
        self.messages.append(message)
        self.updated_at = datetime.now()
        self.message_count = len(self.messages)
        
        # 自动截断超长历史（如果需要在对象层面控制，可以在这里加逻辑，
        # 但通常由 EpisodicMemory 控制，这里只负责数据结构）
    
    def get_messages(self, limit: Optional[int] = None) -> List[dict]:
        """
        获取消息
        
        Args:
            limit: 限制返回的消息数量（返回最近的 limit 条）
            
        Returns:
            消息列表
        """
        if limit is not None and limit > 0:
            return self.messages[-limit:]
        return self.messages
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "session_id": self.session_id,
            "messages": self.messages,
            "created_at": self.created_at.isoformat() if isinstance(self.created_at, datetime) else self.created_at,
            "updated_at": self.updated_at.isoformat() if isinstance(self.updated_at, datetime) else self.updated_at,
            "metadata": self.metadata,
            "agent_id": self.agent_id,
            "user_id": self.user_id,
            "title": self.title,
            "tags": self.tags,
            "summary": self.summary,
            "message_count": self.message_count
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Conversation":
        """
        从字典创建 Conversation 实例
        
        Args:
            data: 字典数据
            
        Returns:
            Conversation 实例
            
        Raises:
            ValueError: 数据无效时抛出
        """
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict, got {type(data)}")
            
        try:
            # 处理时间字段
            created_at = data.get("created_at")
            if isinstance(created_at, str):
                try:
                    created_at = datetime.fromisoformat(created_at)
                except ValueError:
                    created_at = datetime.now()
            elif not isinstance(created_at, datetime):
                created_at = datetime.now()
                
            updated_at = data.get("updated_at")
            if isinstance(updated_at, str):
                try:
                    updated_at = datetime.fromisoformat(updated_at)
                except ValueError:
                    updated_at = datetime.now()
            elif not isinstance(updated_at, datetime):
                updated_at = datetime.now()
            
            # 确保 message_count 一致
            messages = data.get("messages", [])
            message_count = data.get("message_count")
            if message_count is None:
                message_count = len(messages)
                
            return cls(
                session_id=data.get("session_id") or f"session_{datetime.now().timestamp()}",
                messages=messages,
                created_at=created_at,
                updated_at=updated_at,
                metadata=data.get("metadata", {}),
                agent_id=data.get("agent_id"),
                user_id=data.get("user_id"),
                title=data.get("title", ""),
                tags=data.get("tags", []),
                summary=data.get("summary"),
                message_count=message_count
            )
        except Exception as e:
            session_id = data.get("session_id", "unknown")
            logger.error("Failed to deserialize Conversation (session_id=%s): %s", session_id, e)
            raise ValueError(f"Invalid conversation data (session_id={session_id}): {e}") from e


class EpisodicMemory:
    """
    情景记忆
    
    特点：
    - 存储历史对话
    - 存储任务执行记录
    - 支持会话检索
    
    生产级增强：
    - 监控集成
    - 向量搜索支持
    - TTL过期管理
    - 持久化支持
    - 记忆项搜索
    """
    
    def __init__(
        self,
        max_conversations: int = 100,
        max_messages_per_conversation: int = 100,
        ttl_days: int = 30,
        enable_monitoring: bool = True
    ):
        """
        初始化
        
        Args:
            max_conversations: 最大对话数
            max_messages_per_conversation: 每个对话最大消息数
            ttl_days: 对话存活天数
            enable_monitoring: 是否启用监控
        """
        self._max_conversations = max_conversations
        self._max_messages = max_messages_per_conversation
        self._ttl_days = ttl_days
        self._conversations: Dict[str, Conversation] = {}
        self._task_records: Dict[str, List[MemoryItem]] = {}
        self._items: Dict[str, MemoryItem] = {}  # 通用记忆项存储
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_conversations": 0,
            "total_messages": 0,
            "total_task_records": 0,
            "total_items": 0,
            "total_searches": 0
        }
    
    async def create_conversation(
        self,
        session_id: Optional[str] = None,
        metadata: Optional[dict] = None,
        agent_id: Optional[str] = None,
        user_id: Optional[str] = None,
        title: str = "",
        tags: Optional[List[str]] = None
    ) -> str:
        """创建对话"""
        async with self._lock:
            # 如果未提供 session_id，则生成一个新的
            final_session_id = session_id or str(uuid.uuid4())
            
            # 如果 session_id 已存在，则覆盖还是抛出异常？
            # 这里选择覆盖（重新初始化），或者返回现有 ID
            if final_session_id in self._conversations:
                # 策略：如果已存在，记录日志并返回，不覆盖（幂等性）
                logger.info("Session %s already exists, skipping creation", final_session_id)
                return final_session_id
            
            # 清理过期对话
            await self._cleanup_expired_internal()
            
            # 容量控制
            if len(self._conversations) >= self._max_conversations:
                # 淘汰最旧的
                oldest_id = None
                oldest_time = None
                
                for sid, conv in self._conversations.items():
                    if oldest_time is None or conv.updated_at < oldest_time:
                        oldest_time = conv.updated_at
                        oldest_id = sid
                        
                if oldest_id:
                    del self._conversations[oldest_id]
                    # 记录淘汰指标
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_eviction_total",
                            labels={"type": "conversation"}
                        )
            
            self._conversations[final_session_id] = Conversation(
                session_id=final_session_id,
                metadata=metadata or {},
                agent_id=agent_id,
                user_id=user_id,
                title=title,
                tags=tags or []
            )
            self._stats["total_conversations"] += 1
            
            # 记录创建指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_conversation_created_total",
                    labels={"agent_id": str(agent_id), "user_id": str(user_id)}
                )
                await self._monitoring.metrics.gauge_set(
                    "episodic_memory_conversations_count",
                    len(self._conversations)
                )
            
            return final_session_id
    
    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        **kwargs
    ):
        """添加消息"""
        async with self._lock:
            # 确保会话存在
            if session_id not in self._conversations:
                # 生产环境策略：自动创建，或者抛出异常？
                # 这里选择自动创建以提高容错性，但记录日志
                logger.info("Auto-creating session %s during add_message", session_id)
                
                # 检查容量
                if len(self._conversations) >= self._max_conversations:
                    # 简单的 LRU 淘汰
                    oldest_id = None
                    oldest_time = None
                    for sid, c in self._conversations.items():
                        if oldest_time is None or c.updated_at < oldest_time:
                            oldest_time = c.updated_at
                            oldest_id = sid
                    
                    if oldest_id:
                        del self._conversations[oldest_id]

                self._conversations[session_id] = Conversation(session_id=session_id)
                self._stats["total_conversations"] += 1
            
            conv = self._conversations[session_id]
            
            # 消息容量控制 (使用 _max_messages_per_conversation，注意变量名统一)
            # 假设 max_messages_per_conversation 存在，或者使用 self._max_messages
            max_msgs = getattr(self, "_max_messages_per_conversation", 100)
            
            conv.add_message(role, content, **kwargs)
            
            # 如果超出限制，截断旧消息
            if len(conv.messages) > max_msgs:
                excess = len(conv.messages) - max_msgs
                conv.messages = conv.messages[excess:]
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_message_eviction_total",
                        value=excess,
                        labels={"session_id": session_id}
                    )
            
            self._stats["total_messages"] += 1
            
            # 记录消息添加指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_message_added_total",
                    labels={"role": role}
                )
    
    def _is_expired(self, conversation: Conversation) -> bool:
        """检查对话是否过期"""
        if self._ttl_days <= 0:
            return False
        
        updated_at = conversation.updated_at
        if updated_at.tzinfo is None:
            updated_at = updated_at.replace(tzinfo=datetime.now().astimezone().tzinfo)
             
        now = datetime.now()
        if now.tzinfo is None:
            now = now.replace(tzinfo=datetime.now().astimezone().tzinfo)
            
        # 确保时区一致
        if updated_at.tzinfo != now.tzinfo:
            updated_at = updated_at.astimezone(now.tzinfo)
            
        age = now - updated_at
        return age.days > self._ttl_days

    async def get_conversation(self, session_id: str) -> Optional[Conversation]:
        """获取对话"""
        async with self._lock:
            # 清理过期对话（可选，取决于是否希望惰性清理）
            # await self._cleanup_expired_internal()
            
            conv = self._conversations.get(session_id)
            if conv:
                # 检查是否过期
                if self._is_expired(conv):
                    del self._conversations[session_id]
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_expired_total"
                        )
                    return None
                    
                # 更新访问时间？对于 Conversation 对象，通常更新是在 add_message 时
                # 但如果是读取操作是否也算"活跃"？这取决于业务逻辑。
                # 如果我们希望基于最近读取来保留会话，可以更新 updated_at，
                # 但 Conversation.updated_at 通常表示内容的最后修改时间。
                # 这里我们保持原样，不更新 updated_at。
                
                # 记录命中指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_hit_total"
                    )
                return conv
            
            # 记录未命中指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_miss_total"
                )
            return None
    
    async def get_messages(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[dict]:
        """获取对话消息"""
        async with self._lock:
            conv = self._conversations.get(session_id)
            if conv:
                # 检查过期
                if self._is_expired(conv):
                    del self._conversations[session_id]
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_expired_total"
                        )
                    return []
                
                # 记录检索指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_messages_retrieved_total",
                        labels={"session_id": session_id}
                    )
                return conv.get_messages(limit)
            
            return []
    
    async def update_conversation(
        self,
        session_id: str,
        **kwargs
    ) -> bool:
        """
        更新对话元数据
        
        Args:
            session_id: 会话 ID
            **kwargs: 要更新的字段 (title, tags, metadata 等)
        """
        async with self._lock:
            conv = self._conversations.get(session_id)
            if not conv:
                return False
            
            # 检查过期
            if self._is_expired(conv):
                del self._conversations[session_id]
                return False
            
            for key, value in kwargs.items():
                if hasattr(conv, key):
                    # 特殊处理 metadata：合并而非替换
                    if key == "metadata" and isinstance(value, dict):
                        conv.metadata.update(value)
                    else:
                        setattr(conv, key, value)
            
            conv.updated_at = datetime.now()
            
            # 记录更新指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_update_total",
                    labels={"session_id": session_id}
                )
                
            return True
    
    async def delete_conversation(self, session_id: str) -> bool:
        """删除对话"""
        async with self._lock:
            if session_id in self._conversations:
                del self._conversations[session_id]
                
                # 记录删除指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_delete_total"
                    )
                    await self._monitoring.metrics.gauge_set(
                        "episodic_memory_conversations_count",
                        len(self._conversations)
                    )
                return True
            return False
    
    async def record_task(
        self,
        task_id: str,
        content: Any,
        metadata: Optional[dict] = None,
        session_id: Optional[str] = None,
        importance: float = 0.5
    ):
        """记录任务执行"""
        async with self._lock:
            # 自动初始化任务记录列表
            if task_id not in self._task_records:
                self._task_records[task_id] = []
            
            # 任务记录容量控制 (限制单个任务的记录数，防止无限增长)
            # 假设限制为 100 条
            max_records = 100
            if len(self._task_records[task_id]) >= max_records:
                # 移除最早的记录
                self._task_records[task_id].pop(0)
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_task_record_eviction_total",
                        labels={"task_id": task_id}
                    )
            
            item = MemoryItem(
                type=MemoryType.EPISODIC,
                content=content,
                metadata=metadata or {},
                task_id=task_id,
                session_id=session_id,
                importance=importance
            )
            self._task_records[task_id].append(item)
            self._stats["total_task_records"] += 1
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_task_recorded_total",
                    labels={"task_id": task_id}
                )
    
    async def get_task_records(
        self,
        task_id: str,
        limit: Optional[int] = None
    ) -> List[MemoryItem]:
        """
        获取任务记录
        
        Args:
            task_id: 任务 ID
            limit: 限制返回记录数（返回最近的）
            
        Returns:
            任务记录列表
        """
        async with self._lock:
            records = self._task_records.get(task_id, [])
            
            # 记录检索指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_task_records_retrieved_total",
                    labels={"task_id": task_id}
                )
            
            if limit is not None and limit > 0:
                return records[-limit:]
            return records
    
    async def add(
        self,
        content: Any,
        metadata: Optional[dict] = None,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        importance: float = 0.5,
        tags: Optional[List[str]] = None
    ) -> str:
        """
        添加记忆项
        
        Args:
            content: 记忆内容
            metadata: 元数据
            task_id: 关联任务 ID
            session_id: 关联会话 ID
            importance: 重要性 (0.0 - 1.0)
            tags: 标签列表
            
        Returns:
            记忆项 ID
        """
        async with self._lock:
            item = MemoryItem(
                type=MemoryType.EPISODIC,
                content=content,
                metadata=metadata or {},
                task_id=task_id,
                session_id=session_id,
                importance=importance,
                tags=tags or []
            )
            
            # 确保存储容器存在
            if not hasattr(self, "_items"):
                self._items = {}
                
            self._items[item.id] = item
            self._stats["total_items"] += 1
            
            # 如果关联了 task_id，同时也加入到 task_records 中
            if task_id:
                if task_id not in self._task_records:
                    self._task_records[task_id] = []
                self._task_records[task_id].append(item)
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_item_added_total",
                    labels={"type": "general"}
                )
                
            return item.id
    
    async def add_item(self, item: MemoryItem) -> str:
        """
        添加完整的记忆项
        
        Args:
            item: MemoryItem 实例
            
        Returns:
            记忆项 ID
        """
        async with self._lock:
            # 确保存储容器存在
            if not hasattr(self, "_items"):
                self._items = {}
                
            self._items[item.id] = item
            self._stats["total_items"] += 1
            
            # 如果关联了 task_id，同时也加入到 task_records 中
            if item.task_id:
                if item.task_id not in self._task_records:
                    self._task_records[item.task_id] = []
                self._task_records[item.task_id].append(item)
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_item_added_total",
                    labels={"type": "direct"}
                )
                
            return item.id
    
    async def get(self, item_id: str) -> Optional[MemoryItem]:
        """获取记忆项"""
        async with self._lock:
            if not hasattr(self, "_items"):
                return None
                
            item = self._items.get(item_id)
            if item:
                # 检查过期 (虽然情景记忆通常长期保存，但也可以设置 TTL)
                if item.is_expired():
                    del self._items[item_id]
                    # 注意：如果 item 也在 task_records 中，引用仍然存在
                    # 这里主要清理 id 索引
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_item_expired_total"
                        )
                    return None

                await item.touch(self._monitoring)
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_item_hit_total"
                    )
                return item
            
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_item_miss_total"
                )
            return None
    
    async def search(
        self,
        query: str,
        k: int = 5,
        filters: Optional[dict] = None
    ) -> List[MemoryItem]:
        """
        搜索记忆项
        
        使用关键词匹配搜索记忆项
        
        Args:
            query: 查询字符串
            k: 返回结果数量
            filters: 元数据过滤条件 (key-value 必须完全匹配)
            
        Returns:
            记忆项列表
        """
        async with self._lock:
            if not hasattr(self, "_items"):
                return []
                
            self._stats["total_searches"] += 1
            query_lower = query.lower()
            # 存储 (item, score) 元组
            scored_results: List[Tuple[MemoryItem, float]] = []
            
            for item in self._items.values():
                # 检查过期
                if item.is_expired():
                    continue

                # 应用过滤器 (严格匹配)
                if filters:
                    match = True
                    for key, value in filters.items():
                        if item.metadata.get(key) != value:
                            match = False
                            break
                    if not match:
                        continue
                
                # 关键词匹配
                content_str = str(item.content).lower()
                if query_lower in content_str:
                    # 计算相关性分数
                    # 词频
                    term_count = content_str.count(query_lower)
                    # 长度惩罚 (避免长文本占优)
                    length_factor = max(1.0, len(content_str) / 100.0)
                    relevance = term_count / length_factor
                    
                    # 综合分数: 0.7 * 相关性 + 0.3 * 重要性
                    score = (relevance * 0.7) + (item.importance * 0.3)
                    scored_results.append((item, score))
            
            # 按分数降序排序
            scored_results.sort(key=lambda x: x[1], reverse=True)
            
            # 取前 k 个并提取 item
            final_items = [r[0] for r in scored_results[:k]]
            
            # 更新访问时间
            for item in final_items:
                await item.touch(self._monitoring)
                
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_search_total"
                )
                if not final_items:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_search_empty_total"
                    )

            return final_items
    
    async def search_conversations(
        self,
        query: str,
        limit: int = 10,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> List[Conversation]:
        """
        搜索对话
        
        Args:
            query: 查询关键词 (匹配标题、摘要或消息内容)
            limit: 返回数量限制
            user_id: 用户 ID 过滤
            agent_id: Agent ID 过滤
            tags: 标签过滤 (任意匹配)
            
        Returns:
            对话列表 (按更新时间倒序)
        """
        async with self._lock:
            if not hasattr(self, "_conversations"):
                return []

            self._stats["total_searches"] += 1
            query_lower = query.lower()
            results = []
            
            # 使用副本遍历，以允许在迭代中修改字典 (删除过期项)
            conversations = list(self._conversations.values())
            
            for conv in conversations:
                # 检查过期
                if self._is_expired(conv):
                    del self._conversations[conv.session_id]
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_expired_total"
                        )
                    continue
                
                # 过滤条件
                if user_id and conv.user_id != user_id:
                    continue
                if agent_id and conv.agent_id != agent_id:
                    continue
                if tags and not set(tags).intersection(set(conv.tags)):
                    continue
                
                # 关键词匹配
                # 搜索 title, summary 和 messages
                found = False
                
                # 检查 title
                if query_lower in conv.title.lower():
                    found = True
                    
                # 检查 summary
                elif conv.summary and query_lower in conv.summary.lower():
                    found = True
                    
                # 检查消息
                else:
                    for msg in conv.messages:
                        if query_lower in str(msg.get("content", "")).lower():
                            found = True
                            break
                            
                if found:
                    results.append(conv)
            
            # 按更新时间排序
            results.sort(key=lambda x: x.updated_at, reverse=True)
            
            final_results = results[:limit]
            
            # 记录指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_conversation_search_total"
                )
                if not final_results:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_conversation_search_empty_total"
                    )
            
            return final_results
    
    async def list_conversations(
        self,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        limit: int = 20,
        offset: int = 0
    ) -> List[Conversation]:
        """
        列出对话
        
        Args:
            user_id: 用户 ID 过滤
            agent_id: Agent ID 过滤
            limit: 返回数量
            offset: 分页偏移量
            
        Returns:
            对话列表 (按更新时间倒序)
        """
        async with self._lock:
            if not hasattr(self, "_conversations"):
                return []
                
            results = []
            
            # 使用副本遍历以允许删除过期项
            conversations = list(self._conversations.values())
            
            for conv in conversations:
                # 检查过期
                if self._is_expired(conv):
                    del self._conversations[conv.session_id]
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "episodic_memory_expired_total"
                        )
                    continue
                    
                if user_id and conv.user_id != user_id:
                    continue
                if agent_id and conv.agent_id != agent_id:
                    continue
                    
                results.append(conv)
            
            results.sort(key=lambda x: x.updated_at, reverse=True)
            return results[offset:offset + limit]
    
    async def _cleanup_expired_internal(self):
        """清理过期项（内部方法）"""
        # 1. 清理过期对话
        if self._ttl_days > 0 and hasattr(self, "_conversations"):
            expired_sessions = []
            
            # 使用列表副本进行遍历
            for session_id, conv in list(self._conversations.items()):
                if self._is_expired(conv):
                    expired_sessions.append(session_id)
            
            if expired_sessions:
                for session_id in expired_sessions:
                    del self._conversations[session_id]
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_expired_total",
                        value=len(expired_sessions)
                    )
                    
        # 2. 清理过期记忆项 (如果有实现 TTL 逻辑)
        # 目前 MemoryItem 有 expires_at 字段，我们可以利用它
        if hasattr(self, "_items"):
            expired_items = [
                item_id for item_id, item in self._items.items()
                if item.is_expired()
            ]
            
            if expired_items:
                for item_id in expired_items:
                    del self._items[item_id]
                    # 同时清理 task_records 中的引用可能比较昂贵，暂时略过
                    # 或者可以在 get_task_records 时懒清理
                
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "episodic_memory_item_expired_total",
                        value=len(expired_items)
                    )
    
    async def cleanup_expired(self) -> int:
        """清理过期对话"""
        async with self._lock:
            if not hasattr(self, "_conversations"):
                return 0
                
            initial = len(self._conversations)
            await self._cleanup_expired_internal()
            
            removed_count = initial - len(self._conversations)
            
            # 更新仪表盘
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "episodic_memory_conversations_count",
                    len(self._conversations)
                )
                
            return removed_count
    
    async def get_all_conversations(self) -> List[Conversation]:
        """获取所有对话（用于持久化）"""
        async with self._lock:
            # 清理过期项
            await self._cleanup_expired_internal()
            
            if not hasattr(self, "_conversations"):
                return []
                
            # 返回副本防止外部修改
            return list(self._conversations.values())
    
    async def get_all_items(self) -> List[MemoryItem]:
        """获取所有记忆项（用于持久化）"""
        async with self._lock:
            # 清理过期项
            await self._cleanup_expired_internal()
            
            if not hasattr(self, "_items"):
                return []
                
            # 返回副本防止外部修改
            return list(self._items.values())
    
    async def load_conversations(self, conversations: List[Conversation]):
        """加载对话（从持久化恢复）"""
        async with self._lock:
            # 策略：合并加载。保留未过期的，添加新的。
            # 如果 ID 冲突，覆盖（假设持久化的是最新状态）
            
            loaded_count = 0
            for conv in conversations:
                # 检查过期
                if self._is_expired(conv):
                    continue
                
                # 检查容量
                if len(self._conversations) >= self._max_conversations:
                    # 如果不是已存在的更新，则需要腾空间
                    if conv.session_id not in self._conversations:
                        # 淘汰最旧的
                        oldest_id = None
                        oldest_time = None
                        for sid, c in self._conversations.items():
                            if oldest_time is None or c.updated_at < oldest_time:
                                oldest_time = c.updated_at
                                oldest_id = sid
                        
                        if oldest_id:
                            del self._conversations[oldest_id]
                        else:
                            # 无法腾出空间（极少数情况），跳过
                            logger.warning("Episodic memory full during load, skipping conversation %s", conv.session_id)
                            continue

                self._conversations[conv.session_id] = conv
                loaded_count += 1
                
            # 更新监控指标
            if self._monitoring:
                await self._monitoring.metrics.gauge_set(
                    "episodic_memory_conversations_count",
                    len(self._conversations)
                )
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_conversations_loaded_total",
                    value=loaded_count
                )
    
    async def load_items(self, items: List[MemoryItem]):
        """加载记忆项（从持久化恢复）"""
        async with self._lock:
            # 确保存储容器存在
            if not hasattr(self, "_items"):
                self._items = {}
                
            loaded_count = 0
            for item in items:
                # 检查过期
                if item.is_expired():
                    continue
                    
                # 加载到 _items
                self._items[item.id] = item
                
                # 如果有 task_id，同步加载到 task_records
                if item.task_id:
                    if item.task_id not in self._task_records:
                        self._task_records[item.task_id] = []
                    # 避免重复添加 (O(N) 检查，假设恢复时数据量不大)
                    exists = False
                    for existing in self._task_records[item.task_id]:
                        if existing.id == item.id:
                            exists = True
                            break
                    if not exists:
                        self._task_records[item.task_id].append(item)
                
                loaded_count += 1
            
            # 更新监控指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "episodic_memory_items_loaded_total",
                    value=loaded_count
                )
    
    @property
    def conversation_count(self) -> int:
        """对话数量"""
        if not hasattr(self, "_conversations"):
            return 0
        return len(self._conversations)
    
    @property
    def item_count(self) -> int:
        """记忆项数量"""
        if not hasattr(self, "_items"):
            return 0
        return len(self._items)
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        Returns:
            统计信息字典
        """
        stats = self._stats.copy()
        
        # 会话统计
        if hasattr(self, "_conversations"):
            stats.update({
                "current_conversations": len(self._conversations),
                "max_conversations": self._max_conversations,
                "conversations_utilization": len(self._conversations) / self._max_conversations if self._max_conversations > 0 else 0.0
            })
        else:
            stats.update({
                "current_conversations": 0,
                "max_conversations": self._max_conversations,
                "conversations_utilization": 0.0
            })
            
        # 记忆项统计
        if hasattr(self, "_items"):
            stats["current_items"] = len(self._items)
        else:
            stats["current_items"] = 0
            
        # 任务记录统计
        if hasattr(self, "_task_records"):
            stats["active_tasks_count"] = len(self._task_records)
        else:
            stats["active_tasks_count"] = 0
            
        return stats


# ========== 语义记忆 ==========

class SemanticMemory:
    """
    语义记忆
    
    特点：
    - 长期知识存储
    - 向量索引支持
    - RAG检索
    
    生产级增强：
    - 监控集成
    - 去重检测
    - 容量管理
    - 持久化支持
    - 批量操作
    """
    
    def __init__(
        self,
        embedding_func: Optional[Callable] = None,
        similarity_threshold: float = 0.7,
        max_items: int = 10000,
        enable_monitoring: bool = True
    ):
        """
        初始化
        
        Args:
            embedding_func: 嵌入函数（可选）
            similarity_threshold: 相似度阈值
            max_items: 最大存储数量
            enable_monitoring: 是否启用监控
        """
        self._embedding_func = embedding_func
        self._similarity_threshold = similarity_threshold
        self._max_items = max_items
        self._items: Dict[str, MemoryItem] = {}
        self._content_hashes: Dict[str, str] = {}  # hash -> item_id，用于去重
        self._lock = asyncio.Lock()
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and enable_monitoring else None
        
        # 统计
        self._stats = {
            "total_added": 0,
            "total_retrieved": 0,
            "total_searches": 0,
            "total_duplicates": 0,
            "total_evicted": 0,
            "embedding_errors": 0
        }
    
    def _compute_hash(self, content: str) -> str:
        """
        计算内容哈希
        
        Args:
            content: 输入内容
            
        Returns:
            MD5 哈希字符串
        """
        if content is None:
            return hashlib.md5(b"").hexdigest()
            
        try:
            # 规范化内容：去除首尾空白，转为字符串
            normalized = str(content).strip()
            return hashlib.md5(normalized.encode("utf-8")).hexdigest()
        except Exception as e:
            # 兜底：如果编码失败，使用 repr
            logger.warning("Failed to hash content: %s", e)
            return hashlib.md5(repr(content).encode("utf-8")).hexdigest()
    
    async def add(
        self,
        content: str,
        metadata: Optional[dict] = None,
        importance: float = 0.5,
        tags: Optional[List[str]] = None,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        source: str = "user",
        deduplicate: bool = True
    ) -> str:
        """
        添加知识
        
        Args:
            content: 内容
            metadata: 元数据
            importance: 重要性
            tags: 标签
            task_id: 任务ID
            session_id: 会话ID
            source: 来源
            deduplicate: 是否去重
        
        Returns:
            记忆ID（如果重复则返回已存在的ID）
        """
        async with self._lock:
            # 去重检测
            content_hash = None
            if deduplicate:
                content_hash = self._compute_hash(content)
                if content_hash in self._content_hashes:
                    existing_id = self._content_hashes[content_hash]
                    if existing_id in self._items:
                        self._stats["total_duplicates"] += 1
                        # 更新重要性（取最大值）
                        self._items[existing_id].importance = max(
                            self._items[existing_id].importance,
                            importance
                        )
                        # 更新引用元数据
                        if metadata:
                            self._items[existing_id].metadata.update(metadata)
                            
                        await self._items[existing_id].touch(self._monitoring)
                        
                        # 记录重复指标
                        if self._monitoring:
                            await self._monitoring.metrics.counter_inc(
                                "semantic_memory_duplicate_total"
                            )
                        return existing_id
            
            # 容量控制
            while len(self._items) >= self._max_items:
                await self._evict_lowest_priority()
            
            # 计算嵌入
            embedding = None
            if self._embedding_func:
                try:
                    if asyncio.iscoroutinefunction(self._embedding_func):
                        embedding = await self._embedding_func(content)
                    else:
                        embedding = self._embedding_func(content)
                except Exception as e:
                    logger.warning("Embedding error: %s", e)
                    self._stats["embedding_errors"] += 1
                    
                    if self._monitoring:
                        await self._monitoring.metrics.counter_inc(
                            "semantic_memory_embedding_error_total",
                            labels={"error": str(e)}
                        )
            
            item = MemoryItem(
                type=MemoryType.SEMANTIC,
                content=content,
                metadata=metadata or {},
                importance=importance,
                embedding=embedding,
                tags=tags or [],
                task_id=task_id,
                session_id=session_id,
                source=source
            )
            
            self._items[item.id] = item
            if content_hash:
                self._content_hashes[content_hash] = item.id
            
            self._stats["total_added"] += 1
            
            # 记录添加指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "semantic_memory_item_added_total",
                    labels={"source": source, "has_embedding": str(embedding is not None)}
                )
                await self._monitoring.metrics.gauge_set(
                    "semantic_memory_size",
                    len(self._items)
                )
            
            return item.id
    
    async def _evict_lowest_priority(self):
        """淘汰最低优先级的项"""
        if not self._items:
            return
        
        lowest_id = None
        lowest_score = float('inf')
        
        for item_id, item in self._items.items():
            score = item.get_priority_score()
            if score < lowest_score:
                lowest_score = score
                lowest_id = item_id
            elif score == lowest_score:
                # 相同分数下，淘汰 accessed_at 更早的 (LRU)
                current_lowest = self._items[lowest_id]
                if item.accessed_at < current_lowest.accessed_at:
                    lowest_id = item_id
        
        if lowest_id:
            # 同时删除哈希映射
            item = self._items[lowest_id]
            content_hash = self._compute_hash(str(item.content))
            self._content_hashes.pop(content_hash, None)
            
            del self._items[lowest_id]
            self._stats["total_evicted"] += 1
            
            # 记录淘汰指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "semantic_memory_eviction_total"
                )
                await self._monitoring.metrics.histogram_observe(
                    "semantic_memory_evicted_priority_score",
                    lowest_score
                )
    
    async def add_batch(
        self,
        items: List[Tuple[str, Optional[dict], float]],
        deduplicate: bool = True
    ) -> List[str]:
        """
        批量添加知识
        
        Args:
            items: [(content, metadata, importance), ...]
            deduplicate: 是否去重
        
        Returns:
            记忆ID列表
        """
        ids = []
        for content, metadata, importance in items:
            try:
                item_id = await self.add(
                    content, metadata, importance,
                    deduplicate=deduplicate,
                    source="batch"  # 标记来源为批量
                )
                ids.append(item_id)
            except Exception as e:
                logger.error("Failed to add item in batch: %s", e)
                # 记录失败但继续处理后续项
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_batch_add_error_total",
                        labels={"error": str(e)}
                    )
                ids.append(None) # 保持索引对应，或者是直接跳过？这里选择 None 占位
                
        # 记录批量添加指标
        if self._monitoring:
            await self._monitoring.metrics.counter_inc(
                "semantic_memory_batch_add_total",
                value=len(ids)
            )
            
        return [i for i in ids if i is not None]
    
    async def get(self, item_id: str) -> Optional[MemoryItem]:
        """获取知识"""
        async with self._lock:
            item = self._items.get(item_id)
            if item:
                await item.touch(self._monitoring)
                self._stats["total_retrieved"] += 1
                
                # 记录命中指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_hit_total"
                    )
                return item
            
            # 记录未命中指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "semantic_memory_miss_total"
                )
            return None
    
    async def search(
        self,
        query: str,
        k: int = 5,
        filters: Optional[dict] = None,
        min_relevance: float = 0.0,
        **kwargs  # 兼容旧接口参数如 limit
    ) -> List[MemoryItem]:
        """
        搜索知识
        
        Args:
            query: 查询内容
            k: 返回数量
            filters: 过滤条件
            min_relevance: 最小相关度 (0.0 - 1.0)
            **kwargs: 兼容性参数 (如 limit)
            
        Returns:
            记忆项列表
        """
        # 处理兼容性参数
        if 'limit' in kwargs:
            k = kwargs['limit']
            
        async with self._lock:
            self._stats["total_searches"] += 1
            tags = kwargs.get('tags')

            # 优先尝试向量搜索（内部包含 fallback 机制）
            results = await self._vector_search(query, k, filters, min_relevance, tags)
            
            # 记录搜索指标
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "semantic_memory_search_total"
                )
                if not results:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_search_empty_total"
                    )
            
            return results
    
    async def _vector_search(
        self,
        query: str,
        limit: int,
        filters: Optional[dict],
        min_importance: float,
        tags: Optional[List[str]]
    ) -> List[MemoryItem]:
        """
        向量搜索
        
        功能增强：
        1. 支持 numpy 加速计算
        2. 支持 fallback 到 ai_embedding
        3. 完善的错误处理
        """
        query_embedding = None
        
        # 1. 获取 Query Embedding
        try:
            # 方式 A: 使用注入的 embedding_func
            if self._embedding_func:
                if asyncio.iscoroutinefunction(self._embedding_func):
                    query_embedding = await self._embedding_func(query)
                else:
                    query_embedding = self._embedding_func(query)
            
            # 方式 B: Fallback 到 ai_embedding Skill
            else:
                try:
                    # 动态导入以避免循环依赖
                    from skills.builtin.ai import ai_embedding
                    
                    # 调用 AI Skill 获取 embedding
                    # 注意：这里使用 mock/default 参数，实际生产环境可能需要配置 model 等
                    result = await ai_embedding(text=query)
                    
                    # 获取完整 embedding (优先使用 _full_embedding 以避免截断)
                    query_embedding = result.get("_full_embedding") or result.get("embedding")
                    
                    # 验证 embedding 有效性
                    if not query_embedding or not isinstance(query_embedding, list) or (query_embedding and isinstance(query_embedding[0], str)):
                        logger.warning("Invalid embedding from ai_embedding: %s", type(query_embedding))
                        query_embedding = None
                         
                except ImportError:
                    # 如果 skills 模块不可用，忽略
                    pass
                except Exception as e:
                    logger.debug("Fallback to ai_embedding failed: %s", e)
        
        except Exception as e:
            logger.warning("Query embedding generation error: %s", e)
            self._stats["embedding_errors"] += 1
        
        # 如果无法获取 embedding，降级到关键词搜索
        if query_embedding is None:
            return await self._keyword_search(query, limit, filters, min_importance, tags)
            
        # 2. 执行向量搜索
        try:
            # 准备数据
            items_with_embedding = []
            embeddings = []
            
            for item in self._items.values():
                if item.embedding is None:
                    continue
                # 过滤条件
                if item.importance < min_importance:
                    continue
                if tags and not set(tags).intersection(set(item.tags)):
                    continue
                if filters and not self._match_filters(item, filters):
                    continue
                    
                items_with_embedding.append(item)
                embeddings.append(item.embedding)
            
            if not items_with_embedding:
                return []
                
            # 使用 SimilarityCalculator 进行批量计算
            # 尝试导入通用工具
            try:
                from common.similarity import SimilarityCalculator
                scores = SimilarityCalculator.batch_cosine_similarity(embeddings, query_embedding)
            except ImportError:
                # 本地回退实现（使用 _cosine_similarity 逐个计算）
                scores = []
                for emb in embeddings:
                    scores.append(self._cosine_similarity(query_embedding, emb))
            
            # 收集结果
            results = []
            for item, score in zip(items_with_embedding, scores):
                if score >= self._similarity_threshold:
                    item.relevance_score = float(score)
                    results.append(item)
            
            # 排序
            results.sort(key=lambda x: x.relevance_score, reverse=True)
            return results[:limit]

        except Exception as e:
            logger.error("Vector search calculation error: %s", e)
            # 计算出错时，降级到关键词搜索
            return await self._keyword_search(query, limit, filters, min_importance, tags)
    
    async def _keyword_search(
        self,
        query: str,
        limit: int,
        filters: Optional[dict],
        min_importance: float,
        tags: Optional[List[str]]
    ) -> List[MemoryItem]:
        """
        关键词搜索 (增强版)
        
        通过派生调用 text_skills 模块增强关键词提取能力
        """
        query_words = set()
        
        # 1. 尝试使用 jieba 分词 (最优中文支持)
        try:
            import jieba
            query_words = set(jieba.cut(query.lower()))
            # 过滤停用词和空白
            query_words = {w for w in query_words if w.strip()}
        except ImportError:
            pass
            
        # 2. 如果 jieba 不可用，尝试调用 text_skills (项目内模块)
        if not query_words:
            try:
                # 动态导入防止循环依赖
                from skills.builtin.text_skills import text_extract_keywords_skill, _tokenize
                
                # 如果查询较长，尝试提取关键词
                if len(query) > 5:
                    # 调用关键词提取技能
                    result = await text_extract_keywords_skill(
                        text=query,
                        top_n=10,
                        method="tfidf",
                        include_phrases=False,
                        use_cache=True
                    )
                    
                    if result and "keywords" in result:
                        for kw in result["keywords"]:
                            if isinstance(kw, dict) and "word" in kw:
                                query_words.add(kw["word"].lower())
                
                # 如果还是空的，或者查询很短，使用内置分词 (包含中文 2-gram)
                if not query_words:
                    tokens = _tokenize(query)
                    query_words = set(t.lower() for t in tokens if t.strip())
                    
            except Exception as e:
                logger.debug("Fallback to text_skills failed: %s", e)
        
        # 3. 最后的兜底：简单 split
        if not query_words:
            query_words = set(query.lower().split())
            
        query_lower = query.lower()
        results = []
        
        for item in self._items.values():
            # 重要性过滤
            if item.importance < min_importance:
                continue
            
            # 标签过滤
            if tags and not set(tags).intersection(set(item.tags)):
                continue
            
            # 元数据过滤
            if filters and not self._match_filters(item, filters):
                continue
            
            content = str(item.content).lower()
            
            # 匹配逻辑：
            # 1. 完整查询包含 (最高分)
            # 2. 关键词命中 (加分)
            
            matched_count = 0
            for word in query_words:
                if word in content:
                    matched_count += 1
            
            overlap = matched_count
            
            if overlap > 0 or query_lower in content:
                # 计算相关性分数
                if query_lower in content:
                    base_score = 0.9  # 完整包含分数更高
                else:
                    # 关键词覆盖率
                    coverage = overlap / max(len(query_words), 1)
                    # 简单的 TF 模拟 (命中次数越多越好，但也受长度限制)
                    base_score = 0.1 + (0.8 * coverage)
                
                item.relevance_score = base_score
                results.append(item)
        
        # 按相关性和重要性综合排序
        results.sort(
            key=lambda x: 0.6 * x.relevance_score + 0.4 * x.importance,
            reverse=True
        )
        return results[:limit]
    
    def _match_filters(self, item: MemoryItem, filters: dict) -> bool:
        """
        检查是否匹配过滤器 (生产级增强)
        
        功能：
        1. 支持嵌套字段访问 (e.g. "metadata.user.id")
        2. 支持 MongoDB 风格操作符 ($gt, $lt, $in, $ne, $exists)
        3. 类型安全检查
        """
        if not filters or not isinstance(filters, dict):
            return True
            
        # 尝试导入通用工具
        try:
            from common.utils import safe_get
        except ImportError:
            # 本地回退实现
            def safe_get(d, *keys, default=None):
                current = d
                for k in keys:
                    if isinstance(current, dict):
                        current = current.get(k, default)
                    else:
                        return default
                return current

        for key, condition in filters.items():
            # 1. 提取值
            value = None
            
            # Case A: 直接在 metadata 中
            if key in item.metadata:
                value = item.metadata[key]
            # Case B: 对象属性 (e.g. importance, source)
            elif hasattr(item, key):
                value = getattr(item, key)
            # Case C: 嵌套路径 (e.g. metadata.category)
            elif "." in key:
                parts = key.split(".")
                root = parts[0]
                
                # 确定根对象
                root_obj = None
                if root == "metadata":
                    root_obj = item.metadata
                elif hasattr(item, root):
                    root_obj = getattr(item, root)
                
                # 递归查找
                if isinstance(root_obj, dict):
                    value = safe_get(root_obj, *parts[1:])
                else:
                    value = None
            else:
                value = None

            # 2. 执行匹配
            if isinstance(condition, dict):
                # 复杂查询: {$gt: 5}
                for op, op_val in condition.items():
                    if not self._evaluate_operator(value, op, op_val):
                        return False
            else:
                # 简单查询: value
                if value != condition:
                    return False
                    
        return True

    def _evaluate_operator(self, value: Any, op: str, op_val: Any) -> bool:
        """评估操作符"""
        if op == "$eq":
            return value == op_val
        elif op == "$ne":
            return value != op_val
        elif op == "$gt":
            return self._safe_compare(value, op_val, lambda a, b: a > b)
        elif op == "$gte":
            return self._safe_compare(value, op_val, lambda a, b: a >= b)
        elif op == "$lt":
            return self._safe_compare(value, op_val, lambda a, b: a < b)
        elif op == "$lte":
            return self._safe_compare(value, op_val, lambda a, b: a <= b)
        elif op == "$in":
            return isinstance(op_val, (list, tuple)) and value in op_val
        elif op == "$nin":
            return isinstance(op_val, (list, tuple)) and value not in op_val
        elif op == "$exists":
            exists = value is not None
            return exists == bool(op_val)
        return False

    def _safe_compare(self, a: Any, b: Any, func: Callable[[Any, Any], bool]) -> bool:
        """类型安全的比较"""
        try:
            if a is None or b is None:
                return False
            # 确保类型兼容
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return func(a, b)
            if isinstance(a, str) and isinstance(b, str):
                return func(a, b)
            return False
        except TypeError:
            return False
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """计算余弦相似度"""
        # 尝试导入通用工具
        try:
            from common.similarity import SimilarityCalculator
            # 引入惩罚机制：如果向量维度不一致，施加高额惩罚
            penalty = 0.0
            if len(a) != len(b):
                penalty = 1.0 # 最高惩罚

            return SimilarityCalculator.cosine_similarity(a, b, penalty=penalty)
        except ImportError:
            # 本地回退实现
            if not a or not b:
                return 0.0
            
            # 长度检查
            if len(a) != len(b):
                logger.warning("Vector length mismatch in similarity calculation: %d vs %d", len(a), len(b))
                return 0.0
                
            dot_product = sum(x * y for x, y in zip(a, b))
            norm_a = sum(x * x for x in a) ** 0.5
            norm_b = sum(x * x for x in b) ** 0.5
            
            if norm_a == 0 or norm_b == 0:
                return 0.0
            
            return dot_product / (norm_a * norm_b)
    
    async def update(self, item_id: str, **kwargs) -> bool:
        """
        更新知识
        
        功能完善：
        1. 支持内容哈希更新及去重维护
        2. 支持向量嵌入自动更新 (优先使用 embedding_func，降级使用 ai_embedding)
        3. 支持 metadata 合并更新 (而非直接覆盖)
        """
        async with self._lock:
            item = self._items.get(item_id)
            if not item:
                return False
            
            # 1. 处理内容更新
            if "content" in kwargs:
                new_content = kwargs["content"]
                
                # 哈希处理
                old_hash = self._compute_hash(str(item.content))
                new_hash = self._compute_hash(str(new_content))
                
                # 只有哈希改变才更新索引
                if old_hash != new_hash:
                    self._content_hashes.pop(old_hash, None)
                    # 注意：如果开启去重，这里可能会覆盖其他 ID 的索引
                    self._content_hashes[new_hash] = item_id
                
                # 嵌入处理 (如果外部未提供 embedding，则尝试自动重新计算)
                if "embedding" not in kwargs:
                    embedding = None
                    
                    # 方式 A: 使用注入的 embedding_func
                    if self._embedding_func:
                        try:
                            if asyncio.iscoroutinefunction(self._embedding_func):
                                embedding = await self._embedding_func(new_content)
                            else:
                                embedding = self._embedding_func(new_content)
                        except Exception as e:
                            logger.warning("Embedding update error (func): %s", e)
                            self._stats["embedding_errors"] += 1
                    
                    # 方式 B: Fallback 到 ai_embedding Skill
                    if embedding is None:
                        try:
                            # 动态导入避免循环依赖
                            from skills.builtin.ai import ai_embedding
                            
                            # 获取租户上下文 (尝试从 metadata 获取)
                            # kwargs 中的 metadata 还没合并到 item，所以优先查 kwargs，再查 item
                            meta_update = kwargs.get("metadata", {})
                            user_id = meta_update.get("user_id") or item.metadata.get("user_id")
                            tenant_id = meta_update.get("tenant_id") or item.metadata.get("tenant_id", "default")
                            
                            result = await ai_embedding(
                                text=new_content,
                                model="auto",
                                user_id=user_id,
                                tenant_id=tenant_id
                            )
                            # 优先使用完整向量 (_full_embedding)
                            embedding = result.get("_full_embedding") or result.get("embedding")
                            
                        except ImportError:
                            pass
                        except Exception as e:
                            logger.warning("Embedding update fallback error: %s", e)
                            # Fallback 失败不计入主要错误统计
                    
                    if embedding:
                        kwargs["embedding"] = embedding
            
            # 2. 更新字段
            for key, value in kwargs.items():
                if hasattr(item, key):
                    # 特殊处理 metadata: 合并而非替换
                    if key == "metadata" and isinstance(value, dict):
                        item.metadata.update(value)
                    else:
                        setattr(item, key, value)
            
            await item.touch(self._monitoring)
            return True
    
    async def remove(self, item_id: str) -> bool:
        """
        删除知识
        
        功能完善：
        1. 安全清理哈希索引 (防止误删重复内容的索引)
        2. 完善监控指标记录
        3. 维护统计信息
        """
        async with self._lock:
            if item_id in self._items:
                item = self._items[item_id]
                
                # 1. 安全清理哈希索引
                # 只有当索引指向当前被删除的 item 时才移除
                content_hash = self._compute_hash(str(item.content))
                if self._content_hashes.get(content_hash) == item_id:
                    self._content_hashes.pop(content_hash, None)
                
                # 2. 删除条目
                del self._items[item_id]
                
                # 3. 更新统计
                # 动态添加 total_removed 统计
                self._stats["total_removed"] = self._stats.get("total_removed", 0) + 1
                
                # 4. 记录指标 (调用 monitoring 模块)
                if self._monitoring:
                    try:
                        await self._monitoring.metrics.counter_inc(
                            "semantic_memory_remove_total",
                            labels={
                                "source": item.source,
                                "type": item.type.value
                            }
                        )
                        await self._monitoring.metrics.gauge_set(
                            "semantic_memory_size",
                            len(self._items)
                        )
                    except Exception as e:
                        logger.warning("Failed to record remove metrics: %s", e)
                
                logger.info("Removed semantic memory item: %s", item_id)
                return True
                
            return False
    
    async def remove_by_tags(self, tags: List[str]) -> int:
        """
        按标签删除知识
        
        功能完善：
        1. 批量删除并安全清理索引
        2. 监控指标记录 (批量)
        3. 维护统计信息
        """
        async with self._lock:
            tags_set = set(tags)
            to_remove = []
            
            for item_id, item in self._items.items():
                if tags_set.intersection(set(item.tags)):
                    to_remove.append(item_id)
            
            if not to_remove:
                return 0
                
            removed_count = 0
            for item_id in to_remove:
                item = self._items.get(item_id)
                if not item:
                    continue
                    
                # 安全清理哈希索引
                content_hash = self._compute_hash(str(item.content))
                if self._content_hashes.get(content_hash) == item_id:
                    self._content_hashes.pop(content_hash, None)
                    
                del self._items[item_id]
                removed_count += 1
            
            # 更新统计
            self._stats["total_removed"] = self._stats.get("total_removed", 0) + removed_count
            
            # 记录指标
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_remove_total",
                        value=removed_count,
                        labels={
                            "source": "batch_tags",
                            "type": "semantic"
                        }
                    )
                    await self._monitoring.metrics.gauge_set(
                        "semantic_memory_size",
                        len(self._items)
                    )
                except Exception as e:
                    logger.warning("Failed to record batch remove metrics: %s", e)
            
            logger.info("Removed %d semantic memory items by tags: %s", removed_count, tags)
            return removed_count
    
    async def get_all(self) -> List[MemoryItem]:
        """
        获取所有知识（用于持久化）
        
        功能完善：
        1. 获取前自动清理过期数据 (cleanup_expired_internal)
        2. 返回浅拷贝列表以防止外部修改
        3. 记录监控指标
        """
        async with self._lock:
            # 清理过期项 (需要实现 cleanup_expired_internal)
            await self._cleanup_expired_internal()
            
            items = list(self._items.values())
            
            # 记录指标
            if self._monitoring:
                try:
                    await self._monitoring.metrics.gauge_set(
                        "semantic_memory_dump_size",
                        len(items)
                    )
                except Exception as e:
                    logger.warning("Failed to record get_all metrics: %s", e)
            
            return items
            
    async def _cleanup_expired_internal(self):
        """清理过期项（内部方法）"""
        if not self._items:
            return
            
        expired_ids = []
        for item_id, item in self._items.items():
            if item.is_expired():
                expired_ids.append(item_id)
        
        if not expired_ids:
            return
            
        for item_id in expired_ids:
            item = self._items[item_id]
            content_hash = self._compute_hash(str(item.content))
            self._content_hashes.pop(content_hash, None)
            del self._items[item_id]
            
        self._stats["total_evicted"] = self._stats.get("total_evicted", 0) + len(expired_ids)
        
        if self._monitoring:
            try:
                await self._monitoring.metrics.counter_inc(
                    "semantic_memory_expired_total",
                    value=len(expired_ids)
                )
            except Exception as e:
                logger.warning("Failed to record expired metrics: %s", e)
    
    async def load(self, items: List[MemoryItem]):
        """
        加载知识（从持久化恢复）
        
        功能完善：
        1. 鲁棒的加载逻辑 (过滤过期、检查容量)
        2. 重建哈希索引
        3. 记录加载指标
        """
        async with self._lock:
            loaded_count = 0
            
            for item in items:
                # 检查过期
                if item.is_expired():
                    continue
                    
                # 检查容量
                if len(self._items) >= self._max_items:
                    # 如果已满，尝试淘汰
                    await self._evict_lowest_priority()
                    # 如果仍然满，则跳过
                    if len(self._items) >= self._max_items:
                        logger.warning("Semantic memory full during load, skipping item %s", item.id)
                        continue
                
                # 加载到存储
                self._items[item.id] = item
                
                # 重建哈希索引
                content_hash = self._compute_hash(str(item.content))
                self._content_hashes[content_hash] = item.id
                
                loaded_count += 1
                
            # 更新统计
            self._stats["total_loaded"] = self._stats.get("total_loaded", 0) + loaded_count
            
            # 记录指标
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_loaded_total",
                        value=loaded_count
                    )
                    await self._monitoring.metrics.gauge_set(
                        "semantic_memory_size",
                        len(self._items)
                    )
                except Exception as e:
                    logger.warning("Failed to record load metrics: %s", e)
            
            logger.info("Loaded %d semantic memory items", loaded_count)
    
    async def clear(self):
        """
        清空所有知识
        
        功能完善：
        1. 完整清理数据和索引
        2. 记录清理指标
        3. 维护统计信息
        """
        async with self._lock:
            count = len(self._items)
            self._items.clear()
            self._content_hashes.clear()
            
            # 更新统计
            self._stats["total_cleared"] = self._stats.get("total_cleared", 0) + 1
            
            # 记录指标
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "semantic_memory_clear_total",
                        value=count
                    )
                    await self._monitoring.metrics.gauge_set(
                        "semantic_memory_size",
                        0
                    )
                except Exception as e:
                    logger.warning("Failed to record clear metrics: %s", e)
            
            logger.info("Cleared semantic memory (removed %d items)", count)
    
    @property
    def size(self) -> int:
        """
        知识库大小
        
        功能完善：
        1. 返回当前有效条目数
        2. 触发被动监控指标更新 (Gauge)
        注意：属性访问通常不进行耗时的清理操作，保持轻量
        """
        current_size = len(self._items)
        
        # 记录指标 (作为属性访问的副作用，采样更新监控)
        if self._monitoring:
            try:
                # 使用 create_task 异步更新，避免属性访问阻塞
                asyncio.create_task(
                    self._monitoring.metrics.gauge_set(
                        "semantic_memory_size",
                        current_size
                    )
                )
            except Exception:
                # 属性访问中忽略所有错误
                pass
                
        return current_size
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 包含嵌入覆盖率统计
        2. 包含哈希索引健康度
        3. 记录监控指标
        """
        current_size = len(self._items)
        utilization = current_size / self._max_items if self._max_items > 0 else 0
        
        # 计算嵌入覆盖率
        embedding_count = sum(1 for item in self._items.values() if item.embedding is not None)
        embedding_coverage = embedding_count / current_size if current_size > 0 else 0.0
        
        stats = {
            **self._stats,
            "current_size": current_size,
            "max_size": self._max_items,
            "utilization": round(utilization, 4),
            "has_embedding_func": self._embedding_func is not None,
            "embedding_count": embedding_count,
            "embedding_coverage": round(embedding_coverage, 4),
            "index_health": {
                "hash_index_size": len(self._content_hashes),
                "consistent": len(self._content_hashes) <= current_size # 哈希数应该 <= 条目数 (考虑去重)
            }
        }
        
        # 记录关键指标
        if self._monitoring:
            try:
                # 异步更新
                asyncio.create_task(
                    self._monitoring.metrics.gauge_set(
                        "semantic_memory_utilization",
                        utilization
                    )
                )
            except Exception:
                pass
                
        return stats


# ========== 记忆系统 ==========

class MemorySystem:
    """
    统一记忆系统
    
    整合三层记忆，提供统一接口
    
    生产级增强：
    - 配置化初始化
    - 记忆整合（工作→情景→语义）
    - 持久化支持
    - 健康检查
    - 后台任务
    """
    
    def __init__(
        self,
        config: Optional[MemoryConfig] = None,
        working_capacity: int = 20,
        max_conversations: int = 100,
        embedding_func: Optional[Callable] = None
    ):
        """
        初始化
        
        Args:
            config: 记忆配置（优先使用）
            working_capacity: 工作记忆容量（仅在 config 为空时使用）
            max_conversations: 最大对话数（仅在 config 为空时使用）
            embedding_func: 嵌入函数
        """
        # 配置
        self._config = config or MemoryConfig(
            working_capacity=working_capacity,
            max_conversations=max_conversations
        )
        
        # 初始化三层记忆
        self.working = WorkingMemory(
            capacity=self._config.working_capacity,
            ttl_seconds=self._config.working_ttl_seconds,
            enable_monitoring=self._config.enable_monitoring
        )
        self.episodic = EpisodicMemory(
            max_conversations=self._config.max_conversations,
            max_messages_per_conversation=self._config.max_messages_per_conversation,
            ttl_days=self._config.conversation_ttl_days,
            enable_monitoring=self._config.enable_monitoring
        )
        self.semantic = SemanticMemory(
            embedding_func=embedding_func,
            similarity_threshold=self._config.semantic_similarity_threshold,
            max_items=self._config.semantic_max_items,
            enable_monitoring=self._config.enable_monitoring
        )
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 持久化路径
        self._persistence_path = Path(self._config.persistence_path)
        
        # 后台任务
        self._running = False
        self._background_tasks: List[asyncio.Task] = []
        
        # 统计
        self._stats = {
            "total_consolidations": 0,
            "total_persists": 0,
            "total_loads": 0,
            "last_consolidation": None,
            "last_persist": None
        }
        
        logger.info(
            "Memory system initialized (working=%d, conversations=%d, semantic=%d)",
            self._config.working_capacity,
            self._config.max_conversations,
            self._config.semantic_max_items
        )
    
    async def start(self):
        """
        启动后台任务
        
        功能完善：
        1. 幂等启动检查
        2. 生产级异常处理
        3. 记录系统启动指标
        """
        if self._running:
            logger.warning("Memory system already running")
            return
        
        self._running = True
        
        # 记录启动时间
        start_time = datetime.now()
        
        try:
            # 加载持久化数据
            if self._config.enable_persistence:
                logger.info("Loading memory from: %s", self._config.persistence_path)
                await self.load_from_disk()
            
            # 启动后台任务
            if self._config.enable_persistence and self._config.auto_save_interval > 0:
                task = asyncio.create_task(self._auto_save_loop())
                self._background_tasks.append(task)
                logger.info("Auto-save task started (interval=%ds)", self._config.auto_save_interval)
            
            if self._config.enable_consolidation:
                task = asyncio.create_task(self._consolidation_loop())
                self._background_tasks.append(task)
                logger.info("Consolidation task started (interval=%ds)", self._config.consolidation_interval)
            
            # 记录系统启动指标
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_start_total"
                    )
                    await self._monitoring.metrics.gauge_set(
                        "memory_system_running",
                        1
                    )
                except Exception as e:
                    logger.warning("Failed to record start metrics: %s", e)
            
            logger.info("Memory system started successfully in %.2fs", 
                       (datetime.now() - start_time).total_seconds())
                       
        except Exception as e:
            logger.error("Failed to start memory system: %s", e, exc_info=True)
            self._running = False
            # 取消已启动的任务
            await self.stop()
            raise
    
    async def stop(self):
        """
        停止后台任务
        
        功能完善：
        1. 优雅关闭后台任务
        2. 执行最终持久化
        3. 记录系统停止指标
        """
        if not self._running:
            return
            
        logger.info("Stopping memory system...")
        self._running = False
        
        # 1. 取消后台任务
        if self._background_tasks:
            for task in self._background_tasks:
                if not task.done():
                    task.cancel()
            
            # 等待所有任务结束
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._background_tasks.clear()
        
        # 2. 最终保存
        try:
            if self._config.enable_persistence:
                logger.info("Performing final save to disk...")
                await self.save_to_disk()
        except Exception as e:
            logger.error("Error during final save: %s", e)
            
        # 3. 记录停止指标
        if self._monitoring:
            try:
                await self._monitoring.metrics.counter_inc(
                    "memory_system_stop_total"
                )
                await self._monitoring.metrics.gauge_set(
                    "memory_system_running",
                    0
                )
            except Exception as e:
                logger.warning("Failed to record stop metrics: %s", e)
        
        logger.info("Memory system stopped")
    
    async def _auto_save_loop(self):
        """
        自动保存循环
        
        功能完善：
        1. 鲁棒的循环执行 (遇到错误不退出)
        2. 记录自动保存指标
        3. 动态调整保存间隔 (当错误发生时)
        """
        error_count = 0
        while self._running:
            try:
                await asyncio.sleep(self._config.auto_save_interval)
                
                # 执行保存
                start_time = time.time()
                await self.save_to_disk()
                duration = time.time() - start_time
                
                # 成功后重置错误计数
                error_count = 0
                
                # 记录指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_auto_save_total",
                        labels={"status": "success"}
                    )
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_auto_save_duration_seconds",
                        duration
                    )
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                error_count += 1
                logger.error("Auto save error (attempt %d): %s", error_count, e)
                
                # 记录失败指标
                if self._monitoring:
                    try:
                        await self._monitoring.metrics.counter_inc(
                            "memory_system_auto_save_total",
                            labels={"status": "error"}
                        )
                    except Exception:
                        pass
                
                # 错误退避策略：连续失败时增加等待时间，防止刷屏日志
                if error_count > 3:
                    await asyncio.sleep(min(300, self._config.auto_save_interval * error_count))
    
    async def _consolidation_loop(self):
        """
        记忆整合循环
        
        功能完善：
        1. 鲁棒的循环执行 (遇到错误不退出)
        2. 记录整合指标
        3. 错误处理与退避
        """
        error_count = 0
        while self._running:
            try:
                await asyncio.sleep(self._config.consolidation_interval)
                
                # 检查是否需要整合
                if self.working.size >= self._config.consolidation_threshold:
                    start_time = time.time()
                    
                    # 执行整合
                    consolidated_count = await self.consolidate()
                    duration = time.time() - start_time
                    
                    # 成功后重置错误计数
                    error_count = 0
                    
                    # 记录指标
                    if self._monitoring and consolidated_count > 0:
                        await self._monitoring.metrics.counter_inc(
                            "memory_system_consolidation_total",
                            labels={"status": "success"}
                        )
                        await self._monitoring.metrics.counter_inc(
                            "memory_system_consolidated_items_total",
                            value=consolidated_count
                        )
                        await self._monitoring.metrics.histogram_observe(
                            "memory_system_consolidation_duration_seconds",
                            duration
                        )
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                error_count += 1
                logger.error("Consolidation error (attempt %d): %s", error_count, e)
                
                # 记录失败指标
                if self._monitoring:
                    try:
                        await self._monitoring.metrics.counter_inc(
                            "memory_system_consolidation_total",
                            labels={"status": "error"}
                        )
                    except Exception:
                        pass
                        
                # 错误退避策略
                if error_count > 3:
                    await asyncio.sleep(min(300, self._config.consolidation_interval * error_count))
    
    async def consolidate(self):
        """
        记忆整合
        
        功能完善：
        1. 智能摘要 (对长文本进行摘要后再存入语义记忆)
        2. 迁移逻辑 (整合后从工作记忆移除)
        3. 错误处理与指标记录
        """
        # 获取高重要性记忆
        working_items = await self.working.get_by_importance(min_importance=0.6)
        if not working_items:
            return 0
            
        consolidated_count = 0
        items_to_remove = []
        
        # 尝试导入摘要技能
        summary_skill = None
        try:
            from skills.builtin.text_skills import text_summary_skill
            summary_skill = text_summary_skill
        except ImportError:
            pass
            
        for item in working_items:
            try:
                # 1. 添加到情景记忆 (作为完整记录)
                # 注意：这里需要确保 tags 也能传递
                await self.episodic.add(
                    content=item.content,
                    metadata={**item.metadata, "consolidated_from": "working", "original_id": item.id},
                    task_id=item.task_id,
                    session_id=item.session_id,
                    importance=item.importance,
                    tags=item.tags
                )
                
                # 2. 处理语义记忆 (作为知识索引)
                if item.importance >= 0.8 and isinstance(item.content, str):
                    content_to_save = item.content
                    summary_generated = False
                    
                    # 如果文本过长，尝试摘要
                    if len(content_to_save) > 500 and summary_skill:
                        try:
                            # 获取用户上下文
                            user_id = item.metadata.get("user_id")
                            tenant_id = item.metadata.get("tenant_id", "default")
                            
                            summary_result = await summary_skill(
                                text=content_to_save,
                                max_length=200,
                                style="concise",
                                user_id=user_id,
                                tenant_id=tenant_id
                            )
                            if summary_result and "summary" in summary_result:
                                content_to_save = summary_result["summary"]
                                summary_generated = True
                        except Exception as e:
                            logger.warning("Summary failed during consolidation for item %s: %s", item.id, e)
                    
                    # 更新元数据
                    semantic_meta = {**item.metadata, "consolidated_from": "working", "original_id": item.id}
                    if summary_generated:
                        semantic_meta["is_summary"] = True
                        semantic_meta["original_length"] = len(item.content)
                    
                    await self.semantic.add(
                        content=content_to_save,
                        metadata=semantic_meta,
                        importance=item.importance,
                        source="consolidation",
                        tags=item.tags,
                        task_id=item.task_id,
                        session_id=item.session_id
                    )
                
                items_to_remove.append(item.id)
                consolidated_count += 1
                
            except Exception as e:
                logger.error("Error consolidating item %s: %s", item.id, e)
        
        # 3. 从工作记忆移除 (完成迁移)
        # 只有成功整合的才移除，避免数据丢失
        for item_id in items_to_remove:
            await self.working.remove(item_id)
            
        # 4. 更新统计
        self._stats["total_consolidations"] += 1
        self._stats["last_consolidation"] = datetime.now().isoformat()
        
        logger.info("Consolidated %d items from working memory", consolidated_count)
        return consolidated_count
    
    # ========== 工作记忆接口 ==========
    
    async def add_to_working(
        self,
        content: Any,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        importance: float = 0.5,
        **kwargs
    ) -> str:
        """
        添加到工作记忆
        
        功能完善：
        1. 自动触发整合 (当达到阈值且开启自动整合时)
        2. 记录添加指标
        3. 派生调用工作记忆的 add 方法
        """
        item_id = await self.working.add(
            content,
            task_id=task_id,
            session_id=session_id,
            importance=importance,
            **kwargs
        )
        
        # 记录指标
        if self._monitoring:
            try:
                await self._monitoring.metrics.counter_inc(
                    "memory_system_working_add_total",
                    labels={"has_task": str(task_id is not None)}
                )
            except Exception:
                pass
        
        # 检查是否需要立即触发整合
        # (如果在后台循环之外，例如短时间大量写入，可能需要激进策略)
        if (
            self._config.enable_consolidation and 
            self.working.size >= self._config.consolidation_threshold * 1.5
        ):
            logger.info("Triggering urgent consolidation (working size: %d)", self.working.size)
            # 异步触发，不阻塞当前写入
            asyncio.create_task(self.consolidate())
            
        return item_id
    
    async def get_working_context(
        self,
        task_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 10
    ) -> List[MemoryItem]:
        """
        获取工作上下文
        
        功能完善：
        1. 智能检索策略 (优先 task -> session -> recent)
        2. 记录检索指标
        3. 自动 touch 更新访问时间
        """
        start_time = time.time()
        source_type = "recent"
        
        try:
            # 策略：
            # 1. 如果有 task_id，优先获取任务相关的 (强上下文)
            # 2. 如果没有 task_id 但有 session_id，获取会话相关的 (弱上下文)
            # 3. 都没有，获取最近的 (默认上下文)
            
            if task_id:
                items = await self.working.get_by_task(task_id)
                source_type = "task"
                # 如果任务上下文太少，补充最近的？
                # 暂时保持简单，只返回明确匹配的
            elif session_id:
                items = await self.working.get_by_session(session_id)
                source_type = "session"
            else:
                items = await self.working.get_recent(limit)
                source_type = "recent"
            
            # 如果数量超过 limit，截断（对于非 recent 模式也适用，防止上下文过大）
            # 注意：get_recent 已经处理了 limit，但 get_by_task/session 没有
            if limit > 0 and len(items) > limit:
                # 假设 items 是按时间排序的，保留最近的 limit 个
                # 对于 get_by_task/session，通常应该按时间排序
                items = items[-limit:]
            
            # 记录指标
            if self._monitoring:
                duration = time.time() - start_time
                try:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_context_retrieval_total",
                        labels={"source_type": source_type}
                    )
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_context_retrieval_duration_seconds",
                        duration
                    )
                    # 记录返回的条目数分布
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_context_size",
                        len(items)
                    )
                except Exception:
                    pass
            
            return items
            
        except Exception as e:
            logger.error("Error retrieving working context: %s", e)
            return []
    
    # ========== 情景记忆接口 ==========
    
    async def create_conversation(
        self,
        session_id: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        创建对话
        
        功能完善：
        1. 派生调用情景记忆的 create_conversation
        2. 记录创建指标
        3. 增加创建前的限流/配额检查逻辑 (预留)
        """
        # 1. 检查总对话数配额 (简单保护)
        if self.episodic.conversation_count >= self._config.max_conversations * 1.2:
            logger.warning("Conversation count exceeded limit, triggering cleanup")
            await self.episodic.cleanup_expired()
            
        # 2. 创建对话
        sid = await self.episodic.create_conversation(session_id, **kwargs)
        
        # 3. 记录指标
        if self._monitoring:
            try:
                # 尝试从 kwargs 提取用户和代理 ID
                user_id = kwargs.get("user_id", "unknown")
                agent_id = kwargs.get("agent_id", "unknown")
                
                await self._monitoring.metrics.counter_inc(
                    "memory_system_conversation_created_total",
                    labels={
                        "user_id": str(user_id),
                        "agent_id": str(agent_id)
                    }
                )
            except Exception:
                pass
                
        return sid
    
    async def add_conversation_message(
        self,
        session_id: str,
        role: str,
        content: str,
        **kwargs
    ):
        """
        添加对话消息
        
        功能完善：
        1. 派生调用情景记忆的 add_message
        2. 记录消息添加指标
        3. 自动截断超长内容（防止 context overflow）
        """
        # 1. 简单的输入验证/处理
        if not content:
            logger.warning("Attempted to add empty message to session %s", session_id)
            return
            
        # 2. 调用核心逻辑
        await self.episodic.add_message(session_id, role, content, **kwargs)
        
        # 3. 记录指标
        if self._monitoring:
            try:
                # 记录消息数
                await self._monitoring.metrics.counter_inc(
                    "memory_system_message_added_total",
                    labels={"role": role}
                )
                # 记录 token 估算 (字符数/4)
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_message_tokens_estimated",
                    len(content) / 4
                )
            except Exception:
                pass
    
    async def get_conversation_history(
        self,
        session_id: str,
        limit: Optional[int] = None
    ) -> List[dict]:
        """
        获取对话历史
        
        功能完善：
        1. 派生调用情景记忆的 get_messages
        2. 记录检索指标
        3. 懒惰清理过期会话（访问时检查）
        """
        # 1. 尝试获取历史
        messages = await self.episodic.get_messages(session_id, limit)
        
        # 2. 如果返回空，检查是否因为过期被清理了
        # (get_messages 内部已经处理了过期检查并返回空列表，但这里可以做进一步的审计)
        
        # 3. 记录指标
        if self._monitoring:
            try:
                # 记录检索次数
                await self._monitoring.metrics.counter_inc(
                    "memory_system_history_retrieval_total",
                    labels={"found": str(len(messages) > 0)}
                )
                
                # 记录检索到的消息数量分布
                if messages:
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_history_size",
                        len(messages)
                    )
            except Exception:
                pass
                
        return messages
    
    async def search_conversations(
        self,
        query: str,
        limit: int = 10,
        **kwargs
    ) -> List[Conversation]:
        """
        搜索对话
        
        功能完善：
        1. 派生调用情景记忆的 search_conversations
        2. 记录搜索指标和耗时
        """
        start_time = time.time()
        
        # 1. 执行搜索
        results = await self.episodic.search_conversations(query, limit, **kwargs)
        
        # 2. 记录指标
        if self._monitoring:
            try:
                duration = time.time() - start_time
                await self._monitoring.metrics.counter_inc(
                    "memory_system_conversation_search_total",
                    labels={"has_results": str(len(results) > 0)}
                )
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_conversation_search_duration_seconds",
                    duration
                )
            except Exception:
                pass
                
        return results
    
    # ========== 语义记忆接口 ==========
    
    async def add_knowledge(
        self,
        content: str,
        metadata: Optional[dict] = None,
        importance: float = 0.5,
        **kwargs
    ) -> str:
        """
        添加知识
        
        功能完善：
        1. 派生调用语义记忆的 add (支持自动 embedding)
        2. 记录添加指标
        3. 派生调用 ai_embedding (作为 fallback 已在 SemanticMemory.add 中实现，这里主要做监控)
        """
        start_time = time.time()
        
        item_id = await self.semantic.add(content, metadata, importance, **kwargs)
        
        # 记录指标
        if self._monitoring:
            try:
                duration = time.time() - start_time
                await self._monitoring.metrics.counter_inc(
                    "memory_system_knowledge_add_total"
                )
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_knowledge_add_duration_seconds",
                    duration
                )
            except Exception:
                pass
                
        return item_id
    
    async def search_knowledge(
        self,
        query: str,
        limit: int = 5,
        filters: Optional[dict] = None,
        **kwargs
    ) -> List[MemoryItem]:
        """
        搜索知识
        
        功能完善：
        1. 派生调用语义记忆的 search
        2. 记录搜索指标和耗时
        3. 输入验证
        """
        if not query:
            return []
            
        start_time = time.time()
        
        # 1. 执行搜索
        results = await self.semantic.search(query, limit=limit, filters=filters, **kwargs)
        
        # 2. 记录指标
        if self._monitoring:
            try:
                duration = time.time() - start_time
                await self._monitoring.metrics.counter_inc(
                    "memory_system_knowledge_search_total",
                    labels={"has_results": str(len(results) > 0)}
                )
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_knowledge_search_duration_seconds",
                    duration
                )
            except Exception:
                pass
                
        return results
    
    # ========== 上下文构建 ==========
    
    async def build_context(
        self,
        query: str,
        session_id: Optional[str] = None,
        task_id: Optional[str] = None,
        include_working: bool = True,
        include_conversation: bool = True,
        include_knowledge: bool = True,
        working_limit: int = 5,
        conversation_limit: int = 10,
        knowledge_limit: int = 3
    ) -> Dict[str, Any]:
        """
        构建上下文
        
        功能完善：
        1. 并行获取多层记忆 (AsyncIO gather)
        2. 鲁棒的错误处理 (单个源失败不影响整体)
        3. 记录构建耗时和组件大小
        """
        start_time = time.time()
        
        context = {
            "working": [],
            "conversation": [],
            "knowledge": [],
            "metadata": {
                "query": query,
                "session_id": session_id,
                "task_id": task_id,
                "timestamp": datetime.now().isoformat()
            }
        }
        
        # 定义任务
        tasks = []
        task_names = []
        
        if include_working:
            tasks.append(self.get_working_context(task_id, session_id, limit=working_limit))
            task_names.append("working")
            
        if include_conversation and session_id:
            tasks.append(self.get_conversation_history(session_id, limit=conversation_limit))
            task_names.append("conversation")
            
        if include_knowledge:
            tasks.append(self.search_knowledge(query, limit=knowledge_limit))
            task_names.append("knowledge")
            
        if not tasks:
            return context
            
        # 并行执行
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理结果
        for name, result in zip(task_names, results):
            if isinstance(result, Exception):
                logger.error("Error fetching %s context: %s", name, result)
                continue
                
            if name == "working":
                context["working"] = [
                    {"id": item.id, "content": item.content, "importance": item.importance}
                    for item in result if isinstance(item, MemoryItem)
                ]
            elif name == "conversation":
                context["conversation"] = result
            elif name == "knowledge":
                context["knowledge"] = [
                    {"id": item.id, "content": item.content, "relevance": item.relevance_score}
                    for item in result if isinstance(item, MemoryItem)
                ]
        
        # 记录指标
        if self._monitoring:
            try:
                duration = time.time() - start_time
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_context_build_duration_seconds",
                    duration
                )
                
                # 记录组件大小
                labels = {"type": "working"}
                if context["working"]:
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_context_component_size",
                        len(context["working"]),
                        labels=labels
                    )
                    
                labels["type"] = "conversation"
                if context["conversation"]:
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_context_component_size",
                        len(context["conversation"]),
                        labels=labels
                    )
                    
                labels["type"] = "knowledge"
                if context["knowledge"]:
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_context_component_size",
                        len(context["knowledge"]),
                        labels=labels
                    )
            except Exception:
                pass
        
        return context
    
    async def build_rag_context(
        self,
        query: str,
        max_tokens: int = 2000,
        include_conversation: bool = True,
        session_id: Optional[str] = None
    ) -> str:
        """
        构建RAG上下文（格式化为字符串）
        
        功能完善：
        1. 智能 Token 分配 (动态分配知识与对话的比例)
        2. 结构化 Prompt 模板
        3. 记录构建指标
        """
        start_time = time.time()
        
        # 1. 获取原始数据 (复用 build_context 的逻辑以保证一致性)
        # 这里为了精细控制 Token，手动分步获取
        
        # 分配 Token 预算
        # 假设 1 token ~= 4 chars (英文)，中文约 1-2 chars
        # 简单估算：chars = tokens * 3
        chars_budget = max_tokens * 3
        knowledge_budget = int(chars_budget * 0.7) # 知识占 70%
        history_budget = int(chars_budget * 0.3)   # 历史占 30%
        
        parts = []
        
        try:
            # 2. 获取相关知识
            knowledge_items = await self.search_knowledge(query, limit=5)
            if knowledge_items:
                parts.append("## 相关知识")
                knowledge_text = ""
                for i, item in enumerate(knowledge_items, 1):
                    # 尝试使用摘要，如果没有则使用原始内容
                    content = str(item.content)
                    if item.metadata.get("is_summary") and item.content:
                        content = f"[摘要] {content}"
                    
                    # 单条截断 (防止单条过长占满预算)
                    entry = f"{i}. {content[:1000]}\n"
                    
                    if len(knowledge_text) + len(entry) > knowledge_budget:
                        break
                    knowledge_text += entry
                parts.append(knowledge_text)
            
            # 3. 获取对话历史
            if include_conversation and session_id:
                messages = await self.get_conversation_history(session_id, limit=10)
                if messages:
                    parts.append("\n## 对话历史")
                    history_text = ""
                    # 倒序取最近的消息
                    for msg in reversed(messages):
                        role = msg.get('role', 'unknown')
                        content = str(msg.get('content', ''))[:500]
                        entry = f"- {role}: {content}\n"
                        
                        if len(history_text) + len(entry) > history_budget:
                            break
                        # 插入到头部保持顺序
                        history_text = entry + history_text
                    parts.append(history_text)
            
            result_context = "\n".join(parts)
            
            # 4. 记录指标
            if self._monitoring:
                duration = time.time() - start_time
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_rag_context_build_duration_seconds",
                    duration
                )
                await self._monitoring.metrics.histogram_observe(
                    "memory_system_rag_context_length_chars",
                    len(result_context)
                )
            
            return result_context
            
        except Exception as e:
            logger.error("Error building RAG context: %s", e)
            return ""
    
    # ========== 清理 ==========
    
    async def clear_working(self, task_id: Optional[str] = None):
        """
        清空工作记忆
        
        功能完善：
        1. 派生调用工作记忆的 clear/clear_task
        2. 记录清理指标 (清除数量)
        3. 记录操作日志
        """
        cleared_count = 0
        if task_id:
            cleared_count = await self.working.clear_task(task_id)
            logger.info("Cleared working memory for task %s (removed %d items)", task_id, cleared_count)
        else:
            # 获取清除前的数量以便记录
            cleared_count = self.working.size
            await self.working.clear()
            logger.info("Cleared all working memory (removed %d items)", cleared_count)
            
        # 记录指标
        if self._monitoring:
            try:
                await self._monitoring.metrics.counter_inc(
                    "memory_system_working_clear_total",
                    value=cleared_count,
                    labels={"scope": "task" if task_id else "all"}
                )
            except Exception:
                pass
    
    async def clear_session(self, session_id: str):
        """
        清空会话相关记忆
        
        功能完善：
        1. 清除工作记忆中的会话数据
        2. 删除情景记忆中的会话记录
        3. 记录清理指标
        """
        # 1. 清除工作记忆
        working_cleared = await self.working.clear_session(session_id)
        
        # 2. 删除情景记忆
        episodic_deleted = await self.episodic.delete_conversation(session_id)
        
        logger.info(
            "Cleared session %s: working_items=%d, conversation_deleted=%s",
            session_id, working_cleared, episodic_deleted
        )
        
        # 3. 记录指标
        if self._monitoring:
            try:
                await self._monitoring.metrics.counter_inc(
                    "memory_system_session_clear_total"
                )
                if working_cleared > 0:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_working_clear_total",
                        value=working_cleared,
                        labels={"scope": "session"}
                    )
            except Exception:
                pass
    
    async def cleanup_expired(self) -> Dict[str, int]:
        """
        清理过期记忆
        
        功能完善：
        1. 执行各层记忆的清理逻辑
        2. 返回详细的清理计数
        3. 记录清理指标
        """
        working_cleaned = await self.working.cleanup_expired()
        episodic_cleaned = await self.episodic.cleanup_expired()
        
        # 语义记忆目前没有公开的 cleanup_expired，但有内部的 _cleanup_expired_internal
        # 这里我们在 get_all 或 search 时会懒惰触发，但为了主动维护，
        # 如果需要，可以暴露一个 cleanup 方法。
        # 暂时只统计前两层
        
        result = {
            "working": working_cleaned,
            "episodic": episodic_cleaned
        }
        
        # 记录指标
        if self._monitoring:
            try:
                if working_cleaned > 0:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_expired_cleanup_total",
                        value=working_cleaned,
                        labels={"type": "working"}
                    )
                if episodic_cleaned > 0:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_expired_cleanup_total",
                        value=episodic_cleaned,
                        labels={"type": "episodic"}
                    )
            except Exception:
                pass
                
        if working_cleaned > 0 or episodic_cleaned > 0:
            logger.info("Cleaned up expired items: %s", result)
            
        return result
    
    # ========== 持久化 ==========
    
    async def save_to_disk(self):
        """
        保存到磁盘
        
        功能完善：
        1. 异步获取数据 (减少主线程阻塞)
        2. 原子写入 (写临时文件 -> 重命名，防止数据损坏)
        3. 记录保存指标
        """
        if not self._config.enable_persistence:
            return
        
        start_time = time.time()
        
        try:
            self._persistence_path.mkdir(parents=True, exist_ok=True)
            
            # 1. 异步获取数据 (内部已实现浅拷贝和过期清理)
            working_items, conversations, semantic_items = await asyncio.gather(
                self.working.get_all(),
                self.episodic.get_all_conversations(),
                self.semantic.get_all()
            )
            
            # 2. 定义原子写入函数
            def atomic_write(filename, data):
                temp_file = self._persistence_path / f"{filename}.tmp"
                target_file = self._persistence_path / filename
                with open(temp_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
                temp_file.replace(target_file)
            
            # 3. 执行写入 (在线程池中运行，避免阻塞事件循环)
            loop = asyncio.get_running_loop()
            
            working_data = [item.to_dict() for item in working_items]
            await loop.run_in_executor(None, atomic_write, "working.json", working_data)
            
            conv_data = [c.to_dict() for c in conversations]
            await loop.run_in_executor(None, atomic_write, "episodic.json", conv_data)
            
            semantic_data = [item.to_dict() for item in semantic_items]
            await loop.run_in_executor(None, atomic_write, "semantic.json", semantic_data)
            
            # 4. 更新统计
            self._stats["total_persists"] += 1
            self._stats["last_persist"] = datetime.now().isoformat()
            
            # 5. 记录指标
            if self._monitoring:
                duration = time.time() - start_time
                try:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_persist_total",
                        labels={"status": "success"}
                    )
                    await self._monitoring.metrics.histogram_observe(
                        "memory_system_persist_duration_seconds",
                        duration
                    )
                    # 记录文件大小 (条目数)
                    await self._monitoring.metrics.gauge_set("memory_system_persisted_items", len(working_data), labels={"type": "working"})
                    await self._monitoring.metrics.gauge_set("memory_system_persisted_items", len(conv_data), labels={"type": "episodic"})
                    await self._monitoring.metrics.gauge_set("memory_system_persisted_items", len(semantic_data), labels={"type": "semantic"})
                except Exception:
                    pass
            
            logger.info(
                "Memory saved in %.2fs: working=%d, episodic=%d, semantic=%d",
                time.time() - start_time, len(working_data), len(conv_data), len(semantic_data)
            )
            
        except Exception as e:
            logger.error("Save to disk error: %s", e)
            if self._monitoring:
                try:
                    await self._monitoring.metrics.counter_inc(
                        "memory_system_persist_total",
                        labels={"status": "error"}
                    )
                except Exception:
                    pass
            raise # 重新抛出，以便上层知晓失败
    
    async def load_from_disk(self):
        """从磁盘加载"""
        if not self._config.enable_persistence:
            return
        
        if not self._persistence_path.exists():
            return
        
        try:
            # 加载工作记忆
            working_file = self._persistence_path / "working.json"
            if working_file.exists():
                with open(working_file, "r", encoding="utf-8") as f:
                    working_data = json.load(f)
                    items = [MemoryItem.from_dict(d) for d in working_data]
                    await self.working.load(items)
            
            # 加载情景记忆
            episodic_file = self._persistence_path / "episodic.json"
            if episodic_file.exists():
                with open(episodic_file, "r", encoding="utf-8") as f:
                    conv_data = json.load(f)
                    conversations = [Conversation.from_dict(d) for d in conv_data]
                    await self.episodic.load_conversations(conversations)
            
            # 加载语义记忆
            semantic_file = self._persistence_path / "semantic.json"
            if semantic_file.exists():
                with open(semantic_file, "r", encoding="utf-8") as f:
                    semantic_data = json.load(f)
                    items = [MemoryItem.from_dict(d) for d in semantic_data]
                    await self.semantic.load(items)
            
            self._stats["total_loads"] += 1
            
            logger.info(
                "Memory loaded: working=%d, episodic=%d, semantic=%d",
                self.working.size,
                self.episodic.conversation_count,
                self.semantic.size
            )
        except Exception as e:
            logger.error("Load from disk error: %s", e)
    
    # ========== 统计和健康检查 ==========
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取统计信息
        
        功能完善：
        1. 聚合子系统统计
        2. 计算系统级汇总指标
        3. 记录监控指标
        """
        # 获取子系统统计
        working_stats = self.working.get_stats()
        episodic_stats = self.episodic.get_stats()
        semantic_stats = self.semantic.get_stats()
        
        # 计算汇总
        total_items = (
            working_stats.get("current_size", 0) + 
            episodic_stats.get("current_items", 0) + 
            semantic_stats.get("current_size", 0)
        )
        
        stats = {
            **self._stats,
            "system": {
                "running": self._running,
                "background_tasks_count": len(self._background_tasks),
                "total_items": total_items
            },
            "working": working_stats,
            "episodic": episodic_stats,
            "semantic": semantic_stats,
            "config": {
                # 简化配置展示，避免过于冗长
                "working_capacity": self._config.working_capacity,
                "max_conversations": self._config.max_conversations,
                "semantic_max_items": self._config.semantic_max_items,
                "persistence": self._config.enable_persistence,
                "consolidation": self._config.enable_consolidation
            }
        }
        
        # 记录指标
        if self._monitoring:
            try:
                # 尝试获取运行中的循环
                loop = asyncio.get_running_loop()
                if loop.is_running():
                    loop.create_task(
                        self._monitoring.metrics.gauge_set(
                            "memory_system_total_items",
                            total_items
                        )
                    )
                    loop.create_task(
                        self._monitoring.metrics.gauge_set(
                            "memory_system_background_tasks",
                            len(self._background_tasks)
                        )
                    )
            except Exception:
                pass
                
        return stats
    
    def health_check(self) -> Dict[str, Any]:
        """
        健康检查
        
        功能完善：
        1. 检查各组件状态 (Persistence, Monitoring, Memory usage)
        2. 检查后台任务活跃度
        3. 记录健康状态指标
        """
        issues = []
        
        # 1. 检查工作记忆使用率
        if self._config.working_capacity > 0:
            working_util = self.working.size / self._config.working_capacity
            if working_util > 0.9:
                issues.append(f"Working memory utilization high: {working_util:.1%}")
        
        # 2. 检查语义记忆使用率
        if self._config.semantic_max_items > 0:
            semantic_util = self.semantic.size / self._config.semantic_max_items
            if semantic_util > 0.9:
                issues.append(f"Semantic memory utilization high: {semantic_util:.1%}")
        
        # 3. 检查持久化路径 (如果是启用的)
        if self._config.enable_persistence:
            if not self._persistence_path.exists():
                # 尝试创建
                try:
                    self._persistence_path.mkdir(parents=True, exist_ok=True)
                except Exception as e:
                    issues.append(f"Persistence path not created/writable: {e}")
            elif not os.access(self._persistence_path, os.W_OK):
                issues.append("Persistence path not writable")
                
        # 4. 检查后台任务 (如果系统是 running 状态)
        if self._running:
            active_tasks = [t for t in self._background_tasks if not t.done()]
            expected_tasks = 0
            if self._config.enable_persistence and self._config.auto_save_interval > 0:
                expected_tasks += 1
            if self._config.enable_consolidation:
                expected_tasks += 1
                
            if len(active_tasks) < expected_tasks:
                issues.append(f"Background tasks missing (active={len(active_tasks)}, expected={expected_tasks})")
        
        # 5. 检查监控状态
        if self._config.enable_monitoring and not self._monitoring:
            issues.append("Monitoring enabled but not initialized")
            
        healthy = len(issues) == 0
        status = "healthy" if healthy else "degraded"
        
        # 6. 记录指标
        if self._monitoring:
            try:
                # 异步更新
                asyncio.create_task(
                    self._monitoring.metrics.gauge_set(
                        "memory_system_health_status",
                        1 if healthy else 0
                    )
                )
            except Exception:
                pass
        
        return {
            "healthy": healthy,
            "status": status,
            "issues": issues,
            "details": {
                "working_size": self.working.size,
                "episodic_conversations": self.episodic.conversation_count,
                "semantic_size": self.semantic.size,
                "background_tasks": len([t for t in self._background_tasks if not t.done()]),
                "running": self._running,
                "persistence_enabled": self._config.enable_persistence
            }
        }


# ========== 全局实例 ==========

_memory_system: Optional[MemorySystem] = None
_memory_config: Optional[MemoryConfig] = None
_memory_lock = threading.Lock()


def get_memory_system() -> MemorySystem:
    """
    获取记忆系统单例
    
    功能完善：
    1. 线程安全的懒加载
    2. 环境变量配置支持
    3. 日志记录
    """
    global _memory_system, _memory_config  # pylint: disable=global-statement
    
    # 快速检查（无锁）
    if _memory_system is None:
        with _memory_lock:
            # 双重检查锁定
            if _memory_system is None:
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug("Initializing global MemorySystem instance lazily")
                
                # 尝试获取配置
                config = _memory_config
                
                if config is None:
                    try:
                        config = MemoryConfig.from_env()
                        logger.info("Loaded MemoryConfig from environment variables for lazy init")
                        # 同时也更新全局配置
                        _memory_config = config
                    except Exception as e:
                        logger.warning("Failed to load MemoryConfig from env: %s, using default configuration", e)
                    
                _memory_system = MemorySystem(config=config)
                
    return _memory_system


def init_memory_system(
    config: Optional[MemoryConfig] = None,
    **kwargs
) -> MemorySystem:
    """
    初始化记忆系统
    
    功能完善：
    1. 完善的配置加载优先级 (Args > Global > Env > Default)
    2. 重复初始化警告
    3. 线程安全
    
    Args:
        config: 记忆配置
        **kwargs: 传递给 MemorySystem 的参数
    
    Returns:
        MemorySystem 实例
    """
    global _memory_system, _memory_config  # pylint: disable=global-statement
    
    with _memory_lock:
        # 检查是否已初始化
        if _memory_system is not None:
            logger.warning("Re-initializing MemorySystem. This may leave the previous instance and its background tasks running.")

        # 确定配置
        target_config = config
        
        if target_config is None:
            # 尝试使用全局配置
            target_config = _memory_config
            
        if target_config is None:
            # 尝试从环境变量加载
            try:
                target_config = MemoryConfig.from_env()
                logger.info("Loaded MemoryConfig from environment variables")
            except Exception as e:
                logger.warning("Failed to load MemoryConfig from environment: %s", e)
                # MemorySystem 内部会处理 None config，使用默认值
        
        # 更新全局配置引用
        if target_config:
            _memory_config = target_config
        
        logger.info("Initializing global MemorySystem instance explicitly")
        _memory_system = MemorySystem(config=_memory_config, **kwargs)
        
    return _memory_system


def set_memory_config(config: MemoryConfig):
    """
    设置默认配置（在初始化之前调用）
    
    功能完善：
    1. 线程安全
    2. 运行时状态检查（防止在系统已运行后修改配置导致的不一致）
    3. 类型检查和验证
    4. 日志记录
    """
    global _memory_config  # pylint: disable=global-statement
    
    if not isinstance(config, MemoryConfig):
        # 如果不是 MemoryConfig 实例，尝试转换或报错
        logger.error("Invalid config type: expected MemoryConfig, got %s", type(config))
        raise ValueError(f"Invalid config type: expected MemoryConfig, got {type(config)}")

    with _memory_lock:
        # 检查是否已有运行实例
        if _memory_system is not None:
            logger.warning(
                "Setting memory config after MemorySystem has been initialized. "
                "This will only affect future initializations, not the current instance."
            )
            
        _memory_config = config
        logger.info("Global memory configuration set explicitly")


# ========== 便捷工厂函数 ==========

def create_memory_system_from_env() -> MemorySystem:
    """
    从环境变量创建记忆系统
    
    功能完善：
    1. 异常处理：捕获配置解析错误
    2. 降级策略：解析失败时回退到默认配置
    3. 日志记录：记录创建过程和配置状态
    """
    try:
        logger.info("Attempting to create MemorySystem from environment variables")
        
        # 尝试加载配置
        config = None
        try:
            config = MemoryConfig.from_env()
            logger.debug("Successfully loaded MemoryConfig from environment")
        except (ValueError, TypeError) as e:
            logger.error("Failed to parse environment variables for MemoryConfig: %s", e)
            logger.warning("Falling back to default MemoryConfig due to parsing error")
            config = MemoryConfig()
        except Exception as e:
            logger.error("Unexpected error loading MemoryConfig from env: %s", e)
            # 对于非解析类的未知错误，为了安全起见，也回退
            config = MemoryConfig()
            
        system = MemorySystem(config=config)
        
        logger.info(
            "MemorySystem created successfully (working=%d, semantic=%d, persistence=%s)", 
            config.working_capacity,
            config.semantic_max_items,
            config.enable_persistence
        )
        return system
        
    except Exception as e:
        logger.critical("Critical error creating MemorySystem: %s", e)
        raise


MEMORY_AVAILABLE = True  # 标记模块可用
