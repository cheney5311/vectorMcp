"""
LangGraph 持久化

基于现有 MemorySystem 实现 LangGraph 的检查点存储，
支持会话恢复和跨线程记忆共享。

生产环境增强:
- 监控集成（链路追踪、指标记录）
- 超时控制
- 并发安全（锁机制）
- 缓存管理和统计
- 数据压缩支持
"""

import asyncio
import gzip
import json
import logging
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple
from datetime import datetime

from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import MemorySaver

# 复用现有记忆系统
from agent.memory import MemorySystem, MemoryItem, MemoryType

# 监控模块（可选）
from common.monitoring import get_monitoring

logger = logging.getLogger(__name__)

# 压缩阈值（字节）
COMPRESSION_THRESHOLD = 10 * 1024  # 10KB


class MemorySystemCheckpointer(BaseCheckpointSaver):
    """
    基于现有 MemorySystem 的 LangGraph Checkpointer
    
    将 LangGraph 的状态检查点存储到现有的三层记忆系统中：
    - 使用情景记忆 (Episodic Memory) 存储检查点
    - 支持按 thread_id 检索和恢复
    
    生产环境增强:
    - 监控集成
    - 并发安全
    - 缓存管理
    - 数据压缩
    """
    
    def __init__(
        self,
        memory_system: Optional[MemorySystem] = None,
        cache_max_size: int = 100,
        enable_compression: bool = True,
        operation_timeout: float = 30.0,
        enable_monitoring: bool = True
    ):
        """
        初始化检查点存储器
        
        Args:
            memory_system: 记忆系统实例，如果不提供则创建新实例
            cache_max_size: 每个线程的最大缓存检查点数
            enable_compression: 是否启用压缩
            operation_timeout: 操作超时时间（秒）
            enable_monitoring: 是否启用监控
        """
        super().__init__()
        self._memory = memory_system
        self._cache: Dict[str, List[CheckpointTuple]] = {}
        self._cache_max_size = cache_max_size
        self._enable_compression = enable_compression
        self._operation_timeout = operation_timeout
        
        # 并发安全锁
        self._lock = threading.RLock()
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 统计信息
        self._stats = {
            "get_count": 0,
            "put_count": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "compression_count": 0,
            "errors": 0,
            "total_get_time": 0.0,
            "total_put_time": 0.0
        }
    
    def _get_memory(self) -> MemorySystem:
        """获取记忆系统"""
        if self._memory is None:
            self._memory = MemorySystem()
        return self._memory
    
    def _make_key(self, thread_id: str, checkpoint_ns: str = "") -> str:
        """生成存储键"""
        if checkpoint_ns:
            return f"checkpoint:{thread_id}:{checkpoint_ns}"
        return f"checkpoint:{thread_id}"
    
    def _serialize_checkpoint(self, checkpoint: Checkpoint) -> dict:
        """序列化检查点"""
        data = {
            "v": checkpoint.get("v", 1),
            "id": checkpoint.get("id", ""),
            "ts": checkpoint.get("ts", datetime.now().isoformat()),
            "channel_values": self._serialize_values(checkpoint.get("channel_values", {})),
            "channel_versions": checkpoint.get("channel_versions", {}),
            "versions_seen": checkpoint.get("versions_seen", {}),
            "pending_sends": checkpoint.get("pending_sends", []),
        }
        
        # 检查是否需要压缩
        if self._enable_compression:
            json_str = json.dumps(data)
            if len(json_str) > COMPRESSION_THRESHOLD:
                compressed = self._compress_data(json_str)
                self._stats["compression_count"] += 1
                return {
                    "__compressed__": True,
                    "data": compressed.decode("latin-1")  # 二进制转字符串
                }
        
        return data
    
    def _deserialize_checkpoint(self, data: dict) -> Checkpoint:
        """反序列化检查点"""
        # 检查是否是压缩数据
        if data.get("__compressed__"):
            json_str = self._decompress_data(data["data"].encode("latin-1"))
            data = json.loads(json_str)
        
        return Checkpoint(
            v=data.get("v", 1),
            id=data.get("id", ""),
            ts=data.get("ts", ""),
            channel_values=self._deserialize_values(data.get("channel_values", {})),
            channel_versions=data.get("channel_versions", {}),
            versions_seen=data.get("versions_seen", {}),
            pending_sends=data.get("pending_sends", []),
        )
    
    def _compress_data(self, data: str) -> bytes:
        """压缩数据"""
        return gzip.compress(data.encode("utf-8"))
    
    def _decompress_data(self, data: bytes) -> str:
        """解压数据"""
        return gzip.decompress(data).decode("utf-8")
    
    def _serialize_values(self, values: dict) -> dict:
        """序列化通道值"""
        result = {}
        for key, value in values.items():
            try:
                # 尝试 JSON 序列化
                json.dumps(value)
                result[key] = value
            except (TypeError, ValueError):
                # 如果无法序列化，转为字符串
                result[key] = str(value)
        return result
    
    def _deserialize_values(self, values: dict) -> dict:
        """反序列化通道值"""
        return values  # 直接返回，值已经是可用格式
    
    def get_tuple(self, config: dict) -> Optional[CheckpointTuple]:
        """
        获取检查点元组
        
        Args:
            config: 配置字典，包含 configurable.thread_id
        
        Returns:
            检查点元组或 None
        """
        start_time = time.time()
        self._stats["get_count"] += 1
        
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id")
        
        key = self._make_key(thread_id, checkpoint_ns)
        
        # 1. 先检查缓存（带锁）
        with self._lock:
            if key in self._cache and self._cache[key]:
                checkpoints = self._cache[key]
                if checkpoint_id:
                    for cp in checkpoints:
                        if cp.checkpoint.get("id") == checkpoint_id:
                            self._stats["cache_hits"] += 1
                            self._stats["total_get_time"] += time.time() - start_time
                            return cp
                else:
                    # 如果没有指定 ID，返回最新的
                    self._stats["cache_hits"] += 1
                    self._stats["total_get_time"] += time.time() - start_time
                    return checkpoints[-1]
        
        self._stats["cache_misses"] += 1
        
        # 2. 从记忆系统获取
        try:
            memory = self._get_memory()
            
            async def get_checkpoint_item():
                if checkpoint_id:
                    # 精确查找
                    item_id = f"{key}:{checkpoint_id}"
                    item = await memory.episodic.get(item_id)
                    return [item] if item else []
                else:
                    # 搜索最新的 (使用过滤器)
                    # 注意: EpisodicMemory.search 默认按相关性排序，我们需要按时间排序
                    # 这里取较多数量以确保能找到最新的
                    items = await memory.episodic.search(
                        query="", 
                        filters={
                            "thread_id": thread_id, 
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_type": "langgraph"
                        }, 
                        k=20
                    )
                    return items
            
            items = self._run_async_with_timeout(get_checkpoint_item())
            
            if items:
                # 转换为检查点元组列表
                checkpoints = []
                for item in items:
                    if isinstance(item, MemoryItem):
                        data = item.content
                    else:
                        data = item
                    
                    # 检查数据格式（包括压缩数据）
                    if isinstance(data, dict) and ("channel_values" in data or data.get("__compressed__")):
                        try:
                            checkpoint = self._deserialize_checkpoint(data)
                            metadata = CheckpointMetadata(
                                source=data.get("metadata", {}).get("source", "input"),
                                step=data.get("metadata", {}).get("step", 0),
                                writes=data.get("metadata", {}).get("writes"),
                            )
                            
                            checkpoints.append(CheckpointTuple(
                                config={
                                    "configurable": {
                                        "thread_id": thread_id,
                                        "checkpoint_ns": checkpoint_ns,
                                        "checkpoint_id": checkpoint.get("id"),
                                    }
                                },
                                checkpoint=checkpoint,
                                metadata=metadata,
                                parent_config={
                                    "configurable": {
                                        "thread_id": thread_id,
                                        "checkpoint_ns": checkpoint_ns,
                                        "checkpoint_id": data.get("parent_config"),
                                    }
                                } if data.get("parent_config") else None,
                            ))
                        except Exception as e:
                            logger.warning("Failed to deserialize checkpoint data: %s", e)
                            continue
                
                # 按时间戳排序 (ts 字符串比较通常可行，ISO格式)
                checkpoints.sort(key=lambda cp: cp.checkpoint.get("ts", ""), reverse=False)
                
                if checkpoints:
                    # 更新缓存
                    with self._lock:
                        # 合并缓存逻辑：保留现有的，添加新的，去重并排序
                        existing = self._cache.get(key, [])
                        existing_ids = {cp.checkpoint["id"] for cp in existing}
                        
                        for cp in checkpoints:
                            if cp.checkpoint["id"] not in existing_ids:
                                existing.append(cp)
                        
                        # 重新排序并截断
                        existing.sort(key=lambda cp: cp.checkpoint.get("ts", ""))
                        if len(existing) > self._cache_max_size:
                            existing = existing[-self._cache_max_size:]
                        
                        self._cache[key] = existing
                    
                    # 返回结果
                    if checkpoint_id:
                        for cp in checkpoints:
                            if cp.checkpoint.get("id") == checkpoint_id:
                                self._stats["total_get_time"] += time.time() - start_time
                                return cp
                    else:
                        self._stats["total_get_time"] += time.time() - start_time
                        return checkpoints[-1] # 返回最新的
            
            self._stats["total_get_time"] += time.time() - start_time
            return None
            
        except asyncio.TimeoutError:
            logger.error("Get checkpoint timeout for thread: %s", thread_id)
            self._stats["errors"] += 1
            return None
        except Exception as e:
            logger.warning("Failed to get checkpoint: %s", e)
            self._stats["errors"] += 1
            return None
    
    def _run_async_with_timeout(self, coro):
        """带超时的异步执行"""
        async def with_timeout():
            return await asyncio.wait_for(coro, timeout=self._operation_timeout)
        
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(asyncio.run, with_timeout())
                    return future.result(timeout=self._operation_timeout + 5)
            else:
                return loop.run_until_complete(with_timeout())
        except RuntimeError:
            return asyncio.run(with_timeout())
    
    def list(
        self,
        config: Optional[dict],
        *,
        filter: Optional[dict] = None,  # pylint: disable=redefined-builtin
        before: Optional[dict] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """
        列出检查点
        
        Args:
            config: 配置字典
            filter: 过滤条件
            before: 在此之前的检查点
            limit: 数量限制
        
        Yields:
            检查点元组
        """
        if config is None:
            return
        
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        key = self._make_key(thread_id, checkpoint_ns)
        
        # 1. 尝试从缓存获取
        cached_checkpoints = []
        with self._lock:
            if key in self._cache:
                cached_checkpoints = list(self._cache[key])
        
        # 2. 从记忆系统获取 (如果缓存为空或需要更多)
        # 注意: 这里的逻辑是如果缓存有数据，优先用缓存。
        # 但如果缓存不完整 (例如 limit 很大)，可能需要从存储获取。
        # 简单起见，我们总是从存储获取最新的一批，然后与缓存合并。
        
        try:
            memory = self._get_memory()
            
            async def list_checkpoints():
                # 1. 尝试使用 get_task_records 获取按时间排序的检查点 (新方式)
                # 这利用了 EpisodicMemory 的 task_records 机制，它按插入顺序保存
                thread_task_id = f"thread_checkpoints:{thread_id}:{checkpoint_ns}"
                items = await memory.episodic.get_task_records(
                    thread_task_id, 
                    limit=limit * 2 if limit else 100
                )
                
                # 2. 如果没有找到记录（可能是旧数据或未迁移），回退到 search (旧方式)
                if not items:
                    items = await memory.episodic.search(
                        query="",
                        filters={
                            "thread_id": thread_id,
                            "checkpoint_ns": checkpoint_ns,
                            "checkpoint_type": "langgraph"
                        },
                        k=limit * 2 if limit else 50 # 获取足够多的数据以便过滤
                    )
                return items
            
            items = self._run_async_with_timeout(list_checkpoints())
            
            stored_checkpoints = []
            if items:
                for item in items:
                    if isinstance(item, MemoryItem):
                        data = item.content
                    else:
                        data = item
                    
                    if isinstance(data, dict) and ("channel_values" in data or data.get("__compressed__")):
                        try:
                            checkpoint = self._deserialize_checkpoint(data)
                            metadata = CheckpointMetadata(
                                source=data.get("metadata", {}).get("source", "input"),
                                step=data.get("metadata", {}).get("step", 0),
                                writes=data.get("metadata", {}).get("writes"),
                            )
                            
                            stored_checkpoints.append(CheckpointTuple(
                                config={
                                    "configurable": {
                                        "thread_id": thread_id,
                                        "checkpoint_ns": checkpoint_ns,
                                        "checkpoint_id": checkpoint.get("id"),
                                    }
                                },
                                checkpoint=checkpoint,
                                metadata=metadata,
                                parent_config={
                                    "configurable": {
                                        "thread_id": thread_id,
                                        "checkpoint_ns": checkpoint_ns,
                                        "checkpoint_id": data.get("parent_config"),
                                    }
                                } if data.get("parent_config") else None,
                            ))
                        except Exception as e:
                            logger.warning("Failed to deserialize checkpoint during list: %s", e)
            
            # 合并缓存和存储的检查点
            all_checkpoints = cached_checkpoints + stored_checkpoints
            
            # 去重 (基于 id)
            seen_ids = set()
            unique_checkpoints = []
            for cp in all_checkpoints:
                if cp.checkpoint["id"] not in seen_ids:
                    unique_checkpoints.append(cp)
                    seen_ids.add(cp.checkpoint["id"])
            
            # 排序 (按时间戳倒序，最新的在前，方便 before 过滤)
            # 注意: LangGraph 通常期望 list 返回从新到旧? 
            # BaseCheckpointSaver.list 文档: "List checkpoints matching the config, sorted by timestamp descending."
            unique_checkpoints.sort(key=lambda cp: cp.checkpoint.get("ts", ""), reverse=True)
            
            # 应用 before 过滤
            if before:
                before_id = before.get("configurable", {}).get("checkpoint_id")
                if before_id:
                    filtered = []
                    found = False
                    for cp in unique_checkpoints:
                        if cp.checkpoint.get("id") == before_id:
                            found = True
                            continue # 跳过 before 自身
                        if found:
                            filtered.append(cp)
                    
                    # 如果没找到 before_id，可能意味着 before_id 比所有都新，或者不存在。
                    # 如果 before_id 应该在列表中间，那么我们只返回它之后的。
                    # 按照标准逻辑，我们应该只返回比 before_id 更旧的。
                    # 如果列表是倒序 (新 -> 旧)，一旦找到 before_id，后续的都是更旧的。
                    if found:
                        unique_checkpoints = filtered
                    else:
                        # 如果没找到 before_id，尝试获取该检查点以比较时间戳
                        try:
                            # 构造查询配置，确保包含当前的 thread_id 和 checkpoint_ns
                            query_config = {
                                "configurable": {
                                    "thread_id": thread_id,
                                    "checkpoint_ns": checkpoint_ns,
                                    "checkpoint_id": before_id
                                }
                            }
                            
                            # 尝试获取 before 对应的检查点
                            # 使用 get_tuple 可以利用缓存和存储查找
                            before_cp = self.get_tuple(query_config)
                            
                            if before_cp:
                                before_ts = before_cp.checkpoint.get("ts", "")
                                # 过滤出比 before_ts 小（更旧）的检查点
                                # 注意：unique_checkpoints 已经按 ts 倒序排列
                                unique_checkpoints = [
                                    cp for cp in unique_checkpoints 
                                    if cp.checkpoint.get("ts", "") < before_ts
                                ]
                            else:
                                # before_id 不存在或无法获取，保守起见返回空，或者记录警告
                                logger.warning(
                                    "Checkpoint ID %s specified in 'before' not found in storage.", 
                                    before_id
                                )
                                unique_checkpoints = []
                                
                        except Exception as e:
                            logger.error("Error retrieving before checkpoint: %s", e)
                            unique_checkpoints = []

            # 应用 filter 过滤
            if filter:
                filtered = []
                for cp in unique_checkpoints:
                    match = True
                    for k, v in filter.items():
                        # 检查 metadata
                        if cp.metadata and getattr(cp.metadata, k, None) != v:
                            match = False
                            break
                    if match:
                        filtered.append(cp)
                unique_checkpoints = filtered
            
            # 应用 limit
            if limit:
                unique_checkpoints = unique_checkpoints[:limit]
            
            for cp in unique_checkpoints:
                yield cp
                
        except Exception as e:
            logger.error("Error listing checkpoints: %s", e)
            # 出错时尝试仅返回缓存
            for cp in reversed(cached_checkpoints): # 缓存通常是正序存储的，list 需要倒序
                yield cp
    
    def put(
        self,
        config: dict,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> dict:
        """
        保存检查点
        
        Args:
            config: 配置字典
            checkpoint: 检查点
            metadata: 元数据
            new_versions: 新版本信息
        
        Returns:
            更新后的配置
        """
        start_time = time.time()
        self._stats["put_count"] += 1
        
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = checkpoint.get("id", "")
        
        key = self._make_key(thread_id, checkpoint_ns)
        
        # 序列化数据（可能包含压缩）
        data = self._serialize_checkpoint(checkpoint)
        
        # 添加元数据和版本信息（如果不是压缩数据）
        # 注意: 如果已压缩，这些信息应该已经在 _serialize_checkpoint 中包含或作为外部元数据处理
        # 这里我们假设 _serialize_checkpoint 只处理 checkpoint 本身
        if not data.get("__compressed__"):
            data["metadata"] = {
                "source": metadata.source if metadata else "input",
                "step": metadata.step if metadata else 0,
                "writes": metadata.writes if metadata else None,
            }
            data["parent_config"] = config.get("configurable", {}).get("checkpoint_id")
            data["new_versions"] = new_versions # 存储新版本信息
        
        # 存储到记忆系统
        try:
            memory = self._get_memory()
            
            # 使用 task_id 索引线程的检查点，以便按时间顺序检索
            thread_task_id = f"thread_checkpoints:{thread_id}:{checkpoint_ns}"
            
            item = MemoryItem(
                id=f"{key}:{checkpoint_id}",
                type=MemoryType.EPISODIC,
                content=data,
                metadata={
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                    "checkpoint_type": "langgraph",
                    "compressed": data.get("__compressed__", False),
                    "timestamp": datetime.now().isoformat(),
                    # 也可以在这里存储部分 new_versions 以便索引，但这取决于 MemorySystem 的能力
                },
                task_id=thread_task_id
            )
            
            async def store_checkpoint():
                # 使用 add_item 直接添加构建好的 MemoryItem
                if hasattr(memory.episodic, "add_item"):
                    await memory.episodic.add_item(item)
                else:
                    # 回退兼容
                    await memory.episodic.add(
                        content=data,
                        metadata=item.metadata,
                        task_id=thread_task_id
                    )
            
            self._run_async_with_timeout(store_checkpoint())
            
            if self._monitoring:
                # 记录存储指标（异步，不阻塞）
                try:
                    asyncio.create_task(
                        self._monitoring.metrics.counter_inc(
                            "checkpoint_put_total",
                            labels={"thread_id": thread_id}
                        )
                    )
                except RuntimeError:
                    pass  # 如果不在异步上下文中，忽略
            
        except asyncio.TimeoutError:
            logger.error("Store checkpoint timeout for thread: %s", thread_id)
            self._stats["errors"] += 1
        except Exception as e:
            logger.warning("Failed to store checkpoint: %s", e)
            self._stats["errors"] += 1
        
        # 更新缓存（带锁）
        checkpoint_tuple = CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": config.get("configurable", {}).get("checkpoint_id"),
                }
            },
        )
        
        with self._lock:
            if key not in self._cache:
                self._cache[key] = []
            self._cache[key].append(checkpoint_tuple)
            
            # 限制缓存大小
            if len(self._cache[key]) > self._cache_max_size:
                self._cache[key] = self._cache[key][-self._cache_max_size:]
        
        self._stats["total_put_time"] += time.time() - start_time
        
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        }
    
    def put_writes(
        self,
        config: dict,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """
        保存写入操作
        
        Args:
            config: 配置字典
            writes: 写入操作列表
            task_id: 任务ID
            task_path: 任务路径
        """
        thread_id = config.get("configurable", {}).get("thread_id", "default")
        checkpoint_ns = config.get("configurable", {}).get("checkpoint_ns", "")
        checkpoint_id = config.get("configurable", {}).get("checkpoint_id")
        
        if not checkpoint_id:
            logger.warning("put_writes: Missing checkpoint_id in config")
            return

        # key = self._make_key(thread_id, checkpoint_ns)  # Unused in put_writes
        
        logger.debug(
            "put_writes: thread_id=%s, checkpoint_id=%s, task_id=%s, writes_count=%d",
            thread_id, checkpoint_id, task_id, len(writes)
        )
        
        # 1. 序列化 writes (MemorySystem 一般能处理 dict/list，但为了安全这里转 list)
        safe_writes = []
        for channel, value in writes:
            safe_writes.append((channel, value))

        # 2. 存储到 MemorySystem
        try:
            memory = self._get_memory()
            
            # 使用特定的 ID 格式存储 writes
            item_id = f"writes:{thread_id}:{checkpoint_id}:{task_id}"
            
            data = {
                "writes": safe_writes,
                "task_id": task_id,
                "task_path": task_path,
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id
            }
            
            item = MemoryItem(
                id=item_id,
                type=MemoryType.EPISODIC,
                content=data,
                metadata={
                    "type": "checkpoint_writes",
                    "thread_id": thread_id,
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "timestamp": datetime.now().isoformat()
                },
                task_id=task_id
            )
            
            async def store_writes_item():
                if hasattr(memory.episodic, "add_item"):
                    await memory.episodic.add_item(item)
                else:
                    await memory.episodic.add(
                        content=data,
                        metadata=item.metadata,
                        task_id=task_id
                    )
            
            self._run_async_with_timeout(store_writes_item())
            
        except Exception as e:
            logger.error("Failed to store writes: %s", e)
            self._stats["errors"] += 1

        # 3. 更新缓存（如果存在对应的 checkpoint tuple）
        # 注意：这里我们仅记录日志，因为 writes 是作为独立项存储的
        # CheckpointTuple 更新比较复杂，且 writes 通常用于恢复 pending 状态
        logger.debug("Stored %d writes for task %s", len(safe_writes), task_id)

    # ========== 辅助方法 ==========
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        with self._lock:
            cache_size = sum(len(v) for v in self._cache.values())
            cache_threads = len(self._cache)
        
        return {
            **self._stats,
            "cache_size": cache_size,
            "cache_threads": cache_threads,
            "cache_max_size": self._cache_max_size,
            "compression_enabled": self._enable_compression,
            "operation_timeout": self._operation_timeout,
            "avg_get_time": (
                self._stats["total_get_time"] / self._stats["get_count"]
                if self._stats["get_count"] > 0 else 0
            ),
            "avg_put_time": (
                self._stats["total_put_time"] / self._stats["put_count"]
                if self._stats["put_count"] > 0 else 0
            ),
            "cache_hit_rate": (
                self._stats["cache_hits"] / (self._stats["cache_hits"] + self._stats["cache_misses"])
                if (self._stats["cache_hits"] + self._stats["cache_misses"]) > 0 else 0
            )
        }
    
    def clear_cache(self, thread_id: Optional[str] = None) -> int:
        """
        清除缓存
        
        Args:
            thread_id: 可选，指定线程ID，为 None 时清除所有
        
        Returns:
            清除的检查点数量
        """
        with self._lock:
            if thread_id:
                key = self._make_key(thread_id)
                if key in self._cache:
                    count = len(self._cache[key])
                    del self._cache[key]
                    logger.info("Cleared cache for thread: %s (%d checkpoints)", thread_id, count)
                    return count
                return 0
            else:
                count = sum(len(v) for v in self._cache.values())
                self._cache.clear()
                logger.info("Cleared all cache (%d checkpoints)", count)
                return count
    
    def get_thread_ids(self) -> List[str]:
        """获取所有已缓存的线程ID"""
        with self._lock:
            thread_ids = set()
            for key in self._cache.keys():
                # 解析 "checkpoint:thread_id:ns" 格式
                parts = key.split(":")
                if len(parts) >= 2:
                    thread_ids.add(parts[1])
            return list(thread_ids)
    
    def get_checkpoint_count(self, thread_id: str) -> int:
        """获取指定线程的检查点数量"""
        key = self._make_key(thread_id)
        with self._lock:
            return len(self._cache.get(key, []))
    
    def reset_statistics(self):
        """重置统计信息"""
        self._stats = {
            "get_count": 0,
            "put_count": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "compression_count": 0,
            "errors": 0,
            "total_get_time": 0.0,
            "total_put_time": 0.0
        }
        logger.info("Statistics reset")
    
    # ========== 异步方法实现（BaseCheckpointSaver 要求）==========
    
    async def aget_tuple(self, config: dict) -> Optional[CheckpointTuple]:
        """异步获取检查点元组"""
        return self.get_tuple(config)
    
    async def alist(
        self,
        config: Optional[dict],
        *,
        filter: Optional[dict] = None,  # pylint: disable=redefined-builtin
        before: Optional[dict] = None,
        limit: Optional[int] = None,
    ):
        """异步列出检查点"""
        for cp in self.list(config, filter=filter, before=before, limit=limit):
            yield cp
    
    async def aput(
        self,
        config: dict,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> dict:
        """异步保存检查点"""
        return self.put(config, checkpoint, metadata, new_versions)
    
    async def aput_writes(
        self,
        config: dict,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """异步保存写入操作"""
        self.put_writes(config, writes, task_id, task_path)
    
    def delete_thread(self, thread_id: str) -> None:
        """删除线程的所有检查点"""
        key = self._make_key(thread_id)
        with self._lock:
            if key in self._cache:
                del self._cache[key]
        logger.info("Deleted thread: %s", thread_id)
    
    async def adelete_thread(self, thread_id: str) -> None:
        """异步删除线程的所有检查点"""
        self.delete_thread(thread_id)


class WorkingMemoryStore:
    """
    LangGraph 跨线程记忆存储
    
    基于现有 WorkingMemory 实现，用于智能体间共享状态
    
    生产环境增强:
    - 监控集成
    - 超时控制
    - 缓存支持
    - TTL 支持
    """
    
    def __init__(
        self,
        memory_system: Optional[MemorySystem] = None,
        operation_timeout: float = 30.0,
        enable_local_cache: bool = True,
        cache_ttl: float = 300.0,  # 5分钟
        enable_monitoring: bool = True
    ):
        """
        初始化跨线程存储
        
        Args:
            memory_system: 记忆系统实例
            operation_timeout: 操作超时时间（秒）
            enable_local_cache: 是否启用本地缓存
            cache_ttl: 缓存TTL（秒）
            enable_monitoring: 是否启用监控
        """
        self._memory = memory_system
        self._operation_timeout = operation_timeout
        self._enable_cache = enable_local_cache
        self._cache_ttl = cache_ttl
        
        # 本地缓存 {full_key: (value, timestamp)}
        self._cache: Dict[str, Tuple[dict, float]] = {}
        self._cache_lock = threading.RLock()
        
        # 监控
        self._monitoring = None
        if enable_monitoring:
            self._monitoring = get_monitoring()
        
        # 统计
        self._stats = {
            "get_count": 0,
            "put_count": 0,
            "delete_count": 0,
            "search_count": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0
        }
    
    def _get_memory(self) -> MemorySystem:
        """获取记忆系统"""
        if self._memory is None:
            self._memory = MemorySystem()
        return self._memory
    
    def _is_cache_valid(self, timestamp: float) -> bool:
        """检查缓存是否有效"""
        return time.time() - timestamp < self._cache_ttl
    
    async def get(self, namespace: Tuple[str, ...], key: str) -> Optional[dict]:
        """
        获取存储项
        
        Args:
            namespace: 命名空间元组
            key: 键名
        
        Returns:
            存储的值或 None
        """
        start_time = time.time()
        self._stats["get_count"] += 1
        full_key = ":".join(namespace) + f":{key}"
        
        # 开启追踪
        span = None
        if self._monitoring:
            span = await self._monitoring.tracer.start_span(
                parent_span=None,
                operation_name="store_get",
                tags={"key": full_key, "namespace": str(namespace)}
            )
        
        try:
            # 先检查本地缓存
            if self._enable_cache:
                with self._cache_lock:
                    if full_key in self._cache:
                        value, timestamp = self._cache[full_key]
                        if self._is_cache_valid(timestamp):
                            self._stats["cache_hits"] += 1
                            if self._monitoring:
                                await self._monitoring.metrics.counter_inc(
                                    "store_cache_hits_total", 
                                    labels={"type": "working"}
                                )
                            if span: 
                                await self._monitoring.tracer.finish_span(span)
                            return value
                        else:
                            # 缓存过期，删除
                            del self._cache[full_key]
            
            self._stats["cache_misses"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc(
                    "store_cache_misses_total",
                    labels={"type": "working"}
                )
            
            memory = self._get_memory()
            
            item = await asyncio.wait_for(
                memory.working.get(full_key),
                timeout=self._operation_timeout
            )
            
            result = None
            if item:
                if isinstance(item, MemoryItem):
                    result = item.content
                else:
                    result = item
            
            # 更新本地缓存
            if result and self._enable_cache:
                with self._cache_lock:
                    self._cache[full_key] = (result, time.time())
            
            if span: 
                await self._monitoring.tracer.finish_span(span)
            return result
            
        except asyncio.TimeoutError:
            logger.error("Get from working memory timeout: %s", full_key)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "timeout", "operation": "get"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error="Timeout")
            return None
        except Exception as e:
            logger.warning("Failed to get from working memory: %s", e)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "exception", "operation": "get"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
            return None
        finally:
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "store_operation_duration_seconds",
                    time.time() - start_time,
                    labels={"operation": "get"}
                )
    
    async def put(
        self,
        namespace: Tuple[str, ...],
        key: str,
        value: dict
    ) -> None:
        """
        存储项
        
        Args:
            namespace: 命名空间元组
            key: 键名
            value: 要存储的值
        """
        start_time = time.time()
        self._stats["put_count"] += 1
        full_key = ":".join(namespace) + f":{key}"
        
        span = None
        if self._monitoring:
            span = await self._monitoring.tracer.start_span(
                parent_span=None,
                operation_name="store_put",
                tags={"key": full_key, "namespace": str(namespace)}
            )

        memory = self._get_memory()
        
        try:
            # 确保存储的是字典
            if not isinstance(value, dict):
                logger.warning("WorkingMemoryStore.put expected dict, got %s", type(value))
                if not isinstance(value, (str, int, float, bool, list)):
                    # 尝试转换为 dict 或者包装
                    value = {"value": value}
            
            # 使用 add_item 以确保 ID 为 full_key，从而支持 get(full_key)
            item = MemoryItem(
                id=full_key,
                type=MemoryType.WORKING,
                content=value,
                metadata={
                    "namespace": namespace,
                    "key": key,
                    "timestamp": datetime.now().isoformat()
                }
            )
            
            async def store_item():
                if hasattr(memory.working, "add_item"):
                    await memory.working.add_item(item)
                else:
                    # 回退兼容 (虽然会导致 get(full_key) 失败，但在过渡期可能需要)
                    logger.warning("WorkingMemory.add_item not found, using add (ID will be random)")
                    await memory.working.add(
                        content=value,
                        metadata=item.metadata
                    )

            await asyncio.wait_for(
                store_item(),
                timeout=self._operation_timeout
            )
            
            # 更新本地缓存
            if self._enable_cache:
                with self._cache_lock:
                    self._cache[full_key] = (value, time.time())
            
            if span: 
                await self._monitoring.tracer.finish_span(span)
            
        except asyncio.TimeoutError:
            logger.error("Put to working memory timeout: %s", full_key)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "timeout", "operation": "put"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error="Timeout")
        except Exception as e:
            logger.warning("Failed to put to working memory: %s", e)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "exception", "operation": "put"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
        finally:
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "store_operation_duration_seconds",
                    time.time() - start_time,
                    labels={"operation": "put"}
                )
    
    async def delete(self, namespace: Tuple[str, ...], key: str) -> bool:
        """
        删除存储项
        
        Args:
            namespace: 命名空间元组
            key: 键名
        
        Returns:
            是否删除成功
        """
        start_time = time.time()
        self._stats["delete_count"] += 1
        full_key = ":".join(namespace) + f":{key}"
        
        span = None
        if self._monitoring:
            span = await self._monitoring.tracer.start_span(
                parent_span=None,
                operation_name="store_delete",
                tags={"key": full_key, "namespace": str(namespace)}
            )

        memory = self._get_memory()
        
        try:
            await asyncio.wait_for(
                memory.working.remove(full_key),
                timeout=self._operation_timeout
            )
            
            # 从本地缓存删除
            if self._enable_cache:
                with self._cache_lock:
                    if full_key in self._cache:
                        del self._cache[full_key]
            
            if span: 
                await self._monitoring.tracer.finish_span(span)
            return True
            
        except asyncio.TimeoutError:
            logger.error("Delete from working memory timeout: %s", full_key)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "timeout", "operation": "delete"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error="Timeout")
            return False
        except Exception as e:
            logger.warning("Failed to delete from working memory: %s", e)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "exception", "operation": "delete"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
            return False
        finally:
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "store_operation_duration_seconds",
                    time.time() - start_time,
                    labels={"operation": "delete"}
                )
    
    async def search(
        self,
        namespace: Tuple[str, ...],
        query: str,
        limit: int = 10
    ) -> List[dict]:
        """
        搜索存储项
        
        使用语义记忆进行相似度搜索
        
        Args:
            namespace: 命名空间元组
            query: 搜索查询
            limit: 结果数量限制
        
        Returns:
            匹配的值列表
        """
        start_time = time.time()
        self._stats["search_count"] += 1
        
        span = None
        if self._monitoring:
            span = await self._monitoring.tracer.start_span(
                parent_span=None,
                operation_name="store_search",
                tags={"namespace": str(namespace), "query": query}
            )

        memory = self._get_memory()
        
        try:
            # 优先使用 WorkingMemory.search (文本匹配)
            # 如果不存在，尝试回退到 SemanticMemory.search (语义匹配，需同步)
            async def do_search():
                if hasattr(memory.working, "search"):
                    return await memory.working.search(query=query, limit=limit * 2)
                else:
                    return await memory.semantic.search(query=query, k=limit * 2)

            results = await asyncio.wait_for(
                do_search(),
                timeout=self._operation_timeout
            )
            
            # 过滤命名空间
            namespace_prefix = ":".join(namespace)
            filtered = []
            for item in results:
                item_content = None
                item_ns_str = ""
                
                if isinstance(item, MemoryItem):
                    item_content = item.content
                    item_ns = item.metadata.get("namespace", ())
                    if isinstance(item_ns, (list, tuple)):
                        item_ns_str = ":".join(str(x) for x in item_ns)
                    else:
                        item_ns_str = str(item_ns)
                elif isinstance(item, dict) and "metadata" in item:
                    # 处理字典形式的返回
                    item_content = item.get("content", item)
                    item_ns = item.get("metadata", {}).get("namespace", ())
                    if isinstance(item_ns, (list, tuple)):
                        item_ns_str = ":".join(str(x) for x in item_ns)
                    else:
                        item_ns_str = str(item_ns)

                if item_content and item_ns_str.startswith(namespace_prefix):
                    filtered.append(item_content)
            
            final_results = filtered[:limit]
            if span: 
                await self._monitoring.tracer.finish_span(span)
            return final_results
            
        except asyncio.TimeoutError:
            logger.error("Search working memory timeout")
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "timeout", "operation": "search"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error="Timeout")
            return []
        except Exception as e:
            logger.warning("Failed to search working memory: %s", e)
            self._stats["errors"] += 1
            if self._monitoring:
                await self._monitoring.metrics.counter_inc("store_errors_total", labels={"type": "exception", "operation": "search"})
            if span: 
                await self._monitoring.tracer.finish_span(span, status="error", error=str(e))
            return []
        finally:
            if self._monitoring:
                await self._monitoring.metrics.histogram_observe(
                    "store_operation_duration_seconds",
                    time.time() - start_time,
                    labels={"operation": "search"}
                )
    
    # ========== 辅助方法 ==========
    
    def get_statistics(self) -> dict:
        """获取统计信息"""
        with self._cache_lock:
            cache_size = len(self._cache)
        
        return {
            **self._stats,
            "cache_size": cache_size,
            "cache_ttl": self._cache_ttl,
            "cache_enabled": self._enable_cache,
            "operation_timeout": self._operation_timeout
        }
    
    def clear_cache(self) -> int:
        """清除本地缓存"""
        with self._cache_lock:
            count = len(self._cache)
            self._cache.clear()
        logger.info("Cleared working memory cache (%d items)", count)
        return count
    
    def cleanup_expired_cache(self) -> int:
        """清理过期缓存"""
        with self._cache_lock:
            expired_keys = [
                k for k, (_, ts) in self._cache.items()
                if not self._is_cache_valid(ts)
            ]
            for k in expired_keys:
                del self._cache[k]
        
        if expired_keys:
            logger.debug("Cleaned up %d expired cache items", len(expired_keys))
        return len(expired_keys)
    
    def reset_statistics(self):
        """重置统计信息"""
        self._stats = {
            "get_count": 0,
            "put_count": 0,
            "delete_count": 0,
            "search_count": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0
        }
    
    async def batch_get(
        self,
        namespace: Tuple[str, ...],
        keys: List[str]
    ) -> Dict[str, Optional[dict]]:
        """
        批量获取多个键
        
        Args:
            namespace: 命名空间元组
            keys: 键列表
        
        Returns:
            {key: value} 字典
        """
        results = {}
        tasks = [self.get(namespace, key) for key in keys]
        values = await asyncio.gather(*tasks, return_exceptions=True)
        
        for key, value in zip(keys, values):
            if isinstance(value, Exception):
                results[key] = None
            else:
                results[key] = value
        
        return results
    
    async def batch_put(
        self,
        namespace: Tuple[str, ...],
        items: Dict[str, dict]
    ) -> int:
        """
        批量存储多个键值对
        
        Args:
            namespace: 命名空间元组
            items: {key: value} 字典
        
        Returns:
            成功存储的数量
        """
        tasks = [self.put(namespace, key, value) for key, value in items.items()]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        success = sum(1 for r in results if not isinstance(r, Exception))
        return success


# ========== 便捷函数 ==========

def create_memory_checkpointer(
    memory_system: Optional[MemorySystem] = None,
    cache_max_size: int = 100,
    enable_compression: bool = True,
    operation_timeout: float = 30.0,
    enable_monitoring: bool = True,
    **kwargs
) -> MemorySystemCheckpointer:
    """
    创建基于记忆系统的检查点存储器
    
    Args:
        memory_system: 记忆系统实例
        cache_max_size: 每个线程的最大缓存检查点数 (默认: 100)
        enable_compression: 是否启用压缩 (默认: True)
        operation_timeout: 操作超时时间（秒） (默认: 30.0)
        enable_monitoring: 是否启用监控 (默认: True)
        **kwargs: 其他配置参数
    
    Returns:
        MemorySystemCheckpointer 实例
    """
    # 1. 自动发现 MemorySystem
    if memory_system is None:
        try:
            from common.runtime import get_runtime
            runtime = get_runtime()
            if runtime and hasattr(runtime, "memory"):
                memory_system = runtime.memory
        except (ImportError, AttributeError):
            pass
            
    if memory_system is None:
        logger.info("create_memory_checkpointer: Creating new MemorySystem instance")
        memory_system = MemorySystem()
        
    # 2. 准备配置 (优先使用 kwargs，然后是 ConfigManager，最后是函数参数默认值)
    # 注意: 函数参数已经提供了默认值，所以这里主要处理 ConfigManager 的覆盖
    
    # 实际使用的配置字典
    final_config = {
        "cache_max_size": cache_max_size,
        "enable_compression": enable_compression,
        "operation_timeout": operation_timeout,
        "enable_monitoring": enable_monitoring
    }
    
    # 尝试从 ConfigManager 加载配置以覆盖默认值 (如果 kwargs 中没有指定)
    # 只有当调用者使用默认值时 (即没有在 kwargs 中显式传递)，我们才查看配置管理器
    # 但由于 Python 函数参数的特性，我们很难区分"用户传递了默认值"和"使用了默认值"。
    # 所以这里的逻辑是: ConfigManager 的配置优先级高于函数默认值，但低于 kwargs。
    # 为了简化，我们假设函数参数主要用于代码硬编码，ConfigManager 用于外部配置。
    # 如果 kwargs 存在，它应该覆盖一切。
    
    try:
        from common.runtime import get_runtime
        runtime = get_runtime()
        if runtime and hasattr(runtime, "config"):
            config_manager = runtime.config
            
            # 只有当参数未在 kwargs 中提供时，才从 config 加载
            if "cache_max_size" not in kwargs:
                final_config["cache_max_size"] = config_manager.get_sync(
                    "checkpointer.cache_max_size", final_config["cache_max_size"]
                )
            if "enable_compression" not in kwargs:
                final_config["enable_compression"] = config_manager.get_sync(
                    "checkpointer.enable_compression", final_config["enable_compression"]
                )
            if "operation_timeout" not in kwargs:
                final_config["operation_timeout"] = config_manager.get_sync(
                    "checkpointer.operation_timeout", final_config["operation_timeout"]
                )
            if "enable_monitoring" not in kwargs:
                final_config["enable_monitoring"] = config_manager.get_sync(
                    "checkpointer.enable_monitoring", final_config["enable_monitoring"]
                )
    except (ImportError, AttributeError, Exception) as e:
        logger.debug("create_memory_checkpointer: Failed to load config from manager: %s", e)

    # 3. 应用 kwargs (覆盖之前的配置)
    final_config.update(kwargs)
    
    # 4. 类型转换与验证
    try:
        final_config["cache_max_size"] = int(final_config["cache_max_size"])
        final_config["operation_timeout"] = float(final_config["operation_timeout"])
        
        for bool_key in ["enable_compression", "enable_monitoring"]:
            val = final_config[bool_key]
            if isinstance(val, str):
                final_config[bool_key] = val.lower() in ("true", "1", "yes", "on")
            else:
                final_config[bool_key] = bool(val)
                
    except (ValueError, TypeError) as e:
        logger.error("create_memory_checkpointer: Config type error: %s. Reverting to safe defaults.", e)
        # 回退到函数参数默认值
        final_config = {
            "cache_max_size": cache_max_size,
            "enable_compression": enable_compression,
            "operation_timeout": operation_timeout,
            "enable_monitoring": enable_monitoring
        }

    return MemorySystemCheckpointer(
        memory_system=memory_system,
        **final_config
    )


def create_working_memory_store(
    memory_system: Optional[MemorySystem] = None,
    operation_timeout: float = 30.0,
    enable_local_cache: bool = True,
    cache_ttl: float = 300.0,
    enable_monitoring: bool = True,
    **kwargs
) -> WorkingMemoryStore:
    """
    创建跨线程工作记忆存储
    
    Args:
        memory_system: 记忆系统实例
        operation_timeout: 操作超时时间（秒）
        enable_local_cache: 是否启用本地缓存
        cache_ttl: 缓存TTL（秒）
        enable_monitoring: 是否启用监控
        **kwargs: 其他配置参数
    
    Returns:
        WorkingMemoryStore 实例
    """
    # 1. 自动发现 MemorySystem
    if memory_system is None:
        try:
            from common.runtime import get_runtime
            runtime = get_runtime()
            if runtime and hasattr(runtime, "memory"):
                memory_system = runtime.memory
        except (ImportError, AttributeError):
            pass
            
    if memory_system is None:
        logger.info("create_working_memory_store: Creating new MemorySystem instance")
        memory_system = MemorySystem()

    # 2. 准备配置
    final_config = {
        "operation_timeout": operation_timeout,
        "enable_local_cache": enable_local_cache,
        "cache_ttl": cache_ttl,
        "enable_monitoring": enable_monitoring
    }
    
    # 3. 从 ConfigManager 加载配置
    try:
        from common.runtime import get_runtime
        runtime = get_runtime()
        if runtime and hasattr(runtime, "config"):
            config_manager = runtime.config
            
            if "operation_timeout" not in kwargs:
                final_config["operation_timeout"] = config_manager.get_sync(
                    "working_memory.operation_timeout", final_config["operation_timeout"]
                )
            if "enable_local_cache" not in kwargs:
                final_config["enable_local_cache"] = config_manager.get_sync(
                    "working_memory.enable_local_cache", final_config["enable_local_cache"]
                )
            if "cache_ttl" not in kwargs:
                final_config["cache_ttl"] = config_manager.get_sync(
                    "working_memory.cache_ttl", final_config["cache_ttl"]
                )
            if "enable_monitoring" not in kwargs:
                final_config["enable_monitoring"] = config_manager.get_sync(
                    "working_memory.enable_monitoring", final_config["enable_monitoring"]
                )
    except (ImportError, AttributeError, Exception) as e:
        logger.debug("create_working_memory_store: Failed to load config from manager: %s", e)

    # 4. 应用 kwargs
    final_config.update(kwargs)
    
    # 5. 类型转换与验证
    try:
        final_config["operation_timeout"] = float(final_config["operation_timeout"])
        final_config["cache_ttl"] = float(final_config["cache_ttl"])
        
        for bool_key in ["enable_local_cache", "enable_monitoring"]:
            val = final_config[bool_key]
            if isinstance(val, str):
                final_config[bool_key] = val.lower() in ("true", "1", "yes", "on")
            else:
                final_config[bool_key] = bool(val)
                
    except (ValueError, TypeError) as e:
        logger.error("create_working_memory_store: Config type error: %s. Reverting to safe defaults.", e)
        final_config = {
            "operation_timeout": operation_timeout,
            "enable_local_cache": enable_local_cache,
            "cache_ttl": cache_ttl,
            "enable_monitoring": enable_monitoring
        }

    return WorkingMemoryStore(
        memory_system=memory_system,
        **final_config
    )


def create_simple_checkpointer() -> MemorySaver:
    """
    创建简单的内存检查点存储器
    
    用于开发和测试环境，或者不需要持久化的场景。
    
    Returns:
        MemorySaver 实例
    """
    logger.info("create_simple_checkpointer: Creating in-memory MemorySaver (NOT persistent)")
    return MemorySaver()


def create_production_checkpointer(
    memory_system: Optional[MemorySystem] = None,
    **kwargs
) -> MemorySystemCheckpointer:
    """
    创建生产环境检查点存储器
    
    使用推荐的生产环境配置（启用压缩、监控、大缓存），并支持从 ConfigManager 加载配置。
    配置优先级: kwargs > ConfigManager > 默认值
    
    默认配置：
    - cache_max_size: 200
    - enable_compression: True
    - operation_timeout: 60.0
    - enable_monitoring: True
    
    Args:
        memory_system: 记忆系统实例
        **kwargs: 覆盖配置的参数 (e.g. cache_max_size=500)
    
    Returns:
        配置好的 MemorySystemCheckpointer 实例
    """
    # 1. 自动发现 MemorySystem
    if memory_system is None:
        try:
            from common.runtime import get_runtime
            runtime = get_runtime()
            if runtime and hasattr(runtime, "memory"):
                memory_system = runtime.memory
        except (ImportError, AttributeError):
            pass
            
    if memory_system is None:
        logger.info("create_production_checkpointer: Creating new MemorySystem instance")
        memory_system = MemorySystem()

    # 2. 准备默认配置
    final_config = {
        "cache_max_size": 200,
        "enable_compression": True,
        "operation_timeout": 60.0,
        "enable_monitoring": True
    }
    
    # 3. 尝试从 ConfigManager 加载配置 (只覆盖未在 kwargs 中指定的)
    try:
        from common.runtime import get_runtime
        runtime = get_runtime()
        if runtime and hasattr(runtime, "config"):
            config_manager = runtime.config
            
            if "cache_max_size" not in kwargs:
                final_config["cache_max_size"] = config_manager.get_sync(
                    "checkpointer.cache_max_size", final_config["cache_max_size"]
                )
            if "enable_compression" not in kwargs:
                final_config["enable_compression"] = config_manager.get_sync(
                    "checkpointer.enable_compression", final_config["enable_compression"]
                )
            if "operation_timeout" not in kwargs:
                final_config["operation_timeout"] = config_manager.get_sync(
                    "checkpointer.operation_timeout", final_config["operation_timeout"]
                )
            if "enable_monitoring" not in kwargs:
                final_config["enable_monitoring"] = config_manager.get_sync(
                    "checkpointer.enable_monitoring", final_config["enable_monitoring"]
                )
    except (ImportError, AttributeError, Exception) as e:
        logger.debug("create_production_checkpointer: Failed to load config from manager: %s", e)
    
    # 4. 使用 kwargs 覆盖 (优先级最高)
    final_config.update(kwargs)
    
    # 5. 过滤有效参数 (防止传入不支持的参数导致 TypeError)
    valid_keys = {"cache_max_size", "enable_compression", "operation_timeout", "enable_monitoring"}
    filtered_config = {k: v for k, v in final_config.items() if k in valid_keys}
    
    # 记录被忽略的参数
    unused_keys = set(kwargs.keys()) - valid_keys
    if unused_keys:
        logger.warning("create_production_checkpointer: Ignoring unsupported arguments: %s", unused_keys)

    # 6. 类型转换 (确保类型安全)
    try:
        if "cache_max_size" in filtered_config:
            filtered_config["cache_max_size"] = int(filtered_config["cache_max_size"])
        if "operation_timeout" in filtered_config:
            filtered_config["operation_timeout"] = float(filtered_config["operation_timeout"])
        
        # 处理布尔值
        for bool_key in ["enable_compression", "enable_monitoring"]:
            if bool_key in filtered_config:
                val = filtered_config[bool_key]
                if isinstance(val, str):
                    filtered_config[bool_key] = val.lower() in ("true", "1", "yes", "on")
                else:
                    filtered_config[bool_key] = bool(val)
                    
    except (ValueError, TypeError) as e:
        logger.error("create_production_checkpointer: Configuration type error: %s. Using safe defaults.", e)
        # 发生错误时回退到硬编码默认值
        filtered_config = {
            "cache_max_size": 200,
            "enable_compression": True,
            "operation_timeout": 60.0,
            "enable_monitoring": True
        }

    logger.info("create_production_checkpointer: Creating MemorySystemCheckpointer with config: %s", filtered_config)
    return MemorySystemCheckpointer(
        memory_system=memory_system,
        **filtered_config
    )
