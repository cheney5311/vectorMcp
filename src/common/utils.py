"""
通用工具函数

提供跨模块共享的工具函数。
本模块不应依赖项目内其他业务模块，以避免循环引用。
"""

import asyncio
import base64
import functools
import hashlib
import hmac
import json
import logging
import os
import random
import re
import secrets
import string
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import (
    Any, Awaitable, Callable, Dict, Generic, List, 
    Optional, Set, Tuple, Type, TypeVar, Union
)

logger = logging.getLogger(__name__)

T = TypeVar('T')
R = TypeVar('R')


# ========== ID 生成 ==========

# 简单的类 Snowflake ID 生成器状态
_id_sequence = 0
_id_last_timestamp = 0
_id_lock = threading.Lock()


def generate_id(prefix: str = "", length: int = 12) -> str:
    """
    生成唯一ID
    
    Args:
        prefix: ID 前缀
        length: UUID 部分长度 (8-32)
    
    Returns:
        格式: [prefix-]<uuid_hex>
    """
    length = max(8, min(32, length))
    uid = uuid.uuid4().hex[:length]
    if prefix:
        return f"{prefix}-{uid}"
    return uid


def generate_short_id(length: int = 8) -> str:
    """
    生成短 ID（URL 安全）
    
    Args:
        length: ID 长度
    
    Returns:
        URL 安全的短 ID
    """
    alphabet = string.ascii_letters + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))


def generate_sequential_id(prefix: str = "") -> str:
    """
    生成顺序 ID（类 Snowflake，保证时间有序）
    
    格式: [prefix-]<timestamp_hex>-<sequence_hex>-<random_hex>
    
    Args:
        prefix: ID 前缀
    
    Returns:
        时间有序的唯一 ID
    """
    global _id_sequence, _id_last_timestamp
    
    with _id_lock:
        timestamp = int(time.time() * 1000)  # 毫秒
        
        if timestamp == _id_last_timestamp:
            _id_sequence = (_id_sequence + 1) & 0xFFF  # 12 位序列号
        else:
            _id_sequence = 0
            _id_last_timestamp = timestamp
        
        # 时间戳(44位) + 序列号(12位) + 随机数(8位)
        uid = f"{timestamp:011x}-{_id_sequence:03x}-{random.randint(0, 255):02x}"
    
    if prefix:
        return f"{prefix}-{uid}"
    return uid


def generate_trace_id() -> str:
    """生成追踪ID（时间有序）"""
    return generate_sequential_id("trace")


def generate_request_id() -> str:
    """生成请求ID"""
    return generate_sequential_id("req")


def generate_task_id() -> str:
    """生成任务ID"""
    return generate_sequential_id("task")


def generate_session_id() -> str:
    """生成会话ID"""
    return generate_id("sess", 16)


def generate_token(length: int = 32) -> str:
    """
    生成安全令牌
    
    Args:
        length: 令牌长度（字节数，输出为 hex 格式，长度翻倍）
    
    Returns:
        加密安全的随机令牌
    """
    return secrets.token_hex(length)


# ========== 哈希 ==========

HASH_ALGORITHMS = {"md5", "sha1", "sha256", "sha512", "blake2b", "blake2s"}


def hash_string(s: str, algorithm: str = "sha256") -> str:
    """
    计算字符串哈希
    
    Args:
        s: 输入字符串
        algorithm: 哈希算法 (md5, sha1, sha256, sha512, blake2b, blake2s)
    
    Returns:
        哈希值（十六进制）
    """
    if algorithm not in HASH_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}. Supported: {HASH_ALGORITHMS}")
    
    data = s.encode('utf-8')
    h = hashlib.new(algorithm)
    h.update(data)
    return h.hexdigest()


def hash_bytes(data: bytes, algorithm: str = "sha256") -> str:
    """计算字节数据哈希"""
    if algorithm not in HASH_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    
    h = hashlib.new(algorithm)
    h.update(data)
    return h.hexdigest()


def hash_dict(d: dict, algorithm: str = "sha256") -> str:
    """
    计算字典哈希（用于缓存键）
    
    Args:
        d: 输入字典
        algorithm: 哈希算法
    
    Returns:
        哈希值
    """
    s = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str)
    return hash_string(s, algorithm)


def hmac_sign(message: str, secret: str, algorithm: str = "sha256") -> str:
    """
    HMAC 签名
    
    Args:
        message: 消息
        secret: 密钥
        algorithm: 哈希算法
    
    Returns:
        HMAC 签名（十六进制）
    """
    return hmac.new(
        secret.encode('utf-8'),
        message.encode('utf-8'),
        algorithm
    ).hexdigest()


def hmac_verify(message: str, signature: str, secret: str, algorithm: str = "sha256") -> bool:
    """
    验证 HMAC 签名
    
    Args:
        message: 消息
        signature: 签名
        secret: 密钥
        algorithm: 哈希算法
    
    Returns:
        是否验证通过
    """
    expected = hmac_sign(message, secret, algorithm)
    return hmac.compare_digest(expected, signature)


def base64_encode(data: Union[str, bytes]) -> str:
    """Base64 编码"""
    if isinstance(data, str):
        data = data.encode('utf-8')
    return base64.b64encode(data).decode('utf-8')


def base64_decode(data: str) -> bytes:
    """Base64 解码"""
    return base64.b64decode(data)


def base64_url_encode(data: Union[str, bytes]) -> str:
    """URL 安全的 Base64 编码"""
    if isinstance(data, str):
        data = data.encode('utf-8')
    return base64.urlsafe_b64encode(data).decode('utf-8').rstrip('=')


def base64_url_decode(data: str) -> bytes:
    """URL 安全的 Base64 解码"""
    # 补齐 padding
    padding = 4 - len(data) % 4
    if padding != 4:
        data += '=' * padding
    return base64.urlsafe_b64decode(data)


# ========== 时间 ==========

# 常用时间格式
ISO_FORMAT = "%Y-%m-%dT%H:%M:%S"
ISO_FORMAT_MS = "%Y-%m-%dT%H:%M:%S.%f"
DATE_FORMAT = "%Y-%m-%d"
TIME_FORMAT = "%H:%M:%S"
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def now_iso() -> str:
    """获取当前时间 ISO 格式（带时区）"""
    return datetime.now(timezone.utc).isoformat()


def now_local_iso() -> str:
    """获取当前本地时间 ISO 格式"""
    return datetime.now().isoformat()


def now_timestamp() -> float:
    """获取当前时间戳（秒）"""
    return time.time()


def now_timestamp_ms() -> int:
    """获取当前时间戳（毫秒）"""
    return int(time.time() * 1000)


def now_datetime() -> datetime:
    """获取当前 datetime 对象"""
    return datetime.now()


def now_utc() -> datetime:
    """获取当前 UTC datetime 对象"""
    return datetime.now(timezone.utc)


def timestamp_to_datetime(ts: float, tz: Optional[timezone] = None) -> datetime:
    """时间戳转 datetime"""
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    if tz:
        dt = dt.astimezone(tz)
    return dt


def datetime_to_timestamp(dt: datetime) -> float:
    """datetime 转时间戳"""
    return dt.timestamp()


def parse_datetime(s: str, fmt: Optional[str] = None) -> Optional[datetime]:
    """
    解析日期时间字符串
    
    Args:
        s: 日期时间字符串
        fmt: 格式（None 则自动检测）
    
    Returns:
        datetime 对象，解析失败返回 None
    """
    if fmt:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            return None
    
    # 尝试多种格式
    formats = [
        ISO_FORMAT_MS,
        ISO_FORMAT,
        DATETIME_FORMAT,
        DATE_FORMAT,
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
    ]
    
    # 处理 ISO 格式的时区
    if 'T' in s:
        try:
            return datetime.fromisoformat(s.replace('Z', '+00:00'))
        except ValueError:
            pass
    
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    
    return None


def format_datetime(dt: datetime, fmt: str = DATETIME_FORMAT) -> str:
    """格式化 datetime"""
    return dt.strftime(fmt)


def format_duration(seconds: float, precision: int = 1) -> str:
    """
    格式化时间间隔
    
    Args:
        seconds: 秒数
        precision: 小数精度
    
    Returns:
        人类可读的时间间隔
    """
    if seconds < 0:
        return f"-{format_duration(-seconds, precision)}"
    
    if seconds < 0.001:
        return f"{seconds * 1000000:.0f}μs"
    elif seconds < 1:
        return f"{seconds * 1000:.{precision}f}ms"
    elif seconds < 60:
        return f"{seconds:.{precision}f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.{precision}f}s"
    elif seconds < 86400:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"
    else:
        days = int(seconds // 86400)
        hours = int((seconds % 86400) // 3600)
        return f"{days}d {hours}h"


def time_ago(dt: datetime) -> str:
    """
    计算相对时间（如 "5 分钟前"）
    
    Args:
        dt: datetime 对象
    
    Returns:
        相对时间描述
    """
    now = datetime.now(dt.tzinfo) if dt.tzinfo else datetime.now()
    delta = now - dt
    
    seconds = delta.total_seconds()
    
    if seconds < 0:
        return "刚刚"
    elif seconds < 60:
        return f"{int(seconds)} 秒前"
    elif seconds < 3600:
        return f"{int(seconds // 60)} 分钟前"
    elif seconds < 86400:
        return f"{int(seconds // 3600)} 小时前"
    elif seconds < 604800:
        return f"{int(seconds // 86400)} 天前"
    elif seconds < 2592000:
        return f"{int(seconds // 604800)} 周前"
    elif seconds < 31536000:
        return f"{int(seconds // 2592000)} 个月前"
    else:
        return f"{int(seconds // 31536000)} 年前"


def add_time(
    dt: Optional[datetime] = None,
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    seconds: int = 0
) -> datetime:
    """
    时间加法
    
    Args:
        dt: 基准时间（None 则使用当前时间）
        days, hours, minutes, seconds: 增加的时间
    
    Returns:
        计算后的 datetime
    """
    if dt is None:
        dt = datetime.now()
    return dt + timedelta(days=days, hours=hours, minutes=minutes, seconds=seconds)


def is_expired(
    created_at: Union[datetime, float, str],
    ttl_seconds: float
) -> bool:
    """
    检查是否已过期
    
    Args:
        created_at: 创建时间（datetime、时间戳或 ISO 字符串）
        ttl_seconds: 生存时间（秒）
    
    Returns:
        是否已过期
    """
    if isinstance(created_at, str):
        created_at = parse_datetime(created_at)
        if created_at is None:
            return True
    
    if isinstance(created_at, datetime):
        created_at = created_at.timestamp()
    
    return time.time() > created_at + ttl_seconds


# ========== 重试 ==========

@dataclass
class RetryConfig:
    """重试配置"""
    max_retries: int = 3
    delay: float = 1.0
    backoff: float = 2.0
    max_delay: float = 60.0
    jitter: bool = True  # 添加随机抖动
    exceptions: Tuple[Type[Exception], ...] = (Exception,)
    
    # 回调
    on_retry: Optional[Callable[[int, Exception, float], None]] = None
    should_retry: Optional[Callable[[Exception], bool]] = None


@dataclass
class RetryResult(Generic[T]):
    """重试结果"""
    success: bool
    result: Optional[T] = None
    exception: Optional[Exception] = None
    attempts: int = 0
    total_delay: float = 0.0


def calculate_delay(
    attempt: int,
    base_delay: float,
    backoff: float,
    max_delay: float,
    jitter: bool = True
) -> float:
    """
    计算重试延迟
    
    Args:
        attempt: 当前尝试次数（从 0 开始）
        base_delay: 基础延迟
        backoff: 退避倍数
        max_delay: 最大延迟
        jitter: 是否添加随机抖动
    
    Returns:
        延迟秒数
    """
    delay = min(base_delay * (backoff ** attempt), max_delay)
    
    if jitter:
        # 添加 ±25% 的随机抖动
        jitter_range = delay * 0.25
        delay = delay + random.uniform(-jitter_range, jitter_range)
    
    return max(0.0, delay)


async def retry_async(
    func: Callable[..., Union[T, Awaitable[T]]],
    config: Optional[RetryConfig] = None,
    max_retries: Optional[int] = None,
    delay: Optional[float] = None,
    backoff: Optional[float] = None,
    exceptions: Optional[Tuple[Type[Exception], ...]] = None
) -> T:
    """
    异步重试执行
    
    Args:
        func: 要重试的函数（无参数，返回结果或协程）
        config: 重试配置（优先使用）
        max_retries: 最大重试次数
        delay: 初始延迟
        backoff: 退避倍数
        exceptions: 要捕获的异常类型
    
    Returns:
        函数执行结果
    
    Raises:
        最后一次异常
    """
    # 构建配置
    if config is None:
        config = RetryConfig(
            max_retries=max_retries if max_retries is not None else 3,
            delay=delay if delay is not None else 1.0,
            backoff=backoff if backoff is not None else 2.0,
            exceptions=exceptions if exceptions is not None else (Exception,)
        )
    
    last_exception: Optional[Exception] = None
    total_delay = 0.0
    
    for attempt in range(config.max_retries + 1):
        try:
            result = func()
            if asyncio.iscoroutine(result):
                return await result
            return result  # type: ignore
        except Exception as e:
            # 检查是否是配置的异常类型
            if not isinstance(e, config.exceptions):
                raise
            last_exception = e
            
            # 检查是否应该重试
            if config.should_retry and not config.should_retry(e):
                raise
            
            if attempt < config.max_retries:
                current_delay = calculate_delay(
                    attempt,
                    config.delay,
                    config.backoff,
                    config.max_delay,
                    config.jitter
                )
                
                # 回调
                if config.on_retry:
                    try:
                        config.on_retry(attempt + 1, e, current_delay)
                    except Exception:
                        pass
                
                logger.warning(
                    "Retry %d/%d after error: %s, delay: %.2fs",
                    attempt + 1, config.max_retries, e, current_delay
                )
                
                await asyncio.sleep(current_delay)
                total_delay += current_delay
    
    if last_exception:
        raise last_exception
    raise RuntimeError("Retry failed with no exception")


async def retry_with_result(
    func: Callable[..., Union[T, Awaitable[T]]],
    config: Optional[RetryConfig] = None,
    **kwargs
) -> RetryResult[T]:
    """
    重试执行并返回详细结果（不抛出异常）
    
    Args:
        func: 要重试的函数
        config: 重试配置
        **kwargs: 传递给 retry_async 的参数
    
    Returns:
        RetryResult 包含成功/失败信息
    """
    if config is None:
        config = RetryConfig(**{k: v for k, v in kwargs.items() if v is not None})
    
    attempts = 0
    total_delay = 0.0
    
    for attempt in range(config.max_retries + 1):
        attempts = attempt + 1
        try:
            result = func()
            if asyncio.iscoroutine(result):
                result = await result
            return RetryResult(
                success=True,
                result=result,  # type: ignore
                attempts=attempts,
                total_delay=total_delay
            )
        except Exception as e:
            # 检查是否是配置的异常类型
            if not isinstance(e, config.exceptions):
                raise
            if attempt < config.max_retries:
                current_delay = calculate_delay(
                    attempt,
                    config.delay,
                    config.backoff,
                    config.max_delay,
                    config.jitter
                )
                await asyncio.sleep(current_delay)
                total_delay += current_delay
            else:
                return RetryResult(
                    success=False,
                    exception=e,
                    attempts=attempts,
                    total_delay=total_delay
                )
    
    return RetryResult(success=False, attempts=attempts, total_delay=total_delay)


def retry(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
    on_retry: Optional[Callable[[int, Exception, float], None]] = None
):
    """
    重试装饰器
    
    Args:
        max_retries: 最大重试次数
        delay: 初始延迟
        backoff: 退避倍数
        max_delay: 最大延迟
        jitter: 是否添加随机抖动
        exceptions: 要捕获的异常类型
        on_retry: 重试回调
    
    Usage:
        @retry(max_retries=3, delay=1.0)
        async def my_function():
            ...
    """
    config = RetryConfig(
        max_retries=max_retries,
        delay=delay,
        backoff=backoff,
        max_delay=max_delay,
        jitter=jitter,
        exceptions=exceptions,
        on_retry=on_retry
    )
    
    def decorator(func: Callable[..., T]) -> Callable[..., Awaitable[T]]:
        @functools.wraps(func)
        async def wrapper(*args, **kwargs) -> T:
            return await retry_async(
                lambda: func(*args, **kwargs),
                config=config
            )
        return wrapper
    
    return decorator


def retry_sync(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    max_delay: float = 60.0,
    jitter: bool = True,
    exceptions: Tuple[Type[Exception], ...] = (Exception,)
):
    """
    同步重试装饰器
    
    Usage:
        @retry_sync(max_retries=3)
        def my_function():
            ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception: Optional[Exception] = None
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        current_delay = calculate_delay(
                            attempt, delay, backoff, max_delay, jitter
                        )
                        logger.warning(
                            "Retry %d/%d after error: %s",
                            attempt + 1, max_retries, e
                        )
                        time.sleep(current_delay)
            
            if last_exception:
                raise last_exception
            raise RuntimeError("Retry failed")
        
        return wrapper
    
    return decorator


# ========== 计时 ==========

class Timer:
    """
    计时器
    
    支持同步和异步上下文管理器，支持多次计时和统计。
    
    Usage:
        # 基本用法
        with Timer("operation") as t:
            do_something()
        print(f"Elapsed: {t.elapsed}s")
        
        # 异步用法
        async with Timer("async_op") as t:
            await do_something_async()
        
        # 多次计时
        timer = Timer("multi")
        for i in range(10):
            with timer.lap():
                do_something()
        print(f"Avg: {timer.average}s, Total: {timer.total}s")
    """
    
    def __init__(
        self, 
        name: str = "",
        log_level: int = logging.DEBUG,
        auto_log: bool = True
    ):
        self.name = name
        self.log_level = log_level
        self.auto_log = auto_log
        
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self._laps: List[float] = []
        self._lap_start: Optional[float] = None
    
    def start(self) -> "Timer":
        """开始计时"""
        self.start_time = time.perf_counter()
        self.end_time = None
        return self
    
    def stop(self) -> float:
        """停止计时并返回耗时"""
        self.end_time = time.perf_counter()
        elapsed = self.elapsed
        
        if self._lap_start is not None:
            self._laps.append(elapsed)
            self._lap_start = None
        
        return elapsed
    
    def reset(self):
        """重置计时器"""
        self.start_time = None
        self.end_time = None
        self._laps.clear()
        self._lap_start = None
    
    @property
    def elapsed(self) -> float:
        """已用时间（秒）"""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time is not None else time.perf_counter()
        return end - self.start_time
    
    @property
    def elapsed_ms(self) -> float:
        """已用时间（毫秒）"""
        return self.elapsed * 1000
    
    @property
    def total(self) -> float:
        """所有分段的总时间"""
        return sum(self._laps)
    
    @property
    def average(self) -> float:
        """分段平均时间"""
        if not self._laps:
            return 0.0
        return self.total / len(self._laps)
    
    @property
    def lap_count(self) -> int:
        """分段数量"""
        return len(self._laps)
    
    @property
    def min_lap(self) -> float:
        """最短分段时间"""
        return min(self._laps) if self._laps else 0.0
    
    @property
    def max_lap(self) -> float:
        """最长分段时间"""
        return max(self._laps) if self._laps else 0.0
    
    @contextmanager
    def lap(self):
        """
        分段计时上下文管理器
        
        Usage:
            timer = Timer()
            for i in range(10):
                with timer.lap():
                    do_something()
        """
        self._lap_start = time.perf_counter()
        try:
            yield self
        finally:
            lap_end = time.perf_counter()
            if self._lap_start is not None:
                self._laps.append(lap_end - self._lap_start)
                self._lap_start = None
    
    def _log_result(self):
        """记录计时结果"""
        if self.auto_log and self.name:
            logger.log(
                self.log_level,
                "%s took %s",
                self.name,
                format_duration(self.elapsed)
            )
    
    def __enter__(self) -> "Timer":
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()
        self._log_result()
    
    async def __aenter__(self) -> "Timer":
        self.start()
        return self
    
    async def __aexit__(self, *args):
        self.stop()
        self._log_result()
    
    def __repr__(self) -> str:
        status = "running" if self.start_time and not self.end_time else "stopped"
        return f"Timer(name={self.name!r}, elapsed={self.elapsed:.4f}s, status={status})"


def timed(name: Optional[str] = None, log_level: int = logging.DEBUG):
    """
    计时装饰器
    
    Args:
        name: 操作名称（默认使用函数名）
        log_level: 日志级别
    
    Usage:
        @timed("my_operation")
        async def my_function():
            ...
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        op_name = name or func.__name__
        
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs) -> T:
            async with Timer(op_name, log_level=log_level):
                return await func(*args, **kwargs)
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs) -> T:
            with Timer(op_name, log_level=log_level):
                return func(*args, **kwargs)
        
        if asyncio.iscoroutinefunction(func):
            return async_wrapper  # type: ignore
        return sync_wrapper  # type: ignore
    
    return decorator


@asynccontextmanager
async def async_timer(name: str = "", log_level: int = logging.DEBUG):
    """
    异步计时上下文管理器
    
    Usage:
        async with async_timer("operation"):
            await do_something()
    """
    timer = Timer(name, log_level=log_level)
    timer.start()
    try:
        yield timer
    finally:
        timer.stop()
        if name:
            logger.log(log_level, "%s took %s", name, format_duration(timer.elapsed))


# ========== 缓存 ==========

class LRUCache(Generic[T]):
    """
    LRU 缓存（线程安全）
    
    支持 TTL、最大容量、统计信息。
    
    Usage:
        cache = LRUCache[str](max_size=100, ttl=300)
        cache.set("key", "value")
        value = cache.get("key")
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl: Optional[float] = None,
        on_evict: Optional[Callable[[str, T], None]] = None
    ):
        """
        Args:
            max_size: 最大缓存数量
            ttl: 默认过期时间（秒），None 表示不过期
            on_evict: 淘汰回调
        """
        self.max_size = max_size
        self.default_ttl = ttl
        self.on_evict = on_evict
        
        self._cache: OrderedDict[str, Tuple[T, Optional[float]]] = OrderedDict()
        self._lock = threading.RLock()
        
        # 统计
        self._hits = 0
        self._misses = 0
        self._evictions = 0
    
    def get(self, key: str, default: Optional[T] = None) -> Optional[T]:
        """获取缓存值"""
        with self._lock:
            if key not in self._cache:
                self._misses += 1
                return default
            
            value, expire_at = self._cache[key]
            
            # 检查是否过期
            if expire_at is not None and time.time() > expire_at:
                self._evict(key)
                self._misses += 1
                return default
            
            # 移动到末尾（最近使用）
            self._cache.move_to_end(key)
            self._hits += 1
            return value
    
    def set(
        self, 
        key: str, 
        value: T, 
        ttl: Optional[float] = None
    ) -> None:
        """
        设置缓存值
        
        Args:
            key: 缓存键
            value: 缓存值
            ttl: 过期时间（秒），None 使用默认值
        """
        with self._lock:
            # 如果 key 已存在，先删除
            if key in self._cache:
                del self._cache[key]
            
            # 检查容量
            while len(self._cache) >= self.max_size:
                # 淘汰最老的
                oldest_key = next(iter(self._cache))
                self._evict(oldest_key)
            
            # 计算过期时间
            expire_ttl = ttl if ttl is not None else self.default_ttl
            expire_at = time.time() + expire_ttl if expire_ttl else None
            
            self._cache[key] = (value, expire_at)
    
    def delete(self, key: str) -> bool:
        """删除缓存项"""
        with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    def _evict(self, key: str) -> None:
        """淘汰缓存项"""
        if key in self._cache:
            value, _ = self._cache.pop(key)
            self._evictions += 1
            if self.on_evict:
                try:
                    self.on_evict(key, value)
                except Exception:
                    pass
    
    def clear(self) -> None:
        """清空缓存"""
        with self._lock:
            self._cache.clear()
    
    def cleanup_expired(self) -> int:
        """清理过期项，返回清理数量"""
        now = time.time()
        expired_keys = []
        
        with self._lock:
            for key, (_, expire_at) in self._cache.items():
                if expire_at is not None and now > expire_at:
                    expired_keys.append(key)
            
            for key in expired_keys:
                self._evict(key)
        
        return len(expired_keys)
    
    def __contains__(self, key: str) -> bool:
        """检查 key 是否存在（不更新访问时间）"""
        with self._lock:
            if key not in self._cache:
                return False
            _, expire_at = self._cache[key]
            if expire_at is not None and time.time() > expire_at:
                return False
            return True
    
    def __len__(self) -> int:
        return len(self._cache)
    
    @property
    def stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        total = self._hits + self._misses
        hit_rate = self._hits / total if total > 0 else 0.0
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "hit_rate": hit_rate
        }


class AsyncLRUCache(Generic[T]):
    """
    异步 LRU 缓存
    
    Usage:
        cache = AsyncLRUCache[str](max_size=100, ttl=300)
        await cache.set("key", "value")
        value = await cache.get("key")
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        ttl: Optional[float] = None
    ):
        self.max_size = max_size
        self.default_ttl = ttl
        self._cache: OrderedDict[str, Tuple[T, Optional[float]]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0
    
    async def get(self, key: str, default: Optional[T] = None) -> Optional[T]:
        """获取缓存值"""
        async with self._lock:
            if key not in self._cache:
                self._misses += 1
                return default
            
            value, expire_at = self._cache[key]
            
            if expire_at is not None and time.time() > expire_at:
                del self._cache[key]
                self._misses += 1
                return default
            
            self._cache.move_to_end(key)
            self._hits += 1
            return value
    
    async def set(self, key: str, value: T, ttl: Optional[float] = None) -> None:
        """设置缓存值"""
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
            
            while len(self._cache) >= self.max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            
            expire_ttl = ttl if ttl is not None else self.default_ttl
            expire_at = time.time() + expire_ttl if expire_ttl else None
            self._cache[key] = (value, expire_at)
    
    async def delete(self, key: str) -> bool:
        """删除缓存项"""
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    async def clear(self) -> None:
        """清空缓存"""
        async with self._lock:
            self._cache.clear()


def simple_cache(ttl: float = 300.0, max_size: int = 1000):
    """
    简单的内存缓存装饰器
    
    Args:
        ttl: 缓存时间（秒）
        max_size: 最大缓存数量
    
    Usage:
        @simple_cache(ttl=60)
        async def get_user(user_id: str):
            ...
    """
    cache = LRUCache[Any](max_size=max_size, ttl=ttl)
    
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def async_wrapper(*args, **kwargs):
            key = hash_dict({"func": func.__name__, "args": args, "kwargs": kwargs})
            
            cached = cache.get(key)
            if cached is not None:
                return cached
            
            result = await func(*args, **kwargs)
            cache.set(key, result)
            return result
        
        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            key = hash_dict({"func": func.__name__, "args": args, "kwargs": kwargs})
            
            cached = cache.get(key)
            if cached is not None:
                return cached
            
            result = func(*args, **kwargs)
            cache.set(key, result)
            return result
        
        if asyncio.iscoroutinefunction(func):
            async_wrapper.cache = cache  # type: ignore
            return async_wrapper
        
        sync_wrapper.cache = cache  # type: ignore
        return sync_wrapper
    
    return decorator


def memoize(func: Callable[..., T]) -> Callable[..., T]:
    """
    简单的记忆化装饰器（无过期）
    
    Usage:
        @memoize
        def expensive_computation(n):
            ...
    """
    cache: Dict[str, T] = {}
    
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        key = hash_dict({"args": args, "kwargs": kwargs})
        if key not in cache:
            cache[key] = func(*args, **kwargs)
        return cache[key]
    
    wrapper.cache = cache  # type: ignore
    wrapper.clear_cache = cache.clear  # type: ignore
    return wrapper


# ========== 并发控制 ==========

class Semaphore:
    """
    带超时的信号量
    
    Usage:
        sem = Semaphore(5)
        async with sem:
            await do_something()
    """
    
    def __init__(self, value: int = 1):
        self._semaphore = asyncio.Semaphore(value)
        self._max_value = value
        self._acquired_count = 0
        self._lock = asyncio.Lock()
    
    async def acquire(self, timeout: Optional[float] = None) -> bool:
        """获取信号量"""
        if timeout is None:
            await self._semaphore.acquire()
            async with self._lock:
                self._acquired_count += 1
            return True
        
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=timeout
            )
            async with self._lock:
                self._acquired_count += 1
            return True
        except asyncio.TimeoutError:
            return False
    
    def release(self):
        """释放信号量"""
        self._semaphore.release()
        # 注意：这里不能用 async lock，因为 release 通常在 __aexit__ 中调用
    
    @property
    def available(self) -> int:
        """可用槽位数"""
        return self._max_value - self._acquired_count
    
    async def __aenter__(self):
        await self.acquire()
        return self
    
    async def __aexit__(self, *args):
        self.release()


class RateLimiter:
    """
    令牌桶限流器
    
    Usage:
        limiter = RateLimiter(rate=10, burst=20)  # 10 req/s, burst 20
        
        async with limiter:
            await make_request()
        
        # 或者
        if await limiter.acquire():
            await make_request()
    """
    
    def __init__(
        self,
        rate: float,
        burst: Optional[int] = None,
        key: str = "default"
    ):
        """
        Args:
            rate: 每秒请求数
            burst: 突发容量（默认等于 rate）
            key: 限流器标识
        """
        self.rate = rate
        self.burst = burst or int(rate)
        self.key = key
        
        self._tokens = float(self.burst)
        self._last_update = time.time()
        self._lock = asyncio.Lock()
        
        # 统计
        self._total_requests = 0
        self._rejected_requests = 0
    
    async def acquire(self, tokens: int = 1, wait: bool = True) -> bool:
        """
        获取令牌
        
        Args:
            tokens: 需要的令牌数
            wait: 是否等待（False 则立即返回）
        
        Returns:
            是否获取成功
        """
        async with self._lock:
            self._refill()
            self._total_requests += 1
            
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            
            if not wait:
                self._rejected_requests += 1
                return False
        
        # 等待令牌
        wait_time = (tokens - self._tokens) / self.rate
        await asyncio.sleep(wait_time)
        
        async with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            
            self._rejected_requests += 1
            return False
    
    def _refill(self):
        """补充令牌"""
        now = time.time()
        elapsed = now - self._last_update
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
        self._last_update = now
    
    @property
    def available_tokens(self) -> float:
        """当前可用令牌数"""
        return self._tokens
    
    @property
    def stats(self) -> Dict[str, Any]:
        """统计信息"""
        return {
            "key": self.key,
            "rate": self.rate,
            "burst": self.burst,
            "tokens": self._tokens,
            "total_requests": self._total_requests,
            "rejected_requests": self._rejected_requests,
            "rejection_rate": (
                self._rejected_requests / self._total_requests 
                if self._total_requests > 0 else 0.0
            )
        }
    
    async def __aenter__(self):
        await self.acquire()
        return self
    
    async def __aexit__(self, *args):
        pass


class CircuitBreaker:
    """
    断路器
    
    状态转换：
    - CLOSED -> OPEN: 失败次数达到阈值
    - OPEN -> HALF_OPEN: 等待恢复时间后
    - HALF_OPEN -> CLOSED: 测试请求成功
    - HALF_OPEN -> OPEN: 测试请求失败
    
    Usage:
        breaker = CircuitBreaker(failure_threshold=5, recovery_timeout=30)
        
        async with breaker:
            await make_request()
    """
    
    # 状态常量
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: float = 30.0,
        half_open_max_calls: int = 1,
        exceptions: Tuple[Type[Exception], ...] = (Exception,),
        on_state_change: Optional[Callable[[str, str], None]] = None
    ):
        """
        Args:
            failure_threshold: 失败阈值
            recovery_timeout: 恢复超时时间（秒）
            half_open_max_calls: 半开状态最大调用次数
            exceptions: 触发断路的异常类型
            on_state_change: 状态变化回调
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        self.exceptions = exceptions
        self.on_state_change = on_state_change
        
        self._state = self.CLOSED
        self._failure_count = 0
        self._last_failure_time: Optional[float] = None
        self._half_open_calls = 0
        self._lock = asyncio.Lock()
        
        # 统计
        self._total_calls = 0
        self._successful_calls = 0
        self._failed_calls = 0
        self._rejected_calls = 0
    
    @property
    def state(self) -> str:
        """当前状态"""
        return self._state
    
    @property
    def is_closed(self) -> bool:
        return self._state == self.CLOSED
    
    @property
    def is_open(self) -> bool:
        return self._state == self.OPEN
    
    async def _check_state(self) -> bool:
        """
        检查并更新状态
        
        Returns:
            是否允许请求通过
        """
        async with self._lock:
            self._total_calls += 1
            
            if self._state == self.CLOSED:
                return True
            
            if self._state == self.OPEN:
                # 检查是否可以进入半开状态
                if self._last_failure_time is not None:
                    elapsed = time.time() - self._last_failure_time
                    if elapsed >= self.recovery_timeout:
                        self._transition_to(self.HALF_OPEN)
                        self._half_open_calls = 0
                        return True
                
                self._rejected_calls += 1
                return False
            
            if self._state == self.HALF_OPEN:
                if self._half_open_calls < self.half_open_max_calls:
                    self._half_open_calls += 1
                    return True
                
                self._rejected_calls += 1
                return False
            
            return False
    
    async def _record_success(self):
        """记录成功"""
        async with self._lock:
            self._successful_calls += 1
            
            if self._state == self.HALF_OPEN:
                self._transition_to(self.CLOSED)
                self._failure_count = 0
    
    async def _record_failure(self, exc: Exception):  # noqa: ARG002
        """记录失败"""
        _ = exc  # 保留异常引用，可用于日志
        async with self._lock:
            self._failed_calls += 1
            self._failure_count += 1
            self._last_failure_time = time.time()
            
            if self._state == self.CLOSED:
                if self._failure_count >= self.failure_threshold:
                    self._transition_to(self.OPEN)
            elif self._state == self.HALF_OPEN:
                self._transition_to(self.OPEN)
    
    def _transition_to(self, new_state: str):
        """状态转换"""
        old_state = self._state
        self._state = new_state
        
        logger.info(
            "Circuit breaker state changed: %s -> %s",
            old_state, new_state
        )
        
        if self.on_state_change:
            try:
                self.on_state_change(old_state, new_state)
            except Exception:
                pass
    
    def reset(self):
        """重置断路器"""
        self._state = self.CLOSED
        self._failure_count = 0
        self._last_failure_time = None
        self._half_open_calls = 0
    
    @property
    def stats(self) -> Dict[str, Any]:
        """统计信息"""
        return {
            "state": self._state,
            "failure_count": self._failure_count,
            "total_calls": self._total_calls,
            "successful_calls": self._successful_calls,
            "failed_calls": self._failed_calls,
            "rejected_calls": self._rejected_calls
        }
    
    async def __aenter__(self):
        if not await self._check_state():
            raise RuntimeError(f"Circuit breaker is {self._state}")
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_val is None:
            await self._record_success()
        elif isinstance(exc_val, self.exceptions):
            await self._record_failure(exc_val)
        return False  # 不抑制异常


class Debouncer:
    """
    防抖器
    
    在指定时间内只执行最后一次调用。
    
    Usage:
        debouncer = Debouncer(delay=0.5)
        
        # 快速连续调用，只有最后一次会执行
        await debouncer.call(async_func, arg1, arg2)
        await debouncer.call(async_func, arg1, arg2)
        await debouncer.call(async_func, arg1, arg2)
    """
    
    def __init__(self, delay: float = 0.5):
        self.delay = delay
        self._task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()
    
    async def call(
        self, 
        func: Callable[..., Awaitable[T]], 
        *args, 
        **kwargs
    ) -> None:
        """
        防抖调用
        
        注意：此方法不返回结果，因为调用可能被取消
        """
        async with self._lock:
            if self._task and not self._task.done():
                self._task.cancel()
            
            async def delayed_call():
                await asyncio.sleep(self.delay)
                try:
                    await func(*args, **kwargs)
                except asyncio.CancelledError:
                    pass
            
            self._task = asyncio.create_task(delayed_call())
    
    async def cancel(self):
        """取消待执行的调用"""
        async with self._lock:
            if self._task and not self._task.done():
                self._task.cancel()


class Throttler:
    """
    节流器
    
    在指定时间间隔内最多执行一次。
    
    Usage:
        throttler = Throttler(interval=1.0)
        
        for i in range(100):
            await throttler.call(async_func, i)  # 每秒最多执行一次
    """
    
    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._last_call: Optional[float] = None
        self._lock = asyncio.Lock()
    
    async def call(
        self, 
        func: Callable[..., Awaitable[T]], 
        *args, 
        **kwargs
    ) -> Optional[T]:
        """
        节流调用
        
        Returns:
            函数返回值，如果被节流则返回 None
        """
        async with self._lock:
            now = time.time()
            
            if self._last_call is None or (now - self._last_call) >= self.interval:
                self._last_call = now
                return await func(*args, **kwargs)
            
            return None


# ========== 数据处理 ==========

def safe_get(d: dict, *keys, default: Any = None) -> Any:
    """
    安全获取嵌套字典值
    
    Args:
        d: 字典
        *keys: 嵌套键路径
        default: 默认值
    
    Returns:
        找到的值或默认值
    
    Usage:
        data = {"a": {"b": {"c": 1}}}
        safe_get(data, "a", "b", "c")  # 1
        safe_get(data, "a", "x", default=0)  # 0
    """
    result = d
    for key in keys:
        if isinstance(result, dict):
            result = result.get(key)
        elif isinstance(result, (list, tuple)) and isinstance(key, int):
            try:
                result = result[key]
            except IndexError:
                return default
        else:
            return default
        if result is None:
            return default
    return result


def safe_set(d: dict, value: Any, *keys) -> dict:
    """
    安全设置嵌套字典值
    
    Args:
        d: 字典
        value: 要设置的值
        *keys: 嵌套键路径
    
    Returns:
        修改后的字典
    
    Usage:
        data = {}
        safe_set(data, 1, "a", "b", "c")  # {"a": {"b": {"c": 1}}}
    """
    if not keys:
        return d
    
    current = d
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    
    current[keys[-1]] = value
    return d


def flatten_dict(
    d: dict, 
    separator: str = ".", 
    prefix: str = "",
    max_depth: Optional[int] = None,
    _depth: int = 0
) -> dict:
    """
    扁平化字典
    
    Args:
        d: 输入字典
        separator: 键分隔符
        prefix: 键前缀
        max_depth: 最大深度（None 表示无限制）
    
    Returns:
        扁平化的字典
    
    Usage:
        flatten_dict({"a": {"b": 1}})  # {"a.b": 1}
    """
    items = []
    for key, value in d.items():
        new_key = f"{prefix}{separator}{key}" if prefix else str(key)
        
        if isinstance(value, dict) and (max_depth is None or _depth < max_depth):
            items.extend(
                flatten_dict(value, separator, new_key, max_depth, _depth + 1).items()
            )
        else:
            items.append((new_key, value))
    
    return dict(items)


def unflatten_dict(d: dict, separator: str = ".") -> dict:
    """
    反扁平化字典
    
    Args:
        d: 扁平化的字典
        separator: 键分隔符
    
    Returns:
        嵌套字典
    
    Usage:
        unflatten_dict({"a.b": 1})  # {"a": {"b": 1}}
    """
    result: Dict[str, Any] = {}
    
    for key, value in d.items():
        parts = key.split(separator)
        safe_set(result, value, *parts)
    
    return result


def merge_dicts(*dicts: dict, deep: bool = True) -> dict:
    """
    合并多个字典
    
    Args:
        *dicts: 要合并的字典
        deep: 是否深度合并
    
    Returns:
        合并后的字典
    """
    result: Dict[str, Any] = {}
    
    for d in dicts:
        if not d:
            continue
        
        for key, value in d.items():
            if deep and key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = merge_dicts(result[key], value, deep=True)
            else:
                result[key] = value
    
    return result


def pick(d: dict, *keys: str) -> dict:
    """
    从字典中选取指定键
    
    Usage:
        pick({"a": 1, "b": 2, "c": 3}, "a", "c")  # {"a": 1, "c": 3}
    """
    return {k: d[k] for k in keys if k in d}


def omit(d: dict, *keys: str) -> dict:
    """
    从字典中排除指定键
    
    Usage:
        omit({"a": 1, "b": 2, "c": 3}, "b")  # {"a": 1, "c": 3}
    """
    return {k: v for k, v in d.items() if k not in keys}


def truncate_string(s: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    截断字符串
    
    Args:
        s: 输入字符串
        max_length: 最大长度（包含后缀）
        suffix: 截断后缀
    
    Returns:
        截断后的字符串
    """
    if len(s) <= max_length:
        return s
    return s[:max_length - len(suffix)] + suffix


def mask_string(
    s: str, 
    visible_start: int = 3, 
    visible_end: int = 3, 
    mask_char: str = "*"
) -> str:
    """
    掩码字符串（用于敏感信息）
    
    Args:
        s: 输入字符串
        visible_start: 开头可见字符数
        visible_end: 结尾可见字符数
        mask_char: 掩码字符
    
    Returns:
        掩码后的字符串
    
    Usage:
        mask_string("1234567890")  # "123****890"
    """
    if len(s) <= visible_start + visible_end:
        return mask_char * len(s)
    
    return s[:visible_start] + mask_char * (len(s) - visible_start - visible_end) + s[-visible_end:]


def mask_email(email: str) -> str:
    """
    掩码邮箱
    
    Usage:
        mask_email("test@example.com")  # "te**@example.com"
    """
    if "@" not in email:
        return mask_string(email)
    
    local, domain = email.rsplit("@", 1)
    if len(local) <= 2:
        masked_local = local[0] + "*"
    else:
        masked_local = local[:2] + "*" * (len(local) - 2)
    
    return f"{masked_local}@{domain}"


def mask_phone(phone: str) -> str:
    """
    掩码手机号
    
    Usage:
        mask_phone("13812345678")  # "138****5678"
    """
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 7:
        return mask_string(phone)
    
    return digits[:3] + "****" + digits[-4:]


def to_snake_case(s: str) -> str:
    """
    转换为蛇形命名
    
    Usage:
        to_snake_case("HelloWorld")  # "hello_world"
        to_snake_case("helloWorld")  # "hello_world"
    """
    s = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", s)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s).lower()


def to_camel_case(s: str, upper_first: bool = False) -> str:
    """
    转换为驼峰命名
    
    Args:
        s: 输入字符串
        upper_first: 首字母是否大写（PascalCase）
    
    Usage:
        to_camel_case("hello_world")  # "helloWorld"
        to_camel_case("hello_world", upper_first=True)  # "HelloWorld"
    """
    parts = re.split(r"[_\-\s]+", s)
    if not parts:
        return s
    
    result = parts[0].lower() if not upper_first else parts[0].capitalize()
    for part in parts[1:]:
        result += part.capitalize()
    
    return result


def chunk_list(lst: List[T], size: int) -> List[List[T]]:
    """
    将列表分块
    
    Args:
        lst: 输入列表
        size: 每块大小
    
    Returns:
        分块后的列表
    
    Usage:
        chunk_list([1, 2, 3, 4, 5], 2)  # [[1, 2], [3, 4], [5]]
    """
    return [lst[i:i + size] for i in range(0, len(lst), size)]


def unique(lst: List[T], key: Optional[Callable[[T], Any]] = None) -> List[T]:
    """
    列表去重（保持顺序）
    
    Args:
        lst: 输入列表
        key: 去重键函数
    
    Returns:
        去重后的列表
    """
    seen: Set[Any] = set()
    result: List[T] = []
    
    for item in lst:
        k = key(item) if key else item
        if k not in seen:
            seen.add(k)
            result.append(item)
    
    return result


# ========== JSON 工具 ==========

class JSONEncoder(json.JSONEncoder):
    """
    增强的 JSON 编码器
    
    支持 datetime, bytes, set, dataclass 等类型
    """
    
    def default(self, o: Any) -> Any:
        if isinstance(o, datetime):
            return o.isoformat()
        if isinstance(o, bytes):
            return base64.b64encode(o).decode('utf-8')
        if isinstance(o, set):
            return list(o)
        if hasattr(o, '__dataclass_fields__'):
            return {k: getattr(o, k) for k in o.__dataclass_fields__}
        if hasattr(o, 'to_dict'):
            return o.to_dict()
        if hasattr(o, '__dict__'):
            return o.__dict__
        return super().default(o)


def to_json(
    obj: Any, 
    indent: Optional[int] = None, 
    ensure_ascii: bool = False,
    sort_keys: bool = False
) -> str:
    """
    对象转 JSON 字符串
    
    Args:
        obj: 要转换的对象
        indent: 缩进空格数
        ensure_ascii: 是否转义非 ASCII 字符
        sort_keys: 是否排序键
    
    Returns:
        JSON 字符串
    """
    return json.dumps(
        obj, 
        cls=JSONEncoder, 
        indent=indent, 
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys
    )


def from_json(s: str, default: Any = None) -> Any:
    """
    JSON 字符串转对象
    
    Args:
        s: JSON 字符串
        default: 解析失败时的默认值
    
    Returns:
        解析后的对象
    """
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return default


def load_json_file(path: str, default: Any = None) -> Any:
    """
    从文件加载 JSON
    
    Args:
        path: 文件路径
        default: 加载失败时的默认值
    
    Returns:
        解析后的对象
    """
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError, IOError):
        return default


def save_json_file(
    path: str, 
    obj: Any, 
    indent: int = 2,
    ensure_ascii: bool = False
) -> bool:
    """
    保存对象到 JSON 文件
    
    Args:
        path: 文件路径
        obj: 要保存的对象
        indent: 缩进空格数
        ensure_ascii: 是否转义非 ASCII 字符
    
    Returns:
        是否保存成功
    """
    try:
        # 确保目录存在
        dir_path = os.path.dirname(path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, cls=JSONEncoder, indent=indent, ensure_ascii=ensure_ascii)
        return True
    except (IOError, TypeError):
        return False


# ========== 验证工具 ==========

def is_valid_email(email: str) -> bool:
    """验证邮箱格式"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return bool(re.match(pattern, email))


def is_valid_phone(phone: str, country: str = "CN") -> bool:
    """
    验证手机号格式
    
    Args:
        phone: 手机号
        country: 国家代码 (CN, US, etc.)
    """
    patterns = {
        "CN": r'^1[3-9]\d{9}$',
        "US": r'^\+?1?[2-9]\d{2}[2-9]\d{6}$',
    }
    
    digits = re.sub(r'\D', '', phone)
    pattern = patterns.get(country, patterns["CN"])
    return bool(re.match(pattern, digits))


def is_valid_url(url: str) -> bool:
    """验证 URL 格式"""
    pattern = r'^https?://[^\s/$.?#].[^\s]*$'
    return bool(re.match(pattern, url, re.IGNORECASE))


def is_valid_ip(ip: str, version: int = 4) -> bool:
    """
    验证 IP 地址格式
    
    Args:
        ip: IP 地址
        version: IP 版本 (4 或 6)
    """
    if version == 4:
        pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
        if not re.match(pattern, ip):
            return False
        parts = ip.split('.')
        return all(0 <= int(p) <= 255 for p in parts)
    elif version == 6:
        pattern = r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$'
        return bool(re.match(pattern, ip))
    return False


def is_valid_uuid(s: str, version: Optional[int] = None) -> bool:
    """
    验证 UUID 格式
    
    Args:
        s: UUID 字符串
        version: UUID 版本（None 接受任意版本）
    """
    try:
        u = uuid.UUID(s)
        if version is not None and u.version != version:
            return False
        return True
    except ValueError:
        return False


def validate_required(value: Any, name: str) -> None:
    """
    验证必填项
    
    Raises:
        ValueError: 如果值为空
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        raise ValueError(f"{name} is required")


def validate_length(
    value: str, 
    name: str, 
    min_length: Optional[int] = None, 
    max_length: Optional[int] = None
) -> None:
    """
    验证字符串长度
    
    Raises:
        ValueError: 如果长度不符合要求
    """
    length = len(value) if value else 0
    
    if min_length is not None and length < min_length:
        raise ValueError(f"{name} must be at least {min_length} characters")
    
    if max_length is not None and length > max_length:
        raise ValueError(f"{name} must be at most {max_length} characters")


def validate_range(
    value: Union[int, float], 
    name: str, 
    min_value: Optional[Union[int, float]] = None, 
    max_value: Optional[Union[int, float]] = None
) -> None:
    """
    验证数值范围
    
    Raises:
        ValueError: 如果值不在范围内
    """
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be at least {min_value}")
    
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be at most {max_value}")
