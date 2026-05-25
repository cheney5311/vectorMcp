"""
文件处理技能 - 生产级文件操作能力

包含：
- 文件读取（支持多种编码、部分读取、缓存）
- 文件写入（原子写入、备份、版本控制）
- 文件分析（代码分析、文本分析、二进制检测）
- 文件搜索（内容搜索、正则匹配）
- 文件复制/移动/删除
- 目录操作

生产级特性：
- 沙箱安全控制
- RBAC权限控制
- 监控与链路追踪
- 审计日志
- 多租户隔离
- 文件缓存
- 原子操作
- 路径遍历防护
"""

import gzip
import hashlib
import logging
import os
import re
import shutil
import tempfile
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
class FileSkillConfig:
    """文件技能配置 - 生产级增强版"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_sandbox: bool = True
    enable_path_traversal_check: bool = True
    
    # 沙箱目录（允许访问的目录列表）
    sandbox_dirs: List[str] = field(default_factory=lambda: ["/tmp", "/var/tmp"])
    
    # 允许的文件扩展名
    allowed_extensions: set = field(default_factory=lambda: {
        '.txt', '.md', '.json', '.yaml', '.yml', '.xml', '.csv',
        '.py', '.js', '.ts', '.java', '.c', '.cpp', '.h', '.go',
        '.rs', '.rb', '.php', '.html', '.css', '.sql', '.sh',
        '.log', '.conf', '.ini', '.env', '.toml', '.gitignore',
        '.dockerfile', '.makefile', '.rst', '.tex', '.bib'
    })
    
    # 文件大小限制
    max_file_size: int = 50 * 1024 * 1024  # 50MB
    max_write_size: int = 10 * 1024 * 1024  # 10MB
    max_search_files: int = 1000
    max_search_depth: int = 10
    
    # 缓存
    enable_cache: bool = True
    cache_ttl: int = 300
    cache_max_size: int = 100
    cache_max_file_size: int = 1024 * 1024  # 只缓存1MB以下的文件
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 10000  # 每日操作限额
    
    # 备份
    enable_backup: bool = True
    backup_dir: str = "/tmp/file_skill_backups"
    max_backups_per_file: int = 5
    
    # 原子写入
    enable_atomic_write: bool = True


# 全局配置实例
_file_skill_config: Optional[FileSkillConfig] = None


def get_file_skill_config() -> FileSkillConfig:
    """获取文件技能配置"""
    global _file_skill_config
    if _file_skill_config is None:
        _file_skill_config = FileSkillConfig()
    return _file_skill_config


def set_file_skill_config(config: FileSkillConfig) -> None:
    """设置文件技能配置"""
    global _file_skill_config
    _file_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantFileQuota:
    """租户文件操作配额"""
    tenant_id: str
    max_operations_per_day: int = 10000
    current_day_operations: int = 0
    total_bytes_read: int = 0
    total_bytes_written: int = 0
    last_reset_day: datetime = field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantFileQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantFileQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_file_skill_config()
        _tenant_quotas[tenant_id] = TenantFileQuota(
            tenant_id=tenant_id,
            max_operations_per_day=config.default_tenant_quota
        )
    
    quota = _tenant_quotas[tenant_id]
    now = datetime.now()
    
    # 重置日配额
    if now.date() > quota.last_reset_day.date():
        quota.current_day_operations = 0
        quota.last_reset_day = now
    
    return quota


async def _check_tenant_quota(tenant_id: str) -> Tuple[bool, Optional[str]]:
    """检查租户配额"""
    config = get_file_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_operations >= quota.max_operations_per_day:
        return False, f"Daily quota exceeded ({quota.max_operations_per_day})"
    
    return True, None


async def _record_tenant_operation(tenant_id: str, bytes_read: int = 0, bytes_written: int = 0) -> None:
    """记录租户操作"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_operations += 1
    quota.total_bytes_read += bytes_read
    quota.total_bytes_written += bytes_written


# ========== 监控和安全工具 ==========

def _get_monitoring():
    """获取监控管理器"""
    try:
        from common.monitoring import get_monitoring
        return get_monitoring()
    except ImportError:
        return None


def _get_rbac():
    """获取RBAC系统"""
    try:
        from common.rbac import get_rbac
        return get_rbac()
    except ImportError:
        return None


async def _check_permission(
    skill_id: str,
    user_id: Optional[str],
    tenant_id: str  # pylint: disable=unused-argument
) -> Tuple[bool, Optional[str]]:
    """检查RBAC权限"""
    config = get_file_skill_config()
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
        return True, None


# ========== 安全检查 ==========

class FileSecurityChecker:
    """文件安全检查器"""
    
    @classmethod
    def check_path_traversal(cls, path: str) -> Tuple[bool, Optional[str]]:
        """检查路径遍历攻击"""
        # 检查相对路径攻击
        if '..' in path:
            return False, "Path traversal detected: '..' not allowed"
        
        # 检查绝对路径中的敏感目录
        sensitive_dirs = ['/etc', '/root', '/var/log', '/proc', '/sys', '/dev']
        abs_path = os.path.abspath(path)
        for sensitive in sensitive_dirs:
            if abs_path.startswith(sensitive):
                return False, f"Access to sensitive directory not allowed: {sensitive}"
        
        return True, None
    
    @classmethod
    def check_sandbox(cls, path: str, sandbox_dirs: List[str]) -> Tuple[bool, Optional[str]]:
        """检查沙箱限制"""
        if not sandbox_dirs:
            return True, None
        
        abs_path = os.path.abspath(path)
        for sandbox_dir in sandbox_dirs:
            if abs_path.startswith(os.path.abspath(sandbox_dir)):
                return True, None
        
        return False, f"Path not in sandbox: {path}"
    
    @classmethod
    def check_extension(cls, path: str, allowed_extensions: set) -> Tuple[bool, Optional[str]]:
        """检查文件扩展名"""
        ext = Path(path).suffix.lower()
        if ext and ext not in allowed_extensions:
            return False, f"File extension not allowed: {ext}"
        return True, None
    
    @classmethod
    def validate_path(cls, path: str, config: FileSkillConfig) -> Tuple[bool, Optional[str]]:
        """综合验证路径"""
        # 路径遍历检查
        if config.enable_path_traversal_check:
            ok, msg = cls.check_path_traversal(path)
            if not ok:
                return ok, msg
        
        # 沙箱检查
        if config.enable_sandbox:
            ok, msg = cls.check_sandbox(path, config.sandbox_dirs)
            if not ok:
                return ok, msg
        
        # 扩展名检查
        ok, msg = cls.check_extension(path, config.allowed_extensions)
        if not ok:
            return ok, msg
        
        return True, None


# ========== 文件缓存 ==========

@dataclass
class FileCacheEntry:
    """文件缓存条目"""
    path: str
    content: str
    hash: str
    mtime: float
    created_at: float
    ttl: int
    hits: int = 0
    
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl
    
    def is_stale(self, current_mtime: float) -> bool:
        return current_mtime > self.mtime


class FileCache:
    """文件缓存"""
    
    def __init__(self, max_size: int = 100, default_ttl: int = 300):
        self._cache: Dict[str, FileCacheEntry] = {}
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
    
    async def get(self, path: str) -> Optional[str]:
        """获取缓存"""
        abs_path = os.path.abspath(path)
        entry = self._cache.get(abs_path)
        
        if not entry:
            self._stats["misses"] += 1
            return None
        
        # 检查过期
        if entry.is_expired():
            del self._cache[abs_path]
            self._stats["misses"] += 1
            return None
        
        # 检查文件是否被修改
        try:
            current_mtime = os.path.getmtime(abs_path)
            if entry.is_stale(current_mtime):
                del self._cache[abs_path]
                self._stats["misses"] += 1
                return None
        except OSError:
            del self._cache[abs_path]
            self._stats["misses"] += 1
            return None
        
        entry.hits += 1
        self._stats["hits"] += 1
        return entry.content
    
    async def set(self, path: str, content: str, ttl: Optional[int] = None) -> None:
        """设置缓存"""
        abs_path = os.path.abspath(path)
        
        if len(self._cache) >= self._max_size:
            await self._evict_oldest()
        
        try:
            mtime = os.path.getmtime(abs_path)
            content_hash = hashlib.md5(content.encode()).hexdigest()
            
            self._cache[abs_path] = FileCacheEntry(
                path=abs_path,
                content=content,
                hash=content_hash,
                mtime=mtime,
                created_at=time.time(),
                ttl=ttl or self._default_ttl
            )
        except OSError:
            pass
    
    async def invalidate(self, path: str) -> None:
        """使缓存失效"""
        abs_path = os.path.abspath(path)
        if abs_path in self._cache:
            del self._cache[abs_path]
    
    async def _evict_oldest(self) -> None:
        """淘汰最旧的条目"""
        if not self._cache:
            return
        oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k].created_at)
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
        count = len(self._cache)
        self._cache.clear()
        return count


# 全局文件缓存
_file_cache = FileCache()


def get_file_cache() -> FileCache:
    return _file_cache


# ========== 辅助函数 ==========

def _format_size(size: int) -> str:
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def _compute_file_hash(path: str, algorithm: str = "md5") -> str:
    """计算文件哈希"""
    hash_func = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hash_func.update(chunk)
    return hash_func.hexdigest()


def _create_backup(path: str, backup_dir: str, max_backups: int) -> Optional[str]:
    """创建文件备份"""
    if not os.path.exists(path):
        return None
    
    os.makedirs(backup_dir, exist_ok=True)
    
    # 生成备份文件名
    filename = os.path.basename(path)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_name = f"{filename}.{timestamp}.bak"
    backup_path = os.path.join(backup_dir, backup_name)
    
    # 复制文件
    shutil.copy2(path, backup_path)
    
    # 清理旧备份
    backups = sorted([
        f for f in os.listdir(backup_dir)
        if f.startswith(filename) and f.endswith('.bak')
    ])
    
    while len(backups) > max_backups:
        old_backup = backups.pop(0)
        os.remove(os.path.join(backup_dir, old_backup))
    
    return backup_path


# 允许的文件扩展名（兼容旧代码）
ALLOWED_EXTENSIONS = get_file_skill_config().allowed_extensions

# 最大文件大小（兼容旧代码）
MAX_FILE_SIZE = get_file_skill_config().max_file_size


# ========== 文件读取技能 ==========

@skill(
    skill_id="file_read",
    name="文件读取",
    description="安全地读取文本文件内容，支持缓存、部分读取和多种编码",
    parameters=[
        SkillParameter(name="file_path", type="string", description="文件路径"),
        SkillParameter(name="encoding", type="string", description="文件编码", required=False, default="utf-8", enum=["utf-8", "gbk", "gb2312", "latin-1", "ascii", "utf-16"]),
        SkillParameter(name="lines", type="integer", description="读取行数（0表示全部）", required=False, default=0, min_value=0, max_value=100000),
        SkillParameter(name="start_line", type="integer", description="起始行号（1开始）", required=False, default=1, min_value=1),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="compute_hash", type="boolean", description="是否计算文件哈希", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=60.0,
    tags=["file", "read", "io"]
)
async def file_read_skill(
    file_path: str,
    encoding: str = "utf-8",
    lines: int = 0,
    start_line: int = 1,
    use_cache: bool = True,
    compute_hash: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    文件读取技能
    
    生产级特性：
    - 沙箱安全控制
    - RBAC权限控制
    - 文件缓存
    - 监控与审计
    - 多租户隔离
    """
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-read-{uuid.uuid4().hex[:12]}"
    skill_id = "file_read"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="file_skill.read",
            trace_id=trace_id,
            tags={"file_path": file_path, "tenant_id": tenant_id}
        )
    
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
        
        # 3. 安全检查
        path_ok, path_error = FileSecurityChecker.validate_path(file_path, config)
        if not path_ok:
            return {
                "success": False,
                "error": path_error,
                "trace_id": trace_id
            }
        
        path = Path(file_path)
        
        # 4. 检查文件是否存在
        if not path.exists():
            return {
                "success": False,
                "error": f"File not found: {file_path}",
                "trace_id": trace_id
            }
        
        if not path.is_file():
            return {
                "success": False,
                "error": f"Not a file: {file_path}",
                "trace_id": trace_id
            }
        
        # 5. 检查文件大小
        file_size = path.stat().st_size
        if file_size > config.max_file_size:
            return {
                "success": False,
                "error": f"File too large: {_format_size(file_size)} (max: {_format_size(config.max_file_size)})",
                "trace_id": trace_id
            }
        
        # 6. 尝试从缓存获取
        content = None
        from_cache = False
        
        if use_cache and config.enable_cache and lines == 0 and start_line == 1:
            if file_size <= config.cache_max_file_size:
                content = await _file_cache.get(str(path))
                if content:
                    from_cache = True
        
        # 7. 读取文件
        if content is None:
            try:
                with open(path, 'r', encoding=encoding) as f:
                    if start_line > 1 or lines > 0:
                        # 部分读取
                        content_lines = []
                        for i, line in enumerate(f, 1):
                            if i < start_line:
                                continue
                            if lines > 0 and len(content_lines) >= lines:
                                break
                            content_lines.append(line)
                        content = ''.join(content_lines)
                        total_lines = len(content_lines)
                    else:
                        content = f.read()
                        total_lines = content.count('\n') + 1
                        
                        # 缓存完整文件
                        if use_cache and config.enable_cache and file_size <= config.cache_max_file_size:
                            await _file_cache.set(str(path), content)
                            
            except UnicodeDecodeError as e:
                return {
                    "success": False,
                    "error": f"Encoding error: {e}. Try a different encoding.",
                    "trace_id": trace_id
                }
        else:
            # 从缓存获取，需要处理部分读取
            if start_line > 1 or lines > 0:
                all_lines = content.split('\n')
                start_idx = start_line - 1
                end_idx = start_idx + lines if lines > 0 else len(all_lines)
                content = '\n'.join(all_lines[start_idx:end_idx])
                total_lines = min(lines, len(all_lines) - start_idx) if lines > 0 else len(all_lines)
            else:
                total_lines = content.count('\n') + 1
        
        # 8. 计算哈希（如果需要）
        file_hash = None
        if compute_hash:
            file_hash = _compute_file_hash(str(path))
        
        # 9. 构建结果
        result = {
            "success": True,
            "content": content,
            "file_path": str(path.absolute()),
            "file_name": path.name,
            "file_size": file_size,
            "file_size_human": _format_size(file_size),
            "total_lines": total_lines,
            "encoding": encoding,
            "from_cache": from_cache,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        if file_hash:
            result["file_hash"] = file_hash
        
        if start_line > 1:
            result["start_line"] = start_line
        
        # 10. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, bytes_read=file_size)
        
        result["duration_ms"] = round(duration_ms, 2)
        
        # 11. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "file_skill_read_total", 1,
                {"success": "true", "cached": str(from_cache).lower(), "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "file_skill_read_duration_seconds", duration_ms / 1000,
                {"cached": str(from_cache).lower()}
            )
        
        # 12. 审计日志
        if monitoring and config.enable_audit:
            await monitoring.audit.log(
                action="file_skill.read",
                user_id=user_id or "anonymous",
                resource_type="file",
                resource_id=str(path.absolute()),
                success=True,
                details={"size": file_size, "lines": total_lines}
            )
        
        logger.info("File read completed: path=%s, size=%d, cached=%s, duration=%.2fms",
                    file_path, file_size, from_cache, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File read error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"File read failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 文件写入技能 ==========

@skill(
    skill_id="file_write",
    name="文件写入",
    description="安全地写入文本文件，支持原子写入、备份和版本控制",
    parameters=[
        SkillParameter(name="file_path", type="string", description="文件路径"),
        SkillParameter(name="content", type="string", description="要写入的内容"),
        SkillParameter(name="mode", type="string", description="写入模式", required=False, default="write", enum=["write", "append", "insert"]),
        SkillParameter(name="encoding", type="string", description="文件编码", required=False, default="utf-8"),
        SkillParameter(name="create_dirs", type="boolean", description="是否创建父目录", required=False, default=False),
        SkillParameter(name="create_backup", type="boolean", description="是否创建备份", required=False, default=True),
        SkillParameter(name="atomic", type="boolean", description="是否原子写入", required=False, default=True),
        SkillParameter(name="insert_line", type="integer", description="插入位置行号（insert模式）", required=False, default=1),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=60.0,
    tags=["file", "write", "io"]
)
async def file_write_skill(
    file_path: str,
    content: str,
    mode: str = "write",
    encoding: str = "utf-8",
    create_dirs: bool = False,
    create_backup: bool = True,
    atomic: bool = True,
    insert_line: int = 1,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    文件写入技能 - 生产级增强版
    
    生产级特性：
    - 原子写入（防止写入中断导致数据损坏）
    - 自动备份
    - 沙箱安全控制
    - RBAC权限控制
    - 监控与审计
    """
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-write-{uuid.uuid4().hex[:12]}"
    skill_id = "file_write"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="file_skill.write",
            trace_id=trace_id,
            tags={"file_path": file_path, "mode": mode, "tenant_id": tenant_id}
        )
    
    backup_path = None
    temp_path = None
    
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
        
        # 3. 安全检查
        path_ok, path_error = FileSecurityChecker.validate_path(file_path, config)
        if not path_ok:
            return {
                "success": False,
                "error": path_error,
                "trace_id": trace_id
            }
        
        path = Path(file_path)
        
        # 4. 检查内容大小
        content_bytes = content.encode(encoding)
        content_size = len(content_bytes)
        if content_size > config.max_write_size:
            return {
                "success": False,
                "error": f"Content too large: {_format_size(content_size)} (max: {_format_size(config.max_write_size)})",
                "trace_id": trace_id
            }
        
        # 5. 创建父目录
        if create_dirs and not path.parent.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
        
        if not path.parent.exists():
            return {
                "success": False,
                "error": f"Parent directory does not exist: {path.parent}",
                "trace_id": trace_id
            }
        
        # 6. 创建备份（如果文件存在）
        if create_backup and config.enable_backup and path.exists():
            backup_path = _create_backup(
                str(path),
                config.backup_dir,
                config.max_backups_per_file
            )
        
        # 7. 处理不同写入模式
        final_content = content
        
        if mode == "append" and path.exists():
            with open(path, 'r', encoding=encoding) as f:
                existing_content = f.read()
            final_content = existing_content + content
            
        elif mode == "insert" and path.exists():
            with open(path, 'r', encoding=encoding) as f:
                lines = f.readlines()
            insert_idx = max(0, insert_line - 1)
            lines.insert(insert_idx, content if content.endswith('\n') else content + '\n')
            final_content = ''.join(lines)
        
        # 8. 写入文件
        if atomic and config.enable_atomic_write:
            # 原子写入：先写入临时文件，再重命名
            fd, temp_path = tempfile.mkstemp(
                suffix=path.suffix,
                dir=str(path.parent)
            )
            try:
                with os.fdopen(fd, 'w', encoding=encoding) as f:
                    f.write(final_content)
                
                # 原子重命名
                shutil.move(temp_path, str(path))
                temp_path = None  # 重命名成功，清除临时路径
            except Exception:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)
                raise
        else:
            # 直接写入
            with open(path, 'w', encoding=encoding) as f:
                f.write(final_content)
        
        # 9. 使缓存失效
        await _file_cache.invalidate(str(path))
        
        # 10. 构建结果
        result = {
            "success": True,
            "file_path": str(path.absolute()),
            "bytes_written": content_size,
            "total_size": len(final_content.encode(encoding)),
            "mode": mode,
            "encoding": encoding,
            "atomic_write": atomic and config.enable_atomic_write,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        if backup_path:
            result["backup_path"] = backup_path
        
        # 11. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, bytes_written=content_size)
        
        result["duration_ms"] = round(duration_ms, 2)
        
        # 12. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "file_skill_write_total", 1,
                {"mode": mode, "success": "true", "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "file_skill_write_bytes", content_size,
                {"mode": mode}
            )
        
        # 13. 审计日志
        if monitoring and config.enable_audit:
            await monitoring.audit.log(
                action="file_skill.write",
                user_id=user_id or "anonymous",
                resource_type="file",
                resource_id=str(path.absolute()),
                success=True,
                details={"mode": mode, "size": content_size, "backup": backup_path is not None}
            )
        
        logger.info("File write completed: path=%s, size=%d, mode=%s, duration=%.2fms",
                    file_path, content_size, mode, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File write error: %s", e, exc_info=True)
        
        # 清理临时文件
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass
        
        raise SkillExecutionError.sys_error(f"File write failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 文件分析技能 ==========

@skill(
    skill_id="file_analyze",
    name="文件分析",
    description="分析文件内容和统计信息，支持代码分析、文本分析和安全检查",
    parameters=[
        SkillParameter(name="file_path", type="string", description="文件路径"),
        SkillParameter(name="analysis_type", type="string", description="分析类型", default="basic", enum=["basic", "code", "text", "security", "full"]),
        SkillParameter(name="compute_hash", type="boolean", description="是否计算哈希", required=False, default=True),
        SkillParameter(name="detect_encoding", type="boolean", description="是否检测编码", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=120.0,
    tags=["file", "analyze", "stats"]
)
async def file_analyze_skill(
    file_path: str,
    analysis_type: str = "basic",
    compute_hash: bool = True,
    detect_encoding: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    文件分析技能 - 生产级增强版
    
    分析类型：
    - basic: 基本信息（大小、时间、行数）
    - code: 代码分析（函数、类、注释）
    - text: 文本分析（段落、句子、词频）
    - security: 安全检查（敏感信息检测）
    - full: 完整分析（包含以上所有）
    """
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-analyze-{uuid.uuid4().hex[:12]}"
    skill_id = "file_analyze"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        path = Path(file_path)
        
        # 2. 基本检查
        if not path.exists():
            return {
                "success": False,
                "error": f"File not found: {file_path}",
                "trace_id": trace_id
            }
        
        if not path.is_file():
            return {
                "success": False,
                "error": f"Not a file: {file_path}",
                "trace_id": trace_id
            }
        
        # 3. 获取文件信息
        stat = path.stat()
        file_info: Dict[str, Any] = {
            "success": True,
            "file_path": str(path.absolute()),
            "file_name": path.name,
            "extension": path.suffix,
            "size_bytes": stat.st_size,
            "size_human": _format_size(stat.st_size),
            "created_time": datetime.fromtimestamp(stat.st_ctime).isoformat(),
            "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            "accessed_time": datetime.fromtimestamp(stat.st_atime).isoformat(),
            "is_readable": os.access(path, os.R_OK),
            "is_writable": os.access(path, os.W_OK),
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        # 4. 计算哈希
        if compute_hash and stat.st_size <= config.max_file_size:
            file_info["md5"] = _compute_file_hash(str(path), "md5")
            file_info["sha256"] = _compute_file_hash(str(path), "sha256")
        
        # 5. 检测编码
        detected_encoding = "utf-8"
        if detect_encoding:
            try:
                import chardet
                with open(path, 'rb') as f:
                    raw = f.read(10000)  # 读取前10KB检测
                result = chardet.detect(raw)
                detected_encoding = result.get('encoding', 'utf-8') or 'utf-8'
                file_info["detected_encoding"] = detected_encoding
                file_info["encoding_confidence"] = result.get('confidence', 0)
            except ImportError:
                file_info["detected_encoding"] = "utf-8 (chardet not available)"
        
        # 6. 检查是否可以分析内容
        if path.suffix.lower() not in config.allowed_extensions:
            file_info["content_analysis"] = "File type not supported"
            return file_info
        
        if stat.st_size > config.max_file_size:
            file_info["content_analysis"] = "File too large"
            return file_info
        
        # 7. 读取内容
        try:
            with open(path, 'r', encoding=detected_encoding) as f:
                content = f.read()
        except UnicodeDecodeError:
            file_info["content_analysis"] = "Cannot decode file content"
            return file_info
        
        # 8. 基本统计
        lines = content.split('\n')
        file_info["total_lines"] = len(lines)
        file_info["non_empty_lines"] = len([l for l in lines if l.strip()])
        file_info["total_characters"] = len(content)
        file_info["total_words"] = len(content.split())
        
        # 9. 根据分析类型执行分析
        if analysis_type in ["code", "full"]:
            file_info["code_analysis"] = _analyze_code(content, path.suffix)
        
        if analysis_type in ["text", "full"]:
            file_info["text_analysis"] = _analyze_text(content)
        
        if analysis_type in ["security", "full"]:
            file_info["security_analysis"] = _analyze_security(content)
        
        # 10. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, bytes_read=stat.st_size)
        
        file_info["duration_ms"] = round(duration_ms, 2)
        
        # 11. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "file_skill_analyze_total", 1,
                {"type": analysis_type, "tenant_id": tenant_id}
            )
        
        logger.info("File analyze completed: path=%s, type=%s, duration=%.2fms",
                    file_path, analysis_type, duration_ms)
        return file_info
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File analyze error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"File analyze failed: {str(e)}") from e


def _analyze_security(content: str) -> Dict[str, Any]:
    """安全分析"""
    findings = []
    
    # 检测敏感信息模式
    patterns = {
        "api_key": r'["\']?(?:api[_-]?key|apikey)["\']?\s*[:=]\s*["\']?([a-zA-Z0-9_\-]{20,})["\']?',
        "password": r'["\']?(?:password|passwd|pwd)["\']?\s*[:=]\s*["\']?([^\s"\']{6,})["\']?',
        "secret": r'["\']?(?:secret|token)["\']?\s*[:=]\s*["\']?([a-zA-Z0-9_\-]{16,})["\']?',
        "aws_key": r'(?:AKIA|ABIA|ACCA|ASIA)[A-Z0-9]{16}',
        "private_key": r'-----BEGIN (?:RSA |DSA |EC )?PRIVATE KEY-----',
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "ip_address": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
        "credit_card": r'\b(?:\d{4}[- ]?){3}\d{4}\b',
        "phone": r'\b1[3-9]\d{9}\b',
        "id_card": r'\b[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b',
    }
    
    for pattern_name, pattern in patterns.items():
        matches = re.findall(pattern, content, re.IGNORECASE)
        if matches:
            findings.append({
                "type": pattern_name,
                "count": len(matches),
                "severity": "high" if pattern_name in ["api_key", "password", "secret", "aws_key", "private_key"] else "medium"
            })
    
    # 计算风险等级
    high_count = sum(1 for f in findings if f["severity"] == "high")
    medium_count = sum(1 for f in findings if f["severity"] == "medium")
    
    if high_count > 0:
        risk_level = "high"
    elif medium_count > 2:
        risk_level = "medium"
    elif medium_count > 0:
        risk_level = "low"
    else:
        risk_level = "none"
    
    return {
        "findings": findings,
        "total_findings": len(findings),
        "risk_level": risk_level,
        "recommendation": "Review and remove sensitive information" if findings else "No sensitive information detected"
    }


# ========== 文件搜索技能 ==========

@skill(
    skill_id="file_search",
    name="文件搜索",
    description="在目录中搜索文件，支持内容搜索和正则匹配",
    parameters=[
        SkillParameter(name="directory", type="string", description="搜索目录"),
        SkillParameter(name="pattern", type="string", description="搜索模式（文件名或内容）"),
        SkillParameter(name="search_type", type="string", description="搜索类型", default="filename", enum=["filename", "content", "regex"]),
        SkillParameter(name="extensions", type="array", description="文件扩展名过滤", required=False),
        SkillParameter(name="max_depth", type="integer", description="最大搜索深度", required=False, default=5),
        SkillParameter(name="max_results", type="integer", description="最大结果数", required=False, default=100),
        SkillParameter(name="case_sensitive", type="boolean", description="是否区分大小写", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=120.0,
    tags=["file", "search", "find"]
)
async def file_search_skill(
    directory: str,
    pattern: str,
    search_type: str = "filename",
    extensions: Optional[List[str]] = None,
    max_depth: int = 5,
    max_results: int = 100,
    case_sensitive: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文件搜索技能 - 生产级增强版"""
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-search-{uuid.uuid4().hex[:12]}"
    skill_id = "file_search"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 安全检查
        path_ok, path_error = FileSecurityChecker.validate_path(directory, config)
        if not path_ok:
            return {"success": False, "error": path_error, "trace_id": trace_id}
        
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            return {"success": False, "error": f"Directory not found: {directory}", "trace_id": trace_id}
        
        # 3. 执行搜索
        results = []
        files_scanned = 0
        regex = None
        search_pattern = ""
        
        # 编译正则或搜索模式
        if search_type == "regex":
            flags = 0 if case_sensitive else re.IGNORECASE
            regex = re.compile(pattern, flags)
        else:
            search_pattern = pattern if case_sensitive else pattern.lower()
        
        def should_include_file(file_path: Path) -> bool:
            if extensions:
                return file_path.suffix.lower() in [e.lower() if e.startswith('.') else f'.{e.lower()}' for e in extensions]
            return file_path.suffix.lower() in config.allowed_extensions
        
        for root, dirs, files in os.walk(directory):
            # 深度限制
            depth = len(Path(root).relative_to(directory).parts)
            if depth > max_depth:
                dirs.clear()
                continue
            
            for file_name in files:
                if len(results) >= max_results:
                    break
                
                file_path = Path(root) / file_name
                files_scanned += 1
                
                if not should_include_file(file_path):
                    continue
                
                match_info = None
                
                if search_type == "filename":
                    check_name = file_name if case_sensitive else file_name.lower()
                    if search_pattern in check_name:
                        match_info = {"match_type": "filename"}
                        
                elif search_type == "content":
                    try:
                        if file_path.stat().st_size <= config.max_file_size:
                            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                                content = f.read()
                            check_content = content if case_sensitive else content.lower()
                            if search_pattern in check_content:
                                # 找到匹配行
                                lines_with_match = []
                                for i, line in enumerate(content.split('\n'), 1):
                                    check_line = line if case_sensitive else line.lower()
                                    if search_pattern in check_line:
                                        lines_with_match.append({"line": i, "content": line[:200]})
                                        if len(lines_with_match) >= 5:
                                            break
                                match_info = {"match_type": "content", "matches": lines_with_match}
                    except (IOError, OSError):
                        pass
                        
                elif search_type == "regex":
                    # 先检查文件名
                    if regex.search(file_name):
                        match_info = {"match_type": "filename"}
                    else:
                        # 检查内容
                        try:
                            if file_path.stat().st_size <= config.max_file_size:
                                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                                    content = f.read()
                                if regex.search(content):
                                    matches = []
                                    for i, line in enumerate(content.split('\n'), 1):
                                        if regex.search(line):
                                            matches.append({"line": i, "content": line[:200]})
                                            if len(matches) >= 5:
                                                break
                                    match_info = {"match_type": "content", "matches": matches}
                        except (IOError, OSError):
                            pass
                
                if match_info:
                    results.append({
                        "path": str(file_path.absolute()),
                        "name": file_name,
                        "size": file_path.stat().st_size,
                        "modified": datetime.fromtimestamp(file_path.stat().st_mtime).isoformat(),
                        **match_info
                    })
            
            if len(results) >= max_results:
                break
        
        # 4. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "results": results,
            "total_matches": len(results),
            "files_scanned": files_scanned,
            "truncated": len(results) >= max_results,
            "search_type": search_type,
            "pattern": pattern,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File search error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"File search failed: {str(e)}") from e


# ========== 文件复制技能 ==========

@skill(
    skill_id="file_copy",
    name="文件复制",
    description="复制文件或目录",
    parameters=[
        SkillParameter(name="source", type="string", description="源路径"),
        SkillParameter(name="destination", type="string", description="目标路径"),
        SkillParameter(name="overwrite", type="boolean", description="是否覆盖", required=False, default=False),
        SkillParameter(name="preserve_metadata", type="boolean", description="保留元数据", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=120.0,
    tags=["file", "copy", "io"]
)
async def file_copy_skill(
    source: str,
    destination: str,
    overwrite: bool = False,
    preserve_metadata: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文件复制技能 - 生产级增强版"""
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-copy-{uuid.uuid4().hex[:12]}"
    skill_id = "file_copy"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 安全检查
        for path in [source, destination]:
            path_ok, path_error = FileSecurityChecker.validate_path(path, config)
            if not path_ok:
                return {"success": False, "error": path_error, "trace_id": trace_id}
        
        src_path = Path(source)
        dst_path = Path(destination)
        
        # 3. 检查源文件
        if not src_path.exists():
            return {"success": False, "error": f"Source not found: {source}", "trace_id": trace_id}
        
        # 4. 检查目标
        if dst_path.exists() and not overwrite:
            return {"success": False, "error": f"Destination exists: {destination}", "trace_id": trace_id}
        
        # 5. 执行复制
        bytes_copied = 0
        files_copied = 0
        
        if src_path.is_file():
            # 复制文件
            if preserve_metadata:
                shutil.copy2(src_path, dst_path)
            else:
                shutil.copy(src_path, dst_path)
            bytes_copied = src_path.stat().st_size
            files_copied = 1
        else:
            # 复制目录
            if dst_path.exists():
                shutil.rmtree(dst_path)
            
            if preserve_metadata:
                shutil.copytree(src_path, dst_path)
            else:
                shutil.copytree(src_path, dst_path, copy_function=shutil.copy)
            
            # 统计
            for root, _, files in os.walk(dst_path):
                for f in files:
                    fp = Path(root) / f
                    bytes_copied += fp.stat().st_size
                    files_copied += 1
        
        # 6. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        result = {
            "success": True,
            "source": str(src_path.absolute()),
            "destination": str(dst_path.absolute()),
            "bytes_copied": bytes_copied,
            "bytes_human": _format_size(bytes_copied),
            "files_copied": files_copied,
            "is_directory": src_path.is_dir(),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
        # 7. 审计日志
        if monitoring and config.enable_audit:
            await monitoring.audit.log(
                action="file_skill.copy",
                user_id=user_id or "anonymous",
                resource_type="file",
                resource_id=str(src_path.absolute()),
                success=True,
                details={"destination": str(dst_path.absolute()), "size": bytes_copied}
            )
        
        logger.info("File copy completed: %s -> %s, size=%d", source, destination, bytes_copied)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File copy error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"File copy failed: {str(e)}") from e


# ========== 文件压缩技能 ==========

@skill(
    skill_id="file_compress",
    name="文件压缩",
    description="压缩文件或目录为ZIP/GZIP格式",
    parameters=[
        SkillParameter(name="source", type="string", description="源路径（文件或目录）"),
        SkillParameter(name="output", type="string", description="输出文件路径"),
        SkillParameter(name="format", type="string", description="压缩格式", default="zip", enum=["zip", "gzip"]),
        SkillParameter(name="compression_level", type="integer", description="压缩级别(1-9)", required=False, default=6),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=300.0,
    tags=["file", "compress", "zip"]
)
async def file_compress_skill(
    source: str,
    output: str,
    format: str = "zip",  # pylint: disable=redefined-builtin
    compression_level: int = 6,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文件压缩技能 - 生产级增强版"""
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"file-compress-{uuid.uuid4().hex[:12]}"
    skill_id = "file_compress"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 安全检查
        for path in [source, output]:
            # 对于压缩，放宽扩展名限制
            path_ok, path_error = FileSecurityChecker.check_path_traversal(path)
            if not path_ok:
                return {"success": False, "error": path_error, "trace_id": trace_id}
        
        src_path = Path(source)
        out_path = Path(output)
        
        # 3. 检查源文件
        if not src_path.exists():
            return {"success": False, "error": f"Source not found: {source}", "trace_id": trace_id}
        
        # 4. 创建输出目录
        out_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 5. 执行压缩
        original_size = 0
        files_count = 0
        
        if format == "zip":
            with zipfile.ZipFile(out_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=compression_level) as zf:
                if src_path.is_file():
                    zf.write(src_path, src_path.name)
                    original_size = src_path.stat().st_size
                    files_count = 1
                else:
                    for root, _, files in os.walk(src_path):
                        for file in files:
                            file_path = Path(root) / file
                            arcname = file_path.relative_to(src_path)
                            zf.write(file_path, arcname)
                            original_size += file_path.stat().st_size
                            files_count += 1
                            
        elif format == "gzip":
            if src_path.is_dir():
                return {"success": False, "error": "GZIP only supports single files", "trace_id": trace_id}
            
            with open(src_path, 'rb') as f_in:
                with gzip.open(out_path, 'wb', compresslevel=compression_level) as f_out:
                    shutil.copyfileobj(f_in, f_out)
            original_size = src_path.stat().st_size
            files_count = 1
        
        # 6. 计算压缩比
        compressed_size = out_path.stat().st_size
        compression_ratio = round(compressed_size / original_size, 4) if original_size > 0 else 0
        
        # 7. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "source": str(src_path.absolute()),
            "output": str(out_path.absolute()),
            "format": format,
            "original_size": original_size,
            "compressed_size": compressed_size,
            "compression_ratio": compression_ratio,
            "savings_percent": round((1 - compression_ratio) * 100, 2),
            "files_count": files_count,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("File compress error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"File compress failed: {str(e)}") from e


# ========== 目录列表技能 ==========

@skill(
    skill_id="dir_list",
    name="目录列表",
    description="列出目录内容",
    parameters=[
        SkillParameter(name="directory", type="string", description="目录路径"),
        SkillParameter(name="recursive", type="boolean", description="是否递归", required=False, default=False),
        SkillParameter(name="max_depth", type="integer", description="最大深度", required=False, default=3),
        SkillParameter(name="include_hidden", type="boolean", description="包含隐藏文件", required=False, default=False),
        SkillParameter(name="sort_by", type="string", description="排序方式", required=False, default="name", enum=["name", "size", "modified"]),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=60.0,
    tags=["file", "directory", "list"]
)
async def dir_list_skill(
    directory: str,
    recursive: bool = False,
    max_depth: int = 3,
    include_hidden: bool = False,
    sort_by: str = "name",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """目录列表技能 - 生产级增强版"""
    start_time = time.time()
    config = get_file_skill_config()
    trace_id = f"dir-list-{uuid.uuid4().hex[:12]}"
    skill_id = "dir_list"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 安全检查
        path_ok, path_error = FileSecurityChecker.validate_path(directory, config)
        if not path_ok:
            return {"success": False, "error": path_error, "trace_id": trace_id}
        
        dir_path = Path(directory)
        
        if not dir_path.exists():
            return {"success": False, "error": f"Directory not found: {directory}", "trace_id": trace_id}
        
        if not dir_path.is_dir():
            return {"success": False, "error": f"Not a directory: {directory}", "trace_id": trace_id}
        
        # 3. 列出内容
        items = []
        total_size = 0
        
        def process_path(path: Path, current_depth: int = 0):
            nonlocal total_size
            
            if recursive and current_depth > max_depth:
                return
            
            try:
                for item in path.iterdir():
                    # 跳过隐藏文件
                    if not include_hidden and item.name.startswith('.'):
                        continue
                    
                    try:
                        stat = item.stat()
                        item_info = {
                            "name": item.name,
                            "path": str(item.absolute()),
                            "type": "directory" if item.is_dir() else "file",
                            "size": stat.st_size if item.is_file() else 0,
                            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                        }
                        
                        if item.is_file():
                            item_info["extension"] = item.suffix
                            total_size += stat.st_size
                        
                        items.append(item_info)
                        
                        # 递归处理子目录
                        if recursive and item.is_dir():
                            process_path(item, current_depth + 1)
                            
                    except (PermissionError, OSError):
                        pass
            except PermissionError:
                pass
        
        process_path(dir_path)
        
        # 4. 排序
        if sort_by == "size":
            items.sort(key=lambda x: x["size"], reverse=True)
        elif sort_by == "modified":
            items.sort(key=lambda x: x["modified"], reverse=True)
        else:
            items.sort(key=lambda x: (x["type"] != "directory", x["name"].lower()))
        
        # 5. 统计
        files = [i for i in items if i["type"] == "file"]
        dirs = [i for i in items if i["type"] == "directory"]
        
        # 6. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        return {
            "success": True,
            "directory": str(dir_path.absolute()),
            "items": items[:1000],  # 限制返回数量
            "total_items": len(items),
            "files_count": len(files),
            "directories_count": len(dirs),
            "total_size": total_size,
            "total_size_human": _format_size(total_size),
            "truncated": len(items) > 1000,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Dir list error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Dir list failed: {str(e)}") from e


# ========== 健康检查技能 ==========

@skill(
    skill_id="file_skill_health",
    name="文件技能健康检查",
    description="检查文件技能的健康状态",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=10.0,
    tags=["health", "status"]
)
async def file_skill_health(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文件技能健康检查"""
    config = get_file_skill_config()
    
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "config": {
            "sandbox_enabled": config.enable_sandbox,
            "rbac_enabled": config.enable_rbac,
            "cache_enabled": config.enable_cache,
            "backup_enabled": config.enable_backup,
            "atomic_write_enabled": config.enable_atomic_write,
            "max_file_size": _format_size(config.max_file_size),
            "sandbox_dirs": config.sandbox_dirs
        },
        "cache_stats": _file_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 检查租户配额
    if config.tenant_quota_enabled and tenant_id:
        quota = _get_tenant_quota(tenant_id)
        health_status["quota"] = {
            "used": quota.current_day_operations,
            "limit": quota.max_operations_per_day,
            "bytes_read": quota.total_bytes_read,
            "bytes_written": quota.total_bytes_written,
            "last_reset": quota.last_reset_day.isoformat()
        }
    
    # 检查沙箱目录
    sandbox_status = []
    for sandbox_dir in config.sandbox_dirs:
        sandbox_status.append({
            "path": sandbox_dir,
            "exists": os.path.exists(sandbox_dir),
            "writable": os.access(sandbox_dir, os.W_OK) if os.path.exists(sandbox_dir) else False
        })
    health_status["sandbox_dirs_status"] = sandbox_status
    
    # 检查备份目录
    if config.enable_backup:
        health_status["backup_dir"] = {
            "path": config.backup_dir,
            "exists": os.path.exists(config.backup_dir),
            "writable": os.access(config.backup_dir, os.W_OK) if os.path.exists(config.backup_dir) else False
        }
    
    return health_status


@skill(
    skill_id="file_skill_stats",
    name="文件技能统计",
    description="获取文件技能的使用统计",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.FILE,
    timeout=10.0,
    tags=["stats", "metrics"]
)
async def file_skill_stats(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文件技能使用统计"""
    stats = {
        "timestamp": datetime.now().isoformat(),
        "cache": _file_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 收集租户统计
    if tenant_id == "admin":
        tenant_stats = {}
        for tid, quota in _tenant_quotas.items():
            tenant_stats[tid] = {
                "operations": quota.current_day_operations,
                "bytes_read": quota.total_bytes_read,
                "bytes_written": quota.total_bytes_written,
                "quota_limit": quota.max_operations_per_day
            }
        stats["all_tenants"] = tenant_stats
    else:
        quota = _get_tenant_quota(tenant_id)
        stats["tenant_stats"] = {
            "operations": quota.current_day_operations,
            "bytes_read": quota.total_bytes_read,
            "bytes_read_human": _format_size(quota.total_bytes_read),
            "bytes_written": quota.total_bytes_written,
            "bytes_written_human": _format_size(quota.total_bytes_written),
            "quota_limit": quota.max_operations_per_day,
            "quota_remaining": quota.max_operations_per_day - quota.current_day_operations
        }
    
    return stats


# ========== 辅助函数 ==========

def _format_size(size: int) -> str:
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"


def _analyze_code(content: str, extension: str) -> Dict[str, Any]:
    """分析代码"""
    lines = content.split('\n')

    # 注释行（简化检测）
    comment_patterns = {
        '.py': r'^\s*#',
        '.js': r'^\s*//|^\s*/\*',
        '.ts': r'^\s*//|^\s*/\*',
        '.java': r'^\s*//|^\s*/\*',
        '.c': r'^\s*//|^\s*/\*',
        '.cpp': r'^\s*//|^\s*/\*',
        '.go': r'^\s*//|^\s*/\*',
        '.rs': r'^\s*//|^\s*/\*',
        '.rb': r'^\s*#',
        '.php': r'^\s*//|^\s*#|^\s*/\*',
        '.sh': r'^\s*#',
    }

    pattern = comment_patterns.get(extension.lower(), r'^\s*#|^\s*//')
    comment_lines = len([line for line in lines if re.match(pattern, line)])

    # 空行
    blank_lines = len([line for line in lines if not line.strip()])

    # 代码行
    code_lines = len(lines) - comment_lines - blank_lines

    # 函数/方法检测（简化）
    function_patterns = {
        '.py': r'^\s*(?:async\s+)?def\s+\w+',
        '.js': r'^\s*(function\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:\(|async))',
        '.ts': r'^\s*(function\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:\(|async))',
        '.java': r'^\s*(?:public|private|protected)?\s*(?:static)?\s*\w+\s+\w+\s*\(',
        '.go': r'^\s*func\s+',
        '.rs': r'^\s*(?:pub\s+)?fn\s+\w+',
        '.rb': r'^\s*def\s+\w+',
    }

    func_pattern = function_patterns.get(extension.lower())
    function_count = 0
    if func_pattern:
        function_count = len([line for line in lines if re.match(func_pattern, line)])

    # 类检测
    class_patterns = {
        '.py': r'^\s*class\s+\w+',
        '.java': r'^\s*(?:public|private)?\s*(?:abstract\s+)?class\s+\w+',
        '.ts': r'^\s*(?:export\s+)?(?:abstract\s+)?class\s+\w+',
        '.js': r'^\s*class\s+\w+',
        '.rs': r'^\s*(?:pub\s+)?(?:struct|enum|impl)\s+\w+',
        '.rb': r'^\s*class\s+\w+',
    }

    class_pattern = class_patterns.get(extension.lower())
    class_count = 0
    if class_pattern:
        class_count = len([line for line in lines if re.match(class_pattern, line)])

    # 导入语句
    import_patterns = {
        '.py': r'^\s*(?:from\s+\S+\s+)?import\s+',
        '.js': r'^\s*import\s+',
        '.ts': r'^\s*import\s+',
        '.java': r'^\s*import\s+',
        '.go': r'^\s*import\s+',
        '.rs': r'^\s*use\s+',
    }
    
    import_pattern = import_patterns.get(extension.lower())
    import_count = 0
    if import_pattern:
        import_count = len([line for line in lines if re.match(import_pattern, line)])

    # TODO/FIXME检测
    todo_pattern = r'(?:TODO|FIXME|XXX|HACK|BUG)[\s:]+.*'
    todos = re.findall(todo_pattern, content, re.IGNORECASE)

    return {
        "code_lines": code_lines,
        "comment_lines": comment_lines,
        "blank_lines": blank_lines,
        "function_count": function_count,
        "class_count": class_count,
        "import_count": import_count,
        "todo_count": len(todos),
        "todos": todos[:10],  # 最多返回10个
        "comment_ratio": round(comment_lines / len(lines), 4) if lines else 0,
        "avg_line_length": round(sum(len(line) for line in lines) / len(lines), 2) if lines else 0,
        "max_line_length": max(len(line) for line in lines) if lines else 0,
    }


def _analyze_text(content: str) -> Dict[str, Any]:
    """分析文本"""
    # 段落
    paragraphs = [p for p in content.split('\n\n') if p.strip()]

    # 句子
    sentences = re.split(r'[.!?。！？]+', content)
    sentences = [s for s in sentences if s.strip()]

    # 词频
    words = re.findall(r'\w+', content.lower())
    word_count: Dict[str, int] = {}
    for word in words:
        word_count[word] = word_count.get(word, 0) + 1

    # 最常见的词
    sorted_words = sorted(word_count.items(), key=lambda x: x[1], reverse=True)
    top_words = sorted_words[:20]

    # 计算可读性指标（简化版）
    avg_word_length = sum(len(w) for w in words) / len(words) if words else 0
    avg_sentence_length = len(words) / len(sentences) if sentences else 0

    # 中文字符统计
    chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', content))
    
    # 英文字符统计
    english_chars = len(re.findall(r'[a-zA-Z]', content))

    return {
        "paragraph_count": len(paragraphs),
        "sentence_count": len(sentences),
        "word_count": len(words),
        "unique_words": len(word_count),
        "chinese_chars": chinese_chars,
        "english_chars": english_chars,
        "average_word_length": round(avg_word_length, 2),
        "average_sentence_length": round(avg_sentence_length, 2),
        "vocabulary_richness": round(len(word_count) / len(words), 4) if words else 0,
        "top_words": [{"word": w, "count": c} for w, c in top_words]
    }


# ========== 注册技能 ==========

async def register_file_skills():
    """注册所有文件技能"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        (file_read_skill, file_read_skill._skill_metadata),
        (file_write_skill, file_write_skill._skill_metadata),
        (file_analyze_skill, file_analyze_skill._skill_metadata),
        (file_search_skill, file_search_skill._skill_metadata),
        (file_copy_skill, file_copy_skill._skill_metadata),
        (file_compress_skill, file_compress_skill._skill_metadata),
        (dir_list_skill, dir_list_skill._skill_metadata),
        (file_skill_health, file_skill_health._skill_metadata),
        (file_skill_stats, file_skill_stats._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
        logger.info("Registered file skill: %s", metadata.skill_id)
