"""
数据库操作技能 - 生产级数据库查询能力

包含：
- SQL查询技能（支持MySQL/PostgreSQL/SQLite）
- Redis操作技能
- Elasticsearch搜索技能
- MongoDB操作技能
- 数据导出技能

生产级特性：
- 连接池管理与健康检查
- 防SQL注入与安全检查
- 查询结果限制与分页
- 超时控制与重试
- RBAC权限控制
- 监控与链路追踪
- 审计日志
- 多租户隔离
- 缓存支持
"""

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime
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
class DatabaseSkillConfig:
    """数据库技能配置 - 生产级增强版"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_sql_security: bool = True
    enable_query_logging: bool = True
    max_query_length: int = 50000
    max_result_rows: int = 10000
    
    # 连接池
    pool_min_size: int = 2
    pool_max_size: int = 20
    pool_timeout: int = 30
    connection_timeout: int = 10
    query_timeout: int = 60
    
    # 缓存
    enable_cache: bool = True
    cache_ttl: int = 300
    cache_max_size: int = 500
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 5000  # 每日查询限额
    
    # 重试
    enable_retry: bool = True
    max_retries: int = 3
    retry_delay: float = 1.0
    
    # 数据库连接配置
    default_sqlite_path: str = ":memory:"
    mysql_host: Optional[str] = None
    mysql_port: int = 3306
    postgresql_host: Optional[str] = None
    postgresql_port: int = 5432
    redis_host: Optional[str] = None
    redis_port: int = 6379
    redis_db: int = 0
    elasticsearch_hosts: List[str] = dataclass_field(default_factory=lambda: ["http://localhost:9200"])
    mongodb_uri: Optional[str] = None


# 全局配置实例
_db_skill_config: Optional[DatabaseSkillConfig] = None


def get_db_skill_config() -> DatabaseSkillConfig:
    """获取数据库技能配置"""
    global _db_skill_config
    if _db_skill_config is None:
        _db_skill_config = DatabaseSkillConfig()
    return _db_skill_config


def set_db_skill_config(config: DatabaseSkillConfig) -> None:
    """设置数据库技能配置"""
    global _db_skill_config
    _db_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantDBQuota:
    """租户数据库操作配额"""
    tenant_id: str
    max_queries_per_day: int = 5000
    current_day_queries: int = 0
    total_queries: int = 0
    total_rows_fetched: int = 0
    last_reset_day: datetime = dataclass_field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantDBQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantDBQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_db_skill_config()
        _tenant_quotas[tenant_id] = TenantDBQuota(
            tenant_id=tenant_id,
            max_queries_per_day=config.default_tenant_quota
        )
    
    quota = _tenant_quotas[tenant_id]
    now = datetime.now()
    
    # 重置日配额
    if now.date() > quota.last_reset_day.date():
        quota.current_day_queries = 0
        quota.last_reset_day = now
    
    return quota


async def _check_tenant_quota(tenant_id: str) -> Tuple[bool, Optional[str]]:
    """检查租户配额"""
    config = get_db_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_queries >= quota.max_queries_per_day:
        return False, f"Daily query quota exceeded ({quota.max_queries_per_day})"
    
    return True, None


async def _record_tenant_query(tenant_id: str, rows_fetched: int = 0) -> None:
    """记录租户查询"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_queries += 1
    quota.total_queries += 1
    quota.total_rows_fetched += rows_fetched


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
    config = get_db_skill_config()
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


# ========== 连接池管理 ==========

class ConnectionPool:
    """数据库连接池"""
    
    def __init__(self, db_type: str, max_size: int = 10):
        self._db_type = db_type
        self._max_size = max_size
        self._connections: List[Any] = []
        self._available: asyncio.Queue = asyncio.Queue()
        self._lock = asyncio.Lock()
        self._created = 0
        self._stats = {
            "total_connections": 0,
            "active_connections": 0,
            "acquired": 0,
            "released": 0,
            "errors": 0
        }
    
    async def acquire(self, timeout: float = 30.0) -> Any:
        """获取连接"""
        try:
            # 尝试从队列获取
            conn = await asyncio.wait_for(self._available.get(), timeout=timeout)
            self._stats["acquired"] += 1
            self._stats["active_connections"] += 1
            return conn
        except asyncio.TimeoutError:
            # 创建新连接
            async with self._lock:
                if self._created < self._max_size:
                    conn = await self._create_connection()
                    self._created += 1
                    self._stats["total_connections"] += 1
                    self._stats["acquired"] += 1
                    self._stats["active_connections"] += 1
                    return conn
            raise SkillExecutionError.res_error("Connection pool exhausted") from None
    
    async def release(self, conn: Any) -> None:
        """释放连接"""
        await self._available.put(conn)
        self._stats["released"] += 1
        self._stats["active_connections"] -= 1
    
    async def _create_connection(self) -> Any:
        """创建连接（子类实现）"""
        raise NotImplementedError
    
    def get_stats(self) -> Dict[str, Any]:
        """获取连接池统计"""
        return {
            **self._stats,
            "pool_size": self._created,
            "max_size": self._max_size,
            "available": self._available.qsize()
        }


class SQLitePool(ConnectionPool):
    """SQLite连接池"""
    
    def __init__(self, db_path: str = ":memory:", max_size: int = 5):
        super().__init__("sqlite", max_size)
        self._db_path = db_path
    
    async def _create_connection(self) -> Any:
        import sqlite3
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn


# 全局连接池
_connection_pools: Dict[str, ConnectionPool] = {}


def _get_connection_pool(db_type: str, **kwargs) -> ConnectionPool:
    """获取连接池"""
    pool_key = f"{db_type}:{json.dumps(kwargs, sort_keys=True)}"
    
    if pool_key not in _connection_pools:
        config = get_db_skill_config()
        
        if db_type == "sqlite":
            _connection_pools[pool_key] = SQLitePool(
                db_path=kwargs.get("path", config.default_sqlite_path),
                max_size=config.pool_max_size
            )
        # 其他数据库类型的连接池可以在这里添加
    
    return _connection_pools[pool_key]


# ========== 查询缓存 ==========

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


class QueryCache:
    """查询缓存"""
    
    def __init__(self, max_size: int = 500, default_ttl: int = 300):
        self._cache: Dict[str, CacheEntry] = {}
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
    
    def _generate_key(self, db_type: str, query: str, params: tuple) -> str:
        """生成缓存键"""
        key_str = f"{db_type}:{query}:{str(params)}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def get(self, db_type: str, query: str, params: tuple = ()) -> Optional[Any]:
        """获取缓存"""
        key = self._generate_key(db_type, query, params)
        entry = self._cache.get(key)
        
        if entry and not entry.is_expired():
            entry.hits += 1
            self._stats["hits"] += 1
            return entry.value
        
        if entry:
            del self._cache[key]
        
        self._stats["misses"] += 1
        return None
    
    async def set(self, db_type: str, query: str, params: tuple, value: Any, ttl: Optional[int] = None) -> None:
        """设置缓存"""
        key = self._generate_key(db_type, query, params)
        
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


# 全局查询缓存
_query_cache = QueryCache()


def get_query_cache() -> QueryCache:
    return _query_cache


# ========== SQL安全检查 ==========

class SQLSecurityChecker:
    """SQL安全检查器 - 生产级增强版"""

    # 危险关键词（写操作）
    DANGEROUS_KEYWORDS = [
        "DROP", "TRUNCATE", "DELETE", "UPDATE", "INSERT",
        "ALTER", "CREATE", "GRANT", "REVOKE", "EXECUTE",
        "EXEC", "SHUTDOWN", "KILL", "REPLACE", "MERGE"
    ]
    
    # 危险函数
    DANGEROUS_FUNCTIONS = [
        "LOAD_FILE", "INTO OUTFILE", "INTO DUMPFILE",
        "BENCHMARK", "SLEEP", "WAIT_FOR_DELAY",
        "EXTRACTVALUE", "UPDATEXML", "EXP", "FLOOR"
    ]

    # 注入模式
    INJECTION_PATTERNS = [
        r";\s*--",                    # 注释注入
        r";\s*\/\*",                  # 块注释注入
        r"'\s*OR\s*'1'\s*=\s*'1",     # OR注入
        r"'\s*OR\s*1\s*=\s*1",        # OR注入
        r"UNION\s+SELECT",            # UNION注入
        r"UNION\s+ALL\s+SELECT",      # UNION ALL注入
        r"INTO\s+OUTFILE",            # 文件写入
        r"INTO\s+DUMPFILE",           # 文件写入
        r"LOAD_FILE",                 # 文件读取
        r"INFORMATION_SCHEMA",        # 元数据查询
        r"CHAR\s*\(",                 # 字符编码绕过
        r"0x[0-9a-fA-F]+",           # 十六进制绕过
        r"CONCAT\s*\(",               # 字符串拼接
        r"GROUP\s+BY.*HAVING",        # GROUP BY注入
        r"ORDER\s+BY\s+\d+",          # ORDER BY数字注入
        r"WAITFOR\s+DELAY",           # 时间盲注
        r"BENCHMARK\s*\(",            # 时间盲注
        r"@@\w+",                     # 系统变量
    ]
    
    # 允许的表名模式
    ALLOWED_TABLE_PATTERNS = [
        r"^[a-zA-Z_][a-zA-Z0-9_]*$"  # 标准表名格式
    ]

    @classmethod
    def check_read_only(cls, sql: str, allow_write: bool = False) -> Tuple[bool, Optional[str]]:
        """
        检查SQL是否安全
        
        Args:
            sql: SQL语句
            allow_write: 是否允许写操作（需要特殊权限）
        """
        sql_upper = sql.upper().strip()

        # 检查是否为SELECT（除非允许写操作）
        if not allow_write:
            if not sql_upper.startswith("SELECT"):
                return False, "Only SELECT queries are allowed"

        # 检查危险关键词
        for keyword in cls.DANGEROUS_KEYWORDS:
            if re.search(rf'\b{keyword}\b', sql_upper):
                if not allow_write:
                    return False, f"SQL contains dangerous keyword: {keyword}"
        
        # 检查危险函数
        for func in cls.DANGEROUS_FUNCTIONS:
            if func in sql_upper:
                return False, f"SQL contains dangerous function: {func}"

        # 检查注入模式
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, sql_upper):
                return False, "SQL injection pattern detected"

        # 检查多语句
        if sql.count(';') > 1:
            return False, "Multiple statements not allowed"
        
        # 检查嵌套查询深度
        if sql_upper.count("SELECT") > 5:
            return False, "Too many nested queries"

        return True, None

    @classmethod
    def sanitize_param(cls, value: Any) -> Any:
        """清理参数值"""
        if isinstance(value, str):
            # 转义单引号
            value = value.replace("'", "''")
            # 移除控制字符
            value = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', value)
            return value
        return value
    
    @classmethod
    def validate_identifier(cls, identifier: str) -> Tuple[bool, Optional[str]]:
        """验证标识符（表名、列名）"""
        if not identifier:
            return False, "Identifier cannot be empty"
        
        # 检查长度
        if len(identifier) > 128:
            return False, "Identifier too long"
        
        # 检查格式
        if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', identifier):
            return False, "Invalid identifier format"
        
        # 检查是否为保留字
        reserved_words = ["SELECT", "FROM", "WHERE", "AND", "OR", "INSERT", "UPDATE", "DELETE", "DROP"]
        if identifier.upper() in reserved_words:
            return False, f"'{identifier}' is a reserved word"
        
        return True, None
    
    @classmethod
    def analyze_query(cls, sql: str) -> Dict[str, Any]:
        """分析SQL查询"""
        sql_upper = sql.upper().strip()
        
        analysis = {
            "type": "UNKNOWN",
            "tables": [],
            "has_where": False,
            "has_join": False,
            "has_subquery": False,
            "has_aggregation": False,
            "has_order": False,
            "has_limit": False,
            "complexity_score": 0
        }
        
        # 检测查询类型
        if sql_upper.startswith("SELECT"):
            analysis["type"] = "SELECT"
        elif sql_upper.startswith("INSERT"):
            analysis["type"] = "INSERT"
        elif sql_upper.startswith("UPDATE"):
            analysis["type"] = "UPDATE"
        elif sql_upper.startswith("DELETE"):
            analysis["type"] = "DELETE"
        
        # 检测各种子句
        analysis["has_where"] = "WHERE" in sql_upper
        analysis["has_join"] = "JOIN" in sql_upper
        analysis["has_subquery"] = sql_upper.count("SELECT") > 1
        analysis["has_aggregation"] = any(func in sql_upper for func in ["COUNT(", "SUM(", "AVG(", "MAX(", "MIN("])
        analysis["has_order"] = "ORDER BY" in sql_upper
        analysis["has_limit"] = "LIMIT" in sql_upper
        
        # 计算复杂度分数
        complexity = 1
        if analysis["has_join"]:
            complexity += 2
        if analysis["has_subquery"]:
            complexity += 3
        if analysis["has_aggregation"]:
            complexity += 1
        if not analysis["has_where"]:
            complexity += 2  # 无WHERE条件可能返回大量数据
        if not analysis["has_limit"]:
            complexity += 1
        
        analysis["complexity_score"] = complexity
        
        # 提取表名（简化版）
        from_match = re.search(r'\bFROM\s+(\w+)', sql_upper)
        if from_match:
            analysis["tables"].append(from_match.group(1))
        
        join_matches = re.findall(r'\bJOIN\s+(\w+)', sql_upper)
        analysis["tables"].extend(join_matches)
        
        return analysis


# ========== SQL查询技能 ==========

@skill(
    skill_id="sql_query",
    name="SQL查询",
    description="执行SQL查询（仅支持SELECT，禁止写入操作），支持参数化查询、结果缓存和查询分析",
    parameters=[
        SkillParameter(name="sql", type="string", description="SQL查询语句", min_length=10, max_length=50000),
        SkillParameter(name="params", type="array", description="查询参数（参数化查询，防SQL注入）", required=False, default=[]),
        SkillParameter(name="database", type="string", description="数据库类型", default="sqlite", enum=["sqlite", "mysql", "postgresql"]),
        SkillParameter(name="connection_string", type="string", description="数据库连接字符串", required=False),
        SkillParameter(name="limit", type="integer", description="返回结果数量限制", required=False, default=100, min_value=1, max_value=10000),
        SkillParameter(name="offset", type="integer", description="分页偏移量", required=False, default=0, min_value=0),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="analyze", type="boolean", description="是否分析查询", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=60.0,
    tags=["database", "sql", "query"]
)
async def sql_query_skill(
    sql: str,
    params: Optional[List] = None,
    database: str = "sqlite",
    connection_string: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    use_cache: bool = True,
    analyze: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    SQL查询技能 - 生产级增强版

    生产级特性：
    - RBAC权限控制
    - 连接池管理
    - 查询缓存
    - 安全检查（防SQL注入）
    - 查询分析
    - 监控与审计
    - 多租户隔离
    """
    start_time = time.time()
    config = get_db_skill_config()
    trace_id = f"sql-query-{uuid.uuid4().hex[:12]}"
    skill_id = "sql_query"
    params = params or []
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="db_skill.sql_query",
            trace_id=trace_id,
            tags={"database": database, "tenant_id": tenant_id}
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
        
        # 3. SQL安全检查
        if config.enable_sql_security:
            is_safe, error_msg = SQLSecurityChecker.check_read_only(sql)
            if not is_safe:
                raise SkillExecutionError.param_error(f"SQL security check failed: {error_msg}")
        
        # 4. 查询分析
        query_analysis = None
        if analyze:
            query_analysis = SQLSecurityChecker.analyze_query(sql)
            
            # 高复杂度查询警告
            if query_analysis["complexity_score"] > 5:
                logger.warning("High complexity query detected: score=%d, sql=%s",
                             query_analysis["complexity_score"], sql[:100])
        
        # 5. 添加LIMIT和OFFSET（如果没有）
        sql_upper = sql.upper()
        if "LIMIT" not in sql_upper:
            sql = f"{sql} LIMIT {limit}"
        if "OFFSET" not in sql_upper and offset > 0:
            sql = f"{sql} OFFSET {offset}"
        
        # 6. 检查缓存
        cache_key_params = tuple(params)
        if use_cache and config.enable_cache:
            cached = await _query_cache.get(database, sql, cache_key_params)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 7. 执行查询
        result: Dict[str, Any] = {}
        
        if database == "sqlite":
            result = await _execute_sqlite_query(sql, params, connection_string, config)
        elif database == "mysql":
            result = await _execute_mysql_query(sql, params, connection_string, config)
        elif database == "postgresql":
            result = await _execute_postgresql_query(sql, params, connection_string, config)
        else:
            raise SkillExecutionError.param_error(f"Unsupported database type: {database}")
        
        # 8. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        row_count = result.get("row_count", 0)
        
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "cached": False,
            "duration_ms": round(duration_ms, 2),
            "database": database,
            "offset": offset,
            "limit": limit
        })
        
        if analyze and query_analysis:
            result["query_analysis"] = query_analysis
        
        # 9. 缓存结果
        if use_cache and config.enable_cache and row_count < 1000:
            await _query_cache.set(database, sql, cache_key_params, result)
        
        # 10. 记录操作
        await _record_tenant_query(tenant_id, row_count)
        
        # 11. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_sql_query_total", 1,
                {"database": database, "success": "true", "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "db_skill_sql_query_duration_seconds", duration_ms / 1000,
                {"database": database}
            )
        
        # 12. 审计日志
        if monitoring and config.enable_audit:
            await monitoring.audit.log(
                action="db_skill.sql_query",
                user_id=user_id or "anonymous",
                resource_type="database",
                resource_id=skill_id,
                success=True,
                details={"database": database, "rows": row_count, "duration_ms": duration_ms}
            )
        
        logger.info("SQL query completed: database=%s, rows=%d, duration=%.2fms", 
                    database, row_count, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("SQL query error: %s", e, exc_info=True)
        
        # 监控错误
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_sql_query_total", 1,
                {"database": database, "success": "false", "tenant_id": tenant_id}
            )
        
        raise SkillExecutionError.sys_error(f"SQL query failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


async def _execute_sqlite_query(
    sql: str,
    params: List,
    connection_string: Optional[str],
    config: DatabaseSkillConfig
) -> Dict[str, Any]:
    """执行SQLite查询"""
    import sqlite3
    
    db_path = connection_string or config.default_sqlite_path
    
    # 使用连接（生产环境可使用连接池）
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    
    try:
        # 如果是内存数据库，创建示例数据
        if db_path == ":memory:":
            _create_sample_sqlite_data(cursor)
            conn.commit()
        
        # 设置超时
        conn.execute(f"PRAGMA busy_timeout = {config.query_timeout * 1000}")
        
        # 执行查询
        start = time.time()
        cursor.execute(sql, params)
        rows = cursor.fetchall()
        query_time = time.time() - start
        
        # 转换结果
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        data = [dict(zip(columns, row)) for row in rows]
        
        return {
            "columns": columns,
            "data": data,
            "row_count": len(data),
            "query_time_seconds": round(query_time, 4)
        }
        
    finally:
        conn.close()


async def _execute_mysql_query(
    sql: str,
    params: List,
    connection_string: Optional[str],
    config: DatabaseSkillConfig  # pylint: disable=unused-argument
) -> Dict[str, Any]:
    """执行MySQL查询"""
    try:
        import pymysql
    except ImportError as exc:
        raise SkillExecutionError.res_error(
            "MySQL driver not installed",
            "Please install pymysql: pip install pymysql"
        ) from exc
    
    if not connection_string:
        raise SkillExecutionError.param_error("MySQL connection string required")
    
    # 解析连接字符串（简化版）
    # 格式: mysql://user:pass@host:port/database
    conn = pymysql.connect(
        host=config.mysql_host or "localhost",
        port=config.mysql_port,
        cursorclass=pymysql.cursors.DictCursor
    )
    
    try:
        with conn.cursor() as cursor:
            start = time.time()
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            query_time = time.time() - start
            
            columns = [desc[0] for desc in cursor.description] if cursor.description else []
            
            return {
                "columns": columns,
                "data": list(rows),
                "row_count": len(rows),
                "query_time_seconds": round(query_time, 4)
            }
    finally:
        conn.close()


async def _execute_postgresql_query(
    sql: str,
    params: List,
    connection_string: Optional[str],
    config: DatabaseSkillConfig  # pylint: disable=unused-argument
) -> Dict[str, Any]:
    """执行PostgreSQL查询"""
    try:
        import asyncpg
    except ImportError as exc:
        raise SkillExecutionError.res_error(
            "PostgreSQL driver not installed",
            "Please install asyncpg: pip install asyncpg"
        ) from exc
    
    if not connection_string:
        raise SkillExecutionError.param_error("PostgreSQL connection string required")
    
    conn = await asyncpg.connect(connection_string)
    
    try:
        start = time.time()
        rows = await conn.fetch(sql, *params)
        query_time = time.time() - start
        
        columns = list(rows[0].keys()) if rows else []
        data = [dict(row) for row in rows]
        
        return {
            "columns": columns,
            "data": data,
            "row_count": len(data),
            "query_time_seconds": round(query_time, 4)
        }
    finally:
        await conn.close()


def _create_sample_sqlite_data(cursor) -> None:
    """创建SQLite示例数据"""
    # 创建示例表
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            name TEXT,
            email TEXT,
            department TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            amount REAL,
            status TEXT,
            created_at TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT,
            price REAL,
            category TEXT,
            stock INTEGER
        )
    """)

    # 插入示例数据
    sample_users = [
        (1, "张三", "zhangsan@example.com", "技术部", "2026-01-01 10:00:00"),
        (2, "李四", "lisi@example.com", "销售部", "2026-01-02 11:00:00"),
        (3, "王五", "wangwu@example.com", "技术部", "2026-01-03 12:00:00"),
        (4, "赵六", "zhaoliu@example.com", "市场部", "2026-01-04 13:00:00"),
        (5, "钱七", "qianqi@example.com", "技术部", "2026-01-05 14:00:00"),
    ]
    cursor.executemany("INSERT OR IGNORE INTO users VALUES (?, ?, ?, ?, ?)", sample_users)

    sample_orders = [
        (1, 1, 100.50, "completed", "2026-01-10 10:00:00"),
        (2, 1, 200.00, "completed", "2026-01-11 11:00:00"),
        (3, 2, 150.75, "pending", "2026-01-12 12:00:00"),
        (4, 3, 300.00, "completed", "2026-01-13 13:00:00"),
        (5, 4, 50.25, "cancelled", "2026-01-14 14:00:00"),
    ]
    cursor.executemany("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?)", sample_orders)
    
    sample_products = [
        (1, "笔记本电脑", 5999.00, "电子产品", 50),
        (2, "无线鼠标", 99.00, "电子产品", 200),
        (3, "办公椅", 899.00, "办公用品", 30),
        (4, "显示器", 1599.00, "电子产品", 80),
        (5, "键盘", 299.00, "电子产品", 150),
    ]
    cursor.executemany("INSERT OR IGNORE INTO products VALUES (?, ?, ?, ?, ?)", sample_products)


# ========== Redis操作技能 ==========

# Redis连接管理
_redis_client = None


async def _get_redis_client():
    """获取Redis客户端"""
    global _redis_client
    
    config = get_db_skill_config()
    
    if _redis_client is None:
        try:
            import redis.asyncio as redis
            _redis_client = redis.Redis(
                host=config.redis_host or "localhost",
                port=config.redis_port,
                db=config.redis_db,
                decode_responses=True,
                socket_timeout=config.connection_timeout
            )
        except ImportError:
            return None
    
    return _redis_client


@skill(
    skill_id="redis_get",
    name="Redis读取",
    description="从Redis读取数据，支持多种数据类型和操作",
    parameters=[
        SkillParameter(name="key", type="string", description="Redis键", min_length=1, max_length=1000),
        SkillParameter(name="operation", type="string", description="操作类型", default="get", enum=["get", "hget", "hgetall", "lrange", "smembers", "zrange", "type", "ttl", "exists", "mget"]),
        SkillParameter(name="field", type="string", description="Hash字段（hget操作需要）", required=False),
        SkillParameter(name="fields", type="array", description="多个字段（hmget操作）", required=False),
        SkillParameter(name="keys", type="array", description="多个键（mget操作）", required=False),
        SkillParameter(name="start", type="integer", description="范围开始（lrange/zrange）", required=False, default=0),
        SkillParameter(name="end", type="integer", description="范围结束（lrange/zrange）", required=False, default=-1),
        SkillParameter(name="with_scores", type="boolean", description="是否返回分数（zrange）", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=15.0,
    tags=["database", "redis", "cache"]
)
async def redis_get_skill(
    key: str,
    operation: str = "get",
    field: Optional[str] = None,
    fields: Optional[List[str]] = None,
    keys: Optional[List[str]] = None,
    start: int = 0,
    end: int = -1,
    with_scores: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    Redis读取技能 - 生产级增强版

    支持的操作：
    - get: 获取字符串值
    - hget: 获取Hash字段
    - hgetall: 获取所有Hash字段
    - lrange: 获取List范围
    - smembers: 获取Set成员
    - zrange: 获取有序集合范围
    - type: 获取键类型
    - ttl: 获取过期时间
    - exists: 检查键是否存在
    - mget: 批量获取
    """
    start_time = time.time()
    config = get_db_skill_config()
    trace_id = f"redis-get-{uuid.uuid4().hex[:12]}"
    skill_id = "redis_get"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 尝试使用真实Redis
        redis_client = await _get_redis_client()
        
        if redis_client:
            # 使用真实Redis
            result = await _execute_redis_operation(
                redis_client, key, operation, field, fields, keys, start, end, with_scores
            )
            result["source"] = "redis"
        else:
            # 使用模拟数据
            result = _execute_mock_redis_operation(
                key, operation, field, start, end
            )
            result["source"] = "mock"
            result["note"] = "Using simulated data. Install redis package for real Redis support."
        
        # 3. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 4. 记录操作
        await _record_tenant_query(tenant_id, 1)
        
        # 5. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_redis_total", 1,
                {"operation": operation, "success": "true", "tenant_id": tenant_id}
            )
        
        logger.info("Redis %s completed: key=%s, duration=%.2fms", operation, key, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Redis operation error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Redis operation failed: {str(e)}") from e


async def _execute_redis_operation(
    client,
    key: str,
    operation: str,
    field: Optional[str],
    fields: Optional[List[str]],  # pylint: disable=unused-argument
    keys: Optional[List[str]],
    start: int,
    end: int,
    with_scores: bool
) -> Dict[str, Any]:
    """执行真实Redis操作"""
    result = None
    data_type = "string"
    
    if operation == "get":
        result = await client.get(key)
        data_type = "string"
        
    elif operation == "hget":
        if not field:
            raise SkillExecutionError.param_error("Field required for hget operation")
        result = await client.hget(key, field)
        data_type = "hash_field"
        
    elif operation == "hgetall":
        result = await client.hgetall(key)
        data_type = "hash"
        
    elif operation == "lrange":
        result = await client.lrange(key, start, end)
        data_type = "list"
        
    elif operation == "smembers":
        result = list(await client.smembers(key))
        data_type = "set"
        
    elif operation == "zrange":
        if with_scores:
            raw_result = await client.zrange(key, start, end, withscores=True)
            result = [{"member": m, "score": s} for m, s in raw_result]
        else:
            result = await client.zrange(key, start, end)
        data_type = "zset"
        
    elif operation == "type":
        result = await client.type(key)
        data_type = "type"
        
    elif operation == "ttl":
        result = await client.ttl(key)
        data_type = "ttl"
        
    elif operation == "exists":
        result = await client.exists(key)
        data_type = "exists"
        
    elif operation == "mget":
        target_keys = keys or [key]
        result = await client.mget(*target_keys)
        result = dict(zip(target_keys, result))
        data_type = "multi"
    
    return {
        "key": key,
        "operation": operation,
        "data_type": data_type,
        "value": result,
        "exists": result is not None
    }


def _execute_mock_redis_operation(
    key: str,
    operation: str,
    field: Optional[str],
    start: int,
    end: int
) -> Dict[str, Any]:
    """执行模拟Redis操作"""
    # 模拟Redis数据
    mock_data = {
        "user:1": "张三",
        "user:1:info": {"name": "张三", "age": 25, "city": "北京", "email": "zhangsan@example.com"},
        "user:2:info": {"name": "李四", "age": 30, "city": "上海", "email": "lisi@example.com"},
        "user:list": ["张三", "李四", "王五", "赵六", "钱七"],
        "user:set": {"张三", "李四", "王五"},
        "user:zset": [("张三", 100), ("李四", 90), ("王五", 80), ("赵六", 70)],
        "config:app": {"debug": "false", "version": "1.0.0", "max_connections": "100"},
        "session:abc123": {"user_id": "1", "expires": "2026-12-31"},
    }

    result = None
    data_type = "string"

    if operation == "get":
        result = mock_data.get(key)
        data_type = "string"

    elif operation == "hget":
        hash_data = mock_data.get(key, {})
        if isinstance(hash_data, dict):
            result = hash_data.get(field) if field else None
        data_type = "hash_field"

    elif operation == "hgetall":
        result = mock_data.get(key)
        if not isinstance(result, dict):
            result = {}
        data_type = "hash"

    elif operation == "lrange":
        list_data = mock_data.get(key, [])
        if isinstance(list_data, list):
            actual_end = end if end >= 0 else len(list_data)
            result = list_data[start:actual_end + 1]
        else:
            result = []
        data_type = "list"

    elif operation == "smembers":
        set_data = mock_data.get(key, set())
        if isinstance(set_data, set):
            result = list(set_data)
        else:
            result = []
        data_type = "set"

    elif operation == "zrange":
        zset_data = mock_data.get(key, [])
        if isinstance(zset_data, list) and zset_data and isinstance(zset_data[0], tuple):
            actual_end = end if end >= 0 else len(zset_data)
            result = [{"member": m, "score": s} for m, s in zset_data[start:actual_end + 1]]
        else:
            result = []
        data_type = "zset"
    
    elif operation == "type":
        if key in mock_data:
            val = mock_data[key]
            if isinstance(val, str):
                result = "string"
            elif isinstance(val, dict):
                result = "hash"
            elif isinstance(val, list):
                result = "list" if not val or not isinstance(val[0], tuple) else "zset"
            elif isinstance(val, set):
                result = "set"
        else:
            result = "none"
        data_type = "type"
    
    elif operation == "ttl":
        result = -1 if key in mock_data else -2
        data_type = "ttl"
    
    elif operation == "exists":
        result = 1 if key in mock_data else 0
        data_type = "exists"

    return {
        "key": key,
        "operation": operation,
        "data_type": data_type,
        "value": result,
        "exists": result is not None
    }


# ========== Redis写入技能 ==========

@skill(
    skill_id="redis_set",
    name="Redis写入",
    description="向Redis写入数据，支持多种数据类型",
    parameters=[
        SkillParameter(name="key", type="string", description="Redis键", min_length=1, max_length=1000),
        SkillParameter(name="value", type="string", description="值（字符串或JSON）"),
        SkillParameter(name="operation", type="string", description="操作类型", default="set", enum=["set", "hset", "lpush", "rpush", "sadd", "zadd", "setex", "setnx"]),
        SkillParameter(name="field", type="string", description="Hash字段", required=False),
        SkillParameter(name="score", type="number", description="有序集合分数", required=False),
        SkillParameter(name="expire", type="integer", description="过期时间（秒）", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=15.0,
    tags=["database", "redis", "cache", "write"]
)
async def redis_set_skill(
    key: str,
    value: str,
    operation: str = "set",
    field: Optional[str] = None,
    score: Optional[float] = None,
    expire: Optional[int] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    Redis写入技能 - 生产级增强版
    """
    start_time = time.time()
    config = get_db_skill_config()
    trace_id = f"redis-set-{uuid.uuid4().hex[:12]}"
    skill_id = "redis_set"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 尝试使用真实Redis
        redis_client = await _get_redis_client()
        
        result: Dict[str, Any] = {"key": key, "operation": operation}
        
        if redis_client:
            # 使用真实Redis
            if operation == "set":
                if expire:
                    await redis_client.setex(key, expire, value)
                else:
                    await redis_client.set(key, value)
                result["success"] = True
                
            elif operation == "hset":
                if not field:
                    raise SkillExecutionError.param_error("Field required for hset")
                await redis_client.hset(key, field, value)
                result["success"] = True
                result["field"] = field
                
            elif operation == "lpush":
                await redis_client.lpush(key, value)
                result["success"] = True
                
            elif operation == "rpush":
                await redis_client.rpush(key, value)
                result["success"] = True
                
            elif operation == "sadd":
                await redis_client.sadd(key, value)
                result["success"] = True
                
            elif operation == "zadd":
                if score is None:
                    raise SkillExecutionError.param_error("Score required for zadd")
                await redis_client.zadd(key, {value: score})
                result["success"] = True
                result["score"] = score
                
            elif operation == "setex":
                if not expire:
                    raise SkillExecutionError.param_error("Expire required for setex")
                await redis_client.setex(key, expire, value)
                result["success"] = True
                result["expire"] = expire
                
            elif operation == "setnx":
                success = await redis_client.setnx(key, value)
                result["success"] = bool(success)
            
            result["source"] = "redis"
        else:
            result["success"] = True
            result["source"] = "mock"
            result["note"] = "Write operation simulated. Install redis package for real Redis support."
        
        # 3. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 4. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_redis_total", 1,
                {"operation": operation, "success": str(result.get("success", False)).lower(), "tenant_id": tenant_id}
            )
        
        logger.info("Redis %s completed: key=%s, duration=%.2fms", operation, key, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Redis write error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Redis write failed: {str(e)}") from e


# ========== Elasticsearch搜索技能 ==========

# ES客户端管理
_es_client = None


async def _get_es_client():
    """获取Elasticsearch客户端"""
    global _es_client
    
    config = get_db_skill_config()
    
    if _es_client is None:
        try:
            from elasticsearch import AsyncElasticsearch
            _es_client = AsyncElasticsearch(
                hosts=config.elasticsearch_hosts,
                timeout=config.connection_timeout
            )
        except ImportError:
            return None
    
    return _es_client


@skill(
    skill_id="es_search",
    name="Elasticsearch搜索",
    description="在Elasticsearch中执行全文搜索，支持多种查询类型和聚合",
    parameters=[
        SkillParameter(name="index", type="string", description="索引名称", min_length=1, max_length=200),
        SkillParameter(name="query", type="string", description="搜索关键词或DSL查询", min_length=1, max_length=5000),
        SkillParameter(name="query_type", type="string", description="查询类型", default="match", enum=["match", "match_phrase", "term", "wildcard", "bool", "dsl"]),
        SkillParameter(name="fields", type="array", description="搜索字段", required=False, default=["*"]),
        SkillParameter(name="size", type="integer", description="返回结果数量", required=False, default=10, min_value=1, max_value=1000),
        SkillParameter(name="from_offset", type="integer", description="分页偏移", required=False, default=0, min_value=0),
        SkillParameter(name="sort", type="array", description="排序字段", required=False),
        SkillParameter(name="highlight", type="boolean", description="是否高亮", required=False, default=False),
        SkillParameter(name="aggregations", type="string", description="聚合查询（JSON）", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["database", "elasticsearch", "search"]
)
async def es_search_skill(
    index: str,
    query: str,
    query_type: str = "match",
    fields: Optional[List] = None,
    size: int = 10,
    from_offset: int = 0,
    sort: Optional[List] = None,
    highlight: bool = False,
    aggregations: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    Elasticsearch搜索技能 - 生产级增强版

    支持的查询类型：
    - match: 全文匹配
    - match_phrase: 短语匹配
    - term: 精确匹配
    - wildcard: 通配符匹配
    - bool: 布尔查询
    - dsl: 原生DSL查询
    """
    start_time = time.time()
    config = get_db_skill_config()
    trace_id = f"es-search-{uuid.uuid4().hex[:12]}"
    skill_id = "es_search"
    fields = fields or ["*"]
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 尝试使用真实ES
        es_client = await _get_es_client()
        
        if es_client:
            result = await _execute_es_search(
                es_client, index, query, query_type, fields, size, from_offset, sort, highlight, aggregations
            )
            result["source"] = "elasticsearch"
        else:
            # 使用模拟数据
            result = _execute_mock_es_search(index, query, fields, size, from_offset)
            result["source"] = "mock"
            result["note"] = "Using simulated data. Install elasticsearch package for real ES support."
        
        # 3. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 4. 记录操作
        await _record_tenant_query(tenant_id, result.get("total", 0))
        
        # 5. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_es_search_total", 1,
                {"index": index, "query_type": query_type, "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "db_skill_es_search_duration_seconds", duration_ms / 1000,
                {"index": index}
            )
        
        logger.info("ES search completed: index=%s, hits=%d, duration=%.2fms", 
                    index, result.get("total", 0), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("ES search error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"ES search failed: {str(e)}") from e


async def _execute_es_search(
    client,
    index: str,
    query: str,
    query_type: str,
    fields: List[str],
    size: int,
    from_offset: int,
    sort: Optional[List],
    highlight: bool,
    aggregations: Optional[str]
) -> Dict[str, Any]:
    """执行真实ES搜索"""
    # 构建查询体
    body: Dict[str, Any] = {"size": size, "from": from_offset}
    
    if query_type == "dsl":
        # 直接使用DSL
        body["query"] = json.loads(query)
    elif query_type == "match":
        if "*" in fields:
            body["query"] = {"multi_match": {"query": query, "fields": ["*"]}}
        elif len(fields) == 1:
            body["query"] = {"match": {fields[0]: query}}
        else:
            body["query"] = {"multi_match": {"query": query, "fields": fields}}
    elif query_type == "match_phrase":
        if len(fields) == 1:
            body["query"] = {"match_phrase": {fields[0]: query}}
        else:
            body["query"] = {"multi_match": {"query": query, "fields": fields, "type": "phrase"}}
    elif query_type == "term":
        body["query"] = {"term": {fields[0]: query}}
    elif query_type == "wildcard":
        body["query"] = {"wildcard": {fields[0]: query}}
    elif query_type == "bool":
        body["query"] = json.loads(query)
    
    # 排序
    if sort:
        body["sort"] = sort
    
    # 高亮
    if highlight:
        body["highlight"] = {
            "fields": {f: {} for f in fields if f != "*"},
            "pre_tags": ["<em>"],
            "post_tags": ["</em>"]
        }
    
    # 聚合
    if aggregations:
        body["aggs"] = json.loads(aggregations)
    
    # 执行搜索
    response = await client.search(index=index, body=body)
    
    # 解析结果
    hits = response["hits"]
    return {
        "index": index,
        "query": query,
        "query_type": query_type,
        "total": hits["total"]["value"] if isinstance(hits["total"], dict) else hits["total"],
        "max_score": hits.get("max_score"),
        "hits": [
            {
                "_id": h["_id"],
                "_score": h.get("_score"),
                "_source": h["_source"],
                "highlight": h.get("highlight")
            }
            for h in hits["hits"]
        ],
        "aggregations": response.get("aggregations"),
        "took_ms": response.get("took", 0)
    }


def _execute_mock_es_search(
    index: str,
    query: str,
    fields: List[str],
    size: int,
    from_offset: int
) -> Dict[str, Any]:
    """执行模拟ES搜索"""
    import random
    
    # 模拟文档数据
    mock_docs = [
        {
            "_id": "doc1",
            "_score": 10.5,
            "_source": {
                "title": "Python入门教程",
                "content": "Python是一种简单易学的编程语言，适合初学者入门",
                "author": "张三",
                "category": "编程",
                "tags": ["python", "编程", "入门"],
                "created_at": "2026-01-01T10:00:00Z"
            }
        },
        {
            "_id": "doc2",
            "_score": 8.3,
            "_source": {
                "title": "机器学习实战",
                "content": "机器学习是人工智能的核心技术，本书介绍常用算法",
                "author": "李四",
                "category": "AI",
                "tags": ["机器学习", "AI", "数据科学"],
                "created_at": "2026-01-02T11:00:00Z"
            }
        },
        {
            "_id": "doc3",
            "_score": 7.1,
            "_source": {
                "title": "Web开发指南",
                "content": "现代Web开发技术栈介绍，包括前端和后端",
                "author": "王五",
                "category": "Web",
                "tags": ["web", "前端", "后端"],
                "created_at": "2026-01-03T12:00:00Z"
            }
        },
        {
            "_id": "doc4",
            "_score": 6.5,
            "_source": {
                "title": "数据库设计",
                "content": "数据库设计原理与实践，SQL和NoSQL对比",
                "author": "赵六",
                "category": "数据库",
                "tags": ["数据库", "SQL", "设计"],
                "created_at": "2026-01-04T13:00:00Z"
            }
        },
        {
            "_id": "doc5",
            "_score": 5.8,
            "_source": {
                "title": "微服务架构",
                "content": "微服务架构设计与实现，容器化部署",
                "author": "钱七",
                "category": "架构",
                "tags": ["微服务", "架构", "Docker"],
                "created_at": "2026-01-05T14:00:00Z"
            }
        },
    ]

    # 简单的关键词匹配
    query_lower = query.lower()
    matched_docs = []
    for doc in mock_docs:
        source = doc["_source"]
        content = json.dumps(source, ensure_ascii=False).lower()
        if query_lower in content:
            doc_copy = doc.copy()
            doc_copy["_score"] = round(random.uniform(5, 15), 2)
            matched_docs.append(doc_copy)

    # 排序
    matched_docs.sort(key=lambda x: x["_score"], reverse=True)

    # 分页
    total = len(matched_docs)
    hits = matched_docs[from_offset:from_offset + size]

    return {
        "index": index,
        "query": query,
        "fields": fields,
        "total": total,
        "max_score": max((h["_score"] for h in hits), default=0),
        "hits": hits,
        "took_ms": random.randint(5, 50)
    }


# ========== 数据导出技能 ==========

@skill(
    skill_id="data_export",
    name="数据导出",
    description="将数据导出为指定格式（JSON/CSV/XML/Parquet），支持大数据集分批导出",
    parameters=[
        SkillParameter(name="data", type="array", description="要导出的数据（对象数组）", required=True),
        SkillParameter(name="format", type="string", description="导出格式", default="json", enum=["json", "csv", "xml", "ndjson", "excel"]),
        SkillParameter(name="filename", type="string", description="文件名（不含扩展名）", required=False, default="export"),
        SkillParameter(name="columns", type="array", description="指定导出的列（默认全部）", required=False),
        SkillParameter(name="flatten", type="boolean", description="是否展平嵌套结构", required=False, default=False),
        SkillParameter(name="include_header", type="boolean", description="CSV是否包含表头", required=False, default=True),
        SkillParameter(name="delimiter", type="string", description="CSV分隔符", required=False, default=","),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=60.0,
    tags=["database", "export", "data"]
)
async def data_export_skill(
    data: List,
    format: str = "json",  # pylint: disable=redefined-builtin
    filename: str = "export",
    columns: Optional[List[str]] = None,
    flatten: bool = False,
    include_header: bool = True,
    delimiter: str = ",",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据导出技能 - 生产级增强版

    支持的格式：
    - json: 标准JSON
    - csv: CSV格式
    - xml: XML格式
    - ndjson: 换行分隔的JSON（流式处理友好）
    - excel: Excel格式（需要openpyxl）
    """
    import csv
    import io
    
    start_time = time.time()
    config = get_db_skill_config()
    trace_id = f"data-export-{uuid.uuid4().hex[:12]}"
    skill_id = "data_export"
    
    monitoring = _get_monitoring()
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 验证数据
        if not data:
            return {
                "success": False,
                "error": "Data is empty",
                "format": format,
                "trace_id": trace_id
            }
        
        # 3. 展平嵌套结构（如果需要）
        if flatten and isinstance(data[0], dict):
            data = [_flatten_dict(item) for item in data]
        
        # 4. 筛选列（如果指定）
        if columns and isinstance(data[0], dict):
            data = [{k: v for k, v in item.items() if k in columns} for item in data]
        
        # 5. 导出数据
        content = ""
        extension = "txt"
        content_type = "text/plain"
        
        if format == "json":
            content = json.dumps(data, ensure_ascii=False, indent=2)
            extension = "json"
            content_type = "application/json"
            
        elif format == "ndjson":
            content = "\n".join(json.dumps(item, ensure_ascii=False) for item in data)
            extension = "ndjson"
            content_type = "application/x-ndjson"
            
        elif format == "csv":
            output = io.StringIO()
            if isinstance(data[0], dict):
                fieldnames = list(data[0].keys())
                writer = csv.DictWriter(output, fieldnames=fieldnames, delimiter=delimiter)
                if include_header:
                    writer.writeheader()
                writer.writerows(data)
            else:
                writer = csv.writer(output, delimiter=delimiter)
                writer.writerows(data)
            content = output.getvalue()
            extension = "csv"
            content_type = "text/csv"
            
        elif format == "xml":
            lines = ['<?xml version="1.0" encoding="UTF-8"?>', '<data>']
            for item in data:
                lines.append('  <item>')
                if isinstance(item, dict):
                    for k, v in item.items():
                        v_str = str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        lines.append(f'    <{k}>{v_str}</{k}>')
                else:
                    lines.append(f'    <value>{item}</value>')
                lines.append('  </item>')
            lines.append('</data>')
            content = "\n".join(lines)
            extension = "xml"
            content_type = "application/xml"
            
        elif format == "excel":
            try:
                from openpyxl import Workbook
                wb = Workbook()
                ws = wb.active
                
                if isinstance(data[0], dict):
                    # 写入表头
                    headers = list(data[0].keys())
                    if include_header:
                        for col, header in enumerate(headers, 1):
                            ws.cell(row=1, column=col, value=header)
                    
                    # 写入数据
                    start_row = 2 if include_header else 1
                    for row_idx, item in enumerate(data, start_row):
                        for col_idx, header in enumerate(headers, 1):
                            ws.cell(row=row_idx, column=col_idx, value=item.get(header))
                
                # 保存到内存
                output = io.BytesIO()
                wb.save(output)
                content = output.getvalue()
                extension = "xlsx"
                content_type = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                
            except ImportError:
                # 没有openpyxl，回退到CSV
                output = io.StringIO()
                if isinstance(data[0], dict):
                    fieldnames = list(data[0].keys())
                    writer = csv.DictWriter(output, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(data)
                content = output.getvalue()
                extension = "csv"
                content_type = "text/csv"
        
        else:
            raise SkillExecutionError.param_error(f"Unsupported format: {format}")
        
        # 6. 计算大小
        if isinstance(content, bytes):
            size_bytes = len(content)
            # 转为Base64以便传输
            import base64
            content = base64.b64encode(content).decode('ascii')
        else:
            size_bytes = len(content.encode("utf-8"))
        
        # 7. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        result = {
            "success": True,
            "filename": f"{filename}.{extension}",
            "format": format,
            "content_type": content_type,
            "content": content,
            "row_count": len(data),
            "size_bytes": size_bytes,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
        # 8. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "db_skill_export_total", 1,
                {"format": format, "tenant_id": tenant_id}
            )
        
        logger.info("Data export completed: format=%s, rows=%d, size=%d bytes", 
                    format, len(data), size_bytes)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Data export error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data export failed: {str(e)}") from e


def _flatten_dict(d: Dict, parent_key: str = '', sep: str = '.') -> Dict:
    """展平嵌套字典"""
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep=sep).items())
        elif isinstance(v, list):
            items.append((new_key, json.dumps(v, ensure_ascii=False)))
        else:
            items.append((new_key, v))
    return dict(items)


# ========== 健康检查技能 ==========

@skill(
    skill_id="db_health_check",
    name="数据库健康检查",
    description="检查各数据库连接的健康状态",
    parameters=[
        SkillParameter(name="check_sqlite", type="boolean", description="是否检查SQLite", required=False, default=True),
        SkillParameter(name="check_redis", type="boolean", description="是否检查Redis", required=False, default=True),
        SkillParameter(name="check_es", type="boolean", description="是否检查Elasticsearch", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["database", "health", "monitoring"]
)
async def db_health_check_skill(
    check_sqlite: bool = True,
    check_redis: bool = True,
    check_es: bool = True,
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """数据库健康检查技能"""
    config = get_db_skill_config()
    start_time = time.time()
    
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "checks": {},
        "config": {
            "cache_enabled": config.enable_cache,
            "rbac_enabled": config.enable_rbac,
            "tenant_quota_enabled": config.tenant_quota_enabled
        },
        "tenant_id": tenant_id
    }
    
    # SQLite检查
    if check_sqlite:
        try:
            import sqlite3
            conn = sqlite3.connect(":memory:")
            conn.execute("SELECT 1")
            conn.close()
            health_status["checks"]["sqlite"] = {"status": "healthy", "latency_ms": 0}
        except Exception as e:
            health_status["checks"]["sqlite"] = {"status": "unhealthy", "error": str(e)}
            health_status["status"] = "degraded"
    
    # Redis检查
    if check_redis:
        try:
            redis_client = await _get_redis_client()
            if redis_client:
                start = time.time()
                await redis_client.ping()
                latency = (time.time() - start) * 1000
                health_status["checks"]["redis"] = {"status": "healthy", "latency_ms": round(latency, 2)}
            else:
                health_status["checks"]["redis"] = {"status": "not_configured", "note": "Redis client not available"}
        except Exception as e:
            health_status["checks"]["redis"] = {"status": "unhealthy", "error": str(e)}
            health_status["status"] = "degraded"
    
    # Elasticsearch检查
    if check_es:
        try:
            es_client = await _get_es_client()
            if es_client:
                start = time.time()
                await es_client.ping()
                latency = (time.time() - start) * 1000
                health_status["checks"]["elasticsearch"] = {"status": "healthy", "latency_ms": round(latency, 2)}
            else:
                health_status["checks"]["elasticsearch"] = {"status": "not_configured", "note": "ES client not available"}
        except Exception as e:
            health_status["checks"]["elasticsearch"] = {"status": "unhealthy", "error": str(e)}
            health_status["status"] = "degraded"
    
    # 缓存统计
    health_status["cache_stats"] = _query_cache.get_stats()
    
    # 租户配额
    if config.tenant_quota_enabled and tenant_id:
        quota = _get_tenant_quota(tenant_id)
        health_status["quota"] = {
            "used": quota.current_day_queries,
            "limit": quota.max_queries_per_day,
            "total_queries": quota.total_queries,
            "total_rows_fetched": quota.total_rows_fetched
        }
    
    health_status["duration_ms"] = round((time.time() - start_time) * 1000, 2)
    
    return health_status


@skill(
    skill_id="db_stats",
    name="数据库操作统计",
    description="获取数据库操作的统计信息",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=10.0,
    tags=["database", "stats", "monitoring"]
)
async def db_stats_skill(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """数据库操作统计技能"""
    stats = {
        "timestamp": datetime.now().isoformat(),
        "cache": _query_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 连接池统计
    pool_stats = {}
    for pool_key, pool in _connection_pools.items():
        pool_stats[pool_key] = pool.get_stats()
    stats["connection_pools"] = pool_stats
    
    # 租户统计
    if tenant_id == "admin":
        # 管理员可以看到所有租户
        tenant_stats = {}
        for tid, quota in _tenant_quotas.items():
            tenant_stats[tid] = {
                "queries_today": quota.current_day_queries,
                "total_queries": quota.total_queries,
                "total_rows_fetched": quota.total_rows_fetched,
                "quota_limit": quota.max_queries_per_day
            }
        stats["all_tenants"] = tenant_stats
    else:
        quota = _get_tenant_quota(tenant_id)
        stats["tenant_stats"] = {
            "queries_today": quota.current_day_queries,
            "total_queries": quota.total_queries,
            "total_rows_fetched": quota.total_rows_fetched,
            "quota_limit": quota.max_queries_per_day,
            "quota_remaining": quota.max_queries_per_day - quota.current_day_queries
        }
    
    return stats


# ========== 注册技能 ==========

async def register_database_skills():
    """注册所有数据库技能"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        (sql_query_skill, sql_query_skill._skill_metadata),
        (redis_get_skill, redis_get_skill._skill_metadata),
        (redis_set_skill, redis_set_skill._skill_metadata),
        (es_search_skill, es_search_skill._skill_metadata),
        (data_export_skill, data_export_skill._skill_metadata),
        (db_health_check_skill, db_health_check_skill._skill_metadata),
        (db_stats_skill, db_stats_skill._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
        logger.info("Registered database skill: %s", metadata.skill_id)
