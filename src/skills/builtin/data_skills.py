"""
数据处理技能 - 生产级数据处理能力

包含：
- JSON格式化和验证
- 数据格式转换（JSON/CSV/XML/YAML/Key-Value）
- Schema数据验证
- 数据加密和解密
- 数据压缩和解压
- 数据统计和分析
- 数据脱敏

生产级特性：
- 监控与链路追踪
- RBAC权限控制
- 输入验证和大小限制
- 多租户隔离
- 缓存支持
- 审计日志
"""

import asyncio
import base64
import csv
import gzip
import hashlib
import io
import json
import logging
import re
import time
import uuid
import zlib
from dataclasses import dataclass, field
from datetime import datetime
# Enum kept for future use
# from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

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
class DataSkillConfig:
    """数据技能配置 - 生产级增强版"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    enable_input_validation: bool = True
    max_input_size: int = 10 * 1024 * 1024  # 10MB
    max_output_size: int = 50 * 1024 * 1024  # 50MB
    enable_sensitive_data_check: bool = True
    
    # 性能
    enable_cache: bool = True
    cache_ttl: int = 300  # 缓存TTL（秒）
    cache_max_size: int = 500
    
    # 并发控制
    enable_concurrency_control: bool = True
    max_concurrent_requests: int = 50
    max_concurrent_per_tenant: int = 10
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 10000  # 每日操作限额
    
    # 数据处理
    default_json_indent: int = 2
    enable_xml_support: bool = True
    enable_yaml_support: bool = True
    enable_compression: bool = True
    enable_encryption: bool = True
    
    # 脱敏规则
    enable_auto_masking: bool = False
    masking_patterns: List[str] = field(default_factory=lambda: [
        r'\b\d{15,18}\b',  # 身份证号
        r'\b1[3-9]\d{9}\b',  # 手机号
        r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # 邮箱
    ])


# 全局配置实例
_data_skill_config: Optional[DataSkillConfig] = None


def get_data_skill_config() -> DataSkillConfig:
    """获取数据技能配置"""
    global _data_skill_config
    if _data_skill_config is None:
        _data_skill_config = DataSkillConfig()
    return _data_skill_config


def set_data_skill_config(config: DataSkillConfig) -> None:
    """设置数据技能配置"""
    global _data_skill_config
    _data_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantDataQuota:
    """租户数据处理配额"""
    tenant_id: str
    max_operations_per_day: int = 10000
    current_day_operations: int = 0
    total_bytes_processed: int = 0
    last_reset_day: datetime = field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantDataQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantDataQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_data_skill_config()
        _tenant_quotas[tenant_id] = TenantDataQuota(
            tenant_id=tenant_id,
            max_operations_per_day=config.default_tenant_quota
        )
    
    quota = _tenant_quotas[tenant_id]
    now = datetime.now()
    
    # 重置日配额
    if now.date() > quota.last_reset_day.date():
        quota.current_day_operations = 0
        quota.total_bytes_processed = 0
        quota.last_reset_day = now
    
    return quota


async def _check_tenant_quota(tenant_id: str) -> Tuple[bool, Optional[str]]:
    """检查租户配额"""
    config = get_data_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_operations >= quota.max_operations_per_day:
        return False, f"Daily quota exceeded ({quota.max_operations_per_day})"
    
    return True, None


async def _record_tenant_operation(tenant_id: str, bytes_processed: int = 0) -> None:
    """记录租户操作"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_operations += 1
    quota.total_bytes_processed += bytes_processed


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


async def _check_permission(
    skill_id: str,
    user_id: Optional[str],
    tenant_id: str  # pylint: disable=unused-argument
) -> Tuple[bool, Optional[str]]:
    """检查RBAC权限"""
    config = get_data_skill_config()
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


# ========== 并发控制 ==========

_global_semaphore: Optional[asyncio.Semaphore] = None
_tenant_semaphores: Dict[str, asyncio.Semaphore] = {}


def _get_global_semaphore() -> asyncio.Semaphore:
    global _global_semaphore
    if _global_semaphore is None:
        config = get_data_skill_config()
        _global_semaphore = asyncio.Semaphore(config.max_concurrent_requests)
    return _global_semaphore


def _get_tenant_semaphore(tenant_id: str) -> asyncio.Semaphore:
    if tenant_id not in _tenant_semaphores:
        config = get_data_skill_config()
        _tenant_semaphores[tenant_id] = asyncio.Semaphore(config.max_concurrent_per_tenant)
    return _tenant_semaphores[tenant_id]


# ========== 缓存管理 ==========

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


class DataCache:
    """数据处理缓存"""
    
    def __init__(self, max_size: int = 500, default_ttl: int = 300):
        self._cache: Dict[str, CacheEntry] = {}
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
    
    def _generate_key(self, operation: str, data_hash: str, **params) -> str:
        """生成缓存键"""
        params_str = json.dumps(params, sort_keys=True)
        key_str = f"{operation}:{data_hash}:{params_str}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def get(self, operation: str, data_hash: str, **params) -> Optional[Any]:
        """获取缓存"""
        key = self._generate_key(operation, data_hash, **params)
        entry = self._cache.get(key)
        
        if entry and not entry.is_expired():
            entry.hits += 1
            self._stats["hits"] += 1
            return entry.value
        
        if entry:
            del self._cache[key]
        
        self._stats["misses"] += 1
        return None
    
    async def set(self, operation: str, data_hash: str, value: Any, ttl: Optional[int] = None, **params) -> None:
        """设置缓存"""
        key = self._generate_key(operation, data_hash, **params)
        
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


# 全局缓存实例
_data_cache = DataCache()


def get_data_cache() -> DataCache:
    return _data_cache


# ========== 数据工具函数 ==========

def _hash_data(data: str) -> str:
    """计算数据哈希"""
    return hashlib.md5(data.encode()).hexdigest()


def _validate_size(data: str, max_size: int) -> Tuple[bool, Optional[str]]:
    """验证数据大小"""
    size = len(data.encode('utf-8'))
    if size > max_size:
        return False, f"Data size ({size} bytes) exceeds maximum ({max_size} bytes)"
    return True, None


def _mask_sensitive_data(data: str, patterns: List[str]) -> Tuple[str, int]:
    """脱敏敏感数据"""
    masked_count = 0
    result = data
    
    for pattern in patterns:
        matches = re.findall(pattern, result)
        masked_count += len(matches)
        result = re.sub(pattern, lambda m: '*' * len(m.group()), result)
    
    return result, masked_count


def _detect_sensitive_data(data: str, patterns: List[str]) -> List[Dict[str, Any]]:
    """检测敏感数据"""
    findings = []
    for pattern in patterns:
        matches = re.finditer(pattern, data)
        for match in matches:
            findings.append({
                "pattern": pattern,
                "position": match.start(),
                "length": len(match.group()),
                "preview": match.group()[:4] + "***"
            })
    return findings



def _analyze_json_structure(obj: Any, depth: int = 0) -> Dict[str, Any]:
    """深度分析JSON结构"""
    if isinstance(obj, dict):
        return {
            "type": "object",
            "keys_count": len(obj),
            "keys": list(obj.keys())[:20],
            "depth": depth,
            "nested": {k: _analyze_json_structure(v, depth+1) for k, v in list(obj.items())[:5]}
        }
    elif isinstance(obj, list):
        return {
            "type": "array",
            "items_count": len(obj),
            "item_types": list(set(type(i).__name__ for i in obj[:100])),
            "depth": depth
        }
    else:
        return {"type": type(obj).__name__, "depth": depth}


def _sort_json_recursive(obj: Any) -> Any:
    """递归排序JSON对象"""
    if isinstance(obj, dict):
        return {k: _sort_json_recursive(v) for k, v in sorted(obj.items())}
    elif isinstance(obj, list):
        return [_sort_json_recursive(item) for item in obj]
    return obj


def _process_json_action(
    data: str, 
    action: str, 
    indent: int, 
    sort_keys: bool
) -> Tuple[Dict[str, Any], int]:
    """处理JSON操作核心逻辑"""
    # 增加类型检查
    if not isinstance(data, str):
        try:
            if isinstance(data, (dict, list)):
                data = json.dumps(data, ensure_ascii=False)
            else:
                data = str(data)
        except Exception:
            data = ""

    result: Dict[str, Any] = {}
    # 假设data是字符串，因为原有逻辑在476行调用了encode
    original_size = len(data.encode('utf-8'))
    
    # 尝试修复常见JSON错误
    if action == "fix":
        fixed_data = data
        fixes_applied = []
        
        # 修复单引号
        if "'" in fixed_data and '"' not in fixed_data:
            fixed_data = fixed_data.replace("'", '"')
            fixes_applied.append("replaced single quotes with double quotes")
        
        # 修复尾部逗号
        fixed_data = re.sub(r',\s*([}\]])', r'\1', fixed_data)
        if fixed_data != data:
            fixes_applied.append("removed trailing commas")
        
        # 修复注释
        fixed_data = re.sub(r'//.*$', '', fixed_data, flags=re.MULTILINE)
        fixed_data = re.sub(r'/\*.*?\*/', '', fixed_data, flags=re.DOTALL)
        if '/*' in data or '//' in data:
            fixes_applied.append("removed comments")
        
        try:
            parsed = json.loads(fixed_data)
            result = {
                "success": True,
                "fixed_data": fixed_data,
                "fixes_applied": fixes_applied,
                "parsed": parsed
            }
        except json.JSONDecodeError as e:
            result = {
                "success": False,
                "error": str(e),
                "fixes_attempted": fixes_applied
            }
    else:
        try:
            parsed = json.loads(data) if isinstance(data, str) else data

            if action == "validate":
                result = {
                    "valid": True,
                    "data_type": type(parsed).__name__,
                    "structure": _analyze_json_structure(parsed),
                    "keys_count": len(parsed) if isinstance(parsed, dict) else None,
                    "items_count": len(parsed) if isinstance(parsed, list) else None,
                    "size_bytes": original_size
                }
                
            elif action == "minify":
                output = json.dumps(parsed, ensure_ascii=False, separators=(',', ':'), sort_keys=sort_keys)
                result = {
                    "result": output,
                    "original_size": original_size,
                    "result_size": len(output.encode('utf-8')),
                    "compression_ratio": round(len(output.encode('utf-8')) / original_size, 4) if original_size > 0 else 1
                }
                
            elif action == "sort":
                sorted_data = _sort_json_recursive(parsed)
                output = json.dumps(sorted_data, ensure_ascii=False, indent=indent)
                result = {
                    "result": output,
                    "original_size": original_size,
                    "result_size": len(output.encode('utf-8'))
                }
                
            else:  # pretty
                output = json.dumps(parsed, ensure_ascii=False, indent=indent, sort_keys=sort_keys)
                result = {
                    "result": output,
                    "original_size": original_size,
                    "result_size": len(output.encode('utf-8'))
                }

        except json.JSONDecodeError as e:
            result = {
                "valid": False,
                "error": str(e),
                "error_position": e.pos,
                "error_line": e.lineno,
                "error_column": e.colno
            }

    return result, original_size


# ========== JSON格式化技能 ==========

@skill(
    skill_id="json_format",
    name="JSON格式化",
    description="格式化、美化或压缩JSON数据，支持验证、排序和敏感数据检测",
    parameters=[
        SkillParameter(name="data", type="string", description="JSON字符串或对象", max_length=10000000),
        SkillParameter(name="action", type="string", description="操作类型", default="pretty", enum=["pretty", "minify", "validate", "sort", "fix"]),
        SkillParameter(name="indent", type="integer", description="缩进空格数", required=False, default=2, min_value=0, max_value=8),
        SkillParameter(name="sort_keys", type="boolean", description="是否排序键", required=False, default=False),
        SkillParameter(name="check_sensitive", type="boolean", description="是否检测敏感数据", required=False, default=False),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["json", "format", "data"]
)
async def json_format_skill(
    data: str,
    action: str = "pretty",
    indent: int = 2,
    sort_keys: bool = False,
    check_sensitive: bool = False,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    JSON格式化技能 - 生产级增强版
    
    操作类型：
    - pretty: 美化格式
    - minify: 压缩格式
    - validate: 验证JSON
    - sort: 排序键值
    - fix: 尝试修复常见JSON错误
    
    生产级特性：RBAC、缓存、敏感数据检测、监控
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"json-format-{uuid.uuid4().hex[:12]}"
    skill_id = "json_format"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="data_skill.json_format",
            trace_id=trace_id,
            tags={"action": action, "tenant_id": tenant_id}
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
        
        # 3. 输入大小验证
        size_ok, size_error = _validate_size(data, config.max_input_size)
        if not size_ok:
            raise SkillExecutionError.param_error(size_error or "Input too large")
        
        # 4. 检查缓存
        data_hash = _hash_data(data)
        if use_cache and config.enable_cache and action != "validate":
            cached = await _data_cache.get("json_format", data_hash, action=action, indent=indent, sort_keys=sort_keys)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 5. 处理JSON
        # 直接调用核心处理逻辑，避免大函数和重复代码
        result, original_size = _process_json_action(data, action, indent, sort_keys)
        
        # 6. 敏感数据检测
        if check_sensitive and config.enable_sensitive_data_check and "result" in result:
            sensitive_findings = _detect_sensitive_data(result["result"], config.masking_patterns)
            if sensitive_findings:
                result["sensitive_data_warning"] = {
                    "found": True,
                    "count": len(sensitive_findings),
                    "details": sensitive_findings[:10]  # 最多显示10个
                }
        
        # 7. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "cached": False,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 8. 缓存结果
        if use_cache and config.enable_cache and action != "validate" and result.get("valid", True):
            await _data_cache.set("json_format", data_hash, result, action=action, indent=indent, sort_keys=sort_keys)
        
        # 9. 记录操作
        await _record_tenant_operation(tenant_id, original_size)
        
        # 10. 监控指标
        if monitoring:
            await monitoring.metrics.counter_inc(
                "data_skill_json_format_total", 1,
                {"action": action, "success": str(result.get("valid", True)), "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "data_skill_json_format_duration_seconds", duration_ms / 1000,
                {"action": action}
            )
        
        # 11. 审计日志
        if monitoring and config.enable_audit:
            await monitoring.audit.log(
                action="data_skill.json_format",
                user_id=user_id or "anonymous",
                resource_type="data",
                resource_id=skill_id,
                success=result.get("valid", True),
                details={"action": action, "size": original_size, "tenant_id": tenant_id}
            )
        
        logger.info("JSON format completed: action=%s, size=%d, duration=%.2fms", action, original_size, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("JSON format error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"JSON format failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 数据转换技能 ==========

# 支持的格式
SUPPORTED_FORMATS = ["json", "csv", "xml", "yaml", "key_value", "toml", "ini"]


def _parse_csv(data: str, delimiter: str = ",", has_header: bool = True) -> List[Dict[str, Any]]:
    """解析CSV数据"""
    result = []
    reader = csv.reader(io.StringIO(data), delimiter=delimiter)
    rows = list(reader)
    
    if not rows:
        return result
    
    if has_header:
        headers = rows[0]
        for row in rows[1:]:
            if row:
                result.append(dict(zip(headers, row)))
    else:
        for row in rows:
            if row:
                result.append({f"col_{j}": val for j, val in enumerate(row)})
    
    return result


def _to_csv(data: Union[List[Dict], Dict], delimiter: str = ",") -> str:
    """转换为CSV格式"""
    output = io.StringIO()
    
    if isinstance(data, list) and data:
        if isinstance(data[0], dict):
            headers = list(data[0].keys())
            writer = csv.DictWriter(output, fieldnames=headers, delimiter=delimiter)
            writer.writeheader()
            writer.writerows(data)
        else:
            writer = csv.writer(output, delimiter=delimiter)
            for row in data:
                writer.writerow([row] if not isinstance(row, (list, tuple)) else row)
    elif isinstance(data, dict):
        writer = csv.writer(output, delimiter=delimiter)
        writer.writerow(data.keys())
        writer.writerow(data.values())
    
    return output.getvalue().strip()


def _parse_xml(data: str) -> Dict[str, Any]:
    """解析XML数据（简化版）"""
    # 移除XML声明
    data = re.sub(r'<\?xml[^?]*\?>', '', data).strip()
    
    def parse_element(element_str: str) -> Tuple[str, Any]:
        # 提取标签名和内容
        match = re.match(r'<(\w+)([^>]*)>(.*?)</\1>', element_str, re.DOTALL)
        if not match:
            return "", element_str
        
        tag, attrs_str, content = match.groups()
        content = content.strip()
        
        # 解析属性
        attrs = dict(re.findall(r'(\w+)=["\']([^"\']*)["\']', attrs_str))
        
        # 检查是否有子元素
        if '<' in content:
            children = {}
            for child_match in re.finditer(r'<(\w+)[^>]*>.*?</\1>', content, re.DOTALL):
                child_tag, child_value = parse_element(child_match.group())
                if child_tag:
                    if child_tag in children:
                        if not isinstance(children[child_tag], list):
                            children[child_tag] = [children[child_tag]]
                        children[child_tag].append(child_value)
                    else:
                        children[child_tag] = child_value
            
            if attrs:
                children["@attributes"] = attrs
            return tag, children
        else:
            if attrs:
                return tag, {"@attributes": attrs, "#text": content}
            return tag, content
    
    tag, value = parse_element(data)
    return {tag: value} if tag else {"root": value}


def _to_xml(data: Any, root_name: str = "root", indent: int = 0) -> str:  # pylint: disable=unused-argument
    """转换为XML格式"""
    prefix = "  " * indent
    
    if isinstance(data, dict):
        lines = []
        for key, value in data.items():
            if key.startswith("@"):
                continue
            lines.append(f"{prefix}<{key}>")
            lines.append(_to_xml(value, key, indent + 1))
            lines.append(f"{prefix}</{key}>")
        return "\n".join(lines)
    elif isinstance(data, list):
        lines = []
        for item in data:
            lines.append(f"{prefix}<item>")
            lines.append(_to_xml(item, "item", indent + 1))
            lines.append(f"{prefix}</item>")
        return "\n".join(lines)
    else:
        return f"{prefix}{data}"


def _parse_yaml(data: str) -> Any:
    """解析YAML数据（简化版）"""
    try:
        import yaml
        return yaml.safe_load(data)
    except ImportError:
        # 简化的YAML解析
        result = {}
        current_key = None
        
        for line in data.split('\n'):
            if not line.strip() or line.strip().startswith('#'):
                continue
            
            content = line.strip()
            
            if ':' in content:
                key, value = content.split(':', 1)
                key = key.strip()
                value = value.strip()
                current_key = key
                
                if value:
                    # 处理值
                    if value.startswith('"') and value.endswith('"'):
                        value = value[1:-1]
                    elif value.lower() == 'true':
                        value = True
                    elif value.lower() == 'false':
                        value = False
                    elif value.isdigit():
                        value = int(value)
                    result[key] = value
                else:
                    # 值为空，可能是列表或嵌套对象
                    result[key] = []
            elif content.startswith('- '):
                item = content[2:].strip()
                if current_key and isinstance(result.get(current_key), list):
                    result[current_key].append(item)
        
        return result


def _to_yaml(data: Any, indent: int = 0) -> str:
    """转换为YAML格式"""
    try:
        import yaml
        return yaml.dump(data, allow_unicode=True, default_flow_style=False)
    except ImportError:
        # 简化的YAML生成
        prefix = "  " * indent
        lines = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, (dict, list)):
                    lines.append(f"{prefix}{key}:")
                    lines.append(_to_yaml(value, indent + 1))
                else:
                    lines.append(f"{prefix}{key}: {value}")
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    lines.append(f"{prefix}-")
                    for k, v in item.items():
                        lines.append(f"{prefix}  {k}: {v}")
                else:
                    lines.append(f"{prefix}- {item}")
        else:
            lines.append(f"{prefix}{data}")
        
        return "\n".join(lines)


def _process_transform_action(
    data: str,
    from_format: str,
    to_format: str,
    csv_delimiter: str,
    csv_has_header: bool,
    xml_root: str,
    config: DataSkillConfig
) -> Tuple[Dict[str, Any], int]:
    """处理数据转换核心逻辑"""
    parsed_data: Any = None
    original_size = len(data.encode('utf-8'))

    if from_format == "json":
        parsed_data = json.loads(data)

    elif from_format == "csv":
        parsed_data = _parse_csv(data, csv_delimiter, csv_has_header)
        
    elif from_format == "xml":
        if not config.enable_xml_support:
            raise SkillExecutionError.param_error("XML support is disabled")
        parsed_data = _parse_xml(data)
        
    elif from_format == "yaml":
        if not config.enable_yaml_support:
            raise SkillExecutionError.param_error("YAML support is disabled")
        parsed_data = _parse_yaml(data)

    elif from_format == "key_value":
        parsed_data = {}
        for line in data.strip().split('\n'):
            if '=' in line:
                key, value = line.split('=', 1)
                parsed_data[key.strip()] = value.strip()
    else:
        raise SkillExecutionError.param_error(f"Unsupported source format: {from_format}")
    
    # 转换为目标格式
    result_str = ""

    if to_format == "json":
        result_str = json.dumps(parsed_data, ensure_ascii=False, indent=2)

    elif to_format == "csv":
        result_str = _to_csv(parsed_data, csv_delimiter)
        
    elif to_format == "xml":
        if not config.enable_xml_support:
            raise SkillExecutionError.param_error("XML support is disabled")
        result_str = f'<?xml version="1.0" encoding="UTF-8"?>\n<{xml_root}>\n{_to_xml(parsed_data, xml_root, 1)}\n</{xml_root}>'
        
    elif to_format == "yaml":
        if not config.enable_yaml_support:
            raise SkillExecutionError.param_error("YAML support is disabled")
        result_str = _to_yaml(parsed_data)

    elif to_format == "key_value":
        if isinstance(parsed_data, dict):
            result_str = '\n'.join(f"{k}={v}" for k, v in parsed_data.items())
        elif isinstance(parsed_data, list):
            lines = []
            for i, item in enumerate(parsed_data):
                if isinstance(item, dict):
                    for k, v in item.items():
                        lines.append(f"item{i}.{k}={v}")
                else:
                    lines.append(f"item{i}={item}")
            result_str = '\n'.join(lines)
        else:
            raise SkillExecutionError.param_error(f"Unsupported target format: {to_format}")
    
    else:
        raise SkillExecutionError.param_error(f"Unsupported target format: {to_format}")

    # 构建结果
    result_size = len(result_str.encode('utf-8'))
    records_count = len(parsed_data) if isinstance(parsed_data, list) else 1
    
    result = {
        "result": result_str,
        "from_format": from_format,
        "to_format": to_format,
        "original_size": original_size,
        "result_size": result_size,
        "records_count": records_count,
        "cached": False
    }
    
    return result, original_size


@skill(
    skill_id="data_transform",
    name="数据转换",
    description="在不同数据格式之间转换（JSON、CSV、XML、YAML、Key-Value等）",
    parameters=[
        SkillParameter(name="data", type="string", description="输入数据", max_length=10000000),
        SkillParameter(name="from_format", type="string", description="源格式", enum=["json", "csv", "xml", "yaml", "key_value"]),
        SkillParameter(name="to_format", type="string", description="目标格式", enum=["json", "csv", "xml", "yaml", "key_value"]),
        SkillParameter(name="csv_delimiter", type="string", description="CSV分隔符", required=False, default=","),
        SkillParameter(name="csv_has_header", type="boolean", description="CSV是否有标题行", required=False, default=True),
        SkillParameter(name="xml_root", type="string", description="XML根元素名称", required=False, default="root"),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["data", "transform", "convert"]
)
async def data_transform_skill(
    data: str,
    from_format: str,
    to_format: str,
    csv_delimiter: str = ",",
    csv_has_header: bool = True,
    xml_root: str = "root",
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据转换技能 - 生产级增强版
    
    支持的格式：JSON、CSV、XML、YAML、Key-Value
    
    生产级特性：RBAC、缓存、监控、多格式支持
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-transform-{uuid.uuid4().hex[:12]}"
    skill_id = "data_transform"
    
    monitoring = _get_monitoring()
    span = None
    
    if monitoring and config.enable_tracing:
        span = monitoring.tracer.start_trace(
            operation_name="data_skill.data_transform",
            trace_id=trace_id,
            tags={"from_format": from_format, "to_format": to_format, "tenant_id": tenant_id}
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
        
        # 3. 输入验证
        size_ok, size_error = _validate_size(data, config.max_input_size)
        if not size_ok:
            raise SkillExecutionError.param_error(size_error or "Input too large")
        
        # 4. 检查缓存
        data_hash = _hash_data(data)
        cache_params = {"from_format": from_format, "to_format": to_format, "delimiter": csv_delimiter}
        if use_cache and config.enable_cache:
            cached = await _data_cache.get("data_transform", data_hash, **cache_params)
            if cached:
                cached["cached"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 5. 执行转换
        result, original_size = _process_transform_action(
            data, from_format, to_format, 
            csv_delimiter, csv_has_header, xml_root, config
        )
        result["trace_id"] = trace_id
        result["tenant_id"] = tenant_id

        # 6. 缓存结果
        if use_cache and config.enable_cache:
            await _data_cache.set("data_transform", data_hash, result, **cache_params)
        
        # 7. 记录操作
        result_size = result["result_size"]
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, original_size + result_size)
        
        result["duration_ms"] = round(duration_ms, 2)
        
        # 8. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "data_skill_transform_total", 1,
                {"from": from_format, "to": to_format, "tenant_id": tenant_id}
            )
            await monitoring.metrics.histogram_observe(
                "data_skill_transform_duration_seconds", duration_ms / 1000,
                {"from": from_format, "to": to_format}
            )
        
        logger.info("Data transform completed: %s -> %s, records=%d, duration=%.2fms",
                    from_format, to_format, result["records_count"], duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except json.JSONDecodeError as e:
        raise SkillExecutionError.param_error(f"Invalid JSON: {str(e)}") from e
    except Exception as e:
        logger.error("Data transform error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data transform failed: {str(e)}") from e
    finally:
        if span:
            span.finish()


# ========== 数据验证技能 ==========

def _validate_with_schema(data_obj: Any, schema_obj: Dict, path: str = "") -> List[str]:
    """
    使用Schema验证数据（增强版）
    
    支持的Schema特性：
    - type: 类型检查
    - required: 必需字段
    - properties: 对象属性
    - items: 数组元素
    - enum: 枚举值
    - minLength/maxLength: 字符串长度
    - minimum/maximum: 数值范围
    - minItems/maxItems: 数组长度
    - pattern: 正则匹配
    - format: 格式验证（email、uri、date等）
    """
    errors = []

    # 类型验证
    expected_type = schema_obj.get("type")
    if expected_type:
        type_map = {
            "object": dict,
            "array": list,
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "null": type(None)
        }
        expected_python_type = type_map.get(expected_type)
        if expected_python_type and not isinstance(data_obj, expected_python_type):
            errors.append(f"{path}: Type mismatch: expected {expected_type}, got {type(data_obj).__name__}")
            return errors
    
    # 字符串验证
    if isinstance(data_obj, str):
        if "minLength" in schema_obj and len(data_obj) < schema_obj["minLength"]:
            errors.append(f"{path}: String too short: {len(data_obj)} < {schema_obj['minLength']}")
        if "maxLength" in schema_obj and len(data_obj) > schema_obj["maxLength"]:
            errors.append(f"{path}: String too long: {len(data_obj)} > {schema_obj['maxLength']}")
        if "pattern" in schema_obj:
            if not re.match(schema_obj["pattern"], data_obj):
                errors.append(f"{path}: Pattern mismatch: {schema_obj['pattern']}")
        if "format" in schema_obj:
            fmt = schema_obj["format"]
            if fmt == "email" and not re.match(r'^[^@]+@[^@]+\.[^@]+$', data_obj):
                errors.append(f"{path}: Invalid email format")
            elif fmt == "uri" and not re.match(r'^https?://', data_obj):
                errors.append(f"{path}: Invalid URI format")
            elif fmt == "date" and not re.match(r'^\d{4}-\d{2}-\d{2}$', data_obj):
                errors.append(f"{path}: Invalid date format (expected YYYY-MM-DD)")
            elif fmt == "date-time" and not re.match(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', data_obj):
                errors.append(f"{path}: Invalid datetime format")
    
    # 数值验证
    if isinstance(data_obj, (int, float)):
        if "minimum" in schema_obj and data_obj < schema_obj["minimum"]:
            errors.append(f"{path}: Value too small: {data_obj} < {schema_obj['minimum']}")
        if "maximum" in schema_obj and data_obj > schema_obj["maximum"]:
            errors.append(f"{path}: Value too large: {data_obj} > {schema_obj['maximum']}")
        if "exclusiveMinimum" in schema_obj and data_obj <= schema_obj["exclusiveMinimum"]:
            errors.append(f"{path}: Value must be > {schema_obj['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema_obj and data_obj >= schema_obj["exclusiveMaximum"]:
            errors.append(f"{path}: Value must be < {schema_obj['exclusiveMaximum']}")
    
    # 枚举验证
    if "enum" in schema_obj and data_obj not in schema_obj["enum"]:
        errors.append(f"{path}: Value must be one of {schema_obj['enum']}")
    
    # 常量验证
    if "const" in schema_obj and data_obj != schema_obj["const"]:
        errors.append(f"{path}: Value must be {schema_obj['const']}")
    
    # 对象验证
    if isinstance(data_obj, dict):
        properties = schema_obj.get("properties", {})
        required = schema_obj.get("required", [])
        additional_properties = schema_obj.get("additionalProperties", True)

        # 检查必需字段
        for req_field in required:
            if req_field not in data_obj:
                errors.append(f"{path}: Missing required field: {req_field}")
        
        # 检查属性
        for prop_name, prop_value in data_obj.items():
            prop_path = f"{path}.{prop_name}" if path else prop_name
            
            if prop_name in properties:
                errors.extend(_validate_with_schema(prop_value, properties[prop_name], prop_path))
            elif not additional_properties:
                errors.append(f"{prop_path}: Additional property not allowed")
        
        # 属性数量检查
        if "minProperties" in schema_obj and len(data_obj) < schema_obj["minProperties"]:
            errors.append(f"{path}: Too few properties: {len(data_obj)} < {schema_obj['minProperties']}")
        if "maxProperties" in schema_obj and len(data_obj) > schema_obj["maxProperties"]:
            errors.append(f"{path}: Too many properties: {len(data_obj)} > {schema_obj['maxProperties']}")
    
    # 数组验证
    if isinstance(data_obj, list):
        items_schema = schema_obj.get("items")
        
        # 长度检查
        if "minItems" in schema_obj and len(data_obj) < schema_obj["minItems"]:
            errors.append(f"{path}: Too few items: {len(data_obj)} < {schema_obj['minItems']}")
        if "maxItems" in schema_obj and len(data_obj) > schema_obj["maxItems"]:
            errors.append(f"{path}: Too many items: {len(data_obj)} > {schema_obj['maxItems']}")
        
        # 唯一性检查
        if schema_obj.get("uniqueItems"):
            seen = []
            for i, item in enumerate(data_obj):
                item_str = json.dumps(item, sort_keys=True)
                if item_str in seen:
                    errors.append(f"{path}[{i}]: Duplicate item")
                seen.append(item_str)
        
        # 元素验证
        if items_schema:
            for i, item in enumerate(data_obj):
                item_path = f"{path}[{i}]"
                errors.extend(_validate_with_schema(item, items_schema, item_path))
    
    return errors


@skill(
    skill_id="data_validate",
    name="数据验证",
    description="根据JSON Schema验证数据结构和内容，支持丰富的验证规则",
    parameters=[
        SkillParameter(name="data", type="string", description="要验证的JSON数据", max_length=10000000),
        SkillParameter(name="schema", type="string", description="JSON Schema定义", max_length=1000000),
        SkillParameter(name="strict", type="boolean", description="严格模式（不允许额外属性）", required=False, default=False),
        SkillParameter(name="max_errors", type="integer", description="最大错误数", required=False, default=100),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["data", "validate", "schema"]
)
async def data_validate_skill(
    data: str,
    schema: str,
    strict: bool = False,
    max_errors: int = 100,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据验证技能 - 生产级增强版
    
    支持的验证规则：
    - type: 类型检查
    - required: 必需字段
    - properties: 对象属性
    - items: 数组元素
    - enum/const: 枚举值/常量
    - minLength/maxLength: 字符串长度
    - minimum/maximum: 数值范围
    - minItems/maxItems: 数组长度
    - pattern: 正则匹配
    - format: 格式验证（email、uri、date等）
    - uniqueItems: 数组唯一性
    - additionalProperties: 额外属性控制
    
    生产级特性：RBAC、监控、详细错误报告
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-validate-{uuid.uuid4().hex[:12]}"
    skill_id = "data_validate"
    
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
        
        # 3. 解析JSON
        try:
            data_obj = json.loads(data)
            schema_obj = json.loads(schema)
        except json.JSONDecodeError as e:
            return {
                "valid": False,
                "errors": [f"JSON parse error: {str(e)}"],
                "trace_id": trace_id,
                "tenant_id": tenant_id
            }
        
        # 4. 严格模式处理
        if strict and "additionalProperties" not in schema_obj:
            schema_obj["additionalProperties"] = False
        
        # 5. 尝试使用jsonschema库
        validation_errors = []
        used_jsonschema = False
        
        try:
            import jsonschema
            validator = jsonschema.Draft7Validator(schema_obj)
            for error in validator.iter_errors(data_obj):
                if len(validation_errors) >= max_errors:
                    break
                validation_errors.append({
                    "path": ".".join(str(p) for p in error.absolute_path) or "(root)",
                    "message": error.message,
                    "validator": error.validator,
                    "schema_path": ".".join(str(p) for p in error.schema_path)
                })
            used_jsonschema = True
        except ImportError:
            # 使用内置验证
            raw_errors = _validate_with_schema(data_obj, schema_obj)
            validation_errors = [{"path": e.split(":")[0], "message": ":".join(e.split(":")[1:]).strip()} for e in raw_errors[:max_errors]]
        
        # 6. 构建结果
        is_valid = len(validation_errors) == 0
        
        result = {
            "valid": is_valid,
            "errors": validation_errors,
            "error_count": len(validation_errors),
            "truncated": len(validation_errors) >= max_errors,
            "schema_info": {
                "type": schema_obj.get("type"),
                "properties_count": len(schema_obj.get("properties", {})),
                "required_count": len(schema_obj.get("required", []))
            },
            "data_info": {
                "type": type(data_obj).__name__,
                "fields_count": len(data_obj) if isinstance(data_obj, dict) else None,
                "items_count": len(data_obj) if isinstance(data_obj, list) else None
            },
            "used_jsonschema": used_jsonschema,
            "strict_mode": strict,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        # 7. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(data))
        
        result["duration_ms"] = round(duration_ms, 2)
        
        # 8. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "data_skill_validate_total", 1,
                {"valid": str(is_valid), "tenant_id": tenant_id}
            )
        
        logger.info("Data validation completed: valid=%s, errors=%d, duration=%.2fms",
                    is_valid, len(validation_errors), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Data validation error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data validation failed: {str(e)}") from e


# ========== 数据压缩技能 ==========

@skill(
    skill_id="data_compress",
    name="数据压缩",
    description="压缩和解压数据，支持gzip和zlib算法",
    parameters=[
        SkillParameter(name="data", type="string", description="输入数据", max_length=50000000),
        SkillParameter(name="action", type="string", description="操作类型", enum=["compress", "decompress"]),
        SkillParameter(name="algorithm", type="string", description="压缩算法", default="gzip", enum=["gzip", "zlib"]),
        SkillParameter(name="level", type="integer", description="压缩级别(1-9)", default=6, required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=60.0,
    tags=["data", "compress", "gzip"]
)
async def data_compress_skill(
    data: str,
    action: str = "compress",
    algorithm: str = "gzip",
    level: int = 6,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据压缩技能 - 生产级增强版
    
    支持gzip和zlib压缩算法
    
    压缩：输入原始数据，输出Base64编码的压缩数据
    解压：输入Base64编码的压缩数据，输出原始数据
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-compress-{uuid.uuid4().hex[:12]}"
    skill_id = "data_compress"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 检查是否启用压缩
        if not config.enable_compression:
            raise SkillExecutionError.param_error("Compression is disabled")
        
        # 3. 处理数据
        result: Dict[str, Any] = {}
        original_size = len(data.encode('utf-8'))
        
        if action == "compress":
            # 压缩数据
            data_bytes = data.encode('utf-8')
            
            if algorithm == "gzip":
                compressed = gzip.compress(data_bytes, compresslevel=level)
            else:  # zlib
                compressed = zlib.compress(data_bytes, level=level)
            
            # Base64编码
            encoded = base64.b64encode(compressed).decode('ascii')
            compressed_size = len(compressed)
            
            result = {
                "result": encoded,
                "action": "compress",
                "algorithm": algorithm,
                "original_size": original_size,
                "compressed_size": compressed_size,
                "encoded_size": len(encoded),
                "compression_ratio": round(compressed_size / original_size, 4) if original_size > 0 else 0,
                "savings_percent": round((1 - compressed_size / original_size) * 100, 2) if original_size > 0 else 0
            }
            
        else:  # decompress
            # Base64解码
            try:
                compressed = base64.b64decode(data.encode('ascii'))
            except Exception as e:
                raise SkillExecutionError.param_error(f"Invalid Base64 data: {str(e)}") from e
            
            # 解压数据
            if algorithm == "gzip":
                decompressed = gzip.decompress(compressed)
            else:  # zlib
                decompressed = zlib.decompress(compressed)
            
            decompressed_str = decompressed.decode('utf-8')
            
            result = {
                "result": decompressed_str,
                "action": "decompress",
                "algorithm": algorithm,
                "compressed_size": len(compressed),
                "decompressed_size": len(decompressed_str)
            }
        
        # 4. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 5. 记录操作
        await _record_tenant_operation(tenant_id, original_size)
        
        logger.info("Data %s completed: algorithm=%s, ratio=%.4f, duration=%.2fms",
                    action, algorithm, result.get("compression_ratio", 0), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Data compress error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data compress failed: {str(e)}") from e


# ========== 数据加密技能 ==========

@skill(
    skill_id="data_encrypt",
    name="数据加密",
    description="加密和解密数据，支持AES和Base64编码",
    parameters=[
        SkillParameter(name="data", type="string", description="输入数据", max_length=10000000),
        SkillParameter(name="action", type="string", description="操作类型", enum=["encrypt", "decrypt", "encode", "decode"]),
        SkillParameter(name="algorithm", type="string", description="加密算法或编码方式", default="base64", enum=["base64", "aes", "hash_sha256", "hash_md5"]),
        SkillParameter(name="key", type="string", description="AES加密密钥（16/24/32字节）", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["data", "encrypt", "security"]
)
async def data_encrypt_skill(
    data: str,
    action: str = "encode",
    algorithm: str = "base64",
    key: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据加密技能 - 生产级增强版
    
    支持的操作：
    - encode/decode: Base64编码/解码
    - encrypt/decrypt: AES加密/解密（需要密钥）
    - hash_sha256/hash_md5: 哈希计算（单向）
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-encrypt-{uuid.uuid4().hex[:12]}"
    skill_id = "data_encrypt"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 检查是否启用加密
        if not config.enable_encryption:
            raise SkillExecutionError.param_error("Encryption is disabled")
        
        # 3. 处理数据
        result: Dict[str, Any] = {}
        
        if algorithm == "base64":
            if action in ["encode", "encrypt"]:
                encoded = base64.b64encode(data.encode('utf-8')).decode('ascii')
                result = {
                    "result": encoded,
                    "action": "encode",
                    "algorithm": "base64",
                    "original_size": len(data),
                    "encoded_size": len(encoded)
                }
            else:  # decode, decrypt
                try:
                    decoded = base64.b64decode(data.encode('ascii')).decode('utf-8')
                    result = {
                        "result": decoded,
                        "action": "decode",
                        "algorithm": "base64",
                        "encoded_size": len(data),
                        "decoded_size": len(decoded)
                    }
                except Exception as e:
                    raise SkillExecutionError.param_error(f"Invalid Base64 data: {str(e)}") from e
                    
        elif algorithm == "aes":
            if not key:
                raise SkillExecutionError.param_error("AES encryption requires a key")
            
            # 确保密钥长度正确
            key_bytes = key.encode('utf-8')
            if len(key_bytes) not in [16, 24, 32]:
                raise SkillExecutionError.param_error("AES key must be 16, 24, or 32 bytes")
            
            try:
                from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
                from cryptography.hazmat.backends import default_backend
                import os
                
                if action in ["encrypt"]:
                    iv = os.urandom(16)
                    cipher = Cipher(algorithms.AES(key_bytes), modes.CBC(iv), backend=default_backend())
                    encryptor = cipher.encryptor()
                    
                    # PKCS7 padding
                    data_bytes = data.encode('utf-8')
                    padding_length = 16 - (len(data_bytes) % 16)
                    padded_data = data_bytes + bytes([padding_length] * padding_length)
                    
                    encrypted = encryptor.update(padded_data) + encryptor.finalize()
                    encoded = base64.b64encode(iv + encrypted).decode('ascii')
                    
                    result = {
                        "result": encoded,
                        "action": "encrypt",
                        "algorithm": "aes",
                        "mode": "CBC",
                        "original_size": len(data),
                        "encrypted_size": len(encoded)
                    }
                else:  # decrypt
                    try:
                        encrypted_data = base64.b64decode(data.encode('ascii'))
                        iv = encrypted_data[:16]
                        ciphertext = encrypted_data[16:]
                        
                        cipher = Cipher(algorithms.AES(key_bytes), modes.CBC(iv), backend=default_backend())
                        decryptor = cipher.decryptor()
                        
                        decrypted = decryptor.update(ciphertext) + decryptor.finalize()
                        
                        # 移除PKCS7 padding
                        padding_length = decrypted[-1]
                        decrypted = decrypted[:-padding_length]
                        
                        result = {
                            "result": decrypted.decode('utf-8'),
                            "action": "decrypt",
                            "algorithm": "aes",
                            "mode": "CBC",
                            "encrypted_size": len(data),
                            "decrypted_size": len(decrypted)
                        }
                    except Exception as e:
                        raise SkillExecutionError.param_error(f"Decryption failed: {str(e)}") from e
                        
            except ImportError:
                # 没有cryptography库，使用简单的XOR加密作为后备
                logger.warning("cryptography library not available, using XOR fallback")
                
                if action in ["encrypt"]:
                    key_cycle = (key * ((len(data) // len(key)) + 1))[:len(data)]
                    encrypted = ''.join(chr(ord(c) ^ ord(k)) for c, k in zip(data, key_cycle))
                    encoded = base64.b64encode(encrypted.encode('latin-1')).decode('ascii')
                    
                    result = {
                        "result": encoded,
                        "action": "encrypt",
                        "algorithm": "xor_fallback",
                        "warning": "Using XOR fallback (cryptography library not available)"
                    }
                else:
                    encrypted = base64.b64decode(data.encode('ascii')).decode('latin-1')
                    key_cycle = (key * ((len(encrypted) // len(key)) + 1))[:len(encrypted)]
                    decrypted = ''.join(chr(ord(c) ^ ord(k)) for c, k in zip(encrypted, key_cycle))
                    
                    result = {
                        "result": decrypted,
                        "action": "decrypt",
                        "algorithm": "xor_fallback",
                        "warning": "Using XOR fallback (cryptography library not available)"
                    }
                    
        elif algorithm in ["hash_sha256", "hash_md5"]:
            if algorithm == "hash_sha256":
                hash_result = hashlib.sha256(data.encode('utf-8')).hexdigest()
            else:
                hash_result = hashlib.md5(data.encode('utf-8')).hexdigest()
            
            result = {
                "result": hash_result,
                "action": "hash",
                "algorithm": algorithm.replace("hash_", ""),
                "input_size": len(data),
                "hash_length": len(hash_result)
            }
        
        # 4. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 5. 记录操作
        await _record_tenant_operation(tenant_id, len(data))
        
        logger.info("Data %s completed: algorithm=%s, duration=%.2fms", action, algorithm, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Data encrypt error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data encrypt failed: {str(e)}") from e


# ========== 数据统计技能 ==========

@skill(
    skill_id="data_stats",
    name="数据统计",
    description="对数据进行统计分析，支持JSON数组和CSV数据",
    parameters=[
        SkillParameter(name="data", type="string", description="输入数据（JSON数组或CSV）", max_length=50000000),
        SkillParameter(name="format", type="string", description="数据格式", default="json", enum=["json", "csv"]),
        SkillParameter(name="field", type="string", description="要分析的字段名", required=False),
        SkillParameter(name="operations", type="string", description="统计操作（逗号分隔）", default="count,sum,avg,min,max"),
        SkillParameter(name="group_by", type="string", description="分组字段", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=60.0,
    tags=["data", "stats", "analysis"]
)
async def data_stats_skill(  # pylint: disable=redefined-outer-name
    data: str,
    format: str = "json",  # pylint: disable=redefined-builtin
    field: Optional[str] = None,
    operations: str = "count,sum,avg,min,max",
    group_by: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据统计技能 - 生产级增强版
    
    支持的统计操作：
    - count: 计数
    - sum: 求和
    - avg: 平均值
    - min: 最小值
    - max: 最大值
    - median: 中位数
    - std: 标准差
    - unique: 唯一值计数
    - distribution: 分布统计
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-stats-{uuid.uuid4().hex[:12]}"
    skill_id = "data_stats"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 解析数据
        if format == "json":
            data_list = json.loads(data)
            if not isinstance(data_list, list):
                data_list = [data_list]
        else:  # csv
            data_list = _parse_csv(data)
        
        if not data_list:
            return {
                "error": "Empty data",
                "trace_id": trace_id,
                "tenant_id": tenant_id
            }
        
        # 3. 解析操作
        ops = [op.strip().lower() for op in operations.split(',')]
        
        # 4. 统计分析函数
        def calculate_stats(values: List[Any]) -> Dict[str, Any]:
            """计算统计数据"""
            stats = {}
            
            # 过滤有效数值
            numeric_values = []
            for v in values:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_values.append(v)
                elif isinstance(v, str):
                    try:
                        numeric_values.append(float(v))
                    except ValueError:
                        pass
            
            if "count" in ops:
                stats["count"] = len(values)
                stats["numeric_count"] = len(numeric_values)
            
            if numeric_values:
                if "sum" in ops:
                    stats["sum"] = sum(numeric_values)
                if "avg" in ops:
                    stats["avg"] = round(sum(numeric_values) / len(numeric_values), 4)
                if "min" in ops:
                    stats["min"] = min(numeric_values)
                if "max" in ops:
                    stats["max"] = max(numeric_values)
                if "median" in ops:
                    sorted_values = sorted(numeric_values)
                    mid = len(sorted_values) // 2
                    if len(sorted_values) % 2 == 0:
                        stats["median"] = (sorted_values[mid-1] + sorted_values[mid]) / 2
                    else:
                        stats["median"] = sorted_values[mid]
                if "std" in ops:
                    avg = sum(numeric_values) / len(numeric_values)
                    variance = sum((x - avg) ** 2 for x in numeric_values) / len(numeric_values)
                    stats["std"] = round(variance ** 0.5, 4)
            
            if "unique" in ops:
                stats["unique"] = len(set(str(v) for v in values))
            
            if "distribution" in ops:
                distribution = {}
                for v in values:
                    key = str(v)
                    distribution[key] = distribution.get(key, 0) + 1
                # 按频率排序，取前20
                sorted_dist = sorted(distribution.items(), key=lambda x: x[1], reverse=True)[:20]
                stats["distribution"] = dict(sorted_dist)
            
            return stats
        
        # 5. 执行统计
        result: Dict[str, Any] = {}
        
        if group_by and isinstance(data_list[0], dict) and group_by in data_list[0]:
            # 分组统计
            groups: Dict[str, List[Any]] = {}
            for item in data_list:
                if isinstance(item, dict):
                    group_key = str(item.get(group_by, "unknown"))
                    if group_key not in groups:
                        groups[group_key] = []
                    if field:
                        groups[group_key].append(item.get(field))
                    else:
                        groups[group_key].append(item)
            
            result["grouped_stats"] = {}
            for group_key, group_values in groups.items():
                result["grouped_stats"][group_key] = calculate_stats(group_values)
            result["group_count"] = len(groups)
            
        elif field and isinstance(data_list[0], dict):
            # 单字段统计
            values = [item.get(field) for item in data_list if isinstance(item, dict)]
            result["field_stats"] = calculate_stats(values)
            result["field"] = field
            
        else:
            # 整体统计
            if isinstance(data_list[0], dict):
                # 统计所有数值字段
                all_fields = list(data_list[0].keys())
                result["field_stats"] = {}
                for f in all_fields:
                    values = [item.get(f) for item in data_list if isinstance(item, dict)]
                    field_stats = calculate_stats(values)
                    if field_stats.get("numeric_count", 0) > 0:
                        result["field_stats"][f] = field_stats
            else:
                result["overall_stats"] = calculate_stats(data_list)
        
        # 6. 补充元数据
        duration_ms = (time.time() - start_time) * 1000
        result.update({
            "total_records": len(data_list),
            "operations": ops,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        })
        
        # 7. 记录操作
        await _record_tenant_operation(tenant_id, len(data))
        
        logger.info("Data stats completed: records=%d, duration=%.2fms", len(data_list), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except json.JSONDecodeError as e:
        raise SkillExecutionError.param_error(f"Invalid JSON: {str(e)}") from e
    except Exception as e:
        logger.error("Data stats error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data stats failed: {str(e)}") from e


# ========== 数据脱敏技能 ==========

@skill(
    skill_id="data_mask",
    name="数据脱敏",
    description="对敏感数据进行脱敏处理，支持自定义规则",
    parameters=[
        SkillParameter(name="data", type="string", description="输入数据", max_length=10000000),
        SkillParameter(name="mask_type", type="string", description="脱敏类型", default="auto", enum=["auto", "phone", "email", "idcard", "name", "custom"]),
        SkillParameter(name="custom_pattern", type="string", description="自定义正则模式（mask_type=custom时使用）", required=False),
        SkillParameter(name="mask_char", type="string", description="脱敏字符", default="*", required=False),
        SkillParameter(name="keep_prefix", type="integer", description="保留前缀长度", default=3, required=False),
        SkillParameter(name="keep_suffix", type="integer", description="保留后缀长度", default=4, required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["data", "mask", "security", "privacy"]
)
async def data_mask_skill(
    data: str,
    mask_type: str = "auto",
    custom_pattern: Optional[str] = None,
    mask_char: str = "*",
    keep_prefix: int = 3,
    keep_suffix: int = 4,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据脱敏技能 - 生产级增强版
    
    支持的脱敏类型：
    - auto: 自动检测并脱敏
    - phone: 手机号（保留前3后4）
    - email: 邮箱（保留前3和域名）
    - idcard: 身份证号（保留前3后4）
    - name: 姓名（保留姓氏）
    - custom: 自定义正则
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-mask-{uuid.uuid4().hex[:12]}"
    skill_id = "data_mask"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 定义脱敏规则
        patterns = {
            "phone": (r'\b1[3-9]\d{9}\b', lambda m: m.group()[:3] + mask_char * 4 + m.group()[-4:]),
            "email": (r'\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Z|a-z]{2,})\b', 
                      lambda m: m.group(1)[:3] + mask_char * 3 + "@" + m.group(2)),
            "idcard": (r'\b[1-9]\d{5}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx]\b',
                       lambda m: m.group()[:3] + mask_char * (len(m.group())-7) + m.group()[-4:]),
            "name": (r'[\u4e00-\u9fa5]{2,4}', lambda m: m.group()[0] + mask_char * (len(m.group())-1)),
        }
        
        # 3. 执行脱敏
        result_data = data
        masked_count = 0
        masked_details = []
        
        if mask_type == "auto":
            # 自动检测所有类型
            for ptype, (pattern, replacer) in patterns.items():
                matches = list(re.finditer(pattern, result_data))
                if matches:
                    masked_count += len(matches)
                    masked_details.append({"type": ptype, "count": len(matches)})
                    result_data = re.sub(pattern, replacer, result_data)
                    
        elif mask_type == "custom":
            if not custom_pattern:
                raise SkillExecutionError.param_error("Custom pattern is required for mask_type=custom")
            
            def custom_replacer(m):
                text = m.group()
                if len(text) <= keep_prefix + keep_suffix:
                    return mask_char * len(text)
                return text[:keep_prefix] + mask_char * (len(text) - keep_prefix - keep_suffix) + text[-keep_suffix:]
            
            matches = list(re.finditer(custom_pattern, result_data))
            masked_count = len(matches)
            masked_details.append({"type": "custom", "pattern": custom_pattern, "count": len(matches)})
            result_data = re.sub(custom_pattern, custom_replacer, result_data)
            
        elif mask_type in patterns:
            pattern, replacer = patterns[mask_type]
            matches = list(re.finditer(pattern, result_data))
            masked_count = len(matches)
            masked_details.append({"type": mask_type, "count": len(matches)})
            result_data = re.sub(pattern, replacer, result_data)
        
        else:
            raise SkillExecutionError.param_error(f"Unknown mask type: {mask_type}")
        
        # 4. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        
        result = {
            "result": result_data,
            "mask_type": mask_type,
            "masked_count": masked_count,
            "masked_details": masked_details,
            "original_size": len(data),
            "result_size": len(result_data),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
        # 5. 记录操作
        await _record_tenant_operation(tenant_id, len(data))
        
        logger.info("Data mask completed: type=%s, masked=%d, duration=%.2fms", mask_type, masked_count, duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Data mask error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data mask failed: {str(e)}") from e


# ========== 数据差异比较技能 ==========

@skill(
    skill_id="data_diff",
    name="数据差异比较",
    description="比较两个数据的差异，支持JSON和文本",
    parameters=[
        SkillParameter(name="data1", type="string", description="第一个数据", max_length=5000000),
        SkillParameter(name="data2", type="string", description="第二个数据", max_length=5000000),
        SkillParameter(name="format", type="string", description="数据格式", default="json", enum=["json", "text"]),
        SkillParameter(name="ignore_order", type="boolean", description="是否忽略数组顺序", default=False, required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=30.0,
    tags=["data", "diff", "compare"]
)
async def data_diff_skill(
    data1: str,
    data2: str,
    format: str = "json",  # pylint: disable=redefined-builtin
    ignore_order: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    数据差异比较技能 - 生产级增强版
    
    支持JSON深度比较和文本行比较
    """
    start_time = time.time()
    config = get_data_skill_config()
    trace_id = f"data-diff-{uuid.uuid4().hex[:12]}"
    skill_id = "data_diff"
    
    try:
        # 1. RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 2. 比较数据
        differences = []
        
        if format == "json":
            obj1 = json.loads(data1)
            obj2 = json.loads(data2)
            
            def compare_values(v1: Any, v2: Any, path: str = "") -> None:
                if type(v1) != type(v2):  # pylint: disable=unidiomatic-typecheck
                    differences.append({
                        "type": "type_change",
                        "path": path,
                        "old": {"type": type(v1).__name__, "value": str(v1)[:100]},
                        "new": {"type": type(v2).__name__, "value": str(v2)[:100]}
                    })
                elif isinstance(v1, dict):
                    all_keys = set(v1.keys()) | set(v2.keys())
                    for key in all_keys:
                        new_path = f"{path}.{key}" if path else key
                        if key not in v1:
                            differences.append({"type": "added", "path": new_path, "value": str(v2[key])[:100]})
                        elif key not in v2:
                            differences.append({"type": "removed", "path": new_path, "value": str(v1[key])[:100]})
                        else:
                            compare_values(v1[key], v2[key], new_path)
                elif isinstance(v1, list):
                    if ignore_order:
                        set1 = set(json.dumps(x, sort_keys=True) for x in v1)
                        set2 = set(json.dumps(x, sort_keys=True) for x in v2)
                        added = set2 - set1
                        removed = set1 - set2
                        if added or removed:
                            differences.append({
                                "type": "array_change",
                                "path": path,
                                "added": len(added),
                                "removed": len(removed)
                            })
                    else:
                        max_len = max(len(v1), len(v2))
                        for i in range(max_len):
                            new_path = f"{path}[{i}]"
                            if i >= len(v1):
                                differences.append({"type": "added", "path": new_path, "value": str(v2[i])[:100]})
                            elif i >= len(v2):
                                differences.append({"type": "removed", "path": new_path, "value": str(v1[i])[:100]})
                            else:
                                compare_values(v1[i], v2[i], new_path)
                elif v1 != v2:
                    differences.append({
                        "type": "modified",
                        "path": path,
                        "old": str(v1)[:100],
                        "new": str(v2)[:100]
                    })
            
            compare_values(obj1, obj2)
            
        else:  # text
            lines1 = data1.splitlines()
            lines2 = data2.splitlines()
            
            # 简单的行比较
            max_lines = max(len(lines1), len(lines2))
            for i in range(max_lines):
                if i >= len(lines1):
                    differences.append({"type": "added", "line": i + 1, "content": lines2[i][:100]})
                elif i >= len(lines2):
                    differences.append({"type": "removed", "line": i + 1, "content": lines1[i][:100]})
                elif lines1[i] != lines2[i]:
                    differences.append({
                        "type": "modified",
                        "line": i + 1,
                        "old": lines1[i][:100],
                        "new": lines2[i][:100]
                    })
        
        # 3. 构建结果
        duration_ms = (time.time() - start_time) * 1000
        is_identical = len(differences) == 0
        
        result = {
            "identical": is_identical,
            "difference_count": len(differences),
            "differences": differences[:100],  # 最多返回100个差异
            "truncated": len(differences) > 100,
            "format": format,
            "ignore_order": ignore_order,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
        # 4. 记录操作
        await _record_tenant_operation(tenant_id, len(data1) + len(data2))
        
        logger.info("Data diff completed: identical=%s, differences=%d, duration=%.2fms",
                    is_identical, len(differences), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except json.JSONDecodeError as e:
        raise SkillExecutionError.param_error(f"Invalid JSON: {str(e)}") from e
    except Exception as e:
        logger.error("Data diff error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Data diff failed: {str(e)}") from e


# ========== 健康检查和统计技能 ==========

@skill(
    skill_id="data_skill_health",
    name="数据技能健康检查",
    description="检查数据处理技能的健康状态",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=10.0,
    tags=["health", "status"]
)
async def data_skill_health(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """数据技能健康检查"""
    config = get_data_skill_config()
    
    # 检查各项功能状态
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "config": {
            "monitoring_enabled": config.enable_monitoring,
            "rbac_enabled": config.enable_rbac,
            "cache_enabled": config.enable_cache,
            "compression_enabled": config.enable_compression,
            "encryption_enabled": config.enable_encryption,
            "xml_support": config.enable_xml_support,
            "yaml_support": config.enable_yaml_support
        },
        "cache_stats": _data_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 检查租户配额
    if config.tenant_quota_enabled and tenant_id:
        quota = _get_tenant_quota(tenant_id)
        health_status["quota"] = {
            "used": quota.current_day_operations,
            "limit": quota.max_operations_per_day,
            "bytes_processed": quota.total_bytes_processed,
            "last_reset": quota.last_reset_day.isoformat()
        }
    
    # 检查依赖
    dependencies = {}
    
    try:
        import jsonschema  # pylint: disable=import-outside-toplevel
        _ = jsonschema.Draft7Validator  # 确认导入
        dependencies["jsonschema"] = "available"
    except ImportError:
        dependencies["jsonschema"] = "not available"
    
    try:
        import yaml  # pylint: disable=import-outside-toplevel
        _ = yaml.safe_load  # 确认导入
        dependencies["yaml"] = "available"
    except ImportError:
        dependencies["yaml"] = "not available"
    
    try:
        from cryptography.hazmat.primitives.ciphers import Cipher  # pylint: disable=import-outside-toplevel,unused-import
        dependencies["cryptography"] = "available"
    except ImportError:
        dependencies["cryptography"] = "not available"
    
    health_status["dependencies"] = dependencies
    
    return health_status


@skill(
    skill_id="data_skill_stats",
    name="数据技能统计",
    description="获取数据处理技能的使用统计",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.DATA,
    timeout=10.0,
    tags=["stats", "metrics"]
)
async def data_skill_stats_func(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """数据技能使用统计"""
    stats = {
        "timestamp": datetime.now().isoformat(),
        "cache": _data_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 收集所有租户的统计
    if tenant_id == "admin":
        tenant_stats = {}
        for tid, quota in _tenant_quotas.items():
            tenant_stats[tid] = {
                "operations": quota.current_day_operations,
                "bytes_processed": quota.total_bytes_processed,
                "quota_limit": quota.max_operations_per_day
            }
        stats["all_tenants"] = tenant_stats
    else:
        quota = _get_tenant_quota(tenant_id)
        stats["tenant_stats"] = {
            "operations": quota.current_day_operations,
            "bytes_processed": quota.total_bytes_processed,
            "quota_limit": quota.max_operations_per_day,
            "quota_remaining": quota.max_operations_per_day - quota.current_day_operations
        }
    
    return stats


# ========== 注册技能 ==========

async def register_data_skills():
    """注册所有数据技能"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        (json_format_skill, json_format_skill._skill_metadata),
        (data_transform_skill, data_transform_skill._skill_metadata),
        (data_validate_skill, data_validate_skill._skill_metadata),
        (data_compress_skill, data_compress_skill._skill_metadata),
        (data_encrypt_skill, data_encrypt_skill._skill_metadata),
        (data_stats_skill, data_stats_skill._skill_metadata),
        (data_mask_skill, data_mask_skill._skill_metadata),
        (data_diff_skill, data_diff_skill._skill_metadata),
        (data_skill_health, data_skill_health._skill_metadata),
        (data_skill_stats_func, data_skill_stats_func._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
        logger.info("Registered data skill: %s", metadata.skill_id)
