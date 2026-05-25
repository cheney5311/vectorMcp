"""
工具类技能 - 通用工具能力

包含：
- 计算器（安全表达式计算、科学计算）
- 日期时间（多时区、格式转换、计算）
- 哈希计算（多种算法）
- UUID生成（多版本）
- 编码转换（Base64、URL编码等）
- 随机数生成
- 数据校验（身份证、邮箱等）
- 单位转换

生产级特性：
- RBAC权限控制
- 监控与链路追踪
- 审计日志
- 多租户隔离
- 输入验证
"""

import ast
import base64
import hashlib
import hmac
import logging
import math
import operator
import random
import re
import secrets
import string
import time
import urllib.parse
import uuid as uuid_module
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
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
class UtilitySkillConfig:
    """工具技能配置"""
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    max_expression_length: int = 1000
    max_random_count: int = 10000
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 50000  # 每日操作限额


# 全局配置实例
_utility_skill_config: Optional[UtilitySkillConfig] = None


def get_utility_skill_config() -> UtilitySkillConfig:
    """获取工具技能配置"""
    global _utility_skill_config
    if _utility_skill_config is None:
        _utility_skill_config = UtilitySkillConfig()
    return _utility_skill_config


def set_utility_skill_config(config: UtilitySkillConfig) -> None:
    """设置工具技能配置"""
    global _utility_skill_config
    _utility_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantUtilityQuota:
    """租户工具操作配额"""
    tenant_id: str
    max_operations_per_day: int = 50000
    current_day_operations: int = 0
    last_reset_day: datetime = field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantUtilityQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantUtilityQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_utility_skill_config()
        _tenant_quotas[tenant_id] = TenantUtilityQuota(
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
    config = get_utility_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_operations >= quota.max_operations_per_day:
        return False, f"Daily quota exceeded ({quota.max_operations_per_day})"
    
    return True, None


async def _record_tenant_operation(tenant_id: str) -> None:
    """记录租户操作"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_operations += 1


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
    config = get_utility_skill_config()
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


# ========== 计算器技能 ==========

# 支持的数学函数
_MATH_FUNCTIONS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "sqrt": math.sqrt, "exp": math.exp, "log": math.log,
    "log10": math.log10, "log2": math.log2,
    "ceil": math.ceil, "floor": math.floor, "round": round,
    "abs": abs, "pow": pow, "max": max, "min": min,
    "degrees": math.degrees, "radians": math.radians,
    "factorial": math.factorial, "gcd": math.gcd,
}

# 数学常量
_MATH_CONSTANTS = {
    "pi": math.pi, "e": math.e, "tau": math.tau,
    "inf": math.inf, "nan": math.nan
}


@skill(
    skill_id="calculator",
    name="计算器",
    description="安全的数学表达式计算器，支持科学计算函数",
    parameters=[
        SkillParameter(name="expression", type="string", description="数学表达式，支持 +,-,*,/,**,%,() 及数学函数", max_length=2000),
        SkillParameter(name="precision", type="integer", description="小数精度", required=False, default=6, min_value=0, max_value=15),
        SkillParameter(name="mode", type="string", description="计算模式", required=False, default="normal", enum=["normal", "scientific", "programmer"]),
        SkillParameter(name="angle_unit", type="string", description="角度单位（三角函数）", required=False, default="radians", enum=["radians", "degrees"]),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["math", "calculator", "utility"]
)
async def calculator_skill(
    expression: str,
    precision: int = 6,
    mode: str = "normal",
    angle_unit: str = "radians",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    安全计算器技能 - 生产级增强版

    支持：
    - 基本运算：+, -, *, /, **, %, //
    - 科学函数：sin, cos, tan, sqrt, log, exp等
    - 数学常量：pi, e, tau
    - 程序员模式：二进制、十六进制转换
    """
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"calc-{uuid_module.uuid4().hex[:12]}"
    skill_id = "calculator"
    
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
        
        # 3. 输入验证
        if len(expression) > config.max_expression_length:
            raise SkillExecutionError.param_error(
                f"Expression too long: {len(expression)} (max: {config.max_expression_length})"
            )
        
        # 4. 执行计算
        if mode == "programmer":
            result = _programmer_calc(expression)
        elif mode == "scientific":
            result = _scientific_eval(expression, angle_unit)
        else:
            result = _safe_eval(expression)
        
        if isinstance(result, float):
            result = round(result, precision)
        
        # 5. 构建响应
        response: Dict[str, Any] = {
            "expression": expression,
            "result": result,
            "result_type": type(result).__name__,
            "mode": mode,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        # 程序员模式额外输出
        if mode == "programmer" and isinstance(result, int):
            response["binary"] = bin(result)
            response["octal"] = oct(result)
            response["hexadecimal"] = hex(result)
        
        # 6. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        response["duration_ms"] = round(duration_ms, 2)
        
        # 7. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "utility_skill_calculator_total", 1,
                {"mode": mode, "tenant_id": tenant_id}
            )
        
        return response
        
    except ZeroDivisionError:
        return {"expression": expression, "error": "Division by zero", "trace_id": trace_id}
    except OverflowError:
        return {"expression": expression, "error": "Result overflow", "trace_id": trace_id}
    except SkillExecutionError:
        raise
    except (ValueError, TypeError) as e:
        return {"expression": expression, "error": f"Invalid expression: {e}", "trace_id": trace_id}
    except Exception as e:  # pylint: disable=broad-exception-caught
        return {"expression": expression, "error": f"Calculation error: {e}", "trace_id": trace_id}


def _safe_eval(expression: str) -> float:
    """安全地计算数学表达式"""
    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    def _eval_node(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError(f"Invalid constant: {node.value}")

        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in allowed_operators:
                raise ValueError(f"Operator not allowed: {op_type.__name__}")

            left = _eval_node(node.left)
            right = _eval_node(node.right)
            return allowed_operators[op_type](left, right)

        elif isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in allowed_operators:
                raise ValueError(f"Operator not allowed: {op_type.__name__}")

            operand = _eval_node(node.operand)
            return allowed_operators[op_type](operand)

        elif isinstance(node, ast.Expression):
            return _eval_node(node.body)

        else:
            raise ValueError(f"Invalid node type: {type(node).__name__}")

    tree = ast.parse(expression, mode='eval')
    return _eval_node(tree)


def _scientific_eval(expression: str, angle_unit: str) -> float:
    """科学计算表达式"""
    # 替换常量
    expr = expression
    for name, value in _MATH_CONSTANTS.items():
        expr = re.sub(rf'\b{name}\b', str(value), expr)
    
    # 替换函数调用
    for func_name, func in _MATH_FUNCTIONS.items():
        pattern = rf'{func_name}\s*\(\s*([^)]+)\s*\)'
        matches = re.findall(pattern, expr)
        for match in matches:
            try:
                arg = _safe_eval(match)
                # 三角函数角度转换
                if func_name in ["sin", "cos", "tan"] and angle_unit == "degrees":
                    arg = math.radians(arg)
                result = func(arg)
                expr = expr.replace(f"{func_name}({match})", str(result), 1)
            except (ValueError, ZeroDivisionError):
                pass
    
    return _safe_eval(expr)


def _programmer_calc(expression: str) -> int:
    """程序员模式计算"""
    expr = expression.strip()
    
    # 检测进制前缀并转换
    if expr.startswith("0b") or expr.startswith("0B"):
        return int(expr, 2)
    elif expr.startswith("0o") or expr.startswith("0O"):
        return int(expr, 8)
    elif expr.startswith("0x") or expr.startswith("0X"):
        return int(expr, 16)
    
    # 处理表达式中的进制数
    expr = re.sub(r'0b[01]+', lambda m: str(int(m.group(), 2)), expr, flags=re.IGNORECASE)
    expr = re.sub(r'0o[0-7]+', lambda m: str(int(m.group(), 8)), expr, flags=re.IGNORECASE)
    expr = re.sub(r'0x[0-9a-fA-F]+', lambda m: str(int(m.group(), 16)), expr)
    
    result = _safe_eval(expr)
    return int(result)


# ========== 日期时间技能 ==========

# 时区映射
_TIMEZONE_MAP = {
    "UTC": timezone.utc,
    "GMT": timezone.utc,
    "CST": timezone(timedelta(hours=8)),  # 中国标准时间
    "EST": timezone(timedelta(hours=-5)),  # 美东
    "PST": timezone(timedelta(hours=-8)),  # 美西
    "JST": timezone(timedelta(hours=9)),   # 日本
    "KST": timezone(timedelta(hours=9)),   # 韩国
    "CET": timezone(timedelta(hours=1)),   # 中欧
    "IST": timezone(timedelta(hours=5, minutes=30)),  # 印度
}


@skill(
    skill_id="datetime",
    name="日期时间",
    description="日期时间处理和格式化，支持多时区",
    parameters=[
        SkillParameter(name="action", type="string", description="操作类型", enum=["now", "format", "parse", "diff", "add", "convert", "range", "is_workday"]),
        SkillParameter(name="datetime_str", type="string", description="日期时间字符串", required=False),
        SkillParameter(name="format", type="string", description="格式字符串", required=False, default="%Y-%m-%d %H:%M:%S"),
        SkillParameter(name="days", type="integer", description="天数（用于add操作）", required=False, default=0),
        SkillParameter(name="hours", type="integer", description="小时数（用于add操作）", required=False, default=0),
        SkillParameter(name="minutes", type="integer", description="分钟数（用于add操作）", required=False, default=0),
        SkillParameter(name="datetime_str2", type="string", description="第二个日期时间字符串", required=False),
        SkillParameter(name="timezone_from", type="string", description="源时区", required=False, default="UTC"),
        SkillParameter(name="timezone_to", type="string", description="目标时区", required=False, default="CST"),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["datetime", "time", "utility"]
)
async def datetime_skill(
    action: str,
    datetime_str: Optional[str] = None,
    format: str = "%Y-%m-%d %H:%M:%S",  # pylint: disable=redefined-builtin
    days: int = 0,
    hours: int = 0,
    minutes: int = 0,
    datetime_str2: Optional[str] = None,
    timezone_from: str = "UTC",
    timezone_to: str = "CST",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """日期时间处理技能 - 生产级增强版"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"datetime-{uuid_module.uuid4().hex[:12]}"
    skill_id = "datetime"
    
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
        
        now = datetime.now()
        result: Dict[str, Any] = {"action": action, "trace_id": trace_id, "tenant_id": tenant_id}

        if action == "now":
            result.update({
                "datetime": now.strftime(format),
                "timestamp": now.timestamp(),
                "timestamp_ms": int(now.timestamp() * 1000),
                "iso": now.isoformat(),
                "utc": datetime.utcnow().isoformat() + "Z",
                "components": {
                    "year": now.year,
                    "month": now.month,
                    "day": now.day,
                    "hour": now.hour,
                    "minute": now.minute,
                    "second": now.second,
                    "microsecond": now.microsecond,
                    "weekday": now.strftime("%A"),
                    "weekday_num": now.weekday(),
                    "day_of_year": now.timetuple().tm_yday,
                    "week_of_year": now.isocalendar()[1],
                    "timezone": now.astimezone().tzname()
                }
            })

        elif action == "format":
            dt = _parse_datetime(datetime_str) if datetime_str else now
            result.update({
                "input": datetime_str or "now",
                "formatted": dt.strftime(format),
                "format_string": format
            })

        elif action == "parse":
            if not datetime_str:
                return {"error": "datetime_str is required for parse action", "trace_id": trace_id}

            dt = _parse_datetime(datetime_str)
            result.update({
                "input": datetime_str,
                "parsed": dt.isoformat(),
                "timestamp": dt.timestamp(),
                "components": {
                    "year": dt.year,
                    "month": dt.month,
                    "day": dt.day,
                    "hour": dt.hour,
                    "minute": dt.minute,
                    "second": dt.second,
                    "weekday": dt.strftime("%A")
                }
            })

        elif action == "diff":
            if not datetime_str or not datetime_str2:
                return {"error": "Both datetime_str and datetime_str2 are required", "trace_id": trace_id}

            dt1 = _parse_datetime(datetime_str)
            dt2 = _parse_datetime(datetime_str2)
            diff = dt2 - dt1

            total_seconds = diff.total_seconds()
            result.update({
                "datetime1": dt1.isoformat(),
                "datetime2": dt2.isoformat(),
                "difference": {
                    "days": diff.days,
                    "seconds": diff.seconds,
                    "microseconds": diff.microseconds,
                    "total_seconds": total_seconds,
                    "total_minutes": total_seconds / 60,
                    "total_hours": total_seconds / 3600,
                    "total_days": total_seconds / 86400,
                    "total_weeks": total_seconds / 604800,
                    "human_readable": _format_duration(total_seconds)
                }
            })

        elif action == "add":
            dt = _parse_datetime(datetime_str) if datetime_str else now
            delta = timedelta(days=days, hours=hours, minutes=minutes)
            result_dt = dt + delta

            result.update({
                "original": dt.isoformat(),
                "added": {"days": days, "hours": hours, "minutes": minutes},
                "result": result_dt.isoformat(),
                "result_formatted": result_dt.strftime(format),
                "result_timestamp": result_dt.timestamp()
            })

        elif action == "convert":
            # 时区转换
            dt = _parse_datetime(datetime_str) if datetime_str else now
            tz_from = _TIMEZONE_MAP.get(timezone_from.upper(), timezone.utc)
            tz_to = _TIMEZONE_MAP.get(timezone_to.upper(), timezone.utc)
            
            dt_with_tz = dt.replace(tzinfo=tz_from)
            dt_converted = dt_with_tz.astimezone(tz_to)
            
            result.update({
                "original": dt.isoformat(),
                "original_timezone": timezone_from,
                "converted": dt_converted.strftime(format),
                "target_timezone": timezone_to,
                "offset_hours": (tz_to.utcoffset(None) - tz_from.utcoffset(None)).total_seconds() / 3600  # type: ignore
            })

        elif action == "range":
            # 生成日期范围
            dt_start = _parse_datetime(datetime_str) if datetime_str else now
            dt_end = _parse_datetime(datetime_str2) if datetime_str2 else dt_start + timedelta(days=7)
            
            dates = []
            current = dt_start
            while current <= dt_end:
                dates.append(current.strftime("%Y-%m-%d"))
                current += timedelta(days=1)
            
            result.update({
                "start": dt_start.isoformat(),
                "end": dt_end.isoformat(),
                "dates": dates[:100],  # 限制返回数量
                "total_days": len(dates)
            })

        elif action == "is_workday":
            # 判断是否为工作日
            dt = _parse_datetime(datetime_str) if datetime_str else now
            is_weekend = dt.weekday() >= 5
            
            result.update({
                "date": dt.strftime("%Y-%m-%d"),
                "weekday": dt.strftime("%A"),
                "weekday_num": dt.weekday(),
                "is_weekend": is_weekend,
                "is_workday": not is_weekend
            })

        else:
            return {"error": f"Unknown action: {action}", "trace_id": trace_id}
        
        # 3. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        result["duration_ms"] = round(duration_ms, 2)
        
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Datetime skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


def _parse_datetime(dt_str: str) -> datetime:
    """解析日期时间字符串"""
    if not dt_str:
        return datetime.now()
    
    # 检查是否为时间戳
    if dt_str.isdigit():
        ts = int(dt_str)
        if ts > 10000000000:  # 毫秒时间戳
            ts = ts / 1000
        return datetime.fromtimestamp(ts)
    
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y%m%d",
        "%Y%m%d%H%M%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%dT%H:%M:%S%z",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(dt_str, fmt)
        except ValueError:
            continue

    raise ValueError(f"Cannot parse datetime: {dt_str}")


def _format_duration(seconds: float) -> str:
    """格式化持续时间为人类可读格式"""
    if abs(seconds) < 60:
        return f"{seconds:.1f} seconds"
    elif abs(seconds) < 3600:
        return f"{seconds / 60:.1f} minutes"
    elif abs(seconds) < 86400:
        return f"{seconds / 3600:.1f} hours"
    else:
        return f"{seconds / 86400:.1f} days"


# ========== 哈希计算技能 ==========

@skill(
    skill_id="hash",
    name="哈希计算",
    description="计算文本或数据的哈希值，支持多种算法",
    parameters=[
        SkillParameter(name="text", type="string", description="要计算哈希的文本"),
        SkillParameter(name="algorithm", type="string", description="哈希算法", default="sha256", enum=["md5", "sha1", "sha256", "sha384", "sha512", "sha3_256", "sha3_512", "blake2b", "blake2s"]),
        SkillParameter(name="encoding", type="string", description="输入编码", required=False, default="utf-8", enum=["utf-8", "ascii", "latin-1"]),
        SkillParameter(name="output_format", type="string", description="输出格式", required=False, default="hex", enum=["hex", "base64", "bytes"]),
        SkillParameter(name="hmac_key", type="string", description="HMAC密钥（可选）", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["hash", "crypto", "utility"]
)
async def hash_skill(
    text: str,
    algorithm: str = "sha256",
    encoding: str = "utf-8",
    output_format: str = "hex",
    hmac_key: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """哈希计算技能 """
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"hash-{uuid_module.uuid4().hex[:12]}"
    skill_id = "hash"
    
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
        
        # 支持的算法
        algorithms = {
            "md5": hashlib.md5,
            "sha1": hashlib.sha1,
            "sha256": hashlib.sha256,
            "sha384": hashlib.sha384,
            "sha512": hashlib.sha512,
            "sha3_256": hashlib.sha3_256,
            "sha3_512": hashlib.sha3_512,
            "blake2b": hashlib.blake2b,
            "blake2s": hashlib.blake2s
        }

        hash_func = algorithms.get(algorithm.lower())
        if not hash_func:
            return {"error": f"Unknown algorithm: {algorithm}", "trace_id": trace_id}

        text_bytes = text.encode(encoding)
        
        # 计算哈希
        if hmac_key:
            # HMAC计算
            key_bytes = hmac_key.encode(encoding)
            hash_obj = hmac.new(key_bytes, text_bytes, algorithm.lower())
        else:
            hash_obj = hash_func(text_bytes)
        
        # 格式化输出
        if output_format == "base64":
            hash_result = base64.b64encode(hash_obj.digest()).decode("ascii")
        elif output_format == "bytes":
            hash_result = list(hash_obj.digest())
        else:  # hex
            hash_result = hash_obj.hexdigest()
        
        # 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)

        return {
            "algorithm": algorithm,
            "input_length": len(text),
            "input_bytes": len(text_bytes),
            "hash": hash_result,
            "hash_length": len(hash_obj.hexdigest()) if isinstance(hash_result, str) else len(hash_obj.digest()),
            "output_format": output_format,
            "is_hmac": bool(hmac_key),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Hash skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


# ========== UUID生成技能 ==========

@skill(
    skill_id="uuid",
    name="UUID生成",
    description="生成各种格式的UUID/ULID",
    parameters=[
        SkillParameter(name="version", type="integer", description="UUID版本", default=4, enum=["1", "4", "5"]),
        SkillParameter(name="count", type="integer", description="生成数量", required=False, default=1, min_value=1, max_value=1000),
        SkillParameter(name="format", type="string", description="输出格式", required=False, default="standard", enum=["standard", "hex", "urn", "base64", "short"]),
        SkillParameter(name="namespace", type="string", description="UUID v5命名空间", required=False, default="dns", enum=["dns", "url", "oid", "x500"]),
        SkillParameter(name="name", type="string", description="UUID v5名称", required=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["uuid", "id", "utility"]
)
async def uuid_skill(
    version: int = 4,
    count: int = 1,
    format: str = "standard",  # pylint: disable=redefined-builtin
    namespace: str = "dns",
    name: Optional[str] = None,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """UUID生成技能 - 生产级增强版"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"uuid-{uuid_module.uuid4().hex[:12]}"
    skill_id = "uuid"
    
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
        
        # 限制数量
        if count > config.max_random_count:
            count = config.max_random_count
        
        # 命名空间映射
        namespaces = {
            "dns": uuid_module.NAMESPACE_DNS,
            "url": uuid_module.NAMESPACE_URL,
            "oid": uuid_module.NAMESPACE_OID,
            "x500": uuid_module.NAMESPACE_X500
        }
        
        results = []

        for _ in range(count):
            if version == 1:
                u = uuid_module.uuid1()
            elif version == 5 and name:
                ns = namespaces.get(namespace, uuid_module.NAMESPACE_DNS)
                u = uuid_module.uuid5(ns, name)
            else:  # version 4
                u = uuid_module.uuid4()

            if format == "hex":
                results.append(u.hex)
            elif format == "urn":
                results.append(u.urn)
            elif format == "base64":
                results.append(base64.urlsafe_b64encode(u.bytes).decode("ascii").rstrip("="))
            elif format == "short":
                # 短格式 (22字符)
                results.append(base64.urlsafe_b64encode(u.bytes).decode("ascii").rstrip("="))
            else:  # standard
                results.append(str(u))
        
        # 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)

        return {
            "version": version,
            "format": format,
            "count": count,
            "uuids": results if count > 1 else results[0],
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("UUID skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


# ========== 编码转换技能 ==========

@skill(
    skill_id="encoding",
    name="编码转换",
    description="各种编码格式的转换：Base64、URL编码、十六进制等",
    parameters=[
        SkillParameter(name="action", type="string", description="操作类型", enum=["base64_encode", "base64_decode", "url_encode", "url_decode", "hex_encode", "hex_decode", "unicode_escape", "unicode_unescape"]),
        SkillParameter(name="text", type="string", description="要处理的文本"),
        SkillParameter(name="encoding", type="string", description="字符编码", required=False, default="utf-8"),
        SkillParameter(name="url_safe", type="boolean", description="Base64使用URL安全编码", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["encoding", "base64", "url", "utility"]
)
async def encoding_skill(
    action: str,
    text: str,
    encoding: str = "utf-8",
    url_safe: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """编码转换技能"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"encoding-{uuid_module.uuid4().hex[:12]}"
    skill_id = "encoding"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        result_text = ""
        
        if action == "base64_encode":
            text_bytes = text.encode(encoding)
            if url_safe:
                result_text = base64.urlsafe_b64encode(text_bytes).decode("ascii")
            else:
                result_text = base64.b64encode(text_bytes).decode("ascii")
                
        elif action == "base64_decode":
            if url_safe:
                result_bytes = base64.urlsafe_b64decode(text)
            else:
                result_bytes = base64.b64decode(text)
            result_text = result_bytes.decode(encoding)
            
        elif action == "url_encode":
            result_text = urllib.parse.quote(text, safe="")
            
        elif action == "url_decode":
            result_text = urllib.parse.unquote(text)
            
        elif action == "hex_encode":
            result_text = text.encode(encoding).hex()
            
        elif action == "hex_decode":
            result_text = bytes.fromhex(text).decode(encoding)
            
        elif action == "unicode_escape":
            result_text = text.encode("unicode_escape").decode("ascii")
            
        elif action == "unicode_unescape":
            result_text = text.encode("ascii").decode("unicode_escape")
            
        else:
            return {"error": f"Unknown action: {action}", "trace_id": trace_id}
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        
        return {
            "action": action,
            "input_length": len(text),
            "output_length": len(result_text),
            "result": result_text,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Encoding skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


# ========== 随机数生成技能 ==========

@skill(
    skill_id="random",
    name="随机数生成",
    description="生成各种类型的随机数据",
    parameters=[
        SkillParameter(name="type", type="string", description="随机类型", enum=["integer", "float", "string", "password", "choice", "shuffle", "sample", "token"]),
        SkillParameter(name="min_value", type="number", description="最小值（integer/float）", required=False, default=0),
        SkillParameter(name="max_value", type="number", description="最大值（integer/float）", required=False, default=100),
        SkillParameter(name="length", type="integer", description="长度（string/password/token）", required=False, default=16, min_value=1, max_value=1024),
        SkillParameter(name="count", type="integer", description="生成数量", required=False, default=1, min_value=1, max_value=1000),
        SkillParameter(name="charset", type="string", description="字符集", required=False, default="alphanumeric", enum=["alphanumeric", "alpha", "numeric", "hex", "custom"]),
        SkillParameter(name="custom_chars", type="string", description="自定义字符集", required=False),
        SkillParameter(name="items", type="array", description="选择列表（choice/shuffle/sample）", required=False),
        SkillParameter(name="include_special", type="boolean", description="包含特殊字符（password）", required=False, default=True),
        SkillParameter(name="secure", type="boolean", description="使用加密安全随机数", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["random", "password", "utility"]
)
async def random_skill(
    type: str,  # pylint: disable=redefined-builtin
    min_value: float = 0,
    max_value: float = 100,
    length: int = 16,
    count: int = 1,
    charset: str = "alphanumeric",
    custom_chars: Optional[str] = None,
    items: Optional[List[Any]] = None,
    include_special: bool = True,
    secure: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """随机数生成技能"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"random-{uuid_module.uuid4().hex[:12]}"
    skill_id = "random"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        # 限制数量
        if count > config.max_random_count:
            count = config.max_random_count
        
        # 字符集定义
        charsets = {
            "alphanumeric": string.ascii_letters + string.digits,
            "alpha": string.ascii_letters,
            "numeric": string.digits,
            "hex": string.hexdigits.lower()[:16],
            "custom": custom_chars or ""
        }
        
        results = []
        
        for _ in range(count):
            if type == "integer":
                if secure:
                    results.append(secrets.randbelow(int(max_value - min_value + 1)) + int(min_value))
                else:
                    results.append(random.randint(int(min_value), int(max_value)))
                    
            elif type == "float":
                results.append(random.uniform(min_value, max_value))
                
            elif type == "string":
                chars = charsets.get(charset, charsets["alphanumeric"])
                if secure:
                    results.append("".join(secrets.choice(chars) for _ in range(length)))
                else:
                    results.append("".join(random.choice(chars) for _ in range(length)))
                    
            elif type == "password":
                chars = string.ascii_letters + string.digits
                if include_special:
                    chars += "!@#$%^&*()_+-=[]{}|;:,.<>?"
                if secure:
                    results.append("".join(secrets.choice(chars) for _ in range(length)))
                else:
                    results.append("".join(random.choice(chars) for _ in range(length)))
                    
            elif type == "token":
                # 生成安全令牌
                results.append(secrets.token_hex(length // 2) if length > 0 else "")
                
            elif type == "choice" and items:
                if secure:
                    results.append(secrets.choice(items))
                else:
                    results.append(random.choice(items))
                    
            elif type == "shuffle" and items:
                shuffled = items.copy()
                random.shuffle(shuffled)
                results.append(shuffled)
                
            elif type == "sample" and items:
                sample_size = min(length, len(items))
                results.append(random.sample(items, sample_size))
                
            else:
                return {"error": f"Invalid type or missing parameters: {type}", "trace_id": trace_id}
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        
        return {
            "type": type,
            "count": count,
            "results": results if count > 1 else results[0],
            "secure": secure,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Random skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


# ========== 数据校验技能 ==========

# 中国身份证校验码计算
def _verify_chinese_id(id_number: str) -> Tuple[bool, str]:
    """验证中国身份证号"""
    if len(id_number) != 18:
        return False, "ID number must be 18 digits"
    
    # 加权因子
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_codes = "10X98765432"
    
    try:
        total = sum(int(id_number[i]) * weights[i] for i in range(17))
        expected_check = check_codes[total % 11]
        if id_number[-1].upper() != expected_check:
            return False, f"Invalid check digit (expected: {expected_check})"
        return True, "Valid"
    except (ValueError, IndexError):
        return False, "Invalid ID number format"


@skill(
    skill_id="validate",
    name="数据校验",
    description="校验各种数据格式：邮箱、电话、身份证、信用卡等",
    parameters=[
        SkillParameter(name="type", type="string", description="校验类型", enum=["email", "phone", "chinese_id", "credit_card", "url", "ip", "isbn", "regex"]),
        SkillParameter(name="value", type="string", description="要校验的值"),
        SkillParameter(name="pattern", type="string", description="正则表达式（regex类型）", required=False),
        SkillParameter(name="country", type="string", description="国家代码（phone类型）", required=False, default="CN"),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["validate", "verification", "utility"]
)
async def validate_skill(
    type: str,  # pylint: disable=redefined-builtin
    value: str,
    pattern: Optional[str] = None,
    country: str = "CN",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """数据校验技能"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"validate-{uuid_module.uuid4().hex[:12]}"
    skill_id = "validate"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        valid = False
        message = ""
        details: Dict[str, Any] = {}
        
        if type == "email":
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            valid = bool(re.match(email_pattern, value))
            message = "Valid email" if valid else "Invalid email format"
            if valid:
                parts = value.split("@")
                details = {"local": parts[0], "domain": parts[1]}
                
        elif type == "phone":
            # 中国手机号
            if country.upper() == "CN":
                phone_pattern = r'^1[3-9]\d{9}$'
                valid = bool(re.match(phone_pattern, value.replace(" ", "").replace("-", "")))
                message = "Valid Chinese phone" if valid else "Invalid Chinese phone format"
            else:
                # 通用国际格式
                phone_pattern = r'^\+?[\d\s-]{7,15}$'
                valid = bool(re.match(phone_pattern, value))
                message = "Valid phone format" if valid else "Invalid phone format"
                
        elif type == "chinese_id":
            valid, message = _verify_chinese_id(value)
            if valid:
                # 提取信息
                details = {
                    "province": value[:2],
                    "city": value[2:4],
                    "district": value[4:6],
                    "birth_year": value[6:10],
                    "birth_month": value[10:12],
                    "birth_day": value[12:14],
                    "gender": "Male" if int(value[16]) % 2 == 1 else "Female"
                }
                
        elif type == "credit_card":
            # Luhn算法校验
            digits = [int(d) for d in value.replace(" ", "").replace("-", "") if d.isdigit()]
            if len(digits) < 13 or len(digits) > 19:
                valid = False
                message = "Invalid credit card length"
            else:
                checksum = 0
                for i, d in enumerate(reversed(digits)):
                    if i % 2 == 1:
                        d *= 2
                        if d > 9:
                            d -= 9
                    checksum += d
                valid = checksum % 10 == 0
                message = "Valid credit card (Luhn check passed)" if valid else "Invalid credit card (Luhn check failed)"
                
                if valid:
                    # 识别卡类型
                    card_num = "".join(map(str, digits))
                    if card_num.startswith("4"):
                        details["card_type"] = "Visa"
                    elif card_num[:2] in ["51", "52", "53", "54", "55"]:
                        details["card_type"] = "MasterCard"
                    elif card_num[:2] in ["34", "37"]:
                        details["card_type"] = "American Express"
                    elif card_num.startswith("62"):
                        details["card_type"] = "UnionPay"
                    else:
                        details["card_type"] = "Unknown"
                        
        elif type == "url":
            url_pattern = r'^https?://[^\s/$.?#].[^\s]*$'
            valid = bool(re.match(url_pattern, value, re.IGNORECASE))
            message = "Valid URL" if valid else "Invalid URL format"
            if valid:
                parsed = urllib.parse.urlparse(value)
                details = {
                    "scheme": parsed.scheme,
                    "host": parsed.hostname,
                    "port": parsed.port,
                    "path": parsed.path
                }
                
        elif type == "ip":
            # IPv4
            ipv4_pattern = r'^(\d{1,3}\.){3}\d{1,3}$'
            # IPv6
            ipv6_pattern = r'^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$'
            
            if re.match(ipv4_pattern, value):
                parts = value.split(".")
                valid = all(0 <= int(p) <= 255 for p in parts)
                message = "Valid IPv4" if valid else "Invalid IPv4 (octets must be 0-255)"
                details["version"] = "IPv4"
            elif re.match(ipv6_pattern, value):
                valid = True
                message = "Valid IPv6"
                details["version"] = "IPv6"
            else:
                valid = False
                message = "Invalid IP format"
                
        elif type == "isbn":
            # 去除分隔符
            isbn = value.replace("-", "").replace(" ", "")
            
            if len(isbn) == 10:
                # ISBN-10
                try:
                    total = sum((10 - i) * (10 if c == 'X' else int(c)) for i, c in enumerate(isbn))
                    valid = total % 11 == 0
                    message = "Valid ISBN-10" if valid else "Invalid ISBN-10 checksum"
                    details["format"] = "ISBN-10"
                except ValueError:
                    valid = False
                    message = "Invalid ISBN-10 format"
            elif len(isbn) == 13:
                # ISBN-13
                try:
                    total = sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(isbn))
                    valid = total % 10 == 0
                    message = "Valid ISBN-13" if valid else "Invalid ISBN-13 checksum"
                    details["format"] = "ISBN-13"
                except ValueError:
                    valid = False
                    message = "Invalid ISBN-13 format"
            else:
                valid = False
                message = "ISBN must be 10 or 13 digits"
                
        elif type == "regex" and pattern:
            try:
                valid = bool(re.match(pattern, value))
                message = "Pattern matched" if valid else "Pattern not matched"
                details["pattern"] = pattern
            except re.error as e:
                valid = False
                message = f"Invalid regex pattern: {e}"
                
        else:
            return {"error": f"Unknown type or missing parameters: {type}", "trace_id": trace_id}
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        
        return {
            "type": type,
            "value": value[:50] + "..." if len(value) > 50 else value,  # 截断长值
            "valid": valid,
            "message": message,
            "details": details,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Validate skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


# ========== 单位转换技能 ==========

# 单位转换系数（以基本单位为1）
_UNIT_CONVERSIONS = {
    "length": {
        "m": 1, "km": 1000, "cm": 0.01, "mm": 0.001,
        "mile": 1609.344, "yard": 0.9144, "foot": 0.3048, "inch": 0.0254,
        "nm": 1e-9, "um": 1e-6
    },
    "weight": {
        "kg": 1, "g": 0.001, "mg": 1e-6, "t": 1000,
        "lb": 0.453592, "oz": 0.0283495, "stone": 6.35029
    },
    "temperature": {
        "celsius": "special", "fahrenheit": "special", "kelvin": "special"
    },
    "volume": {
        "l": 1, "ml": 0.001, "m3": 1000, "cm3": 0.001,
        "gallon": 3.78541, "quart": 0.946353, "pint": 0.473176
    },
    "time": {
        "s": 1, "ms": 0.001, "us": 1e-6, "ns": 1e-9,
        "min": 60, "h": 3600, "day": 86400, "week": 604800, "year": 31536000
    },
    "data": {
        "b": 1, "kb": 1024, "mb": 1024**2, "gb": 1024**3, "tb": 1024**4,
        "bit": 0.125, "kbit": 128, "mbit": 131072, "gbit": 134217728
    }
}


@skill(
    skill_id="unit_convert",
    name="单位转换",
    description="各种单位之间的转换：长度、重量、温度、体积等",
    parameters=[
        SkillParameter(name="value", type="number", description="要转换的值"),
        SkillParameter(name="from_unit", type="string", description="源单位"),
        SkillParameter(name="to_unit", type="string", description="目标单位"),
        SkillParameter(name="category", type="string", description="单位类别", enum=["length", "weight", "temperature", "volume", "time", "data"]),
        SkillParameter(name="precision", type="integer", description="小数精度", required=False, default=6),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["unit", "convert", "utility"]
)
async def unit_convert_skill(
    value: float,
    from_unit: str,
    to_unit: str,
    category: str,
    precision: int = 6,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """单位转换技能"""
    start_time = time.time()
    config = get_utility_skill_config()
    trace_id = f"unit-{uuid_module.uuid4().hex[:12]}"
    skill_id = "unit_convert"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 配额检查
        quota_ok, quota_reason = await _check_tenant_quota(tenant_id)
        if not quota_ok:
            raise SkillExecutionError.res_error(f"Quota exceeded: {quota_reason}")
        
        category = category.lower()
        from_unit = from_unit.lower()
        to_unit = to_unit.lower()
        
        if category not in _UNIT_CONVERSIONS:
            return {"error": f"Unknown category: {category}", "trace_id": trace_id}
        
        units = _UNIT_CONVERSIONS[category]
        
        # 温度特殊处理
        if category == "temperature":
            result = _convert_temperature(value, from_unit, to_unit)
            if result is None:
                return {"error": f"Unknown temperature unit: {from_unit} or {to_unit}", "trace_id": trace_id}
        else:
            if from_unit not in units or to_unit not in units:
                return {"error": f"Unknown unit: {from_unit} or {to_unit}", "trace_id": trace_id}
            
            # 先转换为基本单位，再转换为目标单位
            base_value = value * units[from_unit]
            result = base_value / units[to_unit]
        
        result = round(result, precision)
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id)
        
        return {
            "original_value": value,
            "original_unit": from_unit,
            "converted_value": result,
            "target_unit": to_unit,
            "category": category,
            "formula": f"{value} {from_unit} = {result} {to_unit}",
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Unit convert skill error: %s", e, exc_info=True)
        return {"error": str(e), "trace_id": trace_id}


def _convert_temperature(value: float, from_unit: str, to_unit: str) -> Optional[float]:
    """温度转换"""
    # 先转换为摄氏度
    if from_unit in ["celsius", "c"]:
        celsius = value
    elif from_unit in ["fahrenheit", "f"]:
        celsius = (value - 32) * 5 / 9
    elif from_unit in ["kelvin", "k"]:
        celsius = value - 273.15
    else:
        return None
    
    # 从摄氏度转换为目标单位
    if to_unit in ["celsius", "c"]:
        return celsius
    elif to_unit in ["fahrenheit", "f"]:
        return celsius * 9 / 5 + 32
    elif to_unit in ["kelvin", "k"]:
        return celsius + 273.15
    
    return None


# ========== 健康检查技能 ==========

@skill(
    skill_id="utility_health",
    name="工具技能健康检查",
    description="检查工具类技能的健康状态",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=30.0,
    tags=["health", "utility"]
)
async def utility_health_skill(
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """工具技能健康检查"""
    start_time = time.time()
    trace_id = f"health-{uuid_module.uuid4().hex[:12]}"
    skill_id = "utility_health"
    
    config = get_utility_skill_config()
    
    # RBAC权限检查
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
        if not allowed:
            return {"error": f"Permission denied: {deny_reason}", "trace_id": trace_id}
    
    health_status = {
        "overall": "healthy",
        "trace_id": trace_id,
        "timestamp": datetime.now().isoformat(),
        "tenant_id": tenant_id,
        "checks": {}
    }
    
    # 1. 检查配置
    health_status["checks"]["config"] = {
        "status": "healthy",
        "enable_monitoring": config.enable_monitoring,
        "enable_rbac": config.enable_rbac,
        "enable_tenant_isolation": config.enable_tenant_isolation
    }
    
    # 2. 检查租户配额
    if tenant_id in _tenant_quotas:
        quota = _tenant_quotas[tenant_id]
        usage_percent = (quota.current_day_operations / quota.max_operations_per_day) * 100
        health_status["checks"]["quota"] = {
            "status": "healthy" if usage_percent < 90 else "warning",
            "current": quota.current_day_operations,
            "max": quota.max_operations_per_day,
            "usage_percent": round(usage_percent, 2)
        }
    else:
        health_status["checks"]["quota"] = {
            "status": "healthy",
            "message": "No quota used yet"
        }
    
    # 3. 检查RBAC
    rbac = _get_rbac()
    if rbac:
        health_status["checks"]["rbac"] = {"status": "healthy", "available": True}
    else:
        health_status["checks"]["rbac"] = {"status": "healthy", "available": False, "message": "RBAC not configured"}
    
    # 4. 检查监控
    monitoring = _get_monitoring()
    if monitoring:
        health_status["checks"]["monitoring"] = {"status": "healthy", "available": True}
    else:
        health_status["checks"]["monitoring"] = {"status": "healthy", "available": False, "message": "Monitoring not configured"}
    
    # 5. 快速功能测试
    try:
        # 测试计算器
        test_result = _safe_eval("2 + 2")
        health_status["checks"]["calculator"] = {
            "status": "healthy" if test_result == 4 else "unhealthy",
            "test_result": test_result
        }
    except Exception as e:
        health_status["checks"]["calculator"] = {"status": "unhealthy", "error": str(e)}
        health_status["overall"] = "degraded"
    
    try:
        # 测试日期解析
        _parse_datetime("2024-01-01")
        health_status["checks"]["datetime"] = {"status": "healthy"}
    except Exception as e:
        health_status["checks"]["datetime"] = {"status": "unhealthy", "error": str(e)}
        health_status["overall"] = "degraded"
    
    try:
        # 测试UUID生成
        test_uuid = uuid_module.uuid4()
        health_status["checks"]["uuid"] = {"status": "healthy", "test_uuid": str(test_uuid)[:8] + "..."}
    except Exception as e:
        health_status["checks"]["uuid"] = {"status": "unhealthy", "error": str(e)}
        health_status["overall"] = "degraded"
    
    duration_ms = (time.time() - start_time) * 1000
    health_status["duration_ms"] = round(duration_ms, 2)
    
    return health_status


# ========== 统计技能 ==========

@skill(
    skill_id="utility_stats",
    name="工具技能统计",
    description="获取工具类技能的使用统计信息",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.UTILITY,
    timeout=10.0,
    tags=["stats", "utility"]
)
async def utility_stats_skill(
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """工具技能统计"""
    trace_id = f"stats-{uuid_module.uuid4().hex[:12]}"
    skill_id = "utility_stats"
    
    config = get_utility_skill_config()
    
    # RBAC权限检查
    if config.enable_rbac and user_id:
        allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
        if not allowed:
            return {"error": f"Permission denied: {deny_reason}", "trace_id": trace_id}
    
    stats = {
        "trace_id": trace_id,
        "timestamp": datetime.now().isoformat(),
        "tenant_id": tenant_id,
        "global_stats": {
            "total_tenants": len(_tenant_quotas)
        },
        "tenant_stats": {},
        "available_skills": [
            "calculator", "datetime", "hash", "uuid",
            "encoding", "random", "validate", "unit_convert",
            "utility_health", "utility_stats"
        ]
    }
    
    # 租户统计
    if tenant_id in _tenant_quotas:
        quota = _tenant_quotas[tenant_id]
        stats["tenant_stats"] = {
            "operations_today": quota.current_day_operations,
            "quota_limit": quota.max_operations_per_day,
            "quota_remaining": quota.max_operations_per_day - quota.current_day_operations,
            "last_reset": quota.last_reset_day.isoformat()
        }
    else:
        stats["tenant_stats"] = {
            "operations_today": 0,
            "message": "No operations recorded for this tenant"
        }
    
    # 所有租户汇总
    total_operations = sum(q.current_day_operations for q in _tenant_quotas.values())
    stats["global_stats"]["total_operations_today"] = total_operations
    
    return stats


# ========== 注册技能 ==========

async def register_utility_skills():
    """注册所有工具技能"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        (calculator_skill, calculator_skill._skill_metadata),
        (datetime_skill, datetime_skill._skill_metadata),
        (hash_skill, hash_skill._skill_metadata),
        (uuid_skill, uuid_skill._skill_metadata),
        (encoding_skill, encoding_skill._skill_metadata),
        (random_skill, random_skill._skill_metadata),
        (validate_skill, validate_skill._skill_metadata),
        (unit_convert_skill, unit_convert_skill._skill_metadata),
        (utility_health_skill, utility_health_skill._skill_metadata),
        (utility_stats_skill, utility_stats_skill._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
        logger.info("Registered utility skill: %s", metadata.skill_id)
