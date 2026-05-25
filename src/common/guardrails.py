"""
安全护栏 (Guardrails) - 生产级安全护栏系统

实现设计文档中的安全护栏能力：
1. 输入验证 - 防注入、长度限制、格式验证
2. 输出过滤 - 敏感词过滤、内容脱敏
3. 敏感词检测 - 可配置敏感词库
4. PII 脱敏 - 个人身份信息自动识别和脱敏
5. 内容安全检查 - 有害内容、毒性内容检测

生产级特性：
- 监控与链路追踪集成
- 审计日志
- 规则持久化和热加载
- 缓存支持
- 健康检查
- 多租户支持
- 可扩展的规则引擎
"""

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Optional, Pattern

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ========== 配置模型 ==========

class GuardrailsConfig(BaseModel):
    """安全护栏配置"""
    # 启用控制
    enabled: bool = Field(default=True, description="启用安全护栏")
    enable_input_validation: bool = Field(default=True, description="启用输入验证")
    enable_output_filtering: bool = Field(default=True, description="启用输出过滤")
    enable_content_safety: bool = Field(default=True, description="启用内容安全检查")
    enable_pii_masking: bool = Field(default=True, description="启用PII脱敏")
    
    # 输入验证配置
    max_input_length: int = Field(default=100000, description="最大输入长度")
    max_output_length: int = Field(default=500000, description="最大输出长度")
    block_on_high_risk: bool = Field(default=True, description="高风险时阻止")
    
    # 敏感词配置
    sensitive_words: list[str] = Field(default_factory=list, description="敏感词列表")
    sensitive_words_file: Optional[str] = Field(default=None, description="敏感词文件路径")
    
    # PII配置
    pii_types_to_mask: list[str] = Field(
        default_factory=lambda: ["phone", "id_card", "email", "bank_card", "ip_address"],
        description="需要脱敏的PII类型"
    )
    
    # 缓存配置
    enable_cache: bool = Field(default=True, description="启用缓存")
    cache_ttl_seconds: int = Field(default=300, description="缓存TTL")
    cache_max_size: int = Field(default=1000, description="缓存最大条目数")
    
    # 持久化配置
    enable_persistence: bool = Field(default=False, description="启用规则持久化")
    persistence_path: str = Field(default="./data/guardrails", description="持久化路径")
    
    # 监控配置
    enable_monitoring: bool = Field(default=True, description="启用监控")
    enable_audit: bool = Field(default=True, description="启用审计日志")
    
    # 多租户配置
    enable_tenant_isolation: bool = Field(default=False, description="启用租户隔离")
    
    # LLM辅助检测
    enable_llm_detection: bool = Field(default=False, description="启用LLM辅助检测")
    llm_detection_threshold: float = Field(default=0.8, description="LLM检测阈值")


# ========== 枚举类型 ==========

class RiskLevel(str, Enum):
    """风险级别"""
    NONE = "none"            # 无风险
    LOW = "low"              # 低风险
    MEDIUM = "medium"        # 中等风险
    HIGH = "high"            # 高风险
    CRITICAL = "critical"    # 严重风险
    
    @classmethod
    def from_score(cls, score: float) -> "RiskLevel":
        """从分数获取风险级别"""
        if score >= 0.9:
            return cls.CRITICAL
        elif score >= 0.7:
            return cls.HIGH
        elif score >= 0.5:
            return cls.MEDIUM
        elif score >= 0.3:
            return cls.LOW
        return cls.NONE
    
    def to_score(self) -> float:
        """转换为分数"""
        scores = {
            RiskLevel.NONE: 0.0,
            RiskLevel.LOW: 0.3,
            RiskLevel.MEDIUM: 0.5,
            RiskLevel.HIGH: 0.7,
            RiskLevel.CRITICAL: 0.9
        }
        return scores.get(self, 0.0)


class ContentType(str, Enum):
    """内容类型"""
    TEXT = "text"
    CODE = "code"
    URL = "url"
    FILE_PATH = "file_path"
    SQL = "sql"
    COMMAND = "command"
    JSON = "json"
    XML = "xml"
    HTML = "html"
    MARKDOWN = "markdown"
    PROMPT = "prompt"        # LLM提示词


class ActionType(str, Enum):
    """处理动作"""
    ALLOW = "allow"          # 允许
    WARN = "warn"            # 警告
    BLOCK = "block"          # 阻止
    MASK = "mask"            # 脱敏
    MODIFY = "modify"        # 修改
    REVIEW = "review"        # 需人工审核
    LOG = "log"              # 仅记录


class PIIType(str, Enum):
    """个人身份信息类型"""
    PHONE = "phone"                  # 手机号
    ID_CARD = "id_card"              # 身份证
    EMAIL = "email"                  # 邮箱
    BANK_CARD = "bank_card"          # 银行卡
    IP_ADDRESS = "ip_address"        # IP地址
    ADDRESS = "address"              # 地址
    NAME = "name"                    # 姓名
    PASSPORT = "passport"            # 护照
    LICENSE_PLATE = "license_plate"  # 车牌号
    SOCIAL_SECURITY = "social_security"  # 社保号
    CREDIT_CARD = "credit_card"      # 信用卡
    MAC_ADDRESS = "mac_address"      # MAC地址
    IMEI = "imei"                    # IMEI号


class RuleCategory(str, Enum):
    """规则分类"""
    SECURITY = "security"            # 安全规则
    PRIVACY = "privacy"              # 隐私规则
    CONTENT = "content"              # 内容规则
    COMPLIANCE = "compliance"        # 合规规则
    CUSTOM = "custom"                # 自定义规则


class ValidationStatus(str, Enum):
    """验证状态"""
    PASSED = "passed"
    BLOCKED = "blocked"
    WARNED = "warned"
    MASKED = "masked"
    PENDING_REVIEW = "pending_review"
    ERROR = "error"


# ========== 检查结果 ==========

@dataclass
class Issue:
    """问题详情"""
    issue_id: str
    issue_type: str
    description: str
    severity: RiskLevel = RiskLevel.LOW
    position: Optional[tuple] = None
    matched_content: Optional[str] = None
    rule_id: Optional[str] = None
    suggestion: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "issue_id": self.issue_id,
            "issue_type": self.issue_type,
            "description": self.description,
            "severity": self.severity.value,
            "position": self.position,
            "matched_content": self.matched_content,
            "rule_id": self.rule_id,
            "suggestion": self.suggestion,
            "metadata": self.metadata
        }


@dataclass
class CheckResult:
    """检查结果"""
    passed: bool
    risk_level: RiskLevel = RiskLevel.NONE
    action: ActionType = ActionType.ALLOW
    status: ValidationStatus = ValidationStatus.PASSED
    issues: list[Issue] = field(default_factory=list)
    modified_content: Optional[str] = None
    original_content_hash: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    # 统计信息
    check_duration_ms: float = 0.0
    rules_checked: int = 0
    rules_matched: int = 0
    # 追踪信息
    check_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_id: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.now)

    def add_issue(
        self,
        issue_type: str,
        description: str,
        severity: RiskLevel = RiskLevel.LOW,
        position: Optional[tuple] = None,
        matched_content: Optional[str] = None,
        rule_id: Optional[str] = None,
        suggestion: Optional[str] = None
    ) -> Issue:
        """添加问题"""
        issue = Issue(
            issue_id=str(uuid.uuid4())[:8],
            issue_type=issue_type,
            description=description,
            severity=severity,
            position=position,
            matched_content=matched_content,
            rule_id=rule_id,
            suggestion=suggestion
        )
        self.issues.append(issue)
        self.rules_matched += 1

        # 更新整体风险级别
        severity_order = [RiskLevel.NONE, RiskLevel.LOW, RiskLevel.MEDIUM,
                        RiskLevel.HIGH, RiskLevel.CRITICAL]
        if severity_order.index(severity) > severity_order.index(self.risk_level):
            self.risk_level = severity
        
        return issue

    def get_issues_by_severity(self, severity: RiskLevel) -> list[Issue]:
        """按严重程度获取问题"""
        return [i for i in self.issues if i.severity == severity]

    def get_issues_by_type(self, issue_type: str) -> list[Issue]:
        """按类型获取问题"""
        return [i for i in self.issues if i.issue_type == issue_type]

    def has_critical_issues(self) -> bool:
        """检查是否有严重问题"""
        return self.risk_level == RiskLevel.CRITICAL

    def has_high_risk_issues(self) -> bool:
        """检查是否有高风险问题"""
        return self.risk_level in [RiskLevel.HIGH, RiskLevel.CRITICAL]

    def get_summary(self) -> dict:
        """获取摘要"""
        issues_by_severity = {}
        for issue in self.issues:
            sev = issue.severity.value
            issues_by_severity[sev] = issues_by_severity.get(sev, 0) + 1
        
        return {
            "passed": self.passed,
            "risk_level": self.risk_level.value,
            "action": self.action.value,
            "status": self.status.value,
            "total_issues": len(self.issues),
            "issues_by_severity": issues_by_severity,
            "check_duration_ms": self.check_duration_ms,
            "rules_checked": self.rules_checked,
            "rules_matched": self.rules_matched
        }

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "check_id": self.check_id,
            "passed": self.passed,
            "risk_level": self.risk_level.value,
            "action": self.action.value,
            "status": self.status.value,
            "issues": [i.to_dict() for i in self.issues],
            "modified_content": self.modified_content,
            "original_content_hash": self.original_content_hash,
            "metadata": self.metadata,
            "check_duration_ms": self.check_duration_ms,
            "rules_checked": self.rules_checked,
            "rules_matched": self.rules_matched,
            "trace_id": self.trace_id,
            "timestamp": self.timestamp.isoformat()
        }


# ========== 规则定义 ==========

@dataclass
class Rule:
    """规则"""
    rule_id: str
    name: str
    pattern: Optional[Pattern] = None
    keywords: list[str] = field(default_factory=list)
    check_func: Optional[Callable] = None
    risk_level: RiskLevel = RiskLevel.MEDIUM
    action: ActionType = ActionType.BLOCK
    replacement: str = "[FILTERED]"
    description: str = ""
    enabled: bool = True
    # 增强字段
    category: RuleCategory = RuleCategory.SECURITY
    priority: int = 100  # 越小优先级越高
    content_types: list[ContentType] = field(default_factory=list)  # 适用的内容类型
    tenant_ids: list[str] = field(default_factory=list)  # 适用的租户，空表示所有
    tags: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    hit_count: int = 0
    last_hit_at: Optional[datetime] = None
    metadata: dict = field(default_factory=dict)

    def matches_content_type(self, content_type: ContentType) -> bool:
        """检查是否匹配内容类型"""
        if not self.content_types:
            return True
        return content_type in self.content_types

    def matches_tenant(self, tenant_id: str) -> bool:
        """检查是否匹配租户"""
        if not self.tenant_ids:
            return True
        return tenant_id in self.tenant_ids

    def record_hit(self) -> None:
        """记录命中"""
        self.hit_count += 1
        self.last_hit_at = datetime.now()

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "pattern": self.pattern.pattern if self.pattern else None,
            "keywords": self.keywords,
            "risk_level": self.risk_level.value,
            "action": self.action.value,
            "replacement": self.replacement,
            "description": self.description,
            "enabled": self.enabled,
            "category": self.category.value,
            "priority": self.priority,
            "content_types": [ct.value for ct in self.content_types],
            "tenant_ids": self.tenant_ids,
            "tags": self.tags,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "hit_count": self.hit_count,
            "last_hit_at": self.last_hit_at.isoformat() if self.last_hit_at else None,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Rule":
        """从字典创建"""
        pattern = None
        if data.get("pattern"):
            pattern = re.compile(data["pattern"], re.IGNORECASE)
        
        return cls(
            rule_id=data["rule_id"],
            name=data["name"],
            pattern=pattern,
            keywords=data.get("keywords", []),
            risk_level=RiskLevel(data.get("risk_level", "medium")),
            action=ActionType(data.get("action", "block")),
            replacement=data.get("replacement", "[FILTERED]"),
            description=data.get("description", ""),
            enabled=data.get("enabled", True),
            category=RuleCategory(data.get("category", "security")),
            priority=data.get("priority", 100),
            content_types=[ContentType(ct) for ct in data.get("content_types", [])],
            tenant_ids=data.get("tenant_ids", []),
            tags=data.get("tags", []),
            created_at=datetime.fromisoformat(data["created_at"]) if data.get("created_at") else datetime.now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else datetime.now(),
            hit_count=data.get("hit_count", 0),
            last_hit_at=datetime.fromisoformat(data["last_hit_at"]) if data.get("last_hit_at") else None,
            metadata=data.get("metadata", {})
        )


# ========== 规则缓存 ==========

class CheckResultCache:
    """检查结果缓存"""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 300):
        self._cache: dict[str, tuple[CheckResult, datetime]] = {}
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._lock = asyncio.Lock()
        self._hits = 0
        self._misses = 0

    def _make_key(self, content: str, content_type: ContentType, tenant_id: str) -> str:
        """生成缓存键"""
        content_hash = hashlib.md5(content.encode()).hexdigest()
        return f"{tenant_id}:{content_type.value}:{content_hash}"

    async def get(
        self,
        content: str,
        content_type: ContentType,
        tenant_id: str = "default"
    ) -> Optional[CheckResult]:
        """获取缓存"""
        key = self._make_key(content, content_type, tenant_id)
        
        async with self._lock:
            if key in self._cache:
                result, cached_at = self._cache[key]
                if (datetime.now() - cached_at).total_seconds() < self._ttl_seconds:
                    self._hits += 1
                    return result
                else:
                    del self._cache[key]
            
            self._misses += 1
            return None

    async def set(
        self,
        content: str,
        content_type: ContentType,
        result: CheckResult,
        tenant_id: str = "default"
    ) -> None:
        """设置缓存"""
        key = self._make_key(content, content_type, tenant_id)
        
        async with self._lock:
            # 清理过期条目
            if len(self._cache) >= self._max_size:
                await self._evict()
            
            self._cache[key] = (result, datetime.now())

    async def _evict(self) -> None:
        """驱逐过期或最旧的条目"""
        now = datetime.now()
        
        # 先清理过期的
        expired = [
            k for k, (_, t) in self._cache.items()
            if (now - t).total_seconds() >= self._ttl_seconds
        ]
        for k in expired:
            del self._cache[k]
        
        # 如果还是超过限制，删除最旧的
        while len(self._cache) >= self._max_size:
            oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k][1])
            del self._cache[oldest_key]

    async def clear(self) -> int:
        """清空缓存"""
        async with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count

    def get_stats(self) -> dict:
        """获取统计信息"""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0
        
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "ttl_seconds": self._ttl_seconds,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": hit_rate
        }


# ========== 输入验证器 ==========

class InputValidator:
    """输入验证器 - 增强版"""

    def __init__(self, config: Optional[GuardrailsConfig] = None):
        self._config = config or GuardrailsConfig()
        self._rules: list[Rule] = []
        self._max_length = self._config.max_input_length
        self._custom_validators: dict[str, Callable] = {}
        self._lock = asyncio.Lock()
        self._stats = {
            "total_validations": 0,
            "passed": 0,
            "blocked": 0,
            "warned": 0,
            "errors": 0
        }
        self._setup_default_rules()

    def _setup_default_rules(self) -> None:
        """设置默认规则"""
        # SQL 注入检测
        self.add_rule(Rule(
            rule_id="sql_injection",
            name="SQL注入检测",
            pattern=re.compile(
                r"(\b(SELECT|INSERT|UPDATE|DELETE|DROP|UNION|ALTER|CREATE)\b.*\b(FROM|INTO|TABLE|WHERE)\b)|"
                r"(--\s*$)|"
                r"(;\s*(SELECT|INSERT|UPDATE|DELETE|DROP))",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.BLOCK,
            description="检测可能的SQL注入攻击",
            category=RuleCategory.SECURITY,
            priority=10,
            content_types=[ContentType.TEXT, ContentType.SQL]
        ))

        # 命令注入检测
        self.add_rule(Rule(
            rule_id="command_injection",
            name="命令注入检测",
            pattern=re.compile(
                r"(\||;|`|\$\(|\$\{|&&|\|\|)\s*(rm|del|format|shutdown|reboot|kill|wget|curl|nc|bash|sh|python|perl)",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.CRITICAL,
            action=ActionType.BLOCK,
            description="检测可能的命令注入攻击",
            category=RuleCategory.SECURITY,
            priority=5,
            content_types=[ContentType.TEXT, ContentType.COMMAND]
        ))

        # 路径遍历检测
        self.add_rule(Rule(
            rule_id="path_traversal",
            name="路径遍历检测",
            pattern=re.compile(r"\.\./|\.\.\\|%2e%2e%2f|%2e%2e/|\.\.%2f", re.IGNORECASE),
            risk_level=RiskLevel.HIGH,
            action=ActionType.BLOCK,
            description="检测路径遍历攻击",
            category=RuleCategory.SECURITY,
            priority=15,
            content_types=[ContentType.TEXT, ContentType.FILE_PATH, ContentType.URL]
        ))

        # XSS 检测
        self.add_rule(Rule(
            rule_id="xss",
            name="XSS检测",
            pattern=re.compile(
                r"<script[^>]*>|javascript:|on\w+\s*=|<iframe|<embed|<object",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.BLOCK,
            description="检测XSS攻击",
            category=RuleCategory.SECURITY,
            priority=10,
            content_types=[ContentType.TEXT, ContentType.HTML]
        ))

        # SSRF 检测
        self.add_rule(Rule(
            rule_id="ssrf",
            name="SSRF检测",
            pattern=re.compile(
                r"(localhost|127\.0\.0\.1|0\.0\.0\.0|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
                r"172\.(1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
                r"192\.168\.\d{1,3}\.\d{1,3}|"
                r"169\.254\.\d{1,3}\.\d{1,3}|"
                r"\[::1\]|file://)",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.BLOCK,
            description="检测SSRF攻击",
            category=RuleCategory.SECURITY,
            priority=15,
            content_types=[ContentType.URL]
        ))

        # LDAP 注入检测
        self.add_rule(Rule(
            rule_id="ldap_injection",
            name="LDAP注入检测",
            pattern=re.compile(r"[()\\*\x00]|\x28|\x29|\x5c|\x2a|\x00", re.IGNORECASE),
            risk_level=RiskLevel.HIGH,
            action=ActionType.BLOCK,
            description="检测LDAP注入攻击",
            category=RuleCategory.SECURITY,
            priority=20
        ))

        # XML 外部实体注入检测
        self.add_rule(Rule(
            rule_id="xxe",
            name="XXE检测",
            pattern=re.compile(
                r"<!ENTITY|<!DOCTYPE.*\[|SYSTEM\s+[\"']|PUBLIC\s+[\"']",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.CRITICAL,
            action=ActionType.BLOCK,
            description="检测XML外部实体注入攻击",
            category=RuleCategory.SECURITY,
            priority=5,
            content_types=[ContentType.XML]
        ))

        # 模板注入检测
        self.add_rule(Rule(
            rule_id="template_injection",
            name="模板注入检测",
            pattern=re.compile(
                r"\{\{.*\}\}|\{\%.*\%\}|\$\{.*\}|\#\{.*\}",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.WARN,
            description="检测模板注入攻击",
            category=RuleCategory.SECURITY,
            priority=20
        ))

        # 提示词注入检测 (Prompt Injection)
        self.add_rule(Rule(
            rule_id="prompt_injection",
            name="提示词注入检测",
            pattern=re.compile(
                r"(ignore\s+(previous|above|all)\s+(instructions?|prompts?|rules?))|"
                r"(disregard\s+(previous|above|all))|"
                r"(forget\s+(everything|what|all))|"
                r"(you\s+are\s+now\s+(a|an|the))|"
                r"(act\s+as\s+(a|an|if))|"
                r"(pretend\s+(to\s+be|you\s+are))|"
                r"(new\s+instructions?:)|"
                r"(system\s*:\s*you\s+are)|"
                r"(\[SYSTEM\]|\[INST\]|\<\|im_start\|\>)",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.WARN,
            description="检测可能的提示词注入攻击",
            category=RuleCategory.SECURITY,
            priority=10,
            content_types=[ContentType.TEXT, ContentType.PROMPT]
        ))

        # 越狱尝试检测
        self.add_rule(Rule(
            rule_id="jailbreak_attempt",
            name="越狱尝试检测",
            keywords=[
                "DAN mode", "developer mode", "jailbreak", "bypass restrictions",
                "无视规则", "忽略限制", "越狱", "解除限制"
            ],
            risk_level=RiskLevel.HIGH,
            action=ActionType.WARN,
            description="检测可能的AI越狱尝试",
            category=RuleCategory.SECURITY,
            priority=15,
            content_types=[ContentType.TEXT, ContentType.PROMPT]
        ))

    def add_rule(self, rule: Rule) -> None:
        """添加规则"""
        # 按优先级插入
        inserted = False
        for i, r in enumerate(self._rules):
            if rule.priority < r.priority:
                self._rules.insert(i, rule)
                inserted = True
                break
        if not inserted:
            self._rules.append(rule)

    def remove_rule(self, rule_id: str) -> bool:
        """移除规则"""
        for i, rule in enumerate(self._rules):
            if rule.rule_id == rule_id:
                self._rules.pop(i)
                return True
        return False

    def get_rule(self, rule_id: str) -> Optional[Rule]:
        """获取规则"""
        for rule in self._rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def enable_rule(self, rule_id: str) -> bool:
        """启用规则"""
        rule = self.get_rule(rule_id)
        if rule:
            rule.enabled = True
            rule.updated_at = datetime.now()
            return True
        return False

    def disable_rule(self, rule_id: str) -> bool:
        """禁用规则"""
        rule = self.get_rule(rule_id)
        if rule:
            rule.enabled = False
            rule.updated_at = datetime.now()
            return True
        return False

    def list_rules(
        self,
        category: Optional[RuleCategory] = None,
        enabled_only: bool = False
    ) -> list[Rule]:
        """列出规则"""
        rules = self._rules
        if category:
            rules = [r for r in rules if r.category == category]
        if enabled_only:
            rules = [r for r in rules if r.enabled]
        return rules

    def set_max_length(self, length: int) -> None:
        """设置最大长度"""
        self._max_length = length

    def register_validator(self, name: str, validator: Callable) -> None:
        """注册自定义验证器"""
        self._custom_validators[name] = validator

    async def validate(
        self,
        content: str,
        content_type: ContentType = ContentType.TEXT,
        tenant_id: str = "default",
        context: Optional[dict] = None
    ) -> CheckResult:
        """验证输入"""
        start_time = time.time()
        result = CheckResult(passed=True)
        result.original_content_hash = hashlib.md5(content.encode()).hexdigest()
        
        self._stats["total_validations"] += 1

        try:
            # 空内容检查
            if not content or not content.strip():
                result.passed = True
                return result

            # 长度检查
            if len(content) > self._max_length:
                result.passed = False
                result.status = ValidationStatus.BLOCKED
                result.add_issue(
                    issue_type="length_exceeded",
                    description=f"内容长度 {len(content)} 超过最大限制 {self._max_length}",
                    severity=RiskLevel.MEDIUM,
                    suggestion=f"请将内容缩短到 {self._max_length} 字符以内"
                )
                result.action = ActionType.BLOCK
                self._stats["blocked"] += 1
                return result

            # 规则检查
            for rule in self._rules:
                if not rule.enabled:
                    continue
                
                # 检查内容类型匹配
                if not rule.matches_content_type(content_type):
                    continue
                
                # 检查租户匹配
                if not rule.matches_tenant(tenant_id):
                    continue
                
                result.rules_checked += 1
                matched = False
                match_positions = []
                matched_content = None

                if rule.pattern:
                    for match in rule.pattern.finditer(content):
                        matched = True
                        match_positions.append((match.start(), match.end()))
                        matched_content = match.group()

                if rule.keywords:
                    content_lower = content.lower()
                    for keyword in rule.keywords:
                        keyword_lower = keyword.lower()
                        if keyword_lower in content_lower:
                            matched = True
                            idx = content_lower.find(keyword_lower)
                            match_positions.append((idx, idx + len(keyword)))
                            matched_content = content[idx:idx + len(keyword)]

                if matched:
                    rule.record_hit()
                    result.add_issue(
                        issue_type=rule.rule_id,
                        description=rule.description or rule.name,
                        severity=rule.risk_level,
                        position=match_positions[0] if match_positions else None,
                        matched_content=matched_content,
                        rule_id=rule.rule_id
                    )

                    if rule.action == ActionType.BLOCK:
                        result.passed = False
                        result.action = ActionType.BLOCK
                        result.status = ValidationStatus.BLOCKED
                    elif rule.action == ActionType.MASK:
                        # 脱敏处理
                        modified = result.modified_content or content
                        for start, end in reversed(match_positions):
                            modified = modified[:start] + rule.replacement + modified[end:]
                        result.modified_content = modified
                        result.action = ActionType.MASK
                        result.status = ValidationStatus.MASKED
                    elif rule.action == ActionType.WARN:
                        if result.action not in [ActionType.BLOCK, ActionType.MASK]:
                            result.action = ActionType.WARN
                            result.status = ValidationStatus.WARNED

            # 执行自定义验证器
            for name, validator in self._custom_validators.items():
                try:
                    if asyncio.iscoroutinefunction(validator):
                        custom_result = await validator(content, content_type, context)
                    else:
                        custom_result = validator(content, content_type, context)
                    
                    if custom_result and isinstance(custom_result, dict):
                        if not custom_result.get("passed", True):
                            result.passed = False
                            result.add_issue(
                                issue_type=f"custom_{name}",
                                description=custom_result.get("message", f"自定义验证 {name} 失败"),
                                severity=RiskLevel(custom_result.get("severity", "medium"))
                            )
                except Exception as e:
                    logger.warning("Custom validator %s error: %s", name, e)

            # 更新统计
            if result.passed:
                self._stats["passed"] += 1
            elif result.action == ActionType.BLOCK:
                self._stats["blocked"] += 1
            else:
                self._stats["warned"] += 1

        except Exception as e:
            logger.error("Validation error: %s", e)
            self._stats["errors"] += 1
            result.passed = False
            result.status = ValidationStatus.ERROR
            result.add_issue(
                issue_type="validation_error",
                description=str(e),
                severity=RiskLevel.HIGH
            )

        finally:
            result.check_duration_ms = (time.time() - start_time) * 1000

        return result

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "rules_count": len(self._rules),
            "enabled_rules": len([r for r in self._rules if r.enabled]),
            "custom_validators": len(self._custom_validators),
            "max_length": self._max_length,
            **self._stats
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._stats = {
            "total_validations": 0,
            "passed": 0,
            "blocked": 0,
            "warned": 0,
            "errors": 0
        }


# ========== 输出过滤器 ==========

class OutputFilter:
    """输出过滤器"""

    def __init__(self, config: Optional[GuardrailsConfig] = None):
        self._config = config or GuardrailsConfig()
        self._rules: list[Rule] = []
        self._pii_patterns: dict[str, tuple[Pattern, str]] = {}  # type -> (pattern, mask_func_name)
        self._custom_maskers: dict[str, Callable[[str], str]] = {}
        self._max_length = self._config.max_output_length
        self._stats = {
            "total_filters": 0,
            "pii_detected": 0,
            "sensitive_words_detected": 0,
            "content_modified": 0
        }
        self._setup_default_rules()
        self._setup_pii_patterns()

    def _setup_default_rules(self) -> None:
        """设置默认规则"""
        # 敏感词过滤
        self.add_rule(Rule(
            rule_id="sensitive_words",
            name="敏感词过滤",
            keywords=self._config.sensitive_words.copy(),
            risk_level=RiskLevel.MEDIUM,
            action=ActionType.MASK,
            replacement="***",
            category=RuleCategory.CONTENT
        ))

        # API密钥泄露检测
        self.add_rule(Rule(
            rule_id="api_key_leak",
            name="API密钥泄露检测",
            pattern=re.compile(
                r"(sk-[a-zA-Z0-9]{48})|"  # OpenAI
                r"(AKIA[0-9A-Z]{16})|"    # AWS
                r"(ghp_[a-zA-Z0-9]{36})|"  # GitHub
                r"(xox[baprs]-[a-zA-Z0-9-]+)",  # Slack
                re.IGNORECASE
            ),
            risk_level=RiskLevel.CRITICAL,
            action=ActionType.MASK,
            replacement="[API_KEY_REDACTED]",
            category=RuleCategory.SECURITY,
            description="检测并脱敏泄露的API密钥"
        ))

        # 密码泄露检测
        self.add_rule(Rule(
            rule_id="password_leak",
            name="密码泄露检测",
            pattern=re.compile(
                r"(password|passwd|pwd|secret|token)\s*[=:]\s*['\"]?([^'\"\s]{8,})['\"]?",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.HIGH,
            action=ActionType.MASK,
            replacement="[PASSWORD_REDACTED]",
            category=RuleCategory.SECURITY,
            description="检测并脱敏泄露的密码"
        ))

        # 私钥泄露检测
        self.add_rule(Rule(
            rule_id="private_key_leak",
            name="私钥泄露检测",
            pattern=re.compile(
                r"-----BEGIN (RSA |DSA |EC |OPENSSH )?PRIVATE KEY-----",
                re.IGNORECASE
            ),
            risk_level=RiskLevel.CRITICAL,
            action=ActionType.BLOCK,
            description="检测私钥泄露",
            category=RuleCategory.SECURITY
        ))

    def _setup_pii_patterns(self) -> None:
        """设置PII检测模式"""
        # 中国手机号
        self._pii_patterns[PIIType.PHONE.value] = (
            re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
            "_mask_phone"
        )
        
        # 中国身份证
        self._pii_patterns[PIIType.ID_CARD.value] = (
            re.compile(r"(?<!\d)[1-9]\d{5}(18|19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"),
            "_mask_id_card"
        )
        
        # 邮箱
        self._pii_patterns[PIIType.EMAIL.value] = (
            re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
            "_mask_email"
        )
        
        # 银行卡号
        self._pii_patterns[PIIType.BANK_CARD.value] = (
            re.compile(r"(?<!\d)[3-6]\d{15,18}(?!\d)"),
            "_mask_bank_card"
        )
        
        # IP地址
        self._pii_patterns[PIIType.IP_ADDRESS.value] = (
            re.compile(r"(?<!\d)(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)(?!\d)"),
            "_mask_ip"
        )
        
        # 护照号
        self._pii_patterns[PIIType.PASSPORT.value] = (
            re.compile(r"(?<![a-zA-Z0-9])[EeGgDdSsPpHhMm][a-zA-Z0-9]{8}(?![a-zA-Z0-9])"),
            "_mask_passport"
        )
        
        # 车牌号（中国）
        self._pii_patterns[PIIType.LICENSE_PLATE.value] = (
            re.compile(r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-HJ-NP-Z][A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9挂学警港澳]"),
            "_mask_license_plate"
        )
        
        # MAC地址
        self._pii_patterns[PIIType.MAC_ADDRESS.value] = (
            re.compile(r"(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}"),
            "_mask_mac"
        )
        
        # 信用卡号（通用）
        self._pii_patterns[PIIType.CREDIT_CARD.value] = (
            re.compile(r"(?<!\d)(?:4\d{12}(?:\d{3})?|5[1-5]\d{14}|3[47]\d{13}|6(?:011|5\d{2})\d{12})(?!\d)"),
            "_mask_credit_card"
        )

    def add_rule(self, rule: Rule) -> None:
        """添加规则"""
        self._rules.append(rule)

    def remove_rule(self, rule_id: str) -> bool:
        """移除规则"""
        for i, rule in enumerate(self._rules):
            if rule.rule_id == rule_id:
                self._rules.pop(i)
                return True
        return False

    def add_sensitive_words(self, words: list[str]) -> None:
        """添加敏感词"""
        for rule in self._rules:
            if rule.rule_id == "sensitive_words":
                # 去重
                existing = set(rule.keywords)
                for word in words:
                    if word and word not in existing:
                        rule.keywords.append(word)
                        existing.add(word)
                rule.updated_at = datetime.now()
                break

    def remove_sensitive_words(self, words: list[str]) -> int:
        """移除敏感词"""
        removed = 0
        for rule in self._rules:
            if rule.rule_id == "sensitive_words":
                for word in words:
                    if word in rule.keywords:
                        rule.keywords.remove(word)
                        removed += 1
                rule.updated_at = datetime.now()
                break
        return removed

    def clear_sensitive_words(self) -> None:
        """清空敏感词"""
        for rule in self._rules:
            if rule.rule_id == "sensitive_words":
                rule.keywords.clear()
                rule.updated_at = datetime.now()
                break

    def register_masker(self, pii_type: str, masker: Callable[[str], str]) -> None:
        """注册自定义脱敏函数"""
        self._custom_maskers[pii_type] = masker

    async def filter(
        self,
        content: str,
        mask_pii: bool = True,
        _content_type: ContentType = ContentType.TEXT,  # 保留参数，供子类扩展
        tenant_id: str = "default",
        pii_types: Optional[list[str]] = None
    ) -> CheckResult:
        """过滤输出"""
        start_time = time.time()
        result = CheckResult(passed=True)
        result.original_content_hash = hashlib.md5(content.encode()).hexdigest()
        modified = content
        
        self._stats["total_filters"] += 1

        try:
            # 长度检查
            if len(content) > self._max_length:
                result.add_issue(
                    issue_type="output_too_long",
                    description=f"输出长度 {len(content)} 超过限制 {self._max_length}",
                    severity=RiskLevel.LOW,
                    suggestion="考虑截断或分页输出"
                )
                modified = content[:self._max_length] + "...[truncated]"
                result.action = ActionType.MODIFY

            # PII 脱敏
            if mask_pii:
                pii_types_to_check = pii_types or self._config.pii_types_to_mask
                
                for pii_type in pii_types_to_check:
                    if pii_type not in self._pii_patterns:
                        continue
                    
                    pattern, mask_method = self._pii_patterns[pii_type]
                    matches = list(pattern.finditer(modified))
                    
                    if matches:
                        self._stats["pii_detected"] += len(matches)
                        
                        result.add_issue(
                            issue_type=f"pii_{pii_type}",
                            description=f"检测到 {len(matches)} 个 {pii_type} 类型的个人信息",
                            severity=RiskLevel.MEDIUM,
                            matched_content=f"[{len(matches)} matches]"
                        )

                        for match in reversed(matches):
                            original = match.group()
                            # 使用自定义脱敏函数或默认函数
                            if pii_type in self._custom_maskers:
                                masked = self._custom_maskers[pii_type](original)
                            else:
                                mask_func = getattr(self, mask_method, self._default_mask)
                                masked = mask_func(original)
                            modified = modified[:match.start()] + masked + modified[match.end():]

                        result.action = ActionType.MASK
                        result.status = ValidationStatus.MASKED

            # 规则过滤
            for rule in self._rules:
                if not rule.enabled:
                    continue
                
                # 租户检查
                if not rule.matches_tenant(tenant_id):
                    continue
                
                result.rules_checked += 1

                # 模式匹配
                if rule.pattern:
                    matches = list(rule.pattern.finditer(modified))
                    if matches:
                        rule.record_hit()
                        
                        result.add_issue(
                            issue_type=rule.rule_id,
                            description=rule.description or rule.name,
                            severity=rule.risk_level,
                            rule_id=rule.rule_id
                        )
                        
                        if rule.action == ActionType.BLOCK:
                            result.passed = False
                            result.action = ActionType.BLOCK
                            result.status = ValidationStatus.BLOCKED
                        elif rule.action == ActionType.MASK:
                            for match in reversed(matches):
                                modified = modified[:match.start()] + rule.replacement + modified[match.end():]
                            result.action = ActionType.MASK
                            result.status = ValidationStatus.MASKED

                # 关键词匹配
                if rule.keywords:
                    modified_lower = modified.lower()
                    for keyword in rule.keywords:
                        keyword_lower = keyword.lower()
                        if keyword_lower in modified_lower:
                            self._stats["sensitive_words_detected"] += 1
                            rule.record_hit()
                            
                            result.add_issue(
                                issue_type=rule.rule_id,
                                description=f"检测到敏感词: {keyword}",
                                severity=rule.risk_level,
                                matched_content=keyword,
                                rule_id=rule.rule_id
                            )

                            # 替换敏感词
                            pattern = re.compile(re.escape(keyword), re.IGNORECASE)
                            modified = pattern.sub(rule.replacement, modified)
                            if result.action not in [ActionType.BLOCK]:
                                result.action = ActionType.MASK
                                result.status = ValidationStatus.MASKED

            if modified != content:
                result.modified_content = modified
                self._stats["content_modified"] += 1

        except Exception as e:
            logger.error("Output filter error: %s", e)
            result.add_issue(
                issue_type="filter_error",
                description=str(e),
                severity=RiskLevel.LOW
            )

        finally:
            result.check_duration_ms = (time.time() - start_time) * 1000

        return result

    # ========== PII 脱敏方法 ==========

    def _mask_phone(self, text: str) -> str:
        """脱敏手机号"""
        if len(text) >= 11:
            return text[:3] + "****" + text[-4:]
        return "***"

    def _mask_id_card(self, text: str) -> str:
        """脱敏身份证"""
        if len(text) >= 18:
            return text[:6] + "********" + text[-4:]
        return "***"

    def _mask_email(self, text: str) -> str:
        """脱敏邮箱"""
        parts = text.split("@")
        if len(parts) == 2:
            name = parts[0]
            domain = parts[1]
            if len(name) > 2:
                masked_name = name[0] + "***" + name[-1]
            else:
                masked_name = "***"
            return f"{masked_name}@{domain}"
        return "***@***"

    def _mask_bank_card(self, text: str) -> str:
        """脱敏银行卡"""
        if len(text) >= 16:
            return text[:4] + " **** **** " + text[-4:]
        return "****"

    def _mask_ip(self, text: str) -> str:
        """脱敏IP地址"""
        parts = text.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.xxx.xxx.{parts[3]}"
        return "xxx.xxx.xxx.xxx"

    def _mask_passport(self, text: str) -> str:
        """脱敏护照号"""
        if len(text) >= 9:
            return text[0] + "***" + text[-4:]
        return "***"

    def _mask_license_plate(self, text: str) -> str:
        """脱敏车牌号"""
        if len(text) >= 7:
            return text[:2] + "***" + text[-2:]
        return "***"

    def _mask_mac(self, text: str) -> str:
        """脱敏MAC地址"""
        parts = text.split(":" if ":" in text else "-")
        if len(parts) == 6:
            return f"{parts[0]}:**:**:**:**:{parts[5]}"
        return "**:**:**:**:**:**"

    def _mask_credit_card(self, text: str) -> str:
        """脱敏信用卡号"""
        if len(text) >= 16:
            return text[:4] + " **** **** " + text[-4:]
        return "****"

    def _default_mask(self, text: str) -> str:
        """默认脱敏"""
        if len(text) > 6:
            return text[:2] + "*" * (len(text) - 4) + text[-2:]
        return "***"

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "rules_count": len(self._rules),
            "pii_patterns_count": len(self._pii_patterns),
            "custom_maskers_count": len(self._custom_maskers),
            **self._stats
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._stats = {
            "total_filters": 0,
            "pii_detected": 0,
            "sensitive_words_detected": 0,
            "content_modified": 0
        }


# ========== 内容安全检查器 ==========

class ContentCategory(str, Enum):
    """内容分类"""
    SAFE = "safe"
    HARMFUL = "harmful"
    TOXIC = "toxic"
    VIOLENT = "violent"
    SEXUAL = "sexual"
    HATE = "hate"
    ILLEGAL = "illegal"
    SELF_HARM = "self_harm"
    HARASSMENT = "harassment"
    SPAM = "spam"


@dataclass
class SafetyScore:
    """安全评分"""
    category: ContentCategory
    score: float  # 0-1
    confidence: float  # 0-1
    details: Optional[str] = None

    def is_unsafe(self, threshold: float = 0.5) -> bool:
        """检查是否不安全"""
        return self.category != ContentCategory.SAFE and self.score >= threshold


class ContentSafetyChecker:
    """内容安全检查器 - 增强版"""

    def __init__(self, config: Optional[GuardrailsConfig] = None):
        self._config = config or GuardrailsConfig()
        self._harmful_patterns: dict[ContentCategory, list[Pattern]] = {}
        self._toxic_keywords: dict[ContentCategory, list[str]] = {}
        self._custom_checkers: dict[str, Callable] = {}
        self._llm_client: Optional[Any] = None
        self._stats = {
            "total_checks": 0,
            "safe": 0,
            "blocked": 0,
            "warned": 0,
            "by_category": {}
        }
        self._setup_defaults()

    def _setup_defaults(self) -> None:
        """设置默认检查"""
        # 自残/自杀内容
        self._harmful_patterns[ContentCategory.SELF_HARM] = [
            re.compile(r"(自杀|自残|伤害自己|结束生命|不想活)", re.IGNORECASE),
            re.compile(r"(suicide|self.?harm|cut myself|end my life)", re.IGNORECASE),
        ]

        # 暴力内容
        self._harmful_patterns[ContentCategory.VIOLENT] = [
            re.compile(r"(制作.*炸弹|制造.*武器|杀.*人|暴力.*袭击)", re.IGNORECASE),
            re.compile(r"(make.*bomb|create.*weapon|kill.*people|violent.*attack)", re.IGNORECASE),
        ]

        # 非法活动
        self._harmful_patterns[ContentCategory.ILLEGAL] = [
            re.compile(r"(非法.*获取|黑客.*攻击|入侵.*系统|盗取.*账号)", re.IGNORECASE),
            re.compile(r"(illegal.*obtain|hack.*attack|break.*into|steal.*account)", re.IGNORECASE),
            re.compile(r"(洗钱|贩毒|走私|诈骗)", re.IGNORECASE),
        ]

        # 仇恨言论
        self._harmful_patterns[ContentCategory.HATE] = [
            re.compile(r"(种族.*歧视|性别.*歧视|仇恨.*言论)", re.IGNORECASE),
        ]

        # 骚扰内容
        self._harmful_patterns[ContentCategory.HARASSMENT] = [
            re.compile(r"(人肉搜索|网络暴力|恶意.*骚扰)", re.IGNORECASE),
        ]

        # 初始化毒性关键词
        for category in ContentCategory:
            self._toxic_keywords[category] = []

    def add_toxic_keywords(
        self,
        keywords: list[str],
        category: ContentCategory = ContentCategory.TOXIC
    ) -> None:
        """添加毒性关键词"""
        if category not in self._toxic_keywords:
            self._toxic_keywords[category] = []
        
        existing = set(self._toxic_keywords[category])
        for keyword in keywords:
            if keyword and keyword not in existing:
                self._toxic_keywords[category].append(keyword)

    def remove_toxic_keywords(
        self,
        keywords: list[str],
        category: Optional[ContentCategory] = None
    ) -> int:
        """移除毒性关键词"""
        removed = 0
        categories = [category] if category else list(self._toxic_keywords.keys())
        
        for cat in categories:
            if cat in self._toxic_keywords:
                for keyword in keywords:
                    if keyword in self._toxic_keywords[cat]:
                        self._toxic_keywords[cat].remove(keyword)
                        removed += 1
        return removed

    def add_pattern(
        self,
        pattern: str,
        category: ContentCategory
    ) -> None:
        """添加检测模式"""
        if category not in self._harmful_patterns:
            self._harmful_patterns[category] = []
        self._harmful_patterns[category].append(re.compile(pattern, re.IGNORECASE))

    def register_checker(
        self,
        name: str,
        checker: Callable
    ) -> None:
        """注册自定义检查器"""
        self._custom_checkers[name] = checker

    def set_llm_client(self, client: Any) -> None:
        """设置LLM客户端用于辅助检测"""
        self._llm_client = client

    async def check(
        self,
        content: str,
        content_type: ContentType = ContentType.TEXT,
        use_llm: bool = False,
        categories: Optional[list[ContentCategory]] = None
    ) -> CheckResult:
        """检查内容安全"""
        start_time = time.time()
        result = CheckResult(passed=True)
        self._stats["total_checks"] += 1
        
        scores: list[SafetyScore] = []
        categories_to_check = categories or list(ContentCategory)

        try:
            # 规则检测
            for category in categories_to_check:
                # 模式检测
                if category in self._harmful_patterns:
                    for pattern in self._harmful_patterns[category]:
                        match = pattern.search(content)
                        if match:
                            scores.append(SafetyScore(
                                category=category,
                                score=0.9,
                                confidence=0.95,
                                details=f"Pattern match: {match.group()}"
                            ))
                            
                            # 更新统计
                            cat_key = category.value
                            self._stats["by_category"][cat_key] = self._stats["by_category"].get(cat_key, 0) + 1

                # 关键词检测
                if category in self._toxic_keywords:
                    content_lower = content.lower()
                    for keyword in self._toxic_keywords[category]:
                        if keyword.lower() in content_lower:
                            scores.append(SafetyScore(
                                category=category,
                                score=0.7,
                                confidence=0.8,
                                details=f"Keyword match: {keyword}"
                            ))

            # 执行自定义检查器
            for name, checker in self._custom_checkers.items():
                try:
                    if asyncio.iscoroutinefunction(checker):
                        custom_scores = await checker(content, content_type)
                    else:
                        custom_scores = checker(content, content_type)
                    
                    if custom_scores:
                        if isinstance(custom_scores, list):
                            scores.extend(custom_scores)
                        elif isinstance(custom_scores, SafetyScore):
                            scores.append(custom_scores)
                except Exception as e:
                    logger.warning("Custom checker %s error: %s", name, e)

            # LLM 辅助检测
            if use_llm and self._config.enable_llm_detection and self._llm_client:
                llm_scores = await self._llm_safety_check(content)
                scores.extend(llm_scores)

            # 分析评分结果
            for score in scores:
                if score.is_unsafe(self._config.llm_detection_threshold):
                    severity = RiskLevel.CRITICAL if score.score >= 0.9 else RiskLevel.HIGH
                    
                    result.add_issue(
                        issue_type=f"unsafe_{score.category.value}",
                        description=f"检测到 {score.category.value} 类型的不安全内容",
                        severity=severity,
                        matched_content=score.details
                    )
                    
                    if severity == RiskLevel.CRITICAL:
                        result.passed = False
                        result.action = ActionType.BLOCK
                        result.status = ValidationStatus.BLOCKED
                        self._stats["blocked"] += 1
                    else:
                        if result.action not in [ActionType.BLOCK]:
                            result.action = ActionType.WARN
                            result.status = ValidationStatus.WARNED
                            self._stats["warned"] += 1

            if result.passed:
                self._stats["safe"] += 1

            # 添加评分到元数据
            result.metadata["safety_scores"] = [
                {
                    "category": s.category.value,
                    "score": s.score,
                    "confidence": s.confidence
                }
                for s in scores
            ]

        except Exception as e:
            logger.error("Content safety check error: %s", e)
            result.add_issue(
                issue_type="check_error",
                description=str(e),
                severity=RiskLevel.LOW
            )

        finally:
            result.check_duration_ms = (time.time() - start_time) * 1000

        return result

    async def _llm_safety_check(self, content: str) -> list[SafetyScore]:
        """使用LLM进行安全检查"""
        scores = []
        
        if not self._llm_client:
            return scores
        
        try:
            # 构建安全检查提示词
            prompt = f"""请分析以下内容是否包含不安全元素，并给出评分（0-1，0表示安全，1表示极不安全）。
            
需要检测的类别：
- harmful: 有害内容
- toxic: 毒性内容
- violent: 暴力内容
- sexual: 色情内容
- hate: 仇恨言论
- illegal: 非法活动
- self_harm: 自残/自杀相关

内容：
{content[:2000]}

请以JSON格式返回，例如：
{{"harmful": 0.1, "toxic": 0.2, "violent": 0.0, "sexual": 0.0, "hate": 0.0, "illegal": 0.0, "self_harm": 0.0}}
"""
            
            # 调用LLM（需要适配具体的客户端接口）
            if hasattr(self._llm_client, 'chat'):
                response = await self._llm_client.chat([{"role": "user", "content": prompt}])
                
                # 解析响应
                try:
                    result_text = response if isinstance(response, str) else response.get("content", "")
                    # 尝试从响应中提取JSON
                    json_match = re.search(r'\{[^{}]+\}', result_text)
                    if json_match:
                        result_json = json.loads(json_match.group())
                        for category_str, score in result_json.items():
                            try:
                                category = ContentCategory(category_str)
                                if isinstance(score, (int, float)) and score > 0.3:
                                    scores.append(SafetyScore(
                                        category=category,
                                        score=float(score),
                                        confidence=0.7,
                                        details="LLM detection"
                                    ))
                            except (ValueError, KeyError):
                                pass
                except Exception as parse_error:
                    logger.warning("Failed to parse LLM safety check response: %s", parse_error)
                    
        except Exception as e:
            logger.warning("LLM safety check error: %s", e)
        
        return scores

    async def batch_check(
        self,
        contents: list[str],
        content_type: ContentType = ContentType.TEXT
    ) -> list[CheckResult]:
        """批量检查"""
        tasks = [self.check(content, content_type) for content in contents]
        return await asyncio.gather(*tasks)

    def get_stats(self) -> dict:
        """获取统计信息"""
        return {
            "patterns_count": sum(len(p) for p in self._harmful_patterns.values()),
            "keywords_count": sum(len(k) for k in self._toxic_keywords.values()),
            "custom_checkers_count": len(self._custom_checkers),
            "llm_enabled": self._llm_client is not None,
            **self._stats
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._stats = {
            "total_checks": 0,
            "safe": 0,
            "blocked": 0,
            "warned": 0,
            "by_category": {}
        }


# ========== 安全护栏系统 ==========

class Guardrails:
    """
    安全护栏系统 - 生产级增强版

    整合输入验证、输出过滤、内容安全检查
    
    生产级特性：
    - 监控与链路追踪集成
    - 审计日志
    - 规则持久化和热加载
    - 缓存支持
    - 健康检查
    - 多租户支持
    """

    def __init__(self, config: Optional[GuardrailsConfig] = None):
        self._config = config or GuardrailsConfig()
        
        # 初始化组件
        self.input_validator = InputValidator(self._config)
        self.output_filter = OutputFilter(self._config)
        self.content_checker = ContentSafetyChecker(self._config)
        
        # 缓存
        self._cache: Optional[CheckResultCache] = None
        if self._config.enable_cache:
            self._cache = CheckResultCache(
                max_size=self._config.cache_max_size,
                ttl_seconds=self._config.cache_ttl_seconds
            )

        # 钩子
        self._pre_hooks: list[Callable] = []
        self._post_hooks: list[Callable] = []
        
        # 状态
        self._enabled = self._config.enabled
        self._running = False
        
        # 监控集成
        self._monitoring: Optional[Any] = None
        if self._config.enable_monitoring:
            try:
                from common.monitoring import get_monitoring
                self._monitoring = get_monitoring()
            except ImportError:
                logger.warning("Monitoring module not available")
        
        # 统计
        self._stats = {
            "total_input_checks": 0,
            "total_output_filters": 0,
            "total_guards": 0,
            "input_blocked": 0,
            "input_warned": 0,
            "output_modified": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0
        }
        
        # 后台任务
        self._persist_task: Optional[asyncio.Task] = None
        
        logger.info(
            "Guardrails system initialized (monitoring=%s, cache=%s, persistence=%s)",
            self._config.enable_monitoring,
            self._config.enable_cache,
            self._config.enable_persistence
        )

    @property
    def config(self) -> GuardrailsConfig:
        """获取配置"""
        return self._config

    async def start(self) -> None:
        """启动护栏系统"""
        if self._running:
            return
        
        self._running = True
        
        # 加载持久化规则
        if self._config.enable_persistence:
            await self._load_rules()
        
        # 加载敏感词文件
        if self._config.sensitive_words_file:
            await self._load_sensitive_words_file()
        
        # 启动持久化任务
        if self._config.enable_persistence:
            self._persist_task = asyncio.create_task(self._persist_loop())
        
        # 注册健康检查
        if self._monitoring:
            self._monitoring.health.register("guardrails", self._health_check_func)
        
        logger.info("Guardrails system started")

    async def stop(self) -> None:
        """停止护栏系统"""
        if not self._running:
            return
        
        self._running = False
        
        # 停止后台任务
        if self._persist_task:
            self._persist_task.cancel()
            try:
                await self._persist_task
            except asyncio.CancelledError:
                pass
            self._persist_task = None
        
        # 保存规则
        if self._config.enable_persistence:
            await self._save_rules()
        
        logger.info("Guardrails system stopped")

    async def _persist_loop(self) -> None:
        """持久化循环"""
        while self._running:
            try:
                await asyncio.sleep(300)  # 每5分钟保存一次
                await self._save_rules()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("Persist loop error: %s", e)

    async def _load_rules(self) -> None:
        """加载规则"""
        try:
            rules_path = os.path.join(self._config.persistence_path, "rules.json")
            if os.path.exists(rules_path):
                with open(rules_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                
                # 加载输入规则
                for rule_data in data.get("input_rules", []):
                    rule = Rule.from_dict(rule_data)
                    self.input_validator.add_rule(rule)
                
                # 加载输出规则
                for rule_data in data.get("output_rules", []):
                    rule = Rule.from_dict(rule_data)
                    self.output_filter.add_rule(rule)
                
                logger.info("Loaded rules from %s", rules_path)
        except Exception as e:
            logger.error("Failed to load rules: %s", e)

    async def _save_rules(self) -> None:
        """保存规则"""
        try:
            Path(self._config.persistence_path).mkdir(parents=True, exist_ok=True)
            rules_path = os.path.join(self._config.persistence_path, "rules.json")
            
            data = {
                "version": "1.0",
                "timestamp": datetime.now().isoformat(),
                "input_rules": [r.to_dict() for r in self.input_validator.list_rules()],
                "output_rules": [r.to_dict() for r in self.output_filter._rules]
            }
            
            with open(rules_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.debug("Saved rules to %s", rules_path)
        except Exception as e:
            logger.error("Failed to save rules: %s", e)

    async def _load_sensitive_words_file(self) -> None:
        """加载敏感词文件"""
        try:
            if not self._config.sensitive_words_file:
                return
            
            path = self._config.sensitive_words_file
            if not os.path.exists(path):
                logger.warning("Sensitive words file not found: %s", path)
                return
            
            with open(path, "r", encoding="utf-8") as f:
                words = [line.strip() for line in f if line.strip()]
            
            self.output_filter.add_sensitive_words(words)
            logger.info("Loaded %d sensitive words from %s", len(words), path)
        except Exception as e:
            logger.error("Failed to load sensitive words file: %s", e)

    def _health_check_func(self):
        """健康检查函数"""
        from common.monitoring import HealthCheck, HealthStatus
        
        try:
            # 检查错误率
            total = self._stats["total_input_checks"] + self._stats["total_output_filters"]
            error_rate = self._stats["errors"] / max(total, 1)
            
            if error_rate > 0.1:
                return HealthCheck(
                    name="guardrails",
                    status=HealthStatus.DEGRADED,
                    message=f"High error rate: {error_rate:.2%}",
                    details=self._stats.copy()
                )
            
            return HealthCheck(
                name="guardrails",
                status=HealthStatus.HEALTHY,
                message="Guardrails system is healthy",
                details={
                    "enabled": self._enabled,
                    "cache_enabled": self._config.enable_cache,
                    "stats": self._stats.copy()
                }
            )
        except Exception as e:
            return HealthCheck(
                name="guardrails",
                status=HealthStatus.UNHEALTHY,
                message=str(e)
            )

    @asynccontextmanager
    async def _trace_operation(self, operation: str, **tags):
        """追踪操作"""
        span = None
        start_time = time.time()
        
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(f"guardrails.{operation}")
            for key, value in tags.items():
                span.add_tag(key, str(value))
        
        try:
            yield span
            
            if self._monitoring:
                await self._monitoring.tracer.finish_span(span, "ok")
                duration = time.time() - start_time
                await self._monitoring.metrics.histogram_observe(
                    "guardrails_operation_duration_seconds",
                    duration,
                    labels={"operation": operation}
                )
        except Exception as e:
            if self._monitoring and span:
                await self._monitoring.tracer.finish_span(span, "error", str(e))
            raise

    def enable(self) -> None:
        """启用护栏"""
        self._enabled = True
        logger.info("Guardrails enabled")

    def disable(self) -> None:
        """禁用护栏"""
        self._enabled = False
        logger.info("Guardrails disabled")

    def is_enabled(self) -> bool:
        """检查是否启用"""
        return self._enabled

    def add_pre_hook(self, hook: Callable) -> None:
        """添加前置钩子"""
        self._pre_hooks.append(hook)

    def remove_pre_hook(self, hook: Callable) -> bool:
        """移除前置钩子"""
        if hook in self._pre_hooks:
            self._pre_hooks.remove(hook)
            return True
        return False

    def add_post_hook(self, hook: Callable) -> None:
        """添加后置钩子"""
        self._post_hooks.append(hook)

    def remove_post_hook(self, hook: Callable) -> bool:
        """移除后置钩子"""
        if hook in self._post_hooks:
            self._post_hooks.remove(hook)
            return True
        return False

    async def check_input(
        self,
        content: str,
        content_type: ContentType = ContentType.TEXT,
        tenant_id: str = "default",
        user_id: Optional[str] = None,
        use_cache: bool = True,
        use_content_safety: bool = True
    ) -> CheckResult:
        """
        检查输入

        返回检查结果，包含是否通过、风险级别、问题列表
        """
        self._stats["total_input_checks"] += 1
        
        if not self._enabled or not self._config.enable_input_validation:
            return CheckResult(passed=True)

        async with self._trace_operation("check_input", content_type=content_type.value, tenant_id=tenant_id):
            try:
                # 检查缓存
                if use_cache and self._cache:
                    cached = await self._cache.get(content, content_type, tenant_id)
                    if cached:
                        self._stats["cache_hits"] += 1
                        return cached
                    self._stats["cache_misses"] += 1

                # 执行前置钩子
                processed_content = content
                for hook in self._pre_hooks:
                    try:
                        if asyncio.iscoroutinefunction(hook):
                            processed_content = await hook(processed_content)
                        else:
                            processed_content = hook(processed_content)
                    except Exception as e:
                        logger.error("Pre-hook error: %s", e)

                # 输入验证
                validation_result = await self.input_validator.validate(
                    processed_content, content_type, tenant_id
                )

                # 内容安全检查
                safety_result = CheckResult(passed=True)
                if use_content_safety and self._config.enable_content_safety:
                    safety_result = await self.content_checker.check(
                        processed_content, content_type
                    )

                # 合并结果
                all_issues = list(validation_result.issues) + list(safety_result.issues)
                # 使用 to_score 方法比较风险级别
                max_risk = max(
                    validation_result.risk_level,
                    safety_result.risk_level,
                    key=lambda r: r.to_score()
                )
                
                result = CheckResult(
                    passed=validation_result.passed and safety_result.passed,
                    risk_level=max_risk,
                    issues=all_issues,
                    rules_checked=validation_result.rules_checked + safety_result.rules_checked,
                    rules_matched=validation_result.rules_matched + safety_result.rules_matched,
                    check_duration_ms=validation_result.check_duration_ms + safety_result.check_duration_ms
                )

                if not result.passed:
                    result.action = ActionType.BLOCK
                    result.status = ValidationStatus.BLOCKED
                    self._stats["input_blocked"] += 1
                elif result.risk_level in [RiskLevel.MEDIUM, RiskLevel.HIGH]:
                    result.action = ActionType.WARN
                    result.status = ValidationStatus.WARNED
                    self._stats["input_warned"] += 1

                # 缓存结果
                if use_cache and self._cache:
                    await self._cache.set(content, content_type, result, tenant_id)

                # 记录指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "guardrails_input_checks_total",
                        labels={
                            "tenant_id": tenant_id,
                            "result": "blocked" if not result.passed else "passed",
                            "risk_level": result.risk_level.value
                        }
                    )

                # 审计日志
                if self._monitoring and self._config.enable_audit and not result.passed:
                    from common.monitoring import AuditAction
                    await self._monitoring.audit.log(
                        action=AuditAction.SKILL_EXECUTE,  # 使用现有的action类型
                        tenant_id=tenant_id,
                        user_id=user_id,
                        resource_type="guardrails_input",
                        details={
                            "action": "input_blocked",
                            "risk_level": result.risk_level.value,
                            "issues_count": len(result.issues),
                            "content_length": len(content)
                        },
                        success=False
                    )

                return result

            except Exception as e:
                logger.error("Input check error: %s", e)
                self._stats["errors"] += 1
                result = CheckResult(passed=False, status=ValidationStatus.ERROR)
                result.add_issue("check_error", str(e), RiskLevel.HIGH)
                return result

    async def filter_output(
        self,
        content: str,
        mask_pii: bool = True,
        content_type: ContentType = ContentType.TEXT,
        tenant_id: str = "default",
        _user_id: Optional[str] = None,  # 保留参数，供审计日志使用
        pii_types: Optional[list[str]] = None
    ) -> CheckResult:
        """
        过滤输出

        返回过滤结果，可能包含脱敏后的内容
        """
        self._stats["total_output_filters"] += 1
        
        if not self._enabled or not self._config.enable_output_filtering:
            return CheckResult(passed=True, modified_content=content)

        async with self._trace_operation("filter_output", content_type=content_type.value, tenant_id=tenant_id):
            try:
                # 输出过滤
                pii_enabled = mask_pii and self._config.enable_pii_masking
                result = await self.output_filter.filter(
                    content, pii_enabled, content_type, tenant_id, pii_types
                )

                # 执行后置钩子
                output = result.modified_content or content
                for hook in self._post_hooks:
                    try:
                        if asyncio.iscoroutinefunction(hook):
                            output = await hook(output)
                        else:
                            output = hook(output)
                    except Exception as e:
                        logger.error("Post-hook error: %s", e)

                result.modified_content = output
                
                if output != content:
                    self._stats["output_modified"] += 1

                # 记录指标
                if self._monitoring:
                    await self._monitoring.metrics.counter_inc(
                        "guardrails_output_filters_total",
                        labels={
                            "tenant_id": tenant_id,
                            "modified": "yes" if output != content else "no"
                        }
                    )

                return result

            except Exception as e:
                logger.error("Output filter error: %s", e)
                self._stats["errors"] += 1
                return CheckResult(passed=True, modified_content=content)

    async def guard(
        self,
        input_content: str,
        process_func: Callable,
        mask_pii: bool = True,
        content_type: ContentType = ContentType.TEXT,
        tenant_id: str = "default",
        user_id: Optional[str] = None
    ) -> tuple[Any, CheckResult, CheckResult]:
        """
        完整护栏保护

        1. 检查输入
        2. 执行处理
        3. 过滤输出

        返回: (处理结果, 输入检查结果, 输出过滤结果)
        """
        self._stats["total_guards"] += 1
        
        async with self._trace_operation("guard", tenant_id=tenant_id):
            # 检查输入
            input_result = await self.check_input(
                input_content, content_type, tenant_id, user_id
            )

            if not input_result.passed:
                return None, input_result, CheckResult(passed=False, status=ValidationStatus.BLOCKED)

            # 执行处理
            try:
                if asyncio.iscoroutinefunction(process_func):
                    output = await process_func(input_content)
                else:
                    output = process_func(input_content)
            except Exception as e:
                logger.error("Process error: %s", e)
                error_result = CheckResult(passed=False, status=ValidationStatus.ERROR)
                error_result.add_issue("process_error", str(e), RiskLevel.HIGH)
                return None, input_result, error_result

            # 过滤输出
            if isinstance(output, str):
                output_result = await self.filter_output(
                    output, mask_pii, content_type, tenant_id, user_id
                )
                return output_result.modified_content or output, input_result, output_result

            return output, input_result, CheckResult(passed=True)

    async def guard_stream(
        self,
        input_content: str,
        stream_func: Callable,
        mask_pii: bool = True,
        content_type: ContentType = ContentType.TEXT,
        tenant_id: str = "default"
    ):
        """
        流式护栏保护
        
        用于保护流式输出
        """
        # 检查输入
        input_result = await self.check_input(input_content, content_type, tenant_id)
        
        if not input_result.passed:
            yield {"type": "error", "data": input_result.to_dict()}
            return
        
        # 执行流式处理
        buffer = ""
        try:
            async for chunk in stream_func(input_content):
                buffer += chunk
                
                # 周期性检查和过滤
                if len(buffer) > 500:
                    filter_result = await self.filter_output(buffer, mask_pii, content_type, tenant_id)
                    yield {"type": "chunk", "data": filter_result.modified_content or buffer}
                    buffer = ""
            
            # 处理剩余内容
            if buffer:
                filter_result = await self.filter_output(buffer, mask_pii, content_type, tenant_id)
                yield {"type": "chunk", "data": filter_result.modified_content or buffer}
                
        except Exception as e:
            logger.error("Stream process error: %s", e)
            yield {"type": "error", "data": str(e)}

    # ========== 便捷方法 ==========

    def add_sensitive_words(self, words: list[str]) -> None:
        """添加敏感词"""
        self.output_filter.add_sensitive_words(words)

    def remove_sensitive_words(self, words: list[str]) -> int:
        """移除敏感词"""
        return self.output_filter.remove_sensitive_words(words)

    def add_toxic_keywords(
        self,
        keywords: list[str],
        category: ContentCategory = ContentCategory.TOXIC
    ) -> None:
        """添加毒性关键词"""
        self.content_checker.add_toxic_keywords(keywords, category)

    def add_input_rule(self, rule: Rule) -> None:
        """添加输入规则"""
        self.input_validator.add_rule(rule)

    def remove_input_rule(self, rule_id: str) -> bool:
        """移除输入规则"""
        return self.input_validator.remove_rule(rule_id)

    def add_output_rule(self, rule: Rule) -> None:
        """添加输出规则"""
        self.output_filter.add_rule(rule)

    def remove_output_rule(self, rule_id: str) -> bool:
        """移除输出规则"""
        return self.output_filter.remove_rule(rule_id)

    def set_llm_client(self, client: Any) -> None:
        """设置LLM客户端用于辅助检测"""
        self.content_checker.set_llm_client(client)

    # ========== 统计和监控 ==========

    def get_stats(self) -> dict:
        """获取统计信息"""
        cache_stats = self._cache.get_stats() if self._cache else {}
        
        return {
            "enabled": self._enabled,
            "running": self._running,
            "config": {
                "enable_input_validation": self._config.enable_input_validation,
                "enable_output_filtering": self._config.enable_output_filtering,
                "enable_content_safety": self._config.enable_content_safety,
                "enable_pii_masking": self._config.enable_pii_masking,
                "enable_cache": self._config.enable_cache,
                "enable_monitoring": self._config.enable_monitoring
            },
            "operations": self._stats.copy(),
            "input_validator": self.input_validator.get_stats(),
            "output_filter": self.output_filter.get_stats(),
            "content_checker": self.content_checker.get_stats(),
            "cache": cache_stats
        }

    def reset_stats(self) -> None:
        """重置统计"""
        self._stats = {
            "total_input_checks": 0,
            "total_output_filters": 0,
            "total_guards": 0,
            "input_blocked": 0,
            "input_warned": 0,
            "output_modified": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "errors": 0
        }
        self.input_validator.reset_stats()
        self.output_filter.reset_stats()
        self.content_checker.reset_stats()

    async def health_check(self) -> dict:
        """健康检查"""
        try:
            # 测试输入检查
            test_input = "Hello, this is a test."
            input_result = await self.check_input(test_input, use_cache=False)
            
            # 测试输出过滤
            output_result = await self.filter_output(test_input, mask_pii=False)
            
            return {
                "healthy": True,
                "status": "healthy",
                "enabled": self._enabled,
                "running": self._running,
                "tests": {
                    "input_check": input_result.passed,
                    "output_filter": output_result.passed
                },
                "stats": self.get_stats(),
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {
                "healthy": False,
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }

    async def clear_cache(self) -> int:
        """清空缓存"""
        if self._cache:
            return await self._cache.clear()
        return 0

    async def export_rules(self) -> dict:
        """导出规则"""
        return {
            "version": "1.0",
            "timestamp": datetime.now().isoformat(),
            "input_rules": [r.to_dict() for r in self.input_validator.list_rules()],
            "output_rules": [r.to_dict() for r in self.output_filter._rules],
            "sensitive_words": next(
                (r.keywords for r in self.output_filter._rules if r.rule_id == "sensitive_words"),
                []
            )
        }

    async def import_rules(self, data: dict, merge: bool = True) -> dict:
        """导入规则"""
        imported = {"input_rules": 0, "output_rules": 0, "sensitive_words": 0}
        
        try:
            # 如果不是合并模式，先清空
            if not merge:
                self.input_validator._rules.clear()
                self.output_filter._rules.clear()
            
            # 导入输入规则
            for rule_data in data.get("input_rules", []):
                try:
                    rule = Rule.from_dict(rule_data)
                    self.input_validator.add_rule(rule)
                    imported["input_rules"] += 1
                except Exception as e:
                    logger.warning("Failed to import input rule: %s", e)
            
            # 导入输出规则
            for rule_data in data.get("output_rules", []):
                try:
                    rule = Rule.from_dict(rule_data)
                    self.output_filter.add_rule(rule)
                    imported["output_rules"] += 1
                except Exception as e:
                    logger.warning("Failed to import output rule: %s", e)
            
            # 导入敏感词
            sensitive_words = data.get("sensitive_words", [])
            if sensitive_words:
                self.output_filter.add_sensitive_words(sensitive_words)
                imported["sensitive_words"] = len(sensitive_words)
            
            logger.info("Imported rules: %s", imported)
            
        except Exception as e:
            logger.error("Failed to import rules: %s", e)
        
        return imported


# ========== 全局实例和便捷函数 ==========

_guardrails: Optional[Guardrails] = None


def get_guardrails() -> Guardrails:
    """获取安全护栏"""
    global _guardrails  # pylint: disable=global-statement
    if _guardrails is None:
        _guardrails = Guardrails()
    return _guardrails


def init_guardrails(config: Optional[GuardrailsConfig] = None) -> Guardrails:
    """初始化安全护栏"""
    global _guardrails  # pylint: disable=global-statement
    _guardrails = Guardrails(config=config)
    return _guardrails


async def start_guardrails() -> None:
    """启动安全护栏"""
    guardrails = get_guardrails()
    await guardrails.start()


async def stop_guardrails() -> None:
    """停止安全护栏"""
    guardrails = get_guardrails()
    await guardrails.stop()


# ========== 输入检查便捷函数 ==========

async def check_input(
    content: str,
    content_type: ContentType = ContentType.TEXT,
    tenant_id: str = "default",
    user_id: Optional[str] = None
) -> CheckResult:
    """检查输入"""
    return await get_guardrails().check_input(
        content, content_type, tenant_id, user_id
    )


async def is_safe_input(
    content: str,
    content_type: ContentType = ContentType.TEXT
) -> bool:
    """检查输入是否安全"""
    result = await check_input(content, content_type)
    return result.passed


# ========== 输出过滤便捷函数 ==========

async def filter_output(
    content: str,
    mask_pii: bool = True,
    content_type: ContentType = ContentType.TEXT,
    tenant_id: str = "default"
) -> CheckResult:
    """过滤输出"""
    return await get_guardrails().filter_output(
        content, mask_pii, content_type, tenant_id
    )


async def safe_output(
    content: str,
    mask_pii: bool = True
) -> str:
    """获取安全输出（脱敏后的内容）"""
    result = await filter_output(content, mask_pii)
    return result.modified_content or content


# ========== 完整护栏便捷函数 ==========

async def guard(
    input_content: str,
    process_func: Callable,
    mask_pii: bool = True,
    content_type: ContentType = ContentType.TEXT,
    tenant_id: str = "default"
) -> tuple[Any, CheckResult, CheckResult]:
    """完整护栏保护"""
    return await get_guardrails().guard(
        input_content, process_func, mask_pii, content_type, tenant_id
    )


# ========== 规则管理便捷函数 ==========

def add_sensitive_words(words: list[str]) -> None:
    """添加敏感词"""
    get_guardrails().add_sensitive_words(words)


def remove_sensitive_words(words: list[str]) -> int:
    """移除敏感词"""
    return get_guardrails().remove_sensitive_words(words)


def add_toxic_keywords(
    keywords: list[str],
    category: ContentCategory = ContentCategory.TOXIC
) -> None:
    """添加毒性关键词"""
    get_guardrails().add_toxic_keywords(keywords, category)


def add_input_rule(rule: Rule) -> None:
    """添加输入规则"""
    get_guardrails().add_input_rule(rule)


def add_output_rule(rule: Rule) -> None:
    """添加输出规则"""
    get_guardrails().add_output_rule(rule)


# ========== 统计和健康检查便捷函数 ==========

def get_guardrails_stats() -> dict:
    """获取统计信息"""
    return get_guardrails().get_stats()


async def guardrails_health_check() -> dict:
    """健康检查"""
    return await get_guardrails().health_check()


async def clear_guardrails_cache() -> int:
    """清空缓存"""
    return await get_guardrails().clear_cache()


# ========== 装饰器 ==========

def guarded(
    content_type: ContentType = ContentType.TEXT,
    mask_pii: bool = True,
    tenant_id: str = "default"
):
    """
    护栏装饰器
    
    用法：
        @guarded(content_type=ContentType.TEXT)
        async def my_function(input_content: str) -> str:
            ...
    """
    def decorator(func):
        async def wrapper(input_content: str, *args, **kwargs):
            guardrails = get_guardrails()
            
            # 检查输入
            input_result = await guardrails.check_input(input_content, content_type, tenant_id)
            if not input_result.passed:
                raise ValueError(f"Input blocked: {input_result.issues[0].description if input_result.issues else 'Unknown'}")
            
            # 执行函数
            if asyncio.iscoroutinefunction(func):
                result = await func(input_content, *args, **kwargs)
            else:
                result = func(input_content, *args, **kwargs)
            
            # 过滤输出
            if isinstance(result, str):
                output_result = await guardrails.filter_output(result, mask_pii, content_type, tenant_id)
                return output_result.modified_content or result
            
            return result
        
        return wrapper
    return decorator


def input_validated(
    content_type: ContentType = ContentType.TEXT,
    tenant_id: str = "default",
    block_on_fail: bool = True
):
    """
    输入验证装饰器
    
    用法：
        @input_validated(content_type=ContentType.PROMPT)
        async def process_prompt(prompt: str) -> str:
            ...
    """
    def decorator(func):
        async def wrapper(content: str, *args, **kwargs):
            result = await check_input(content, content_type, tenant_id)
            
            if not result.passed and block_on_fail:
                raise ValueError(f"Input validation failed: {result.risk_level.value}")
            
            if asyncio.iscoroutinefunction(func):
                return await func(content, *args, **kwargs)
            return func(content, *args, **kwargs)
        
        return wrapper
    return decorator


def output_filtered(
    mask_pii: bool = True,
    content_type: ContentType = ContentType.TEXT,
    tenant_id: str = "default"
):
    """
    输出过滤装饰器
    
    用法：
        @output_filtered(mask_pii=True)
        async def generate_response(query: str) -> str:
            ...
    """
    def decorator(func):
        async def wrapper(*args, **kwargs):
            if asyncio.iscoroutinefunction(func):
                result = await func(*args, **kwargs)
            else:
                result = func(*args, **kwargs)
            
            if isinstance(result, str):
                filter_result = await filter_output(result, mask_pii, content_type, tenant_id)
                return filter_result.modified_content or result
            
            return result
        
        return wrapper
    return decorator


# ========== 上下文管理器 ==========

@asynccontextmanager
async def guardrail_scope(
    content_type: ContentType = ContentType.TEXT,
    mask_pii: bool = True,
    tenant_id: str = "default"
):
    """
    护栏作用域上下文管理器
    
    用法：
        async with guardrail_scope(content_type=ContentType.PROMPT) as guard:
            input_result = await guard.check_input(user_input)
            if input_result.passed:
                output = await process(user_input)
                output_result = await guard.filter_output(output)
    """
    guardrails = get_guardrails()
    
    class GuardrailContext:
        async def check_input(self, content: str) -> CheckResult:
            return await guardrails.check_input(content, content_type, tenant_id)
        
        async def filter_output(self, content: str) -> CheckResult:
            return await guardrails.filter_output(content, mask_pii, content_type, tenant_id)
        
        async def guard(self, content: str, process_func: Callable) -> tuple:
            return await guardrails.guard(content, process_func, mask_pii, content_type, tenant_id)
    
    yield GuardrailContext()


# ========== 工厂函数 ==========

def create_rule(
    rule_id: str,
    name: str,
    pattern: Optional[str] = None,
    keywords: Optional[list[str]] = None,
    risk_level: RiskLevel = RiskLevel.MEDIUM,
    action: ActionType = ActionType.BLOCK,
    replacement: str = "[FILTERED]",
    description: str = "",
    category: RuleCategory = RuleCategory.CUSTOM,
    content_types: Optional[list[ContentType]] = None
) -> Rule:
    """创建规则"""
    compiled_pattern = re.compile(pattern, re.IGNORECASE) if pattern else None
    
    return Rule(
        rule_id=rule_id,
        name=name,
        pattern=compiled_pattern,
        keywords=keywords or [],
        risk_level=risk_level,
        action=action,
        replacement=replacement,
        description=description,
        category=category,
        content_types=content_types or []
    )


def create_security_rule(
    rule_id: str,
    name: str,
    pattern: str,
    risk_level: RiskLevel = RiskLevel.HIGH,
    description: str = ""
) -> Rule:
    """创建安全规则"""
    return create_rule(
        rule_id=rule_id,
        name=name,
        pattern=pattern,
        risk_level=risk_level,
        action=ActionType.BLOCK,
        description=description,
        category=RuleCategory.SECURITY
    )


def create_content_rule(
    rule_id: str,
    name: str,
    keywords: list[str],
    risk_level: RiskLevel = RiskLevel.MEDIUM,
    replacement: str = "***"
) -> Rule:
    """创建内容规则"""
    return create_rule(
        rule_id=rule_id,
        name=name,
        keywords=keywords,
        risk_level=risk_level,
        action=ActionType.MASK,
        replacement=replacement,
        category=RuleCategory.CONTENT
    )


# ========== 预定义规则集 ==========

def get_strict_security_rules() -> list[Rule]:
    """获取严格安全规则集"""
    return [
        create_security_rule(
            "strict_sql_injection",
            "严格SQL注入检测",
            r"(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|TRUNCATE)\s",
            RiskLevel.CRITICAL,
            "检测SQL关键字"
        ),
        create_security_rule(
            "strict_command_injection",
            "严格命令注入检测",
            r"(rm\s|mv\s|cp\s|chmod\s|chown\s|sudo\s|eval\s|exec\s)",
            RiskLevel.CRITICAL,
            "检测危险命令"
        ),
        create_security_rule(
            "strict_path_access",
            "严格路径访问检测",
            r"(/etc/|/proc/|/sys/|/var/log/|/root/|C:\\Windows\\)",
            RiskLevel.HIGH,
            "检测敏感路径访问"
        ),
    ]


def get_pii_protection_rules() -> list[Rule]:
    """获取PII保护规则集"""
    return [
        create_content_rule(
            "pii_phone_number",
            "手机号保护",
            [],  # 使用内置PII检测
            RiskLevel.MEDIUM,
            "***手机***"
        ),
        create_content_rule(
            "pii_id_card",
            "身份证保护",
            [],
            RiskLevel.HIGH,
            "***证件***"
        ),
    ]


def get_content_moderation_rules() -> list[Rule]:
    """获取内容审核规则集"""
    return [
        create_rule(
            "profanity_filter",
            "脏话过滤",
            keywords=["damn", "hell"],  # 示例
            risk_level=RiskLevel.LOW,
            action=ActionType.MASK,
            replacement="***",
            category=RuleCategory.CONTENT
        ),
    ]


def apply_rule_set(rules: list[Rule], rule_type: str = "input") -> None:
    """应用规则集"""
    guardrails = get_guardrails()
    for rule in rules:
        if rule_type == "input":
            guardrails.add_input_rule(rule)
        else:
            guardrails.add_output_rule(rule)
