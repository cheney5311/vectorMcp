"""
文本处理技能

包含：
- 文本摘要（提取式、AI生成式）
- 文本翻译（多语言支持）
- 关键词提取（TF-IDF、TextRank）
- 情感分析（词典+规则）
- 文本分类
- 文本相似度
- 文本清洗
- 命名实体识别

生产级特性：
- RBAC权限控制
- 监控与链路追踪
- 审计日志
- 多租户隔离
- 结果缓存
- AI服务集成
"""

import hashlib
import logging
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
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
class TextSkillConfig:
    """文本技能配置 """
    # 监控
    enable_monitoring: bool = True
    enable_tracing: bool = True
    enable_audit: bool = True
    
    # 安全
    enable_rbac: bool = True
    max_text_length: int = 100000
    enable_content_filter: bool = True
    
    # 缓存
    enable_cache: bool = True
    cache_ttl: int = 600
    cache_max_size: int = 500
    
    # 多租户
    enable_tenant_isolation: bool = True
    tenant_quota_enabled: bool = True
    default_tenant_quota: int = 5000  # 每日操作限额
    
    # AI集成
    enable_ai_summary: bool = True
    enable_ai_translate: bool = True
    ai_timeout: int = 30
    
    # NLP配置
    default_summary_length: int = 200
    default_keywords_count: int = 10
    min_word_length: int = 2
    ngram_range: Tuple[int, int] = (1, 2)


# 全局配置实例
_text_skill_config: Optional[TextSkillConfig] = None


def get_text_skill_config() -> TextSkillConfig:
    """获取文本技能配置"""
    global _text_skill_config
    if _text_skill_config is None:
        _text_skill_config = TextSkillConfig()
    return _text_skill_config


def set_text_skill_config(config: TextSkillConfig) -> None:
    """设置文本技能配置"""
    global _text_skill_config
    _text_skill_config = config


# ========== 租户配额管理 ==========

@dataclass
class TenantTextQuota:
    """租户文本操作配额"""
    tenant_id: str
    max_operations_per_day: int = 5000
    current_day_operations: int = 0
    total_chars_processed: int = 0
    last_reset_day: datetime = field(default_factory=datetime.now)


_tenant_quotas: Dict[str, TenantTextQuota] = {}


def _get_tenant_quota(tenant_id: str) -> TenantTextQuota:
    """获取租户配额"""
    if tenant_id not in _tenant_quotas:
        config = get_text_skill_config()
        _tenant_quotas[tenant_id] = TenantTextQuota(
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
    config = get_text_skill_config()
    if not config.tenant_quota_enabled:
        return True, None
    
    quota = _get_tenant_quota(tenant_id)
    
    if quota.current_day_operations >= quota.max_operations_per_day:
        return False, f"Daily quota exceeded ({quota.max_operations_per_day})"
    
    return True, None


async def _record_tenant_operation(tenant_id: str, chars_processed: int = 0) -> None:
    """记录租户操作"""
    quota = _get_tenant_quota(tenant_id)
    quota.current_day_operations += 1
    quota.total_chars_processed += chars_processed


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
    config = get_text_skill_config()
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


# ========== 文本缓存 ==========

@dataclass
class TextCacheEntry:
    """文本缓存条目"""
    key: str
    value: Any
    created_at: float
    ttl: int
    hits: int = 0
    
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl


class TextCache:
    """文本处理结果缓存"""
    
    def __init__(self, max_size: int = 500, default_ttl: int = 600):
        self._cache: Dict[str, TextCacheEntry] = {}
        self._max_size = max_size
        self._default_ttl = default_ttl
        self._stats = {"hits": 0, "misses": 0, "evictions": 0}
    
    def _generate_key(self, skill_id: str, text: str, params: Dict) -> str:
        """生成缓存键"""
        params_str = str(sorted(params.items()))
        key_str = f"{skill_id}:{hashlib.md5(text.encode()).hexdigest()}:{params_str}"
        return hashlib.md5(key_str.encode()).hexdigest()
    
    async def get(self, skill_id: str, text: str, params: Dict) -> Optional[Any]:
        """获取缓存"""
        key = self._generate_key(skill_id, text, params)
        entry = self._cache.get(key)
        
        if entry and not entry.is_expired():
            entry.hits += 1
            self._stats["hits"] += 1
            return entry.value
        
        if entry:
            del self._cache[key]
        
        self._stats["misses"] += 1
        return None
    
    async def set(self, skill_id: str, text: str, params: Dict, value: Any, ttl: Optional[int] = None) -> None:
        """设置缓存"""
        key = self._generate_key(skill_id, text, params)
        
        if len(self._cache) >= self._max_size:
            await self._evict_oldest()
        
        self._cache[key] = TextCacheEntry(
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


# 全局文本缓存
_text_cache = TextCache()


def get_text_cache() -> TextCache:
    return _text_cache


# ========== 文本摘要技能 ==========

@skill(
    skill_id="text_summary",
    name="文本摘要",
    description="对长文本进行智能摘要，支持提取式和AI生成式摘要",
    parameters=[
        SkillParameter(name="text", type="string", description="需要摘要的文本内容", min_length=10, max_length=100000),
        SkillParameter(name="max_length", type="integer", description="摘要最大长度", required=False, default=200, min_value=50, max_value=2000),
        SkillParameter(name="style", type="string", description="摘要风格", required=False, default="concise", enum=["concise", "detailed", "bullet_points", "one_sentence"]),
        SkillParameter(name="method", type="string", description="摘要方法", required=False, default="extractive", enum=["extractive", "textrank", "ai"]),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=60.0,
    tags=["text", "summary", "nlp"]
)
async def text_summary_skill(
    text: str,
    max_length: int = 200,
    style: str = "concise",
    method: str = "extractive",
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    文本摘要技能 - 生产级增强版

    摘要方法：
    - extractive: 提取式摘要（基于词频）
    - textrank: TextRank算法
    - ai: AI生成式摘要
    """
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-summary-{uuid.uuid4().hex[:12]}"
    skill_id = "text_summary"
    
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
        if len(text) > config.max_text_length:
            raise SkillExecutionError.param_error(
                f"Text too long: {len(text)} chars (max: {config.max_text_length})"
            )
        
        # 4. 检查缓存
        cache_params = {"max_length": max_length, "style": style, "method": method}
        if use_cache and config.enable_cache:
            cached = await _text_cache.get(skill_id, text, cache_params)
            if cached:
                cached["from_cache"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 5. 执行摘要
        if method == "ai" and config.enable_ai_summary:
            result = await _ai_summary(text, max_length, style)
        elif method == "textrank":
            result = _textrank_summary(text, max_length, style)
        else:
            result = _extractive_summary(text, max_length, style)
        
        # 6. 补充元数据
        result.update({
            "method": method,
            "from_cache": False,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        })
        
        # 7. 缓存结果
        if use_cache and config.enable_cache:
            await _text_cache.set(skill_id, text, cache_params, result)
        
        # 8. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text))
        result["duration_ms"] = round(duration_ms, 2)
        
        # 9. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "text_skill_summary_total", 1,
                {"method": method, "style": style, "tenant_id": tenant_id}
            )
        
        logger.info("Text summary completed: method=%s, length=%d->%d, duration=%.2fms",
                    method, len(text), len(result.get("summary", "")), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Text summary error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Text summary failed: {str(e)}") from e


def _extractive_summary(text: str, max_length: int, style: str) -> Dict[str, Any]:
    """提取式摘要"""
    sentences = _split_sentences(text)
    if not sentences:
        return {"summary": "", "original_length": len(text), "summary_length": 0}
    
    # 计算词频
    words = _tokenize(text)
    word_freq = Counter(words)
    
    # 计算句子得分
    sentence_scores = []
    for i, sentence in enumerate(sentences):
        sent_words = _tokenize(sentence)
        # 基于词频的得分
        freq_score = sum(word_freq.get(w, 0) for w in sent_words) / (len(sent_words) + 1)
        # 位置加权（开头和结尾的句子更重要）
        position_weight = 1.0
        if i < 3:
            position_weight = 1.5
        elif i >= len(sentences) - 2:
            position_weight = 1.2
        
        score = freq_score * position_weight
        sentence_scores.append((sentence, score, i))
    
    # 排序
    sentence_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 根据风格生成摘要
    if style == "bullet_points":
        top_sentences = sentence_scores[:5]
        # 按原始顺序排列
        top_sentences.sort(key=lambda x: x[2])
        summary = "\n".join(f"• {s[0]}" for s in top_sentences)
    elif style == "one_sentence":
        summary = sentence_scores[0][0] if sentence_scores else ""
    else:
        # 按原始顺序选择句子
        selected = []
        total_length = 0
        for sentence, score, idx in sorted(sentence_scores, key=lambda x: x[1], reverse=True):
            if total_length + len(sentence) <= max_length:
                selected.append((sentence, idx))
                total_length += len(sentence) + 1
        
        selected.sort(key=lambda x: x[1])
        summary = " ".join(s[0] for s in selected)
    
    return {
        "summary": summary,
        "original_length": len(text),
        "summary_length": len(summary),
        "compression_ratio": round(len(summary) / len(text), 4) if text else 0,
        "sentence_count": len(sentences),
        "selected_sentences": min(5, len(sentence_scores))
    }


def _textrank_summary(text: str, max_length: int, style: str) -> Dict[str, Any]:
    """TextRank摘要算法"""
    sentences = _split_sentences(text)
    if not sentences:
        return {"summary": "", "original_length": len(text), "summary_length": 0}
    
    n = len(sentences)
    if n == 1:
        return {
            "summary": sentences[0][:max_length],
            "original_length": len(text),
            "summary_length": len(sentences[0][:max_length]),
            "compression_ratio": round(len(sentences[0][:max_length]) / len(text), 4)
        }
    
    # 构建句子向量（简化版：使用词集合）
    sentence_words = [set(_tokenize(s)) for s in sentences]
    
    # 计算相似度矩阵
    similarity_matrix = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                intersection = len(sentence_words[i] & sentence_words[j])
                union = len(sentence_words[i] | sentence_words[j])
                similarity_matrix[i][j] = intersection / union if union > 0 else 0
    
    # TextRank迭代
    damping = 0.85
    scores = [1.0 / n] * n
    
    for _ in range(30):  # 迭代次数
        new_scores = [(1 - damping) / n] * n
        for i in range(n):
            for j in range(n):
                if i != j and similarity_matrix[j][i] > 0:
                    total_weight = sum(similarity_matrix[j])
                    if total_weight > 0:
                        new_scores[i] += damping * scores[j] * similarity_matrix[j][i] / total_weight
        scores = new_scores
    
    # 排序
    sentence_scores = list(zip(sentences, scores, range(n)))
    sentence_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 生成摘要
    if style == "bullet_points":
        top_sentences = sentence_scores[:5]
        top_sentences.sort(key=lambda x: x[2])
        summary = "\n".join(f"• {s[0]}" for s in top_sentences)
    elif style == "one_sentence":
        summary = sentence_scores[0][0] if sentence_scores else ""
    else:
        selected = []
        total_length = 0
        for sentence, score, idx in sentence_scores:
            if total_length + len(sentence) <= max_length:
                selected.append((sentence, idx))
                total_length += len(sentence) + 1
        
        selected.sort(key=lambda x: x[1])
        summary = " ".join(s[0] for s in selected)
    
    return {
        "summary": summary,
        "original_length": len(text),
        "summary_length": len(summary),
        "compression_ratio": round(len(summary) / len(text), 4) if text else 0,
        "sentence_count": n
    }


async def _ai_summary(text: str, max_length: int, style: str) -> Dict[str, Any]:
    """AI生成式摘要"""
    try:
        from agent.client import get_agent_client
        client = get_agent_client()
        
        style_prompt = {
            "concise": "简洁地",
            "detailed": "详细地",
            "bullet_points": "以要点列表形式",
            "one_sentence": "用一句话"
        }.get(style, "简洁地")
        
        prompt = f"请{style_prompt}总结以下文本，摘要长度不超过{max_length}字：\n\n{text[:10000]}"
        
        response = await client.chat(prompt)
        summary = response.get("content", "")[:max_length]
        
        return {
            "summary": summary,
            "original_length": len(text),
            "summary_length": len(summary),
            "compression_ratio": round(len(summary) / len(text), 4) if text else 0,
            "ai_generated": True
        }
    except Exception as e:
        logger.warning("AI summary failed, falling back to extractive: %s", e)
        result = _extractive_summary(text, max_length, style)
        result["ai_fallback"] = True
        return result


# ========== 文本翻译技能 ==========

@skill(
    skill_id="text_translate",
    name="文本翻译",
    description="多语言文本翻译，支持AI翻译和词典翻译",
    parameters=[
        SkillParameter(name="text", type="string", description="需要翻译的文本", min_length=1, max_length=50000),
        SkillParameter(name="target_language", type="string", description="目标语言", default="auto", enum=["auto", "zh", "en", "ja", "ko", "fr", "de", "es", "ru"]),
        SkillParameter(name="source_language", type="string", description="源语言（auto自动检测）", required=False, default="auto"),
        SkillParameter(name="method", type="string", description="翻译方法", required=False, default="ai", enum=["ai", "dictionary"]),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=60.0,
    tags=["text", "translate", "nlp"]
)
async def text_translate_skill(
    text: str,
    target_language: str = "auto",
    source_language: str = "auto",
    method: str = "ai",
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    文本翻译技能 - 生产级增强版

    支持的语言：
    - zh: 中文
    - en: 英文
    - ja: 日文
    - ko: 韩文
    - fr: 法文
    - de: 德文
    - es: 西班牙文
    - ru: 俄文
    """
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-translate-{uuid.uuid4().hex[:12]}"
    skill_id = "text_translate"
    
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
        
        # 3. 检测源语言
        if source_language == "auto":
            source_language = _detect_language(text)
        
        # 4. 确定目标语言
        if target_language == "auto":
            target_language = "en" if source_language == "zh" else "zh"
        
        # 5. 检查缓存
        cache_params = {"target": target_language, "source": source_language, "method": method}
        if use_cache and config.enable_cache:
            cached = await _text_cache.get(skill_id, text, cache_params)
            if cached:
                cached["from_cache"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 6. 执行翻译
        if method == "ai" and config.enable_ai_translate:
            result = await _ai_translate(text, source_language, target_language)
        else:
            result = _dictionary_translate(text, source_language, target_language)
        
        # 7. 补充元数据
        result.update({
            "method": method,
            "from_cache": False,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        })
        
        # 8. 缓存结果
        if use_cache and config.enable_cache:
            await _text_cache.set(skill_id, text, cache_params, result)
        
        # 9. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text))
        result["duration_ms"] = round(duration_ms, 2)
        
        # 10. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "text_skill_translate_total", 1,
                {"source": source_language, "target": target_language, "tenant_id": tenant_id}
            )
        
        logger.info("Text translate completed: %s->%s, length=%d, duration=%.2fms",
                    source_language, target_language, len(text), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Text translate error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Text translate failed: {str(e)}") from e


async def _ai_translate(text: str, source_lang: str, target_lang: str) -> Dict[str, Any]:
    """AI翻译"""
    try:
        from agent.client import get_agent_client
        client = get_agent_client()
        
        lang_names = {
            "zh": "中文", "en": "英文", "ja": "日文", "ko": "韩文",
            "fr": "法文", "de": "德文", "es": "西班牙文", "ru": "俄文"
        }
        
        source_name = lang_names.get(source_lang, source_lang)
        target_name = lang_names.get(target_lang, target_lang)
        
        prompt = f"请将以下{source_name}文本翻译成{target_name}，只输出翻译结果：\n\n{text[:10000]}"
        
        response = await client.chat(prompt)
        translated = response.get("content", "")
        
        return {
            "original_text": text,
            "translated_text": translated,
            "source_language": source_lang,
            "target_language": target_lang,
            "char_count": len(text),
            "ai_translated": True
        }
    except Exception as e:
        logger.warning("AI translate failed, falling back to dictionary: %s", e)
        result = _dictionary_translate(text, source_lang, target_lang)
        result["ai_fallback"] = True
        return result


def _dictionary_translate(text: str, source_lang: str, target_lang: str) -> Dict[str, Any]:
    """词典翻译（简化版）"""
    # 简单的词典映射
    en_zh_dict = {
        "hello": "你好", "world": "世界", "good": "好", "morning": "早上",
        "thank": "谢谢", "you": "你", "welcome": "欢迎", "please": "请",
        "sorry": "抱歉", "yes": "是", "no": "否", "ok": "好的"
    }
    
    zh_en_dict = {v: k for k, v in en_zh_dict.items()}
    
    # 简单的词级翻译
    words = text.split()
    
    if source_lang == "en" and target_lang == "zh":
        translated_words = [en_zh_dict.get(w.lower(), w) for w in words]
        translated = "".join(translated_words)
    elif source_lang == "zh" and target_lang == "en":
        translated_words = []
        for char in text:
            translated_words.append(zh_en_dict.get(char, char))
        translated = " ".join(translated_words)
    else:
        translated = text
    
    return {
        "original_text": text,
        "translated_text": translated,
        "source_language": source_lang,
        "target_language": target_lang,
        "char_count": len(text),
        "note": "Dictionary translation is limited. Use AI method for better results."
    }


# ========== 关键词提取技能 ==========

@skill(
    skill_id="text_extract_keywords",
    name="关键词提取",
    description="从文本中提取关键词和短语，支持TF-IDF和TextRank算法",
    parameters=[
        SkillParameter(name="text", type="string", description="需要提取关键词的文本", min_length=10, max_length=100000),
        SkillParameter(name="top_n", type="integer", description="返回的关键词数量", required=False, default=10, min_value=1, max_value=100),
        SkillParameter(name="method", type="string", description="提取方法", required=False, default="tfidf", enum=["tfidf", "textrank", "frequency"]),
        SkillParameter(name="include_phrases", type="boolean", description="是否包含短语", required=False, default=True),
        SkillParameter(name="min_word_length", type="integer", description="最小词长", required=False, default=2),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=30.0,
    tags=["text", "keywords", "nlp"]
)
async def text_extract_keywords_skill(
    text: str,
    top_n: int = 10,
    method: str = "tfidf",
    include_phrases: bool = True,
    min_word_length: int = 2,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    关键词提取技能 - 生产级增强版

    提取方法：
    - tfidf: TF-IDF算法
    - textrank: TextRank算法
    - frequency: 简单词频
    """
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-keywords-{uuid.uuid4().hex[:12]}"
    skill_id = "text_extract_keywords"
    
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
        
        # 3. 检查缓存
        cache_params = {"top_n": top_n, "method": method, "include_phrases": include_phrases}
        if use_cache and config.enable_cache:
            cached = await _text_cache.get(skill_id, text, cache_params)
            if cached:
                cached["from_cache"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 4. 分词
        words = _tokenize(text)
        
        # 5. 过滤停用词和短词
        stop_words = _get_stop_words()
        filtered_words = [
            w for w in words
            if w not in stop_words and len(w) >= min_word_length
        ]
        
        # 6. 根据方法提取关键词
        if method == "textrank":
            keywords = _textrank_keywords(filtered_words, top_n)
        elif method == "tfidf":
            keywords = _tfidf_keywords(text, filtered_words, top_n)
        else:
            keywords = _frequency_keywords(filtered_words, top_n)
        
        # 7. 提取短语
        phrases = []
        if include_phrases:
            phrases = _extract_phrases(text, top_n // 2)
        
        # 8. 构建结果
        result = {
            "keywords": keywords,
            "phrases": phrases,
            "total_words": len(words),
            "unique_words": len(set(words)),
            "filtered_words": len(filtered_words),
            "method": method,
            "from_cache": False,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        }
        
        # 9. 缓存结果
        if use_cache and config.enable_cache:
            await _text_cache.set(skill_id, text, cache_params, result)
        
        # 10. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text))
        result["duration_ms"] = round(duration_ms, 2)
        
        # 11. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "text_skill_keywords_total", 1,
                {"method": method, "tenant_id": tenant_id}
            )
        
        logger.info("Keywords extracted: method=%s, found=%d, duration=%.2fms",
                    method, len(keywords), duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Keywords extraction error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Keywords extraction failed: {str(e)}") from e


def _frequency_keywords(words: List[str], top_n: int) -> List[Dict[str, Any]]:
    """简单词频关键词"""
    word_freq = Counter(words)
    total = len(words)
    
    return [
        {
            "word": word,
            "frequency": freq,
            "score": round(freq / total, 4) if total > 0 else 0
        }
        for word, freq in word_freq.most_common(top_n)
    ]


def _tfidf_keywords(text: str, words: List[str], top_n: int) -> List[Dict[str, Any]]:
    """TF-IDF关键词提取"""
    # 计算词频 (TF)
    word_freq = Counter(words)
    total_words = len(words)
    
    # 分段计算IDF（将文本分成句子作为文档）
    sentences = _split_sentences(text)
    num_docs = len(sentences) if sentences else 1
    
    # 计算每个词出现在多少个句子中
    doc_freq: Dict[str, int] = {}
    for sent in sentences:
        sent_words = set(_tokenize(sent))
        for w in sent_words:
            doc_freq[w] = doc_freq.get(w, 0) + 1
    
    # 计算TF-IDF
    tfidf_scores: Dict[str, float] = {}
    for word, freq in word_freq.items():
        tf = freq / total_words
        idf = math.log((num_docs + 1) / (doc_freq.get(word, 0) + 1)) + 1
        tfidf_scores[word] = tf * idf
    
    # 排序
    sorted_words = sorted(tfidf_scores.items(), key=lambda x: x[1], reverse=True)
    
    return [
        {
            "word": word,
            "frequency": word_freq[word],
            "score": round(score, 4),
            "tf": round(word_freq[word] / total_words, 4),
            "idf": round(math.log((num_docs + 1) / (doc_freq.get(word, 0) + 1)) + 1, 4)
        }
        for word, score in sorted_words[:top_n]
    ]


def _textrank_keywords(words: List[str], top_n: int) -> List[Dict[str, Any]]:
    """TextRank关键词提取"""
    if not words:
        return []
    
    # 构建词共现图
    word_set = list(set(words))
    word_to_idx = {w: i for i, w in enumerate(word_set)}
    n = len(word_set)
    
    if n == 0:
        return []
    
    # 共现矩阵（窗口大小=5）
    cooccurrence = [[0] * n for _ in range(n)]
    window_size = 5
    
    for i, word in enumerate(words):
        idx = word_to_idx[word]
        for j in range(max(0, i - window_size), min(len(words), i + window_size + 1)):
            if i != j:
                other_idx = word_to_idx[words[j]]
                cooccurrence[idx][other_idx] += 1
    
    # TextRank迭代
    damping = 0.85
    scores = [1.0 / n] * n
    
    for _ in range(30):
        new_scores = [(1 - damping) / n] * n
        for i in range(n):
            for j in range(n):
                if cooccurrence[j][i] > 0:
                    total_weight = sum(cooccurrence[j])
                    if total_weight > 0:
                        new_scores[i] += damping * scores[j] * cooccurrence[j][i] / total_weight
        scores = new_scores
    
    # 排序
    word_scores = list(zip(word_set, scores))
    word_scores.sort(key=lambda x: x[1], reverse=True)
    
    word_freq = Counter(words)
    
    return [
        {
            "word": word,
            "frequency": word_freq[word],
            "score": round(score, 4)
        }
        for word, score in word_scores[:top_n]
    ]


def _extract_phrases(text: str, top_n: int) -> List[Dict[str, Any]]:
    """提取短语（简化版N-gram）"""
    words = text.split()
    phrases: Dict[str, int] = {}
    
    # 2-gram和3-gram
    for n in [2, 3]:
        for i in range(len(words) - n + 1):
            phrase = " ".join(words[i:i+n])
            # 过滤纯标点
            if re.search(r'[a-zA-Z\u4e00-\u9fff]', phrase):
                phrases[phrase] = phrases.get(phrase, 0) + 1
    
    # 过滤低频短语
    filtered = [(p, f) for p, f in phrases.items() if f >= 2]
    filtered.sort(key=lambda x: x[1], reverse=True)
    
    return [
        {"phrase": phrase, "frequency": freq}
        for phrase, freq in filtered[:top_n]
    ]


# ========== 情感分析技能 ==========

# 扩展的情感词典
_POSITIVE_WORDS = {
    # 中文正面词
    "好", "棒", "优秀", "喜欢", "满意", "推荐", "完美", "出色", "精彩", "赞",
    "厉害", "牛", "强", "美", "佳", "妙", "酷", "帅", "靓", "棒极了",
    "开心", "高兴", "快乐", "幸福", "感谢", "感激", "惊喜", "期待", "信任", "支持",
    "方便", "简单", "快速", "稳定", "安全", "实用", "贴心", "专业", "耐心", "热情",
    # 英文正面词
    "good", "great", "excellent", "love", "happy", "wonderful", "amazing",
    "fantastic", "perfect", "best", "recommend", "awesome", "brilliant",
    "outstanding", "superb", "terrific", "marvelous", "beautiful", "nice",
    "satisfied", "pleased", "delighted", "grateful", "thankful", "impressed",
    "helpful", "useful", "efficient", "reliable", "professional", "friendly"
}

_NEGATIVE_WORDS = {
    # 中文负面词
    "差", "糟糕", "失望", "不好", "垃圾", "讨厌", "差劲", "退款", "坑", "烂",
    "慢", "卡", "假", "骗", "坏", "错", "难", "贵", "丑", "臭",
    "生气", "愤怒", "难过", "伤心", "担心", "害怕", "烦", "累", "无聊", "后悔",
    "问题", "故障", "缺陷", "投诉", "欺骗", "虚假", "敷衍", "推诿", "态度差",
    # 英文负面词
    "bad", "terrible", "poor", "hate", "worst", "disappointed", "horrible",
    "awful", "waste", "refund", "angry", "sad", "upset", "frustrated",
    "annoyed", "boring", "useless", "broken", "fail", "failure", "problem",
    "issue", "bug", "error", "slow", "expensive", "fake", "scam", "rude"
}

# 否定词（会反转情感）
_NEGATION_WORDS = {
    "不", "没", "无", "非", "未", "别", "勿", "莫", "休", "毋",
    "not", "no", "never", "none", "nothing", "neither", "nobody", "nowhere",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't"
}

# 程度词
_DEGREE_WORDS = {
    "很": 1.5, "非常": 2.0, "特别": 2.0, "极其": 2.5, "相当": 1.5, "太": 2.0,
    "最": 2.5, "超": 2.0, "真": 1.5, "好": 1.3, "挺": 1.3, "蛮": 1.3,
    "very": 1.5, "really": 1.5, "extremely": 2.0, "absolutely": 2.0,
    "totally": 2.0, "completely": 2.0, "highly": 1.5, "quite": 1.3, "so": 1.5
}


@skill(
    skill_id="text_sentiment",
    name="情感分析",
    description="分析文本的情感倾向，支持多维度情感分析",
    parameters=[
        SkillParameter(name="text", type="string", description="需要分析情感的文本", min_length=1, max_length=50000),
        SkillParameter(name="detailed", type="boolean", description="是否返回详细分析", required=False, default=False),
        SkillParameter(name="use_cache", type="boolean", description="是否使用缓存", required=False, default=True),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=30.0,
    tags=["text", "sentiment", "nlp"]
)
async def text_sentiment_skill(
    text: str,
    detailed: bool = False,
    use_cache: bool = True,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """
    情感分析技能 - 生产级增强版

    分析维度：
    - 情感极性（正面/负面/中性）
    - 情感强度
    - 情感词统计
    - 否定词处理
    - 程度词加权
    """
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-sentiment-{uuid.uuid4().hex[:12]}"
    skill_id = "text_sentiment"
    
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
        
        # 3. 检查缓存
        cache_params = {"detailed": detailed}
        if use_cache and config.enable_cache:
            cached = await _text_cache.get(skill_id, text, cache_params)
            if cached:
                cached["from_cache"] = True
                cached["trace_id"] = trace_id
                return cached
        
        # 4. 执行情感分析
        result = _analyze_sentiment(text, detailed)
        
        # 5. 补充元数据
        result.update({
            "from_cache": False,
            "trace_id": trace_id,
            "tenant_id": tenant_id
        })
        
        # 6. 缓存结果
        if use_cache and config.enable_cache:
            await _text_cache.set(skill_id, text, cache_params, result)
        
        # 7. 记录操作
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text))
        result["duration_ms"] = round(duration_ms, 2)
        
        # 8. 监控
        if monitoring:
            await monitoring.metrics.counter_inc(
                "text_skill_sentiment_total", 1,
                {"sentiment": result["sentiment"], "tenant_id": tenant_id}
            )
        
        logger.info("Sentiment analysis completed: sentiment=%s, confidence=%.2f, duration=%.2fms",
                    result["sentiment"], result["confidence"], duration_ms)
        return result
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Sentiment analysis error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Sentiment analysis failed: {str(e)}") from e


def _analyze_sentiment(text: str, detailed: bool) -> Dict[str, Any]:
    """执行情感分析"""
    text_lower = text.lower()
    words = _tokenize(text_lower)
    
    if not words:
        return {
            "sentiment": "neutral",
            "confidence": 0.5,
            "score": 0.0,
            "positive_count": 0,
            "negative_count": 0
        }
    
    # 分析每个词
    positive_score = 0.0
    negative_score = 0.0
    positive_words_found = []
    negative_words_found = []
    
    negation_active = False
    degree_multiplier = 1.0
    
    for i, word in enumerate(words):
        # 检查是否为否定词
        if word in _NEGATION_WORDS:
            negation_active = True
            continue
        
        # 检查是否为程度词
        if word in _DEGREE_WORDS:
            degree_multiplier = _DEGREE_WORDS[word]
            continue
        
        # 检查正面词
        if word in _POSITIVE_WORDS:
            score = 1.0 * degree_multiplier
            if negation_active:
                negative_score += score
                negative_words_found.append(f"不{word}" if any(c in text for c in "不没无") else f"not {word}")
            else:
                positive_score += score
                positive_words_found.append(word)
        
        # 检查负面词
        elif word in _NEGATIVE_WORDS:
            score = 1.0 * degree_multiplier
            if negation_active:
                positive_score += score
                positive_words_found.append(f"不{word}" if any(c in text for c in "不没无") else f"not {word}")
            else:
                negative_score += score
                negative_words_found.append(word)
        
        # 重置修饰词状态
        negation_active = False
        degree_multiplier = 1.0
    
    # 计算总分和置信度
    total_score = positive_score - negative_score
    total_sentiment_words = positive_score + negative_score
    
    if total_sentiment_words == 0:
        sentiment = "neutral"
        confidence = 0.5
        normalized_score = 0.0
    else:
        # 归一化分数到 [-1, 1]
        normalized_score = total_score / (total_sentiment_words + 1)
        
        if normalized_score > 0.1:
            sentiment = "positive"
            confidence = min(0.95, 0.5 + normalized_score * 0.5)
        elif normalized_score < -0.1:
            sentiment = "negative"
            confidence = min(0.95, 0.5 + abs(normalized_score) * 0.5)
        else:
            sentiment = "neutral"
            confidence = 0.5 + (0.5 - abs(normalized_score)) * 0.3
    
    result: Dict[str, Any] = {
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "score": round(normalized_score, 4),
        "positive_count": len(positive_words_found),
        "negative_count": len(negative_words_found),
        "total_words": len(words)
    }
    
    if detailed:
        result["details"] = {
            "positive_words": positive_words_found[:20],
            "negative_words": negative_words_found[:20],
            "positive_score": round(positive_score, 2),
            "negative_score": round(negative_score, 2),
            "positive_ratio": round(len(positive_words_found) / len(words), 4) if words else 0,
            "negative_ratio": round(len(negative_words_found) / len(words), 4) if words else 0
        }
    
    return result


# ========== 文本相似度技能 ==========

@skill(
    skill_id="text_similarity",
    name="文本相似度",
    description="计算两段文本的相似度",
    parameters=[
        SkillParameter(name="text1", type="string", description="第一段文本", min_length=1, max_length=50000),
        SkillParameter(name="text2", type="string", description="第二段文本", min_length=1, max_length=50000),
        SkillParameter(name="method", type="string", description="相似度算法", required=False, default="cosine", enum=["cosine", "jaccard", "levenshtein"]),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=30.0,
    tags=["text", "similarity", "nlp"]
)
async def text_similarity_skill(
    text1: str,
    text2: str,
    method: str = "cosine",
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文本相似度技能"""
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-similarity-{uuid.uuid4().hex[:12]}"
    skill_id = "text_similarity"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        # 计算相似度
        if method == "jaccard":
            similarity = _jaccard_similarity(text1, text2)
        elif method == "levenshtein":
            similarity = _levenshtein_similarity(text1, text2)
        else:
            similarity = _cosine_similarity(text1, text2)
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text1) + len(text2))
        
        return {
            "similarity": round(similarity, 4),
            "method": method,
            "text1_length": len(text1),
            "text2_length": len(text2),
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Text similarity error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Text similarity failed: {str(e)}") from e


def _cosine_similarity(text1: str, text2: str) -> float:
    """余弦相似度"""
    words1 = Counter(_tokenize(text1))
    words2 = Counter(_tokenize(text2))
    
    all_words = set(words1.keys()) | set(words2.keys())
    if not all_words:
        return 0.0
    
    dot_product = sum(words1.get(w, 0) * words2.get(w, 0) for w in all_words)
    norm1 = math.sqrt(sum(v ** 2 for v in words1.values()))
    norm2 = math.sqrt(sum(v ** 2 for v in words2.values()))
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def _jaccard_similarity(text1: str, text2: str) -> float:
    """Jaccard相似度"""
    words1 = set(_tokenize(text1))
    words2 = set(_tokenize(text2))
    
    if not words1 and not words2:
        return 1.0
    
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    
    return intersection / union if union > 0 else 0.0


def _levenshtein_similarity(text1: str, text2: str) -> float:
    """基于编辑距离的相似度"""
    if not text1 and not text2:
        return 1.0
    if not text1 or not text2:
        return 0.0
    
    # 简化版编辑距离
    m, n = len(text1), len(text2)
    if m > n:
        text1, text2 = text2, text1
        m, n = n, m
    
    # 限制长度以避免性能问题
    if m > 1000:
        text1 = text1[:1000]
        text2 = text2[:1000]
        m, n = 1000, min(n, 1000)
    
    prev_row = list(range(n + 1))
    for i, c1 in enumerate(text1):
        curr_row = [i + 1]
        for j, c2 in enumerate(text2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    
    distance = prev_row[n]
    max_len = max(m, n)
    return 1 - distance / max_len if max_len > 0 else 1.0


# ========== 文本清洗技能 ==========

@skill(
    skill_id="text_clean",
    name="文本清洗",
    description="清洗和规范化文本",
    parameters=[
        SkillParameter(name="text", type="string", description="需要清洗的文本", min_length=1, max_length=100000),
        SkillParameter(name="remove_html", type="boolean", description="移除HTML标签", required=False, default=True),
        SkillParameter(name="remove_urls", type="boolean", description="移除URL", required=False, default=True),
        SkillParameter(name="remove_emails", type="boolean", description="移除邮箱", required=False, default=True),
        SkillParameter(name="remove_numbers", type="boolean", description="移除数字", required=False, default=False),
        SkillParameter(name="remove_punctuation", type="boolean", description="移除标点", required=False, default=False),
        SkillParameter(name="normalize_whitespace", type="boolean", description="规范化空白", required=False, default=True),
        SkillParameter(name="to_lowercase", type="boolean", description="转小写", required=False, default=False),
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=30.0,
    tags=["text", "clean", "preprocess"]
)
async def text_clean_skill(
    text: str,
    remove_html: bool = True,
    remove_urls: bool = True,
    remove_emails: bool = True,
    remove_numbers: bool = False,
    remove_punctuation: bool = False,
    normalize_whitespace: bool = True,
    to_lowercase: bool = False,
    user_id: Optional[str] = None,
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文本清洗技能"""
    start_time = time.time()
    config = get_text_skill_config()
    trace_id = f"text-clean-{uuid.uuid4().hex[:12]}"
    skill_id = "text_clean"
    
    try:
        # RBAC权限检查
        if config.enable_rbac and user_id:
            allowed, deny_reason = await _check_permission(skill_id, user_id, tenant_id)
            if not allowed:
                raise SkillExecutionError.param_error(f"Permission denied: {deny_reason}")
        
        original_length = len(text)
        cleaned = text
        changes = []
        
        # 移除HTML标签
        if remove_html:
            new_text = re.sub(r'<[^>]+>', '', cleaned)
            if new_text != cleaned:
                changes.append("removed_html")
            cleaned = new_text
        
        # 移除URL
        if remove_urls:
            new_text = re.sub(r'https?://\S+|www\.\S+', '', cleaned)
            if new_text != cleaned:
                changes.append("removed_urls")
            cleaned = new_text
        
        # 移除邮箱
        if remove_emails:
            new_text = re.sub(r'\S+@\S+\.\S+', '', cleaned)
            if new_text != cleaned:
                changes.append("removed_emails")
            cleaned = new_text
        
        # 移除数字
        if remove_numbers:
            new_text = re.sub(r'\d+', '', cleaned)
            if new_text != cleaned:
                changes.append("removed_numbers")
            cleaned = new_text
        
        # 移除标点
        if remove_punctuation:
            new_text = re.sub(r'[^\w\s\u4e00-\u9fff]', '', cleaned)
            if new_text != cleaned:
                changes.append("removed_punctuation")
            cleaned = new_text
        
        # 规范化空白
        if normalize_whitespace:
            new_text = re.sub(r'\s+', ' ', cleaned).strip()
            if new_text != cleaned:
                changes.append("normalized_whitespace")
            cleaned = new_text
        
        # 转小写
        if to_lowercase:
            cleaned = cleaned.lower()
            changes.append("to_lowercase")
        
        duration_ms = (time.time() - start_time) * 1000
        await _record_tenant_operation(tenant_id, len(text))
        
        return {
            "original_text": text[:500] + "..." if len(text) > 500 else text,
            "cleaned_text": cleaned,
            "original_length": original_length,
            "cleaned_length": len(cleaned),
            "reduction": round((original_length - len(cleaned)) / original_length, 4) if original_length > 0 else 0,
            "changes_applied": changes,
            "trace_id": trace_id,
            "tenant_id": tenant_id,
            "duration_ms": round(duration_ms, 2)
        }
        
    except SkillExecutionError:
        raise
    except Exception as e:
        logger.error("Text clean error: %s", e, exc_info=True)
        raise SkillExecutionError.sys_error(f"Text clean failed: {str(e)}") from e


# ========== 健康检查技能 ==========

@skill(
    skill_id="text_skill_health",
    name="文本技能健康检查",
    description="检查文本技能的健康状态",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=10.0,
    tags=["health", "status"]
)
async def text_skill_health(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文本技能健康检查"""
    config = get_text_skill_config()
    
    health_status = {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "config": {
            "rbac_enabled": config.enable_rbac,
            "cache_enabled": config.enable_cache,
            "ai_summary_enabled": config.enable_ai_summary,
            "ai_translate_enabled": config.enable_ai_translate,
            "max_text_length": config.max_text_length,
            "content_filter_enabled": config.enable_content_filter
        },
        "cache_stats": _text_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 检查租户配额
    if config.tenant_quota_enabled and tenant_id:
        quota = _get_tenant_quota(tenant_id)
        health_status["quota"] = {
            "used": quota.current_day_operations,
            "limit": quota.max_operations_per_day,
            "chars_processed": quota.total_chars_processed,
            "last_reset": quota.last_reset_day.isoformat()
        }
    
    # 检查AI服务
    try:
        from agent.client import get_agent_client
        client = get_agent_client()
        health_status["ai_service"] = {"available": client is not None}
    except ImportError:
        health_status["ai_service"] = {"available": False, "reason": "agent.client not available"}
    
    return health_status


@skill(
    skill_id="text_skill_stats",
    name="文本技能统计",
    description="获取文本技能的使用统计",
    parameters=[
        SkillParameter(name="user_id", type="string", description="用户ID", required=False),
        SkillParameter(name="tenant_id", type="string", description="租户ID", required=False, default="default"),
    ],
    category=SkillCategory.TEXT,
    timeout=10.0,
    tags=["stats", "metrics"]
)
async def text_skill_stats(
    user_id: Optional[str] = None,  # pylint: disable=unused-argument
    tenant_id: str = "default"
) -> Dict[str, Any]:
    """文本技能使用统计"""
    stats = {
        "timestamp": datetime.now().isoformat(),
        "cache": _text_cache.get_stats(),
        "tenant_id": tenant_id
    }
    
    # 收集租户统计
    if tenant_id == "admin":
        tenant_stats = {}
        for tid, quota in _tenant_quotas.items():
            tenant_stats[tid] = {
                "operations": quota.current_day_operations,
                "chars_processed": quota.total_chars_processed,
                "quota_limit": quota.max_operations_per_day
            }
        stats["all_tenants"] = tenant_stats
    else:
        quota = _get_tenant_quota(tenant_id)
        stats["tenant_stats"] = {
            "operations": quota.current_day_operations,
            "chars_processed": quota.total_chars_processed,
            "quota_limit": quota.max_operations_per_day,
            "quota_remaining": quota.max_operations_per_day - quota.current_day_operations
        }
    
    return stats


# ========== 辅助函数 ==========

def _split_sentences(text: str) -> List[str]:
    """分句"""
    # 中英文标点分句
    pattern = r'[。！？.!?]+'
    sentences = re.split(pattern, text)
    return [s.strip() for s in sentences if s.strip()]


def _tokenize(text: str) -> List[str]:
    """简单分词"""
    words = []

    # 英文单词
    english_words = re.findall(r'[a-zA-Z]+', text.lower())
    words.extend(english_words)

    # 中文字符（简单处理，生产环境应使用jieba等分词库）
    chinese_chars = re.findall(r'[\u4e00-\u9fff]+', text)
    for chars in chinese_chars:
        # 简单的2-gram
        for i in range(len(chars) - 1):
            words.append(chars[i:i+2])
        # 也添加单字
        for char in chars:
            words.append(char)

    return words


def _detect_language(text: str) -> str:
    """检测语言"""
    chinese_count = len(re.findall(r'[\u4e00-\u9fff]', text))
    english_count = len(re.findall(r'[a-zA-Z]', text))
    japanese_count = len(re.findall(r'[\u3040-\u309f\u30a0-\u30ff]', text))
    korean_count = len(re.findall(r'[\uac00-\ud7af]', text))

    max_count = max(chinese_count, english_count, japanese_count, korean_count)
    
    if max_count == 0:
        return "en"
    elif max_count == chinese_count:
        return "zh"
    elif max_count == japanese_count:
        return "ja"
    elif max_count == korean_count:
        return "ko"
    return "en"


def _get_stop_words() -> set:
    """获取停用词"""
    return {
        # 英文停用词
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "can", "to", "of",
        "in", "for", "on", "with", "at", "by", "from", "as", "into",
        "through", "during", "before", "after", "above", "below", "up",
        "down", "out", "off", "over", "under", "again", "further",
        "then", "once", "here", "there", "when", "where", "why", "how",
        "all", "each", "few", "more", "most", "other", "some", "such",
        "no", "nor", "not", "only", "own", "same", "so", "than", "too",
        "very", "just", "and", "but", "if", "or", "because", "until",
        "while", "this", "that", "these", "those", "it", "its", "i",
        "me", "my", "we", "our", "you", "your", "he", "she", "they",
        # 中文停用词
        "的", "了", "和", "是", "就", "都", "而", "及", "与", "着",
        "或", "一个", "没有", "我们", "你们", "他们", "它们", "这个",
        "那个", "这些", "那些", "什么", "怎么", "如何", "为什么",
        "因为", "所以", "但是", "如果", "虽然", "然后", "可以", "应该",
        "可能", "需要", "已经", "正在", "一直", "只是", "还是", "或者",
    }


# ========== 注册技能 ==========

async def register_text_skills():
    """注册所有文本技能"""
    registry = get_skill_registry()

    # pylint: disable=protected-access
    skills = [
        (text_summary_skill, text_summary_skill._skill_metadata),
        (text_translate_skill, text_translate_skill._skill_metadata),
        (text_extract_keywords_skill, text_extract_keywords_skill._skill_metadata),
        (text_sentiment_skill, text_sentiment_skill._skill_metadata),
        (text_similarity_skill, text_similarity_skill._skill_metadata),
        (text_clean_skill, text_clean_skill._skill_metadata),
        (text_skill_health, text_skill_health._skill_metadata),
        (text_skill_stats, text_skill_stats._skill_metadata),
    ]
    # pylint: enable=protected-access

    for handler, metadata in skills:
        await registry.register(metadata, handler)
        logger.info("Registered text skill: %s", metadata.skill_id)
