"""
RAG 知识检索引擎

实现设计文档中的 RAG Pipeline：
1. 查询改写 (Query Rewriting)
2. 向量检索 (Vector Retrieval)
3. 重排序 (Re-ranking)
4. 上下文构建 (Context Building)
5. LLM 生成 (Generation)

索引策略：
- Chunk-based: 按固定大小切分
- Semantic: 按语义段落切分
- Hierarchical: 多级摘要索引

生产级增强：
- 监控追踪
- 记忆系统集成
- 混合检索（BM25 + 向量）
- 查询扩展
- 结果缓存
- 持久化存储
- 健康检查
"""

import asyncio
import hashlib
import json
import logging
import math
import re
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# 监控模块（可选）
try:
    from common.monitoring import get_monitoring
    MONITORING_AVAILABLE = True
except ImportError:
    MONITORING_AVAILABLE = False

# 记忆模块（可选）
try:
    from agent.memory import get_memory_system, MEMORY_AVAILABLE
except ImportError:
    MEMORY_AVAILABLE = False

logger = logging.getLogger(__name__)


# ========== 配置 ==========

@dataclass
class RAGConfig:
    """RAG 配置"""
    # 切分配置
    chunk_size: int = 500
    chunk_overlap: int = 50
    index_strategy: str = "chunk_based"
    
    # 检索配置
    default_top_k: int = 5
    retrieval_top_k_multiplier: float = 2.0  # 重排序前多检索的倍数
    similarity_threshold: float = 0.5  # 最低相似度阈值
    
    # 混合检索配置
    enable_hybrid_search: bool = True
    bm25_weight: float = 0.3
    vector_weight: float = 0.7
    
    # 查询扩展配置
    enable_query_expansion: bool = True
    max_expansion_queries: int = 3
    
    # 重排序配置
    enable_rerank: bool = True
    use_cross_encoder: bool = False
    
    # 缓存配置
    enable_cache: bool = True
    cache_ttl: int = 3600
    cache_max_size: int = 1000
    
    # 嵌入配置
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    embedding_batch_size: int = 100
    
    # 持久化配置
    enable_persistence: bool = False
    persistence_path: str = "./data/rag_store"
    auto_save_interval: int = 300
    
    # 监控配置
    enable_monitoring: bool = True
    
    # 生成配置
    max_context_tokens: int = 4000
    context_template: str = "基于以下信息回答问题：\n\n{context}\n\n问题：{query}"


# ========== 索引策略 ==========

class IndexStrategy(str, Enum):
    """索引策略"""
    CHUNK_BASED = "chunk_based"      # 按固定大小切分
    SEMANTIC = "semantic"            # 按语义段落切分
    HIERARCHICAL = "hierarchical"    # 多级摘要索引
    SENTENCE = "sentence"            # 按句子切分
    SLIDING_WINDOW = "sliding_window"  # 滑动窗口


class DocumentType(str, Enum):
    """文档类型"""
    TEXT = "text"
    MARKDOWN = "markdown"
    HTML = "html"
    PDF = "pdf"
    CODE = "code"
    JSON = "json"
    CSV = "csv"


class DocumentStatus(str, Enum):
    """文档状态"""
    PENDING = "pending"
    INDEXING = "indexing"
    INDEXED = "indexed"
    FAILED = "failed"
    DELETED = "deleted"


class RetrievalMethod(str, Enum):
    """检索方法"""
    VECTOR = "vector"
    BM25 = "bm25"
    HYBRID = "hybrid"


# ========== 数据模型 ==========

@dataclass
class Document:
    """
    文档
    
    生产级增强：
    - 状态追踪
    - 版本控制
    - 索引统计
    """
    doc_id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_type: DocumentType = DocumentType.TEXT
    source: str = ""
    created_at: datetime = field(default_factory=datetime.now)
    
    # 生产级字段
    status: DocumentStatus = DocumentStatus.PENDING
    version: int = 1
    updated_at: Optional[datetime] = None
    indexed_at: Optional[datetime] = None
    
    # 统计信息
    chunk_count: int = 0
    token_count: int = 0
    char_count: int = 0
    
    # 追踪
    trace_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    
    # 内容哈希（用于去重）
    content_hash: str = ""
    
    def __post_init__(self):
        if not self.doc_id:
            self.doc_id = str(uuid.uuid4())
        if not self.content_hash:
            self.content_hash = hashlib.md5(self.content.encode()).hexdigest()
        self.char_count = len(self.content)
        self.token_count = len(self.content.split())
    
    def mark_indexing(self):
        """标记为索引中"""
        self.status = DocumentStatus.INDEXING
        self.updated_at = datetime.now()
    
    def mark_indexed(self, chunk_count: int):
        """标记为已索引"""
        self.status = DocumentStatus.INDEXED
        self.indexed_at = datetime.now()
        self.updated_at = datetime.now()
        self.chunk_count = chunk_count
    
    def mark_failed(self, error: str):
        """标记为失败"""
        self.status = DocumentStatus.FAILED
        self.updated_at = datetime.now()
        self.metadata["error"] = error
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata,
            "doc_type": self.doc_type.value,
            "source": self.source,
            "status": self.status.value,
            "version": self.version,
            "chunk_count": self.chunk_count,
            "token_count": self.token_count,
            "content_hash": self.content_hash,
            "tags": self.tags,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "indexed_at": self.indexed_at.isoformat() if self.indexed_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Document":
        """从字典创建"""
        if "doc_type" in data and isinstance(data["doc_type"], str):
            data["doc_type"] = DocumentType(data["doc_type"])
        if "status" in data and isinstance(data["status"], str):
            data["status"] = DocumentStatus(data["status"])
        if "created_at" in data and isinstance(data["created_at"], str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if "indexed_at" in data and data["indexed_at"] and isinstance(data["indexed_at"], str):
            data["indexed_at"] = datetime.fromisoformat(data["indexed_at"])
        return cls(**data)


@dataclass
class Chunk:
    """
    文档块
    
    生产级增强：
    - BM25 索引支持
    - 上下文信息
    - 访问统计
    """
    chunk_id: str
    doc_id: str
    content: str
    embedding: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    position: int = 0
    token_count: int = 0
    
    # 生产级字段
    level: int = 0  # 层级（用于层次化索引）
    parent_chunk_id: Optional[str] = None  # 父块ID
    child_chunk_ids: List[str] = field(default_factory=list)  # 子块ID
    
    # 上下文
    prev_chunk_id: Optional[str] = None
    next_chunk_id: Optional[str] = None
    context_before: str = ""  # 上文摘要
    context_after: str = ""   # 下文摘要
    
    # BM25 相关
    term_frequencies: Dict[str, int] = field(default_factory=dict)
    
    # 统计
    access_count: int = 0
    last_accessed: Optional[datetime] = None
    
    # 时间
    created_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if not self.chunk_id:
            content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
            self.chunk_id = f"{self.doc_id}_{self.position}_{content_hash}"
        if not self.token_count:
            self.token_count = len(self.content.split())
        # 计算词频（用于BM25）
        if not self.term_frequencies:
            self._compute_term_frequencies()
    
    def _compute_term_frequencies(self):
        """计算词频"""
        words = self.content.lower().split()
        self.term_frequencies = {}
        for word in words:
            # 简单清理
            word = re.sub(r'[^\w]', '', word)
            if word and len(word) > 1:
                self.term_frequencies[word] = self.term_frequencies.get(word, 0) + 1
    
    def record_access(self):
        """记录访问"""
        self.access_count += 1
        self.last_accessed = datetime.now()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "content": self.content,
            "metadata": self.metadata,
            "position": self.position,
            "token_count": self.token_count,
            "level": self.level,
            "parent_chunk_id": self.parent_chunk_id,
            "prev_chunk_id": self.prev_chunk_id,
            "next_chunk_id": self.next_chunk_id,
            "access_count": self.access_count,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """从字典创建"""
        # 移除不需要的字段
        data.pop("embedding", None)
        data.pop("term_frequencies", None)
        if "created_at" in data and isinstance(data["created_at"], str):
            data["created_at"] = datetime.fromisoformat(data["created_at"])
        if "last_accessed" in data and data["last_accessed"] and isinstance(data["last_accessed"], str):
            data["last_accessed"] = datetime.fromisoformat(data["last_accessed"])
        return cls(**data)


@dataclass
class RetrievalResult:
    """
    检索结果
    
    生产级增强：
    - 多来源得分
    - 解释信息
    """
    chunk: Chunk
    score: float
    rank: int = 0
    
    # 生产级字段
    retrieval_method: RetrievalMethod = RetrievalMethod.VECTOR
    vector_score: float = 0.0
    bm25_score: float = 0.0
    rerank_score: float = 0.0
    
    # 解释
    explanation: str = ""
    matched_terms: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "content": self.chunk.content[:500],
            "score": self.score,
            "rank": self.rank,
            "retrieval_method": self.retrieval_method.value,
            "vector_score": self.vector_score,
            "bm25_score": self.bm25_score,
            "explanation": self.explanation
        }


@dataclass
class RAGResponse:
    """
    RAG 响应
    
    生产级增强：
    - 详细指标
    - 追踪信息
    - 缓存信息
    """
    query: str
    answer: str
    sources: List[RetrievalResult]
    context: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    # 生产级字段
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: Optional[str] = None
    
    # 查询信息
    original_query: str = ""
    rewritten_queries: List[str] = field(default_factory=list)
    
    # 缓存
    cached: bool = False
    cache_key: Optional[str] = None
    
    # 状态
    success: bool = True
    error: Optional[str] = None
    
    # 时间
    created_at: datetime = field(default_factory=datetime.now)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "request_id": self.request_id,
            "query": self.query,
            "answer": self.answer,
            "sources": [s.to_dict() for s in self.sources],
            "context_length": len(self.context),
            "metrics": self.metrics,
            "cached": self.cached,
            "success": self.success,
            "error": self.error,
            "created_at": self.created_at.isoformat()
        }


# ========== 文本切分器 ==========

class TextSplitter:
    """
    文本切分器
    
    生产级增强：
    - 多种切分策略
    - 上下文保留
    - 智能边界检测
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: IndexStrategy = IndexStrategy.CHUNK_BASED,
        add_context: bool = True,
        context_size: int = 100
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.add_context = add_context
        self.context_size = context_size
        
        # 句子分隔符（按优先级）
        self._sentence_separators = [
            '\n\n',  # 段落
            '。',    # 中文句号
            '. ',    # 英文句号
            '！',    # 中文感叹号
            '! ',    # 英文感叹号
            '？',    # 中文问号
            '? ',    # 英文问号
            '；',    # 中文分号
            '; ',    # 英文分号
            '\n',    # 换行
        ]

    def split(self, document: Document) -> List[Chunk]:
        """切分文档"""
        if self.strategy == IndexStrategy.CHUNK_BASED:
            chunks = self._split_by_size(document)
        elif self.strategy == IndexStrategy.SEMANTIC:
            chunks = self._split_by_semantic(document)
        elif self.strategy == IndexStrategy.HIERARCHICAL:
            chunks = self._split_hierarchical(document)
        elif self.strategy == IndexStrategy.SENTENCE:
            chunks = self._split_by_sentence(document)
        elif self.strategy == IndexStrategy.SLIDING_WINDOW:
            chunks = self._split_sliding_window(document)
        else:
            chunks = self._split_by_size(document)
        
        # 添加上下文信息
        if self.add_context and len(chunks) > 1:
            self._add_context_info(chunks)
        
        # 建立前后关系
        self._link_chunks(chunks)
        
        return chunks

    def _split_by_size(self, document: Document) -> List[Chunk]:
        """按固定大小切分"""
        content = document.content
        chunks = []
        position = 0
        start = 0

        while start < len(content):
            end = start + self.chunk_size

            # 尝试在句子边界切分
            if end < len(content):
                best_sep_pos = -1
                for sep in self._sentence_separators:
                    sep_pos = content[start:end].rfind(sep)
                    if sep_pos > self.chunk_size // 2:
                        best_sep_pos = sep_pos + len(sep)
                        break
                if best_sep_pos > 0:
                    end = start + best_sep_pos

            chunk_content = content[start:end].strip()
            if chunk_content:
                chunks.append(Chunk(
                    chunk_id="",
                    doc_id=document.doc_id,
                    content=chunk_content,
                    metadata=document.metadata.copy(),
                    position=position,
                    token_count=len(chunk_content.split())
                ))
                position += 1

            start = end - self.chunk_overlap
            if start >= len(content):
                break

        return chunks

    def _split_by_semantic(self, document: Document) -> List[Chunk]:
        """按语义段落切分"""
        content = document.content
        chunks = []

        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', content)

        position = 0
        current_chunk = ""

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # 如果当前块加上新段落不超过限制
            if len(current_chunk) + len(para) < self.chunk_size:
                current_chunk += "\n\n" + para if current_chunk else para
            else:
                # 保存当前块
                if current_chunk:
                    chunks.append(Chunk(
                        chunk_id="",
                        doc_id=document.doc_id,
                        content=current_chunk,
                        metadata=document.metadata.copy(),
                        position=position,
                        token_count=len(current_chunk.split())
                    ))
                    position += 1
                current_chunk = para

        # 最后一个块
        if current_chunk:
            chunks.append(Chunk(
                chunk_id="",
                doc_id=document.doc_id,
                content=current_chunk,
                metadata=document.metadata.copy(),
                position=position,
                token_count=len(current_chunk.split())
            ))

        return chunks

    def _split_hierarchical(self, document: Document) -> List[Chunk]:
        """多级摘要切分"""
        # 首先按语义切分
        base_chunks = self._split_by_semantic(document)
        
        # 标记基础层级
        for chunk in base_chunks:
            chunk.level = 0

        # 为每组块创建摘要
        summary_chunks = []
        group_size = 5
        summary_position = len(base_chunks)

        for i in range(0, len(base_chunks), group_size):
            group = base_chunks[i:i + group_size]
            combined = " ".join(c.content[:200] for c in group)
            
            summary_chunk = Chunk(
                chunk_id="",
                doc_id=document.doc_id,
                content=f"[Summary] {combined[:500]}...",
                metadata={**document.metadata, "type": "summary"},
                position=summary_position,
                token_count=len(combined.split()),
                level=1  # 摘要层级
            )
            
            # 建立父子关系
            summary_chunk.child_chunk_ids = [c.chunk_id for c in group]
            for c in group:
                c.parent_chunk_id = summary_chunk.chunk_id
            
            summary_chunks.append(summary_chunk)
            summary_position += 1

        return base_chunks + summary_chunks

    def _split_by_sentence(self, document: Document) -> List[Chunk]:
        """按句子切分"""
        content = document.content
        chunks = []
        
        # 分句
        sentences = re.split(r'([。！？.!?])', content)
        
        position = 0
        current_chunk = ""
        
        i = 0
        while i < len(sentences):
            sentence = sentences[i]
            # 添加标点
            if i + 1 < len(sentences) and len(sentences[i + 1]) == 1:
                sentence += sentences[i + 1]
                i += 1
            
            sentence = sentence.strip()
            if not sentence:
                i += 1
                continue
            
            if len(current_chunk) + len(sentence) < self.chunk_size:
                current_chunk += sentence
            else:
                if current_chunk:
                    chunks.append(Chunk(
                        chunk_id="",
                        doc_id=document.doc_id,
                        content=current_chunk.strip(),
                        metadata=document.metadata.copy(),
                        position=position,
                        token_count=len(current_chunk.split())
                    ))
                    position += 1
                current_chunk = sentence
            i += 1
        
        if current_chunk.strip():
            chunks.append(Chunk(
                chunk_id="",
                doc_id=document.doc_id,
                content=current_chunk.strip(),
                metadata=document.metadata.copy(),
                position=position,
                token_count=len(current_chunk.split())
            ))
        
        return chunks

    def _split_sliding_window(self, document: Document) -> List[Chunk]:
        """滑动窗口切分"""
        content = document.content
        chunks = []
        position = 0
        
        step = self.chunk_size - self.chunk_overlap
        
        for start in range(0, len(content), step):
            end = min(start + self.chunk_size, len(content))
            chunk_content = content[start:end].strip()
            
            if chunk_content:
                chunks.append(Chunk(
                    chunk_id="",
                    doc_id=document.doc_id,
                    content=chunk_content,
                    metadata=document.metadata.copy(),
                    position=position,
                    token_count=len(chunk_content.split())
                ))
                position += 1
            
            if end >= len(content):
                break
        
        return chunks

    def _add_context_info(self, chunks: List[Chunk]):
        """添加上下文信息"""
        for i, chunk in enumerate(chunks):
            # 上文摘要
            if i > 0:
                prev_content = chunks[i - 1].content
                chunk.context_before = prev_content[-self.context_size:] if len(prev_content) > self.context_size else prev_content
            
            # 下文摘要
            if i < len(chunks) - 1:
                next_content = chunks[i + 1].content
                chunk.context_after = next_content[:self.context_size] if len(next_content) > self.context_size else next_content

    def _link_chunks(self, chunks: List[Chunk]):
        """建立块之间的链接关系"""
        for i, chunk in enumerate(chunks):
            if i > 0:
                chunk.prev_chunk_id = chunks[i - 1].chunk_id
            if i < len(chunks) - 1:
                chunk.next_chunk_id = chunks[i + 1].chunk_id


# ========== BM25 索引 ==========

class BM25Index:
    """
    BM25 索引
    
    用于关键词检索
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._chunks: Dict[str, Chunk] = {}
        self._doc_lengths: Dict[str, int] = {}
        self._avg_doc_length: float = 0.0
        self._doc_count: int = 0
        self._term_doc_freq: Dict[str, int] = defaultdict(int)  # 词 -> 出现该词的文档数
    
    def add_chunks(self, chunks: List[Chunk]):
        """添加文档块"""
        for chunk in chunks:
            self._chunks[chunk.chunk_id] = chunk
            self._doc_lengths[chunk.chunk_id] = chunk.token_count
            
            # 更新词文档频率
            seen_terms = set()
            for term in chunk.term_frequencies.keys():
                if term not in seen_terms:
                    self._term_doc_freq[term] += 1
                    seen_terms.add(term)
        
        self._doc_count = len(self._chunks)
        if self._doc_count > 0:
            self._avg_doc_length = sum(self._doc_lengths.values()) / self._doc_count
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """BM25 搜索"""
        query_terms = query.lower().split()
        query_terms = [re.sub(r'[^\w]', '', t) for t in query_terms if len(t) > 1]
        
        scores: Dict[str, float] = {}
        matched_terms: Dict[str, List[str]] = defaultdict(list)
        
        for chunk_id, chunk in self._chunks.items():
            # 应用过滤器
            if filters:
                match = True
                for key, value in filters.items():
                    if chunk.metadata.get(key) != value:
                        match = False
                        break
                if not match:
                    continue
            
            score = 0.0
            doc_len = self._doc_lengths.get(chunk_id, 1)
            
            for term in query_terms:
                tf = chunk.term_frequencies.get(term, 0)
                if tf == 0:
                    continue
                
                matched_terms[chunk_id].append(term)
                
                # IDF
                df = self._term_doc_freq.get(term, 0)
                idf = math.log((self._doc_count - df + 0.5) / (df + 0.5) + 1)
                
                # TF 归一化
                tf_norm = (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * doc_len / self._avg_doc_length)
                )
                
                score += idf * tf_norm
            
            if score > 0:
                scores[chunk_id] = score
        
        # 排序
        sorted_chunks = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for rank, (chunk_id, score) in enumerate(sorted_chunks, 1):
            results.append(RetrievalResult(
                chunk=self._chunks[chunk_id],
                score=score,
                rank=rank,
                retrieval_method=RetrievalMethod.BM25,
                bm25_score=score,
                matched_terms=matched_terms[chunk_id]
            ))
        
        return results
    
    def delete_document(self, doc_id: str):
        """删除文档"""
        chunks_to_delete = [
            chunk_id for chunk_id, chunk in self._chunks.items()
            if chunk.doc_id == doc_id
        ]
        
        for chunk_id in chunks_to_delete:
            chunk = self._chunks.pop(chunk_id, None)
            if chunk:
                self._doc_lengths.pop(chunk_id, None)
                for term in chunk.term_frequencies.keys():
                    self._term_doc_freq[term] = max(0, self._term_doc_freq[term] - 1)
        
        self._doc_count = len(self._chunks)
        if self._doc_count > 0:
            self._avg_doc_length = sum(self._doc_lengths.values()) / self._doc_count


# ========== 向量存储 ==========

class VectorStore:
    """
    向量存储
    
    生产级增强：
    - 持久化支持
    - 批量操作
    - 索引优化
    - 统计信息
    
    生产环境应替换为：
    - Milvus
    - Pinecone
    - Faiss
    - Chroma
    """

    def __init__(
        self,
        persistence_path: Optional[str] = None,
        enable_persistence: bool = False
    ):
        self._chunks: Dict[str, Chunk] = {}
        self._embeddings: Dict[str, List[float]] = {}
        self._doc_chunks: Dict[str, List[str]] = {}  # doc_id -> chunk_ids
        
        # 持久化
        self._persistence_path = Path(persistence_path) if persistence_path else None
        self._enable_persistence = enable_persistence
        
        # 统计
        self._stats = {
            "total_chunks": 0,
            "total_searches": 0,
            "total_adds": 0,
            "total_deletes": 0
        }
        
        # 如果启用持久化，尝试加载
        if self._enable_persistence and self._persistence_path:
            asyncio.create_task(self._load_from_disk())

    async def add_chunks(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        batch_size: int = 100
    ):
        """添加文档块和向量"""
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i + batch_size]
            batch_embeddings = embeddings[i:i + batch_size]
            
            for chunk, embedding in zip(batch_chunks, batch_embeddings):
                self._chunks[chunk.chunk_id] = chunk
                self._embeddings[chunk.chunk_id] = embedding
                chunk.embedding = embedding

                if chunk.doc_id not in self._doc_chunks:
                    self._doc_chunks[chunk.doc_id] = []
                self._doc_chunks[chunk.doc_id].append(chunk.chunk_id)

        self._stats["total_chunks"] = len(self._chunks)
        self._stats["total_adds"] += len(chunks)
        
        logger.info("Added %d chunks to vector store", len(chunks))
        
        # 持久化
        if self._enable_persistence:
            await self._save_to_disk()

    async def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        threshold: float = 0.0
    ) -> List[RetrievalResult]:
        """向量搜索"""
        self._stats["total_searches"] += 1
        results = []

        for chunk_id, embedding in self._embeddings.items():
            chunk = self._chunks[chunk_id]

            # 应用过滤器
            if filters:
                match = True
                for key, value in filters.items():
                    if chunk.metadata.get(key) != value:
                        match = False
                        break
                if not match:
                    continue

            # 计算相似度（余弦相似度）
            score = self._cosine_similarity(query_embedding, embedding)
            
            # 应用阈值
            if score < threshold:
                continue
            
            results.append(RetrievalResult(
                chunk=chunk,
                score=score,
                retrieval_method=RetrievalMethod.VECTOR,
                vector_score=score
            ))

        # 排序并返回 top_k
        results.sort(key=lambda x: x.score, reverse=True)
        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1
            r.chunk.record_access()

        return results[:top_k]

    async def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        """获取单个块"""
        return self._chunks.get(chunk_id)
    
    async def get_chunks_by_doc(self, doc_id: str) -> List[Chunk]:
        """获取文档的所有块"""
        chunk_ids = self._doc_chunks.get(doc_id, [])
        return [self._chunks[cid] for cid in chunk_ids if cid in self._chunks]

    async def delete_document(self, doc_id: str):
        """删除文档"""
        if doc_id in self._doc_chunks:
            for chunk_id in self._doc_chunks[doc_id]:
                self._chunks.pop(chunk_id, None)
                self._embeddings.pop(chunk_id, None)
            del self._doc_chunks[doc_id]
            
            self._stats["total_chunks"] = len(self._chunks)
            self._stats["total_deletes"] += 1
            
            logger.info("Deleted document: %s", doc_id)
            
            if self._enable_persistence:
                await self._save_to_disk()

    async def delete_chunk(self, chunk_id: str):
        """删除单个块"""
        if chunk_id in self._chunks:
            chunk = self._chunks.pop(chunk_id)
            self._embeddings.pop(chunk_id, None)
            
            if chunk.doc_id in self._doc_chunks:
                self._doc_chunks[chunk.doc_id] = [
                    cid for cid in self._doc_chunks[chunk.doc_id]
                    if cid != chunk_id
                ]
            
            self._stats["total_chunks"] = len(self._chunks)

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """计算余弦相似度"""
        if len(a) != len(b):
            return 0.0

        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    async def _save_to_disk(self):
        """保存到磁盘"""
        if not self._persistence_path:
            return
        
        try:
            self._persistence_path.mkdir(parents=True, exist_ok=True)
            
            # 保存块信息
            chunks_data = {
                chunk_id: chunk.to_dict()
                for chunk_id, chunk in self._chunks.items()
            }
            with open(self._persistence_path / "chunks.json", "w", encoding="utf-8") as f:
                json.dump(chunks_data, f, ensure_ascii=False)
            
            # 保存嵌入（单独文件，因为可能很大）
            with open(self._persistence_path / "embeddings.json", "w", encoding="utf-8") as f:
                json.dump(self._embeddings, f)
            
            # 保存文档索引
            with open(self._persistence_path / "doc_index.json", "w", encoding="utf-8") as f:
                json.dump(self._doc_chunks, f)
            
            logger.debug("Vector store saved to disk")
            
        except Exception as e:
            logger.error("Failed to save vector store: %s", e)

    async def _load_from_disk(self):
        """从磁盘加载"""
        if not self._persistence_path or not self._persistence_path.exists():
            return
        
        try:
            # 加载块信息
            chunks_file = self._persistence_path / "chunks.json"
            if chunks_file.exists():
                with open(chunks_file, "r", encoding="utf-8") as f:
                    chunks_data = json.load(f)
                for chunk_id, data in chunks_data.items():
                    self._chunks[chunk_id] = Chunk.from_dict(data)
            
            # 加载嵌入
            embeddings_file = self._persistence_path / "embeddings.json"
            if embeddings_file.exists():
                with open(embeddings_file, "r", encoding="utf-8") as f:
                    self._embeddings = json.load(f)
            
            # 加载文档索引
            doc_index_file = self._persistence_path / "doc_index.json"
            if doc_index_file.exists():
                with open(doc_index_file, "r", encoding="utf-8") as f:
                    self._doc_chunks = json.load(f)
            
            self._stats["total_chunks"] = len(self._chunks)
            logger.info("Loaded %d chunks from disk", len(self._chunks))
            
        except Exception as e:
            logger.error("Failed to load vector store: %s", e)

    @property
    def count(self) -> int:
        """文档块数量"""
        return len(self._chunks)
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "total_documents": len(self._doc_chunks),
            "persistence_enabled": self._enable_persistence
        }


# ========== 嵌入模型 ==========

class EmbeddingModel:
    """
    嵌入模型接口
    
    生产级增强：
    - 缓存支持
    - 重试机制
    - 批量处理
    - 多模型支持

    生产环境应使用：
    - OpenAI Embeddings
    - Sentence Transformers
    - BGE 等
    """

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        dimension: int = 1536,
        cache_size: int = 10000,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        batch_size: int = 100
    ):
        self.model_name = model_name
        self.dimension = dimension
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.batch_size = batch_size
        
        # 缓存（LRU）
        self._cache: Dict[str, List[float]] = {}
        self._cache_order: List[str] = []
        self._cache_size = cache_size
        
        # 统计
        self._stats = {
            "total_requests": 0,
            "cache_hits": 0,
            "api_calls": 0,
            "api_errors": 0,
            "total_tokens": 0
        }
        
        # OpenAI 客户端（延迟初始化）
        self._openai_client = None

    async def embed(self, text: str) -> List[float]:
        """获取文本嵌入"""
        self._stats["total_requests"] += 1
        
        # 检查缓存
        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in self._cache:
            self._stats["cache_hits"] += 1
            return self._cache[cache_key]

        # 获取嵌入
        embedding = await self._get_embedding_with_retry(text)
        
        # 更新缓存
        self._update_cache(cache_key, embedding)
        
        return embedding

    async def embed_batch(
        self,
        texts: List[str],
        show_progress: bool = False
    ) -> List[List[float]]:
        """批量获取嵌入"""
        results = []
        
        # 分批处理
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            batch_results = await self._embed_batch_internal(batch)
            results.extend(batch_results)
            
            if show_progress:
                logger.info("Embedded %d/%d texts", min(i + self.batch_size, len(texts)), len(texts))
        
        return results

    async def _embed_batch_internal(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入内部实现"""
        results = []
        uncached_texts = []
        uncached_indices = []
        
        # 检查缓存
        for i, text in enumerate(texts):
            cache_key = hashlib.md5(text.encode()).hexdigest()
            if cache_key in self._cache:
                self._stats["cache_hits"] += 1
                results.append(self._cache[cache_key])
            else:
                results.append(None)  # 占位
                uncached_texts.append(text)
                uncached_indices.append(i)
        
        # 获取未缓存的嵌入
        if uncached_texts:
            embeddings = await self._get_batch_embeddings_with_retry(uncached_texts)
            
            for idx, text, embedding in zip(uncached_indices, uncached_texts, embeddings):
                results[idx] = embedding
                cache_key = hashlib.md5(text.encode()).hexdigest()
                self._update_cache(cache_key, embedding)
        
        return results

    async def _get_embedding_with_retry(self, text: str) -> List[float]:
        """带重试的嵌入获取"""
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                embedding = await self._real_embed(text)
                if embedding:
                    return embedding
            except Exception as e:
                last_error = e
                self._stats["api_errors"] += 1
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
        
        # 所有重试失败，使用模拟嵌入
        logger.warning("Embedding API failed after %d retries: %s", self.max_retries, last_error)
        return self._mock_embed(text)

    async def _get_batch_embeddings_with_retry(self, texts: List[str]) -> List[List[float]]:
        """带重试的批量嵌入获取"""
        last_error = None
        
        for attempt in range(self.max_retries):
            try:
                embeddings = await self._real_embed_batch(texts)
                if embeddings:
                    return embeddings
            except Exception as e:
                last_error = e
                self._stats["api_errors"] += 1
                if attempt < self.max_retries - 1:
                    await asyncio.sleep(self.retry_delay * (2 ** attempt))
        
        # 所有重试失败，使用模拟嵌入
        logger.warning("Batch embedding API failed: %s", last_error)
        return [self._mock_embed(text) for text in texts]

    def _update_cache(self, key: str, embedding: List[float]):
        """更新缓存（LRU）"""
        if key in self._cache:
            self._cache_order.remove(key)
        elif len(self._cache) >= self._cache_size:
            # 移除最旧的
            oldest_key = self._cache_order.pop(0)
            self._cache.pop(oldest_key, None)
        
        self._cache[key] = embedding
        self._cache_order.append(key)

    def _mock_embed(self, text: str) -> List[float]:
        """模拟嵌入（基于文本哈希）"""
        import random
        random.seed(hash(text))
        return [random.gauss(0, 1) for _ in range(self.dimension)]

    async def _real_embed(self, text: str) -> Optional[List[float]]:
        """使用真实嵌入模型"""
        try:
            from openai import AsyncOpenAI
            from common.config import get_config
            config = get_config()

            if config.openai.api_key:
                if self._openai_client is None:
                    self._openai_client = AsyncOpenAI(api_key=config.openai.api_key)
                
                self._stats["api_calls"] += 1
                response = await self._openai_client.embeddings.create(
                    model=self.model_name,
                    input=text
                )
                self._stats["total_tokens"] += response.usage.total_tokens if response.usage else 0
                return response.data[0].embedding
        except ImportError:
            pass
        except Exception as e:
            logger.debug("OpenAI embedding failed: %s", e)
            raise

        return None

    async def _real_embed_batch(self, texts: List[str]) -> Optional[List[List[float]]]:
        """批量使用真实嵌入模型"""
        try:
            from openai import AsyncOpenAI
            from common.config import get_config
            config = get_config()

            if config.openai.api_key:
                if self._openai_client is None:
                    self._openai_client = AsyncOpenAI(api_key=config.openai.api_key)
                
                self._stats["api_calls"] += 1
                response = await self._openai_client.embeddings.create(
                    model=self.model_name,
                    input=texts
                )
                self._stats["total_tokens"] += response.usage.total_tokens if response.usage else 0
                return [item.embedding for item in response.data]
        except ImportError:
            pass
        except Exception as e:
            logger.debug("OpenAI batch embedding failed: %s", e)
            raise

        return None

    def clear_cache(self):
        """清除缓存"""
        self._cache.clear()
        self._cache_order.clear()
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计"""
        return {
            **self._stats,
            "cache_size": len(self._cache),
            "cache_hit_rate": self._stats["cache_hits"] / max(1, self._stats["total_requests"])
        }


# ========== 重排序器 ==========

class Reranker:
    """
    重排序器
    
    生产级增强：
    - 多种重排序策略
    - 上下文感知
    - MMR 多样性

    支持：
    - 基于关键词的重排序
    - 基于交叉编码器的重排序
    - MMR (Maximal Marginal Relevance)
    """

    def __init__(
        self,
        use_cross_encoder: bool = False,
        keyword_weight: float = 0.3,
        vector_weight: float = 0.7
    ):
        self.use_cross_encoder = use_cross_encoder
        self.keyword_weight = keyword_weight
        self.vector_weight = vector_weight

    async def rerank(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int = 5,
        use_mmr: bool = False,
        diversity: float = 0.5
    ) -> List[RetrievalResult]:
        """重排序"""
        if not results:
            return []
        
        if use_mmr:
            return self._rerank_mmr(results, top_k, diversity)
        elif self.use_cross_encoder:
            return await self._rerank_cross_encoder(query, results, top_k)
        else:
            return self._rerank_keyword(query, results, top_k)

    def _rerank_keyword(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int
    ) -> List[RetrievalResult]:
        """基于关键词的重排序"""
        query_words = set(query.lower().split())
        query_words = {re.sub(r'[^\w]', '', w) for w in query_words if len(w) > 1}

        for result in results:
            content_words = set(result.chunk.content.lower().split())
            content_words = {re.sub(r'[^\w]', '', w) for w in content_words if len(w) > 1}
            
            # 关键词重叠
            keyword_overlap = len(query_words & content_words) / max(len(query_words), 1)
            
            # 位置加分（文档开头的块更可能包含关键信息）
            position_boost = 1.0 / (1 + result.chunk.position * 0.1)
            
            # 综合得分
            original_score = result.vector_score if result.vector_score > 0 else result.score
            result.rerank_score = (
                original_score * self.vector_weight +
                keyword_overlap * self.keyword_weight +
                position_boost * 0.1
            )
            result.score = result.rerank_score
            result.matched_terms = list(query_words & content_words)
            result.explanation = f"Vector: {original_score:.3f}, Keyword: {keyword_overlap:.3f}, Position: {result.chunk.position}"

        results.sort(key=lambda x: x.score, reverse=True)

        for i, r in enumerate(results[:top_k]):
            r.rank = i + 1

        return results[:top_k]

    def _rerank_mmr(
        self,
        results: List[RetrievalResult],
        top_k: int,
        diversity: float = 0.5
    ) -> List[RetrievalResult]:
        """
        MMR (Maximal Marginal Relevance) 重排序
        
        平衡相关性和多样性
        """
        if not results:
            return []
        
        selected = []
        remaining = list(results)
        
        while len(selected) < top_k and remaining:
            best_score = float('-inf')
            best_idx = 0
            
            for i, candidate in enumerate(remaining):
                relevance = candidate.score
                
                # 计算与已选结果的最大相似度
                max_similarity = 0.0
                if selected:
                    for s in selected:
                        sim = self._content_similarity(candidate.chunk.content, s.chunk.content)
                        max_similarity = max(max_similarity, sim)
                
                # MMR 得分
                mmr_score = diversity * relevance - (1 - diversity) * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i
            
            selected_result = remaining.pop(best_idx)
            selected_result.rank = len(selected) + 1
            selected_result.explanation = f"MMR score: {best_score:.3f}"
            selected.append(selected_result)
        
        return selected

    def _content_similarity(self, content1: str, content2: str) -> float:
        """计算内容相似度（Jaccard）"""
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / max(union, 1)

    async def _rerank_cross_encoder(
        self,
        query: str,
        results: List[RetrievalResult],
        top_k: int
    ) -> List[RetrievalResult]:
        """基于交叉编码器的重排序"""
        # 尝试使用 LLM 进行重排序
        try:
            from openai import AsyncOpenAI
            from common.config import get_config
            config = get_config()

            if config.openai.api_key:
                client = AsyncOpenAI(api_key=config.openai.api_key)
                
                # 构建重排序提示
                passages = "\n\n".join([
                    f"[{i+1}] {r.chunk.content[:300]}..."
                    for i, r in enumerate(results[:20])  # 限制数量
                ])
                
                prompt = f"""对以下文档段落按与查询的相关性进行排序。
                
查询: {query}

文档段落:
{passages}

请返回最相关的 {top_k} 个段落的编号，用逗号分隔，如: 3,1,5,2,4
"""
                
                response = await client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0
                )
                
                # 解析排序结果
                ranking_str = response.choices[0].message.content.strip()
                ranking = [int(x.strip()) - 1 for x in ranking_str.split(",") if x.strip().isdigit()]
                
                reranked = []
                for rank, idx in enumerate(ranking[:top_k]):
                    if 0 <= idx < len(results):
                        result = results[idx]
                        result.rank = rank + 1
                        result.rerank_score = 1.0 - rank * 0.1
                        result.score = result.rerank_score
                        result.explanation = f"Cross-encoder rank: {rank + 1}"
                        reranked.append(result)
                
                return reranked
                
        except Exception as e:
            logger.warning("Cross-encoder reranking failed: %s", e)
        
        # 降级为关键词重排序
        return self._rerank_keyword(query, results, top_k)


# ========== 查询扩展器 ==========

class QueryExpander:
    """
    查询扩展器
    
    生成查询的多种表达方式以提高召回率
    """
    
    def __init__(self, max_expansions: int = 3):
        self.max_expansions = max_expansions
        self._llm_client = None
    
    async def expand(self, query: str) -> List[str]:
        """扩展查询"""
        expansions = [query]  # 原始查询
        
        # 尝试使用 LLM 扩展
        try:
            llm_expansions = await self._expand_with_llm(query)
            if llm_expansions:
                expansions.extend(llm_expansions)
                return expansions[:self.max_expansions + 1]
        except Exception as e:
            logger.debug("LLM query expansion failed: %s", e)
        
        # 降级为简单扩展
        simple_expansions = self._simple_expand(query)
        expansions.extend(simple_expansions)
        
        return expansions[:self.max_expansions + 1]
    
    async def _expand_with_llm(self, query: str) -> Optional[List[str]]:
        """使用 LLM 扩展查询"""
        try:
            from openai import AsyncOpenAI
            from common.config import get_config
            config = get_config()
            
            if not config.openai.api_key:
                return None
            
            if self._llm_client is None:
                self._llm_client = AsyncOpenAI(api_key=config.openai.api_key)
            
            prompt = f"""为以下查询生成 {self.max_expansions} 个语义相似但表达不同的变体查询，用于提高信息检索的召回率。

原始查询: {query}

请直接返回变体查询，每行一个，不要编号或其他格式："""
            
            response = await self._llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7
            )
            
            content = response.choices[0].message.content.strip()
            expansions = [line.strip() for line in content.split("\n") if line.strip()]
            
            return expansions[:self.max_expansions]
            
        except ImportError:
            return None
        except Exception as e:
            logger.debug("LLM expansion error: %s", e)
            return None
    
    def _simple_expand(self, query: str) -> List[str]:
        """简单查询扩展"""
        expansions = []
        
        # 添加问题形式
        if not query.endswith("?") and not query.endswith("？"):
            expansions.append(f"{query}?")
        
        # 添加关键词形式
        words = query.split()
        if len(words) > 3:
            # 取关键词
            keywords = [w for w in words if len(w) > 2]
            if keywords:
                expansions.append(" ".join(keywords[:5]))
        
        return expansions


# ========== 混合检索器 ==========

class HybridRetriever:
    """
    混合检索器
    
    结合向量检索和 BM25 检索
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_index: BM25Index,
        embedding_model: EmbeddingModel,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.embedding_model = embedding_model
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
    
    async def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievalResult]:
        """混合搜索"""
        # 获取更多结果用于合并
        fetch_k = top_k * 3
        
        # 1. 向量检索
        query_embedding = await self.embedding_model.embed(query)
        vector_results = await self.vector_store.search(
            query_embedding,
            top_k=fetch_k,
            filters=filters
        )
        
        # 2. BM25 检索
        bm25_results = self.bm25_index.search(
            query,
            top_k=fetch_k,
            filters=filters
        )
        
        # 3. 合并结果（RRF - Reciprocal Rank Fusion）
        combined = self._reciprocal_rank_fusion(
            vector_results,
            bm25_results,
            top_k
        )
        
        return combined
    
    def _reciprocal_rank_fusion(
        self,
        vector_results: List[RetrievalResult],
        bm25_results: List[RetrievalResult],
        top_k: int,
        k: int = 60
    ) -> List[RetrievalResult]:
        """Reciprocal Rank Fusion 合并"""
        scores: Dict[str, float] = defaultdict(float)
        results_map: Dict[str, RetrievalResult] = {}
        
        # 向量结果得分
        for rank, result in enumerate(vector_results, 1):
            chunk_id = result.chunk.chunk_id
            scores[chunk_id] += self.vector_weight * (1 / (k + rank))
            if chunk_id not in results_map:
                result.retrieval_method = RetrievalMethod.HYBRID
                results_map[chunk_id] = result
            results_map[chunk_id].vector_score = result.score
        
        # BM25 结果得分
        for rank, result in enumerate(bm25_results, 1):
            chunk_id = result.chunk.chunk_id
            scores[chunk_id] += self.bm25_weight * (1 / (k + rank))
            if chunk_id not in results_map:
                result.retrieval_method = RetrievalMethod.HYBRID
                results_map[chunk_id] = result
            results_map[chunk_id].bm25_score = result.bm25_score
            results_map[chunk_id].matched_terms = result.matched_terms
        
        # 排序
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        final_results = []
        for rank, (chunk_id, score) in enumerate(sorted_results, 1):
            result = results_map[chunk_id]
            result.score = score
            result.rank = rank
            result.explanation = f"RRF: Vector={result.vector_score:.3f}, BM25={result.bm25_score:.3f}"
            final_results.append(result)
        
        return final_results


# ========== RAG 引擎 ==========

class RAGEngine:
    """
    RAG 知识检索引擎
    
    生产级增强：
    - 监控追踪
    - 记忆系统集成
    - 混合检索
    - 查询扩展
    - 结果缓存
    - 健康检查

    实现完整的 RAG Pipeline
    """

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        vector_store: Optional[VectorStore] = None,
        reranker: Optional[Reranker] = None,
        text_splitter: Optional[TextSplitter] = None,
        memory_system: Optional[Any] = None
    ):
        self._config = config or RAGConfig()
        
        # 嵌入模型
        self.embedding_model = embedding_model or EmbeddingModel(
            model_name=self._config.embedding_model,
            dimension=self._config.embedding_dimension,
            batch_size=self._config.embedding_batch_size
        )
        
        # 向量存储
        self.vector_store = vector_store or VectorStore(
            persistence_path=self._config.persistence_path,
            enable_persistence=self._config.enable_persistence
        )
        
        # BM25 索引
        self.bm25_index = BM25Index()
        
        # 重排序器
        self.reranker = reranker or Reranker(
            use_cross_encoder=self._config.use_cross_encoder
        )
        
        # 文本切分器
        self.text_splitter = text_splitter or TextSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
            strategy=IndexStrategy(self._config.index_strategy)
        )
        
        # 混合检索器
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            embedding_model=self.embedding_model,
            vector_weight=self._config.vector_weight,
            bm25_weight=self._config.bm25_weight
        )
        
        # 查询扩展器
        self.query_expander = QueryExpander(
            max_expansions=self._config.max_expansion_queries
        )
        
        # 记忆系统
        if memory_system:
            self._memory = memory_system
        elif MEMORY_AVAILABLE and self._config.enable_monitoring:
            self._memory = get_memory_system()
        else:
            self._memory = None
        
        # 监控
        self._monitoring = get_monitoring() if MONITORING_AVAILABLE and self._config.enable_monitoring else None
        
        # 文档存储
        self._documents: Dict[str, Document] = {}
        
        # 回调函数
        self._query_rewriter: Optional[Callable] = None
        self._generator: Optional[Callable] = None
        
        # 缓存
        self._query_cache: Dict[str, RAGResponse] = {}
        self._cache_order: List[str] = []
        
        # 统计
        self._stats = {
            "total_queries": 0,
            "total_retrievals": 0,
            "total_generations": 0,
            "cache_hits": 0,
            "total_documents_indexed": 0,
            "total_chunks_indexed": 0,
            "total_query_time": 0.0,
            "total_index_time": 0.0
        }

        logger.info("RAG Engine initialized with config: %s", self._config)

    def set_query_rewriter(self, rewriter: Callable):
        """设置查询改写器"""
        self._query_rewriter = rewriter

    def set_generator(self, generator: Callable):
        """设置生成器"""
        self._generator = generator

    # ========== 索引操作 ==========

    async def index_document(
        self,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        doc_id: Optional[str] = None,
        doc_type: DocumentType = DocumentType.TEXT,
        source: str = "",
        tags: Optional[List[str]] = None
    ) -> str:
        """索引文档"""
        start_time = time.time()
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                "rag_index_document",
                {"content_length": len(content), "doc_type": doc_type.value}
            )

        try:
            # 创建文档
            document = Document(
                doc_id=doc_id or str(uuid.uuid4()),
                content=content,
                metadata=metadata or {},
                doc_type=doc_type,
                source=source,
                tags=tags or []
            )
            document.mark_indexing()
            
            # 检查重复
            for existing_doc in self._documents.values():
                if existing_doc.content_hash == document.content_hash:
                    logger.warning("Duplicate document detected: %s", existing_doc.doc_id)
                    return existing_doc.doc_id

            # 切分文档
            chunks = self.text_splitter.split(document)
            
            if not chunks:
                document.mark_failed("No chunks generated")
                return document.doc_id

            # 生成嵌入
            embeddings = await self.embedding_model.embed_batch(
                [c.content for c in chunks],
                show_progress=len(chunks) > 50
            )

            # 存储到向量库
            await self.vector_store.add_chunks(chunks, embeddings)
            
            # 添加到 BM25 索引
            self.bm25_index.add_chunks(chunks)
            
            # 更新文档状态
            document.mark_indexed(len(chunks))
            self._documents[document.doc_id] = document
            
            # 更新统计
            self._stats["total_documents_indexed"] += 1
            self._stats["total_chunks_indexed"] += len(chunks)
            self._stats["total_index_time"] += time.time() - start_time

            logger.info(
                "Indexed document %s: %d chunks in %.2fs",
                document.doc_id, len(chunks), time.time() - start_time
            )

            return document.doc_id
            
        except Exception as e:
            logger.error("Index document error: %s", e)
            raise
        
        finally:
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)

    async def index_documents(
        self,
        documents: List[Dict[str, Any]],
        batch_size: int = 10,
        show_progress: bool = True
    ) -> List[str]:
        """批量索引文档"""
        doc_ids = []
        total = len(documents)
        
        for i in range(0, total, batch_size):
            batch = documents[i:i + batch_size]
            
            for doc in batch:
                try:
                    doc_id = await self.index_document(
                        content=doc["content"],
                        metadata=doc.get("metadata"),
                        doc_id=doc.get("doc_id"),
                        doc_type=DocumentType(doc.get("doc_type", "text")),
                        source=doc.get("source", ""),
                        tags=doc.get("tags", [])
                    )
                    doc_ids.append(doc_id)
                except Exception as e:
                    logger.error("Failed to index document: %s", e)
                    doc_ids.append(None)
            
            if show_progress:
                logger.info("Indexed %d/%d documents", min(i + batch_size, total), total)
        
        return doc_ids

    async def delete_document(self, doc_id: str) -> bool:
        """删除文档"""
        if doc_id not in self._documents:
            return False
        
        await self.vector_store.delete_document(doc_id)
        self.bm25_index.delete_document(doc_id)
        self._documents.pop(doc_id, None)
        
        # 清除相关缓存
        self._clear_document_cache(doc_id)
        
        return True

    async def update_document(
        self,
        doc_id: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """更新文档"""
        old_doc = self._documents.get(doc_id)
        
        # 删除旧文档
        await self.delete_document(doc_id)
        
        # 索引新文档
        return await self.index_document(
            content=content,
            metadata=metadata or (old_doc.metadata if old_doc else {}),
            doc_id=doc_id,
            doc_type=old_doc.doc_type if old_doc else DocumentType.TEXT,
            source=old_doc.source if old_doc else "",
            tags=old_doc.tags if old_doc else []
        )

    def get_document(self, doc_id: str) -> Optional[Document]:
        """获取文档"""
        return self._documents.get(doc_id)

    def list_documents(
        self,
        status: Optional[DocumentStatus] = None,
        tags: Optional[List[str]] = None,
        limit: int = 100
    ) -> List[Document]:
        """列出文档"""
        docs = list(self._documents.values())
        
        if status:
            docs = [d for d in docs if d.status == status]
        
        if tags:
            docs = [d for d in docs if any(t in d.tags for t in tags)]
        
        docs.sort(key=lambda d: d.created_at, reverse=True)
        return docs[:limit]

    # ========== 检索操作 ==========

    async def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        rerank: Optional[bool] = None,
        use_hybrid: Optional[bool] = None,
        expand_query: Optional[bool] = None
    ) -> List[RetrievalResult]:
        """检索相关文档"""
        start_time = time.time()
        self._stats["total_retrievals"] += 1
        
        top_k = top_k or self._config.default_top_k
        rerank = rerank if rerank is not None else self._config.enable_rerank
        use_hybrid = use_hybrid if use_hybrid is not None else self._config.enable_hybrid_search
        expand_query = expand_query if expand_query is not None else self._config.enable_query_expansion
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                "rag_retrieve",
                {"query": query[:100], "top_k": top_k}
            )
        
        try:
            # 1. 查询改写
            rewritten_query = query
            if self._query_rewriter:
                try:
                    rewritten_query = await self._query_rewriter(query)
                except Exception as e:
                    logger.warning("Query rewriting failed: %s", e)
            
            # 2. 查询扩展
            queries = [rewritten_query]
            if expand_query:
                queries = await self.query_expander.expand(rewritten_query)
            
            # 3. 检索
            all_results: List[RetrievalResult] = []
            fetch_k = int(top_k * self._config.retrieval_top_k_multiplier) if rerank else top_k
            
            if use_hybrid:
                # 混合检索
                for q in queries:
                    results = await self.hybrid_retriever.search(q, top_k=fetch_k, filters=filters)
                    all_results.extend(results)
            else:
                # 纯向量检索
                for q in queries:
                    query_embedding = await self.embedding_model.embed(q)
                    results = await self.vector_store.search(
                        query_embedding,
                        top_k=fetch_k,
                        filters=filters,
                        threshold=self._config.similarity_threshold
                    )
                    all_results.extend(results)
            
            # 4. 去重
            seen_chunks = set()
            unique_results = []
            for result in all_results:
                if result.chunk.chunk_id not in seen_chunks:
                    seen_chunks.add(result.chunk.chunk_id)
                    unique_results.append(result)
            
            # 5. 重排序
            if rerank and unique_results:
                unique_results = await self.reranker.rerank(
                    query,
                    unique_results,
                    top_k,
                    use_mmr=len(queries) > 1
                )
            else:
                # 按分数排序
                unique_results.sort(key=lambda x: x.score, reverse=True)
                unique_results = unique_results[:top_k]
                for i, r in enumerate(unique_results):
                    r.rank = i + 1
            
            logger.debug(
                "Retrieved %d results in %.2fs (hybrid=%s, expand=%s)",
                len(unique_results), time.time() - start_time, use_hybrid, expand_query
            )

            return unique_results
            
        finally:
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)

    async def query(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[Dict[str, Any]] = None,
        generate: bool = True,
        use_cache: bool = True
    ) -> RAGResponse:
        """
        完整 RAG 查询

        包含：检索 + 上下文构建 + 生成
        """
        start_time = time.time()
        self._stats["total_queries"] += 1
        
        # 检查缓存
        cache_key = self._get_cache_key(query, top_k, filters)
        if use_cache and self._config.enable_cache and cache_key in self._query_cache:
            self._stats["cache_hits"] += 1
            cached = self._query_cache[cache_key]
            cached.cached = True
            return cached
        
        span = None
        if self._monitoring:
            span = self._monitoring.tracer.start_trace(
                "rag_query",
                {"query": query[:100], "generate": generate}
            )
        
        metrics: Dict[str, Any] = {}
        
        try:
            # 1. 检索
            retrieve_start = time.time()
            results = await self.retrieve(query, top_k, filters)
            metrics["retrieve_time"] = time.time() - retrieve_start
            metrics["sources_count"] = len(results)

            # 2. 构建上下文
            context = self._build_context(results, self._config.max_context_tokens)
            metrics["context_length"] = len(context)
            metrics["context_tokens"] = len(context.split())

            # 3. 生成答案
            answer = ""
            if generate and self._generator:
                self._stats["total_generations"] += 1
                generate_start = time.time()
                try:
                    answer = await self._generator(query, context)
                except Exception as e:
                    logger.error("Generation failed: %s", e)
                    answer = f"生成失败: {e}"
                metrics["generate_time"] = time.time() - generate_start
            elif not generate:
                answer = "[仅检索模式]"
            else:
                answer = self._simple_answer(query, results)

            metrics["total_time"] = time.time() - start_time
            self._stats["total_query_time"] += metrics["total_time"]
            
            # 创建响应
            response = RAGResponse(
                query=query,
                answer=answer,
                sources=results,
                context=context,
                metrics=metrics,
                original_query=query,
                cache_key=cache_key
            )
            
            # 缓存响应
            if self._config.enable_cache:
                self._update_cache(cache_key, response)
            
            # 保存到记忆
            if self._memory and generate:
                try:
                    await self._memory.add_to_working(
                        content={
                            "type": "rag_query",
                            "query": query,
                            "answer": answer[:500],
                            "sources_count": len(results)
                        },
                        importance=0.5
                    )
                except Exception as e:
                    logger.debug("Failed to save to memory: %s", e)

            return response
            
        except Exception as e:
            logger.error("RAG query error: %s", e)
            return RAGResponse(
                query=query,
                answer=f"查询失败: {e}",
                sources=[],
                context="",
                metrics={"total_time": time.time() - start_time, "error": str(e)},
                success=False,
                error=str(e)
            )
        
        finally:
            if self._monitoring and span:
                self._monitoring.tracer.finish_span(span)

    def _build_context(
        self,
        results: List[RetrievalResult],
        max_tokens: int = 4000
    ) -> str:
        """构建上下文"""
        context_parts = []
        total_tokens = 0

        for i, result in enumerate(results):
            source_info = f"[来源 {i + 1}]"
            if result.chunk.metadata.get("source"):
                source_info += f" ({result.chunk.metadata['source']})"
            
            chunk_text = f"{source_info}\n{result.chunk.content}"
            chunk_tokens = len(chunk_text.split())
            
            if total_tokens + chunk_tokens > max_tokens:
                # 截断
                remaining_tokens = max_tokens - total_tokens
                if remaining_tokens > 50:
                    words = chunk_text.split()[:remaining_tokens]
                    context_parts.append(" ".join(words) + "...")
                break
            
            context_parts.append(chunk_text)
            total_tokens += chunk_tokens

        return "\n\n".join(context_parts)

    def _simple_answer(self, _query: str, results: List[RetrievalResult]) -> str:
        """简单答案生成（无 LLM）"""
        # 注: _query 保留用于未来基于查询的答案定制
        if not results:
            return "未找到相关信息。"
        
        answer = f"根据检索到的 {len(results)} 条相关信息：\n\n"
        for i, result in enumerate(results[:3]):
            answer += f"**[{i+1}]** {result.chunk.content[:200]}...\n\n"
        
        return answer

    def _get_cache_key(
        self,
        query: str,
        top_k: Optional[int],
        filters: Optional[Dict[str, Any]]
    ) -> str:
        """生成缓存键"""
        key_parts = [query, str(top_k)]
        if filters:
            key_parts.append(json.dumps(filters, sort_keys=True))
        return hashlib.md5("|".join(key_parts).encode()).hexdigest()

    def _update_cache(self, key: str, response: RAGResponse):
        """更新缓存"""
        if key in self._query_cache:
            self._cache_order.remove(key)
        elif len(self._query_cache) >= self._config.cache_max_size:
            oldest_key = self._cache_order.pop(0)
            self._query_cache.pop(oldest_key, None)
        
        self._query_cache[key] = response
        self._cache_order.append(key)

    def _clear_document_cache(self, _doc_id: str):
        """清除与文档相关的缓存"""
        # 注: _doc_id 保留用于未来实现精细的缓存清除
        # 简单实现：清除所有缓存
        # 生产环境可以维护更精细的映射
        self._query_cache.clear()
        self._cache_order.clear()

    def clear_cache(self):
        """清除所有缓存"""
        self._query_cache.clear()
        self._cache_order.clear()
        self.embedding_model.clear_cache()

    # ========== 统计和健康检查 ==========

    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            **self._stats,
            "documents": len(self._documents),
            "chunks": self.vector_store.count,
            "embedding_model": self.embedding_model.model_name,
            "embedding_dimension": self.embedding_model.dimension,
            "embedding_stats": self.embedding_model.get_stats(),
            "vector_store_stats": self.vector_store.get_stats(),
            "cache_size": len(self._query_cache),
            "avg_query_time": self._stats["total_query_time"] / max(1, self._stats["total_queries"]),
            "cache_hit_rate": self._stats["cache_hits"] / max(1, self._stats["total_queries"])
        }

    def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        issues = []
        
        if self.vector_store.count == 0:
            issues.append("No documents indexed")
        
        if self._stats["total_queries"] > 100 and self._stats["cache_hits"] / self._stats["total_queries"] < 0.1:
            issues.append("Low cache hit rate")
        
        embedding_stats = self.embedding_model.get_stats()
        if embedding_stats["api_errors"] > embedding_stats["api_calls"] * 0.1:
            issues.append("High embedding API error rate")
        
        return {
            "healthy": len(issues) == 0,
            "status": "healthy" if len(issues) == 0 else "degraded",
            "issues": issues,
            "documents": len(self._documents),
            "chunks": self.vector_store.count,
            "cache_size": len(self._query_cache),
            "memory_enabled": self._memory is not None,
            "monitoring_enabled": self._monitoring is not None
        }


# ========== 全局实例 ==========

_rag_engine: Optional[RAGEngine] = None


def get_rag_engine() -> RAGEngine:
    """获取 RAG 引擎实例"""
    global _rag_engine  # pylint: disable=global-statement
    if _rag_engine is None:
        _rag_engine = RAGEngine()
    return _rag_engine


def init_rag_engine(
    config: Optional[RAGConfig] = None,
    memory_system: Optional[Any] = None,
    **kwargs
) -> RAGEngine:
    """
    初始化 RAG 引擎
    
    Args:
        config: RAG 配置
        memory_system: 记忆系统
        **kwargs: 其他参数
    
    Returns:
        RAG 引擎实例
    """
    global _rag_engine  # pylint: disable=global-statement
    _rag_engine = RAGEngine(
        config=config,
        memory_system=memory_system,
        **kwargs
    )
    return _rag_engine


# ========== 便捷函数 ==========

async def index_document(
    content: str,
    metadata: Optional[Dict[str, Any]] = None,
    doc_id: Optional[str] = None,
    doc_type: DocumentType = DocumentType.TEXT,
    source: str = "",
    tags: Optional[List[str]] = None
) -> str:
    """索引文档"""
    return await get_rag_engine().index_document(
        content=content,
        metadata=metadata,
        doc_id=doc_id,
        doc_type=doc_type,
        source=source,
        tags=tags
    )


async def index_documents(
    documents: List[Dict[str, Any]],
    batch_size: int = 10
) -> List[str]:
    """批量索引文档"""
    return await get_rag_engine().index_documents(documents, batch_size=batch_size)


async def rag_query(
    query: str,
    top_k: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
    generate: bool = True,
    use_cache: bool = True
) -> RAGResponse:
    """RAG 查询"""
    return await get_rag_engine().query(
        query=query,
        top_k=top_k,
        filters=filters,
        generate=generate,
        use_cache=use_cache
    )


async def rag_retrieve(
    query: str,
    top_k: Optional[int] = None,
    filters: Optional[Dict[str, Any]] = None,
    rerank: Optional[bool] = None,
    use_hybrid: Optional[bool] = None
) -> List[RetrievalResult]:
    """检索"""
    return await get_rag_engine().retrieve(
        query=query,
        top_k=top_k,
        filters=filters,
        rerank=rerank,
        use_hybrid=use_hybrid
    )


async def delete_document(doc_id: str) -> bool:
    """删除文档"""
    return await get_rag_engine().delete_document(doc_id)


def get_document(doc_id: str) -> Optional[Document]:
    """获取文档"""
    return get_rag_engine().get_document(doc_id)


def list_documents(
    status: Optional[DocumentStatus] = None,
    tags: Optional[List[str]] = None,
    limit: int = 100
) -> List[Document]:
    """列出文档"""
    return get_rag_engine().list_documents(status=status, tags=tags, limit=limit)


def get_rag_stats() -> Dict[str, Any]:
    """获取 RAG 统计"""
    return get_rag_engine().get_stats()


def rag_health_check() -> Dict[str, Any]:
    """RAG 健康检查"""
    return get_rag_engine().health_check()


def clear_rag_cache():
    """清除 RAG 缓存"""
    get_rag_engine().clear_cache()
