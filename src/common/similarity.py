"""
相似度计算工具
"""

import math
import logging
from typing import List, Union

# 尝试导入 numpy
try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

logger = logging.getLogger(__name__)

class SimilarityCalculator:
    """
    相似度计算工具类
    
    提供多种相似度计算方法，自动选择最优实现（Numpy/Pure Python）
    """
    
    @staticmethod
    def calculate_score_with_penalty(
        similarity: float,
        penalty_factor: float = 0.0,
        min_score: float = 0.0
    ) -> float:
        """
        计算带惩罚的相似度分数
        
        Args:
            similarity: 原始相似度 (0.0 - 1.0)
            penalty_factor: 惩罚因子 (0.0 - 1.0)，值越大惩罚越重
            min_score: 最低分数限制
            
        Returns:
            调整后的分数
        """
        if penalty_factor <= 0:
            return max(min_score, similarity)
            
        # 简单线性惩罚：score = similarity * (1 - penalty)
        # 或者指数惩罚：score = similarity * exp(-penalty)
        
        # 这里使用一种混合策略：
        # 如果相似度很高，受惩罚影响较小；相似度低，受惩罚影响较大
        
        adjusted_score = similarity * (1.0 - penalty_factor)
        return max(min_score, min(1.0, adjusted_score))

    @staticmethod
    def cosine_similarity(
        a: Union[List[float], "np.ndarray"], 
        b: Union[List[float], "np.ndarray"],
        penalty: float = 0.0
    ) -> float:
        """
        计算余弦相似度
        
        Args:
            a: 向量 A
            b: 向量 B
            penalty: 惩罚因子 (0.0 - 1.0)
            
        Returns:
            相似度 (0.0 - 1.0)
        """
        if a is None or b is None:
            return 0.0
            
        score = 0.0
        try:
            if NUMPY_AVAILABLE:
                score = SimilarityCalculator._cosine_similarity_numpy(a, b)
            else:
                score = SimilarityCalculator._cosine_similarity_pure(a, b)
        except Exception as e:
            logger.error("Error calculating cosine similarity: %s", e)
            return 0.0
            
        if penalty > 0:
            return SimilarityCalculator.calculate_score_with_penalty(score, penalty)
        return score


    @staticmethod
    def _cosine_similarity_numpy(a, b) -> float:
        """Numpy 实现的余弦相似度"""
        # 转换为 array (如果还不是)
        if not isinstance(a, np.ndarray):
            a = np.array(a, dtype=np.float32)
        if not isinstance(b, np.ndarray):
            b = np.array(b, dtype=np.float32)
            
        if a.shape != b.shape:
            logger.warning("Vector shape mismatch in similarity calculation: %s vs %s", a.shape, b.shape)
            # 尝试修正形状 (例如 (N,) vs (1, N))
            a = a.flatten()
            b = b.flatten()
            if a.shape != b.shape:
                # 截断或补零（这里选择返回 0.0 以保持严格性）
                return 0.0
        
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
            
        dot_product = np.dot(a, b)
        return float(dot_product / (norm_a * norm_b))

    @staticmethod
    def _cosine_similarity_pure(a: List[float], b: List[float]) -> float:
        """纯 Python 实现的余弦相似度"""
        if len(a) != len(b):
            logger.warning("Vector length mismatch: %d vs %d", len(a), len(b))
            return 0.0
            
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)

    @staticmethod
    def jaccard_similarity(set_a: set, set_b: set) -> float:
        """
        计算 Jaccard 相似度
        
        Args:
            set_a: 集合 A
            set_b: 集合 B
            
        Returns:
            相似度 (0.0 - 1.0)
        """
        if not set_a or not set_b:
            return 0.0
            
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        
        if union == 0:
            return 0.0
            
        return intersection / union

    @staticmethod
    def batch_cosine_similarity(
        vectors: Union[List[List[float]], "np.ndarray"],
        query_vector: Union[List[float], "np.ndarray"]
    ) -> Union[List[float], "np.ndarray"]:
        """
        批量计算余弦相似度
        
        Args:
            vectors: 向量列表或矩阵 (N, D)
            query_vector: 查询向量 (D,)
            
        Returns:
            相似度列表或数组 (N,)
        """
        if not vectors or query_vector is None:
            return []
            
        try:
            if NUMPY_AVAILABLE:
                return SimilarityCalculator._batch_cosine_similarity_numpy(vectors, query_vector)
            else:
                return SimilarityCalculator._batch_cosine_similarity_pure(vectors, query_vector)
        except Exception as e:
            logger.error("Error calculating batch cosine similarity: %s", e)
            return [0.0] * len(vectors)

    @staticmethod
    def _batch_cosine_similarity_numpy(vectors, query_vector) -> "np.ndarray":
        """Numpy 实现的批量余弦相似度"""
        # 转换为 array
        if not isinstance(vectors, np.ndarray):
            vectors = np.array(vectors, dtype=np.float32)
        if not isinstance(query_vector, np.ndarray):
            query_vector = np.array(query_vector, dtype=np.float32)
            
        # 维度检查
        if len(vectors.shape) != 2:
            logger.warning("Vectors must be 2D array, got %s", vectors.shape)
            return np.zeros(len(vectors), dtype=np.float32)
            
        if vectors.shape[1] != query_vector.shape[0]:
            logger.warning("Dimension mismatch: vectors %s, query %s", vectors.shape, query_vector.shape)
            return np.zeros(len(vectors), dtype=np.float32)
            
        # 计算范数
        norm_vectors = np.linalg.norm(vectors, axis=1)
        norm_query = np.linalg.norm(query_vector)
        
        # 避免除零
        valid_indices = (norm_vectors > 0) & (norm_query > 0)
        
        scores = np.zeros(len(vectors), dtype=np.float32)
        
        if np.any(valid_indices):
            dot_products = np.dot(vectors[valid_indices], query_vector)
            scores[valid_indices] = dot_products / (norm_vectors[valid_indices] * norm_query)
            
        return scores

    @staticmethod
    def _batch_cosine_similarity_pure(vectors: List[List[float]], query_vector: List[float]) -> List[float]:
        """纯 Python 实现的批量余弦相似度"""
        scores = []
        norm_query = math.sqrt(sum(x * x for x in query_vector))
        
        if norm_query == 0:
            return [0.0] * len(vectors)
            
        for vec in vectors:
            if len(vec) != len(query_vector):
                scores.append(0.0)
                continue
                
            dot_product = sum(x * y for x, y in zip(vec, query_vector))
            norm_vec = math.sqrt(sum(x * x for x in vec))
            
            if norm_vec == 0:
                scores.append(0.0)
            else:
                scores.append(dot_product / (norm_vec * norm_query))
                
        return scores

    @staticmethod
    def euclidean_distance(
        a: Union[List[float], "np.ndarray"], 
        b: Union[List[float], "np.ndarray"],
        penalty: float = 0.0
    ) -> float:
        """
        计算欧几里得距离
        
        Args:
            a: 向量 A
            b: 向量 B
            penalty: 惩罚因子 (0.0 - 1.0)
            
        Returns:
            欧几里得距离 (float >= 0)
        """
        if a is None or b is None:
            return float('inf')

        dist = float('inf')
        try:
            if NUMPY_AVAILABLE:
                # Numpy 实现
                if not isinstance(a, np.ndarray):
                    a = np.array(a, dtype=np.float32)
                if not isinstance(b, np.ndarray):
                    b = np.array(b, dtype=np.float32)
                
                # 检查形状
                if a.shape != b.shape:
                    logger.warning("Vector shape mismatch in euclidean distance: %s vs %s", a.shape, b.shape)
                    # 尝试 flatten
                    a = a.flatten()
                    b = b.flatten()
                    if a.shape != b.shape:
                        return float('inf')
                        
                dist = float(np.linalg.norm(a - b))
            else:
                # Pure Python 实现
                if len(a) != len(b):
                    logger.warning("Vector length mismatch in euclidean distance: %d vs %d", len(a), len(b))
                    return float('inf')
                dist = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
        except Exception as e:
            logger.error("Error calculating euclidean distance: %s", e)
            return float('inf')
            
        if penalty > 0 and dist != float('inf'):
            # 距离越大越不相似，惩罚意味着距离增加
            return dist * (1.0 + penalty)
        return dist

