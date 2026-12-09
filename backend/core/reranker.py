import os
from dataclasses import dataclass
from typing import Optional

import backend.core.torch_compat  # noqa: F401  # 须在 CrossEncoder / from_pretrained 之前

import torch
from sentence_transformers import CrossEncoder

from backend.config import get_settings
from backend.core.logger import get_logger

logger = get_logger(__name__)
backend_path = os.path.dirname(os.path.dirname(__file__))
RERANK_MAX_INPUT_CHARS = 512   # 截断过长文档，防止超出 CrossEncoder max_length=512


@dataclass
class RankedDocument:
    """精排后的单个文档结果"""
    content:        str    # 文档文本
    score:          float  # BGE-Reranker 输出的相关性概率 [0, 1]
    original_index: int    # 在原始召回列表中的位置（0 起）
    metadata:       dict   # 来源元数据（source_name / chunk_type / course_id 等）


class BGEReranker:
    """
    BGE-Reranker-v2-m3 精排服务（单例）。

    对 Hybrid 召回的候选文档做 CrossEncoder 精排，
    直接返回 [0, 1] 置信度，无需额外归一化。

    用法：
        reranker = BGEReranker.get_instance()
        docs, confidence = reranker.rerank_with_confidence(
            query="什么是 Spring IOC？",
            documents=candidates,
            top_k=3,
        )
    """

    _instance: Optional["BGEReranker"] = None

    def __init__(self):
        settings = get_settings()
        model_path = os.path.normpath(
            os.path.join(backend_path, settings.reranker_model_path))
        use_local = (
            os.path.exists(model_path)
            and os.path.isdir(model_path)
            and any(f.endswith((".bin", ".safetensors", ".json")) for f in os.listdir(model_path))
        )
        model_id = model_path if use_local else "BAAI/bge-reranker-v2-m3"
        device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("reranker.loading", model_id=model_id, device=device)
        # automodel_args：sentence-transformers 3.x 传给 from_pretrained；
        # 显式关闭 low_cpu_mem_usage，避免 predict() 内 model.to(device) 撞 meta 张量
        self._model = CrossEncoder(
            model_id,
            device=device,
            max_length=512,
            automodel_args={"low_cpu_mem_usage": False},
        )
        logger.info("reranker.loaded", model_id=model_id)
    @classmethod
    def get_instance(cls) -> "BGEReranker":
        """获取单例，首次调用时加载模型"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def rerank_with_confidence(
            self,
            query: str,
            documents: list[dict],
            top_k: int = 3,
    ) -> tuple[list[RankedDocument], float]:
        """
        精排并返回置信度。

        精排核心步骤（CrossEncoder 交叉编码，区别于 Hybrid 双塔粗排）：
          ① 构造 (query, document) 输入对
          ② CrossEncoder 逐对打分，输出 [0, 1] 相关性概率
          ③ 按 score 降序排列，封装 RankedDocument
          ④ 截取 Top-K，Top-1 score 作为 confidence 供下游路由

        Args:
            query:     用户 Query
            documents: 候选文档列表，每项含 "content" 字段
            top_k:     返回文档数量

        Returns:
            (ranked_docs, confidence)
            ranked_docs:  按相关性降序排列的 RankedDocument，长度 <= top_k
            confidence:   Top-1 文档的 BGE 相关性概率 [0, 1]，
                          ≥ 0.75 → 高置信度，直接走 LLM 生成；
                          < 0.75 → 低置信度，触发 Web 兜底
        """
        if not documents:
            return [], 0.0

        # TODO ① 构造 (query, document) 输入对
        # CrossEncoder 将 Query 与 Doc 联合编码（非双塔各自编码再算相似度），
        # 能捕捉细粒度语义匹配；文档超 512 字符截断，对齐 max_length=512
        pairs = [
            (query, (doc.get("content") or "")[:RERANK_MAX_INPUT_CHARS])
            for doc in documents
        ]

        # TODO ② CrossEncoder 逐对打分
        # predict() 经 sigmoid 激活，直接输出 [0, 1] 相关性概率，无需额外归一化
        scores: list[float] = self._model.predict(pairs).tolist()

        # TODO ③ 按 score 降序排列，封装 RankedDocument（保留原始索引与 metadata 供溯源）
        ranked = sorted(
            [
                RankedDocument(
                    content=documents[i].get("content", ""),
                    score=scores[i],
                    original_index=i,
                    metadata=documents[i].get("metadata", {}),
                )
                for i in range(len(documents))
            ],
            key=lambda x: x.score,
            reverse=True,
        )

        # TODO ④ 截取 Top-K，Top-1 score 作为 confidence
        top_results = ranked[:top_k]
        confidence = top_results[0].score if top_results else 0.0

        logger.info(
            "reranker.done",
            candidates=len(documents),
            top_k=top_k,
            confidence=round(confidence, 4),
        )

        return top_results, confidence


def retrieve(
    query: str,
    tenant_id: str,
    course_id: Optional[str] = None,
    recall_top_k: int = 10,
    rerank_top_k: int = 3,
) -> tuple[list[RankedDocument], float]:
    """
    Hybrid 召回 → BGE 精排一体化 Pipeline。

    完整检索链路（粗排 + 精排）：
      Step 1  向量化   — BGE-M3 编码 Query → (dense, sparse)
      Step 2  粗召回   — Milvus Hybrid 两路检索 + WeightedRanker 融合 → Top-N 候选
      Step 3  精排     — BGE-Reranker CrossEncoder 重打分 → Top-K + confidence

    粗排（Step 2）快而广，得分非概率；精排（Step 3）慢而准，输出 [0,1] 置信度。

    调用方只需传 Query 文本和租户/课程参数，向量化在内部完成。

    Args:
        query:        用户 Query 文本
        tenant_id:    租户 ID（Milvus 过滤条件）
        course_id:    课程 ID（可选，进一步缩小检索范围）
        recall_top_k: Hybrid 召回数量（默认 10，送给精排）
        rerank_top_k: 精排后返回数量（默认 3，送给 LLM）

    Returns:
        (ranked_docs, confidence)
        ranked_docs:  精排后 Top-rerank_top_k 文档
        confidence:   Top-1 文档的 BGE 置信度 [0, 1]
    """
    from backend.core.knowledge_base import BGEMEmbedder, KnowledgeBaseClient  # 延迟导入，避免循环依赖

    # TODO ── Step 1：向量化（Pipeline 内部完成，调用方无需感知）──────────
    embedder = BGEMEmbedder.get_instance() # 以单例的方式，示例化向量模型
    dense_vec, sparse_vec = embedder.encode_query(query) # 将query,转换成稠密和稀疏两种向量

    # TODO ── Step 2：Hybrid 粗召回 ───────────────────────────────────────
    # TODO Dense(语义) + Sparse(关键词) 两路并行 → WeightedRanker(0.7, 0.3) 融合
    kb = KnowledgeBaseClient()
    filters = kb._build_filter(tenant_id, course_id) # 根据用户的ID,课程ID ,过滤MILVUSS
    candidates = kb._hybrid_search(
        query_embedding=dense_vec,
        query_sparse=sparse_vec,
        top_k=recall_top_k,
        filters=filters,
    )

    if not candidates:
        logger.info("retrieve.empty", query_preview=query[:50])
        return [], 0.0

    # TODO ── Step 3：精排 ────────────────────────────────────────────────
    # Hybrid 粗排的 score 仅作排序参考；此处 CrossEncoder 对 (query, doc) 重新打分
    reranker = BGEReranker.get_instance()
    return reranker.rerank_with_confidence(query, candidates, top_k=rerank_top_k)
