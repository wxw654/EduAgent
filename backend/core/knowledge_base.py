"""
知识库核心模块：BGE-M3 嵌入 + Milvus Hybrid 检索。

职责概览
--------
1. BGEMEmbedder
   - 本地加载 BGE-M3，一次推理同时产出 dense（语义）与 sparse（词法）向量
   - 单例模式，避免重复加载大模型占用显存/内存

2. DocumentChunk / generate_chunk_id
   - 定义写入 Milvus 的文档块数据结构
   - 用内容+位置生成稳定 MD5，支持幂等重建（同一 chunk 多次 upsert 不产生重复主键）

3. KnowledgeBaseClient
   - 连接 Milvus，对 knowledge_domain Collection 做 upsert / 删除 / Hybrid 检索
   - 单 Collection + tenant_id（及可选 course_id）过滤实现多租户隔离

依赖兼容补丁（模块加载时执行）
------------------------------
见 backend.core.torch_compat：关闭 accelerate meta device、
dtype 参数别名、强制 low_cpu_mem_usage=False，避免
"Cannot copy out of meta tensor"。
"""

import hashlib
import os
import time
from dataclasses import dataclass, field
from typing import Optional

import backend.core.torch_compat  # noqa: F401  # 须在 FlagEmbedding / from_pretrained 之前

import torch
from FlagEmbedding import BGEM3FlagModel
from pymilvus import AnnSearchRequest, MilvusClient, WeightedRanker

from backend.config import get_settings
from backend.core.logger import get_logger

logger = get_logger(__name__)

# backend/ 根目录，用于拼接配置中的相对模型路径（如 models/bge-m3）
BACKEND_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Milvus Collection 名；建库脚本 scripts/build_knowledge_base.py 需与此保持一致
COLLECTION_NAME = "knowledge_domain"


class BGEMEmbedder:
    """
    BGE-M3 本地嵌入模型单例。

    为何用单例
    ----------
    BGE-M3 体积大、加载慢，进程内只需一份。首次 get_instance() 时从磁盘加载，
    之后 encode / encode_query 复用同一 self._model。

    输出说明
    --------
    - dense：1024 维浮点向量，刻画语义相似度（「意思相近」）
    - sparse：{token_id: weight} 稀疏字典，刻画词法匹配（「关键词命中」）
    下游 KnowledgeBaseClient._hybrid_search 会两路并行召回再加权融合。
    """

    _instance: Optional["BGEMEmbedder"] = None

    def __init__(self, model_path: str):
        """
        加载本地 BGE-M3 权重。

        Args:
            model_path: 模型目录绝对路径（含 config.json、pytorch_model 等）
        """
        logger.info("bge_m3.loading", model_path=model_path)
        # fp16 仅在 CUDA 上启用；MPS 上 BGE-M3 attention 会触发 LLVM ERROR
        _use_fp16 = torch.cuda.is_available()
        self._model = BGEM3FlagModel(
            model_name_or_path=model_path,
            use_fp16=_use_fp16,
        )
        logger.info("bge_m3.loaded", use_fp16=_use_fp16)

    @classmethod
    def get_instance(cls) -> "BGEMEmbedder":
        """
        获取全局单例。

        模型路径来自 settings.bge_m3_model_path（相对 backend/），
        经 normpath 规范化后再加载，避免 Windows/Unix 路径分隔符问题。
        """
        # todo 单例实例化向量模型，首先判断全局变量（_instrance）里面有没有向量模型
        if cls._instance is None:# todo 如果没有，那示例化这个模型
            # todo 1.获取模型的路径
            model_path = os.path.normpath(
                os.path.join(BACKEND_PATH, get_settings().bge_m3_model_path)
            )
            # todo 2.实例化向量模型
            cls._instance = BGEMEmbedder(model_path)
        return cls._instance

    def encode(
        self,
        texts: list[str],
        batch_size: int = 12,
    ) -> tuple[list[list[float]], list[dict]]:
        """
        批量编码文本，同时返回 dense 与 sparse 向量。

        Args:
            texts: 待编码文本列表（入库时通常是 chunk 正文列表）
            batch_size: 推理批大小；显存不足时可调小，默认 12

        Returns:
            (dense_vecs, sparse_vecs)
            - dense_vecs: list[list[float]]，每条文对应一条 1024 维向量
            - sparse_vecs: list[dict]，每条为 {token_id: float_weight}
              权重已转为 Python float，便于 msgpack / Milvus 序列化
              （原始 lexical_weights 可能是 numpy.float16，msgpack 不支持）
        """
        output = self._model.encode(
            texts,
            batch_size=batch_size,
            max_length=8192,           # BGE-M3 支持长上下文；超长文本内部截断
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,  # 本项目不用 ColBERT 多向量，关闭以省算力
        )
        dense_vecs = output["dense_vecs"].tolist()
        # numpy.float16 → Python float：msgpack 不支持 numpy.float16
        sparse_vecs = [
            {int(k): float(v) for k, v in d.items()}
            for d in output["lexical_weights"]
        ]
        return dense_vecs, sparse_vecs

    def encode_query(self, text: str) -> tuple[list[float], dict]:
        """
        编码单条用户查询，供 Hybrid 检索使用。

        内部复用 encode([text])，仅解包为单条结果，避免调用方自己处理 list。

        Returns:
            (dense_vec, sparse_vec)：与 encode 单条元素类型相同
        """
        dense_list, sparse_list = self.encode([text], batch_size=1)
        return dense_list[0], sparse_list[0]


@dataclass
class DocumentChunk:
    """
    准备写入 Milvus 的单个文档块；字段名与 Collection Schema 一一对应。

    字段说明
    --------
    id:               主键，通常由 generate_chunk_id 生成
    content:          chunk 正文（入库时可能再截断到 4096，见 upsert_chunks）
    embedding:        dense 向量（1024 维）
    sparse_embedding: sparse 向量 {token_id: weight}
    course_id:        所属课程 UUID，用于按课过滤
    document_id:      所属文档 UUID，用于整文档删除/重建
    source_name:      来源路径展示，如 "讲义 > 第一章 > 第二节"
    chunk_type:       块类型，当前多为 "text"
    chunk_index:      文档内顺序下标，从 0 起
    version:          文档/知识库版本号，便于灰度或回滚标识
    tenant_id:        租户隔离键，默认 tenant_default
    updated_at:       Unix 时间戳，默认写入时 now
    """

    id: str
    content: str
    embedding: list[float]
    sparse_embedding: dict
    course_id: str
    document_id: str
    source_name: str
    chunk_type: str
    chunk_index: int
    version: str
    tenant_id: str = "tenant_default"
    updated_at: int = field(default_factory=lambda: int(time.time()))


def generate_chunk_id(content: str, document_id: str, chunk_index: int) -> str:
    """
    生成 chunk 全局唯一 ID。

    设计意图
    --------
    raw = document_id + chunk_index + content 前 50 字，再 MD5。
    - 内容与位置不变 → ID 不变 → upsert 幂等，重建知识库不会堆重复行
    - 内容变更 → ID 变 → 旧行需靠 delete_document_chunks 先清再插，避免脏数据残留

    注意：仅用 content 前 50 字做哈希输入，极端情况下前缀相同、后缀不同可能碰撞；
    实务上配合 document_id + chunk_index 已足够区分。
    """
    raw = f"{document_id}_{chunk_index}_{content[:50]}"
    return hashlib.md5(raw.encode()).hexdigest()


class KnowledgeBaseClient:
    """
    Milvus 知识库客户端。

    架构约定
    --------
    - 全站共用一个 Collection（COLLECTION_NAME），用 tenant_id 做行级隔离
    - 可选 course_id 进一步收窄检索范围
    - 类级共享 _client / _loaded：多次实例化不重复建连、不重复 load_collection

    类常量
    ------
    ANN_EF:       HNSW 搜索时的 ef（动态候选集大小），越大越准越慢
    VECTOR_TOP_K: 默认每路召回条数（Hybrid 融合后同样取该量级）
    """

    _client: Optional[MilvusClient] = None
    _loaded: bool = False

    ANN_EF = 64
    VECTOR_TOP_K = 10

    def __init__(self):
        """
        懒连接 Milvus，并尝试 load_collection。

        load 失败时静默跳过（例如 Collection 尚未创建）：允许进程先启动，
        等建库完成后再检索；真正检索失败由 _hybrid_search 捕获并降级。
        """
        if KnowledgeBaseClient._client is None:
            settings = get_settings()
            uri = f"http://{settings.milvus_host}:{settings.milvus_port}"
            KnowledgeBaseClient._client = MilvusClient(uri=uri)
            logger.info("milvus.connected", uri=uri)

        if not KnowledgeBaseClient._loaded:
            try:
                KnowledgeBaseClient._client.load_collection(COLLECTION_NAME)
            except Exception:
                # Collection 不存在或未就绪时忽略，避免阻断应用启动
                pass
            KnowledgeBaseClient._loaded = True
    # TODO 批量写入文档块：主键已存在则更新，否则插入。
    def upsert_chunks(self, chunks: list[DocumentChunk]) -> int:
        """
        批量写入文档块：主键已存在则更新，否则插入。

        content 截断到 4096 字符，与 Schema / 字段长度上限对齐，防止超长写入失败。
        调用方应保证 embedding / sparse_embedding 已由 BGEMEmbedder 填好。

        Returns:
            实际写入条数；空列表时返回 0 且不访问 Milvus。
        """
        if not chunks:
            return 0

        data = [
            {
                "id": c.id,
                "embedding": c.embedding,
                "sparse_embedding": c.sparse_embedding,
                "content": c.content[:4096],
                "chunk_index": c.chunk_index,
                "document_id": c.document_id,
                "course_id": c.course_id,
                "tenant_id": c.tenant_id,
                "source_name": c.source_name,
                "chunk_type": c.chunk_type,
                "version": c.version,
                "updated_at": c.updated_at,
            }
            for c in chunks
        ]
        # TODO Milvus批量插入数据
        self._client.upsert(collection_name=COLLECTION_NAME, data=data)
        logger.info("knowledge_base.chunks_upserted", count=len(chunks))
        return len(chunks)
    # TODO 删除指定文档下的全部 chunk。
    def delete_document_chunks(self, document_id: str) -> None:
        """
        删除指定文档下的全部 chunk。

        典型用法：文档更新时「先删后插」，避免旧 chunk 与新 chunk 混存。
        filter 中对双引号转义，降低 ID 注入风险（与 _build_filter 同策略）。
        """
        safe_id = document_id.replace('"', '\\"')
        self._client.delete(
            collection_name=COLLECTION_NAME,
            filter=f'document_id == "{safe_id}"',
        )
        logger.info("knowledge_base.document_deleted", document_id=document_id)

    @staticmethod
    def generate_chunk_id(content: str, document_id: str, chunk_index: int) -> str:
        """实例方法风格的包装，内部转调模块级 generate_chunk_id。"""
        return generate_chunk_id(content, document_id, chunk_index)
    # TODO 检索流程
    def _hybrid_search(
        self,
        query_embedding: list[float],
        query_sparse: dict,
        top_k: int,
        filters: Optional[str] = None,
    ) -> list[dict]:
        """
        对 knowledge_domain 做 Hybrid 检索（Dense + Sparse → WeightedRanker 融合）。

        检索流程：
          用户问题 → BGEMEmbedder.encode_query() → (dense, sparse)
                 → 本方法两路并行召回 → WeightedRanker 融合 → 候选列表 → Reranker 精排

        功能点：
          1. Dense 路：用 BGE-M3 1024 维语义向量做 COSINE 近似最近邻检索，
             擅长「意思相近但用词不同」的语义匹配（如「IOC」↔「控制反转」）
          2. Sparse 路：用 BGE-M3 lexical_weights 稀疏向量做 IP（内积）检索，
             擅长专有名词、术语、数字等关键词精确命中（如「双塔召回」「Qwen VL」）
          3. 两路各自召回 top_k 条，由 Milvus 在服务端并行执行，降低延迟
          4. WeightedRanker(0.7, 0.3) 加权融合：Dense 权重 0.7，Sparse 权重 0.3
          5. filters 可选：Milvus bool 表达式，如 tenant_id / course_id 过滤
          6. 结果统一格式化为 {content, score, metadata}，供上层 Reranker 精排

        调用示例：
            embedder = BGEMEmbedder.get_instance()
            dense, sparse = embedder.encode_query("双塔召回怎么做？")
            filters = self._build_filter(tenant_id="tenant_default", course_id="xxx")
            hits = self._hybrid_search(dense, sparse, top_k=10, filters=filters)

        Args:
            query_embedding: 查询 Dense 向量（1024 维，来自 BGEMEmbedder.encode_query）
            query_sparse:    查询 Sparse 向量（{token_id: weight}，来自 encode_query）
            top_k:           每路召回数量，融合后同样取 top_k
            filters:         Milvus 过滤表达式；None 表示不过滤

        Returns:
            候选文档列表，每项含：
              - content:  chunk 正文（可能含 Contextual RAG 前缀描述）
              - score:    WeightedRanker 融合后的排序信号（非概率，仅供 Reranker 参考）
              - metadata: 溯源与业务字段，见下方格式化注释
            检索失败时返回空列表（不抛异常，保证上层流程可降级）。
        """
        try:
            # ── 路 1：Dense 语义检索 ──────────────────────────────────
            # anns_field="embedding" 对应建库时 upsert 的 BGE-M3 dense 向量字段
            # COSINE：余弦相似度，BGE-M3 dense 向量经 L2 归一化后，COSINE ≈ 语义相似度
            # ef=ANN_EF(64)：HNSW 图搜索时的动态候选集大小；越大召回越全、越慢
            dense_req = AnnSearchRequest(
                data=[query_embedding],       # 单条 query，故包在 list 里
                anns_field="embedding",       # Milvus Collection 中的 dense 向量列名
                param={
                    "metric_type": "COSINE",
                    "params": {"ef": self.ANN_EF},
                },
                limit=top_k,                  # 本路最多召回 top_k 条
                expr=filters,                 # 与 sparse 路共用，保证租户/课程隔离一致
            )

            # ── 路 2：Sparse 关键词检索 ──────────────────────────────
            # anns_field="sparse_embedding" 对应 BGE-M3 lexical_weights 稀疏向量
            # 存储格式 {token_id: weight}，Milvus 按稀疏向量索引做 ANN
            # IP（内积）：query 与 doc 共有 token 的权重乘积之和，越高表示关键词重合越多
            sparse_req = AnnSearchRequest(
                data=[query_sparse],
                anns_field="sparse_embedding",
                param={"metric_type": "IP"},
                limit=top_k,
                expr=filters,
            )

            # 需要从 Milvus 取回的标量字段（向量列由 ANN 内部使用，不在此列出）
            output_fields = [
                "content",       # chunk 正文，供 Reranker / LLM 阅读
                "source_name",   # 来源标注，如 "sample2 > 一、课程介绍 > 项目二"
                "chunk_type",    # 块类型，默认 "text"
                "course_id",     # 所属课程 UUID
                "document_id",   # 所属文档 UUID
                "chunk_index",   # 在文档内的顺序编号
            ]

            # ── 融合检索 ─────────────────────────────────────────────
            # Milvus 服务端并行执行 dense_req + sparse_req，再经 Ranker 重排
            # WeightedRanker(0.7, 0.3)：权重依次对应 reqs 中的 Dense、Sparse 路
            # 同一 doc 在两路都出现时，得分按权重加权合并；最终取 top_k
            results = self._client.hybrid_search(
                collection_name=COLLECTION_NAME,
                reqs=[dense_req, sparse_req],
                ranker=WeightedRanker(0.7, 0.3),
                limit=top_k,
                output_fields=output_fields,
            )

            # ── 结果格式化（粗排输出，供 BGEReranker 精排） ─────────────
            # 此处 score 来自 WeightedRanker 融合信号，非 [0,1] 概率；
            # 下游 reranker.rerank_with_confidence() 会用 CrossEncoder 重新打分。
            # results 结构：[[hit1, hit2, ...]]，外层对应 batch 中的 query 序号
            # 本方法每次只查 1 条 query，故取 results[0]
            candidates = []
            for hit in results[0]:
                entity = hit["entity"]  # Milvus 返回的标量字段 dict
                candidates.append({
                    "content": entity.get("content") or "",
                    # hit["distance"]：融合后的排序信号，值越大/越小取决于 Ranker 实现，
                    # 不是 0~1 概率，下游 Reranker 会重新打分，此处仅作粗排参考
                    "score": hit.get("distance") or 0.0,
                    "metadata": {
                        "source_name": entity.get("source_name") or "",   # 前端展示引用来源
                        "chunk_type": entity.get("chunk_type") or "text",
                        "course_id": entity.get("course_id") or "",       # 按课程过滤/统计
                        "document_id": entity.get("document_id") or "",   # 溯源到原始文档
                        "chunk_index": entity.get("chunk_index") or 0,    # 文档内位置
                    },
                })

            logger.info(
                "knowledge_base.hybrid_search_done",
                candidates=len(candidates),
            )
            return candidates
        except Exception as e:
            # 检索失败不向上抛：QA 流程可降级为「无检索结果」或纯 LLM 回答
            logger.error("knowledge_base.hybrid_search_failed", error=str(e))
            return []

    @staticmethod
    def _build_filter(tenant_id: str, course_id: Optional[str] = None) -> str:
        """
        构建 Milvus bool 过滤表达式。

        对 ID 中的双引号做转义，避免恶意/异常 ID 破坏表达式语法（简易防注入）。
        仅 tenant 时：tenant_id == "..."
        带 course 时：tenant_id == "..." and course_id == "..."
        """
        safe_tenant = tenant_id.replace('"', '\\"')
        expr = f'tenant_id == "{safe_tenant}"'
        if course_id:
            safe_course = course_id.replace('"', '\\"')
            expr += f' and course_id == "{safe_course}"'
        return expr
