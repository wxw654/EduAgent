"""
知识库 MCP Server：将 EduAgent 混合检索能力以 MCP Tool 形式对外暴露。

职责概览
--------
1. 通过 FastMCP 注册 `search_knowledge_base` 工具
2. 接收 Agent / 客户端传入的 query + tenant_id（及可选 course_id）
3. 委托 `backend.core.reranker.retrieve` 完成：
   BGE-M3 双向量编码 → Milvus Hybrid 粗排 → BGE-Reranker 精排
4. 将精排结果序列化为 MCP 可返回的 dict 列表

运行方式
--------
- 独立进程（本文件 __main__）：Streamable HTTP，默认端口 8001，路径 /mcp
- 也可由上层 MCP 宿主挂载同一 FastMCP 实例

设计要点
--------
- retrieve() 内部含 CPU/GPU 同步阻塞推理，必须用 run_in_executor
  丢到线程池，避免卡住 asyncio 事件循环
- 多租户通过 tenant_id 过滤；course_id 可选，用于把检索范围收窄到某门课
- confidence / is_high_confidence 供下游路由：高置信度走知识库回答，
  低置信度可触发 Web 搜索等兜底（阈值默认 0.75，与 reranker 约定一致）
- json_response=True 时客户端必须带 Accept: application/json，否则会 -32600

"""

import asyncio
import os
import sys

from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# FastMCP 实例
# ---------------------------------------------------------------------------
# name:            MCP 服务标识，客户端连接时可见
# stateless_http:  无状态 HTTP 会话，适合短请求 / 负载均衡多实例
# json_response:   工具返回值以 JSON 序列化，便于 Agent 解析结构化字段
mcp = FastMCP(
    name="EduAgent-KnowledgeBase",
    stateless_http=True,
    json_response=True,
)


# ── MCP 工具 ──────────────────────────────────────────────────────

@mcp.tool()
async def search_knowledge_base(
    query: str,
    tenant_id: str,
    course_id: str | None = None,
    top_k: int = 3,
) -> list[dict]:
    """
    Hybrid semantic + keyword search over the EduAgent Milvus knowledge base.

    检索管线（由 retrieve 内部串联，本工具只负责异步包装与结果整形）：
      ① BGE-M3：一次编码得到 dense（语义）+ sparse（词法）向量
      ② Milvus hybrid_search + WeightedRanker：双路召回并加权融合
      ③ BGE-Reranker CrossEncoder：对候选做精排，输出 [0, 1] 相关性分数

    Args:
        query:     Search query in Chinese or English
        tenant_id: Tenant identifier for data isolation (e.g. "tenant_default")
        course_id: Optional course UUID to restrict search scope
        top_k:     Number of documents to return after reranking (default: 3)

    Returns:
        List of ranked documents, each with:
        - content:            chunk text
        - source_name:        document name and chapter
        - score:              reranker confidence score [0, 1]（单条文档）
        - confidence:         top document confidence score（本轮 Top-1，各条相同）
        - is_high_confidence: whether confidence >= 0.75
    """
    # 延迟导入：避免模块加载阶段就拉起 BGE / Milvus 等重依赖
    from backend.core.reranker import retrieve
    from backend.core.logger import get_logger

    logger = get_logger(__name__)

    # retrieve() 内部包含：
    #   - BGE-M3 编码（同步、偏 CPU/GPU）
    #   - CrossEncoder 精排推理（同步、偏 CPU/GPU）
    # 二者都会阻塞当前线程；用默认线程池 executor 卸载，
    # 保证 MCP HTTP 服务的 asyncio 事件循环不被堵住。
    loop = asyncio.get_running_loop()
    ranked_docs, confidence = await loop.run_in_executor(
        None,  # None → 使用默认 ThreadPoolExecutor
        lambda: retrieve(
            query=query,
            tenant_id=tenant_id,
            course_id=course_id,
            rerank_top_k=top_k,  # 精排后保留的条数，与 MCP 参数 top_k 对齐
        ),
    )

    # 结构化日志：只打 query 前缀，避免长文本刷屏；confidence 保留 4 位便于对比阈值
    logger.info(
        "kb_mcp.search_done",
        query_preview=query[:50],
        hits=len(ranked_docs),
        confidence=round(confidence, 4),
    )

    # 将 RankedDocument 转为纯 dict，便于 MCP JSON 响应序列化。
    # confidence / is_high_confidence 挂在每条结果上，方便调用方不拆包即可做路由判断。
    return [
        {
            "content":            doc.content,
            "source_name":        doc.metadata.get("source_name", ""),
            "score":              round(doc.score, 6),
            "confidence":         round(confidence, 4),
            "is_high_confidence": confidence >= 0.75,  # 与 reranker 高置信度约定一致
        }
        for doc in ranked_docs
    ]


# ── 独立运行入口 ──────────────────────────────────────────────────
# 用法：python -m backend.mcp.knowledge_base_server
# 暴露 Streamable HTTP 端点：http://<host>:8001/mcp
# 手工探测示例见文件顶部「手动测试」注释（tools/list / tools/call）
if __name__ == "__main__":
    import uvicorn

    port = 8001
    print(f"Knowledge Base MCP Server → http://localhost:{port}/mcp")
    # streamable_http_app()：FastMCP 提供的 ASGI 应用，供 uvicorn 托管
    uvicorn.run(mcp.streamable_http_app(), host="0.0.0.0", port=port)
