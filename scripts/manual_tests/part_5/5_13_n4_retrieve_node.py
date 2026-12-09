"""retrieve_node 手动测试：按 query_type 验证三条检索路径 + 低置信度路由。

被测代码：backend/agents/qa/nodes.py → retrieve_node
底层 Pipeline：backend/core/reranker.py → retrieve()
  Step 1  BGE-M3 编码 Query → (dense, sparse)
  Step 2  Milvus Hybrid 粗召回（Dense + Sparse + WeightedRanker）→ Top-N
  Step 3  BGE-Reranker CrossEncoder 精排 → Top-K + confidence

节点职责：
  根据上游 classify / HyDE / multi-query 的结果选择检索策略，
  输出精排后的 ranked_chunks，并用 Top-1 score 做置信度路由：
    confidence ≥ 0.75 → is_high_confidence=True  → 下游 generate_rag
    confidence <  0.75 → is_high_confidence=False → 下游 Web / 直答兜底

路径对照（常量见 nodes.py）：
  PRECISE → 用 original_query；RECALL_TOP_K_PRECISE=8 → RERANK_TOP_K=3
  VAGUE   → 用 hyde_document；RECALL_TOP_K_VAGUE=10 → RERANK_TOP_K=3
  BROAD   → rewritten_queries 并行；每路 RECALL_TOP_K_BROAD_PER=4，
            按 content[:100] 合并去重后截断到 RERANK_TOP_K=3
  低置信  → 无关 query：粗排仍可能有「最近邻」，但精排分通常 < 0.75
            （真正 ranked=[] 仅当过滤无命中或知识库为空）

运行（项目根目录）：
    python scripts/manual_tests/5_13_test_n4_retrieve_node.py

前置：
  - .env.local 已配置（Milvus / Embedding / Reranker 等）
  - 知识库 tenant_default 下已有相关课程内容（用例①②③依赖命中）
  - 用例④故意用不相关 query，验证低置信度分支
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 脚本在 scripts/manual_tests/part_5/ 下，上三级才是项目根；加入 sys.path 才能 import backend
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

# 加载本地环境变量（连接串、模型路径等），需在 import 业务模块前完成亦可，
# 此处在 retrieve_node 调用前加载即可（节点内部懒加载客户端）
load_dotenv(ROOT / ".env.local")

from backend.agents.qa.nodes import retrieve_node

# ── 共用 State 骨架 ──────────────────────────────────────────────
# retrieve_node 实际读取：tenant_id / course_id / query_type /
#   original_query / hyde_document / rewritten_queries
# 下列字段对齐 QAState 形状，便于后续扩展或与其它节点测试共用
BASE = {
    "student_id": "stu-test-001",       # 学员 ID（本节点不读，State 完整性）
    "tenant_id": "tenant_default",      # 多租户隔离 → Milvus filter
    "session_id": "sess-test-001",      # 会话 ID（本节点不读）
    "course_id": None,                  # None = 不限课程；有值则进一步缩小检索范围
    "enable_web_search": False,         # 低置信度时是否允许 Web；本测试只测检索节点
}

# 与 nodes.py 中 is_high_confidence = confidence >= 0.75 保持一致
CONFIDENCE_THRESHOLD = 0.75


def _print_result(title: str, ranked: list, confidence: float, is_high: bool) -> None:
    """统一打印检索结果摘要，便于对照四条路径的输出差异。

    ranked_chunks 每项形如：
      {"content": str, "score": float, "metadata": dict}
    confidence 取自 ranked[0]["score"]（无结果则为 0.0）。
    """
    print(f"\n{title}")
    print(f"  ranked_chunks  : {len(ranked)} 条")
    print(f"  confidence     : {confidence:.4f}")
    print(f"  is_high_conf   : {is_high}  （阈值 {CONFIDENCE_THRESHOLD}）")
    if ranked:
        # 只展示 Top-1 前 80 字，确认召回内容是否语义相关
        print(f"  Top-1 内容     : {ranked[0]['content'][:80]}...")


async def test_retrieve() -> None:
    """覆盖 PRECISE / VAGUE / BROAD / 低置信度 四种场景。

    前三个用例侧重「路径是否走对、能否召回」；
    第四个用例侧重「无关问题能否正确落到低置信度路由」。
    用例①②③不做强断言（依赖库内数据），用例④断言置信度阈值。
    """
    print("\n" + "=" * 60)
    print("【retrieve_node】四种路径")
    print("=" * 60)

    # ════════════════════════════════════════════════════════════
    # 用例① PRECISE：问题表述清晰，直接用 original_query 做 embedding
    # ────────────────────────────────────────────────────────────
    # 节点分支：query_type != BROAD（或无 rewritten_queries）且非 VAGUE+HyDE
    #   → query_text = original_query
    #   → recall_top_k = RECALL_TOP_K_PRECISE (8)
    #   → rerank_top_k = RERANK_TOP_K (3)
    # 期望：召回与「双塔召回」相关的 chunk；Top-1 score 通常较高
    # ════════════════════════════════════════════════════════════
    s1 = {
        **BASE,
        "query_type": "PRECISE",
        "original_query": "商品聚合大模型的双塔召回怎么实现",
        "hyde_document": None,       # PRECISE 路径不使用 HyDE
        "rewritten_queries": [],     # PRECISE 路径不使用多 Query
    }
    r1 = await retrieve_node(s1)
    _print_result(
        "用例① PRECISE 路径（recall_top_k=8 → rerank → Top-3）",
        r1["ranked_chunks"],
        r1["confidence"],
        r1["is_high_confidence"],
    )
    print(f"  检索 query     : {s1['original_query']}")

    # ════════════════════════════════════════════════════════════
    # 用例② VAGUE：用户说「没懂」，原 Query 信息量不足
    # ────────────────────────────────────────────────────────────
    # 上游 hyde_generate_node 会生成假设回答文档；本用例直接注入成品，
    # 模拟「HyDE 已完成」后的 State，避免本脚本再调 LLM。
    #
    # 节点分支：query_type == VAGUE 且 hyde_document 非空
    #   → query_text = hyde_document（用文档向量检索，而非模糊短句）
    #   → recall_top_k = RECALL_TOP_K_VAGUE (10)  # 比 PRECISE 多 2 条，
    #     补偿假设文档与知识库表述不完全对齐带来的召回损失
    # 若 VAGUE 但 hyde_document 缺失，节点会退回 original_query + PRECISE 召回数
    # ════════════════════════════════════════════════════════════
    s2 = {
        **BASE,
        "query_type": "VAGUE",
        "original_query": "Hard Negative Sampling 没懂",
        # 模拟 HyDE 产物：语气接近知识库 chunk，利于 dense/sparse 对齐
        "hyde_document": (
            "Hard Negative Sampling 是大模型检索微调的关键技术，"
            "通过挑选与正样本高度相似但标签不同的负样本提升模型判别能力，"
            "常见方法包括 BM25 Hard Negative 和 In-Batch Hard Negative。"
        ),
        "rewritten_queries": [],
    }
    r2 = await retrieve_node(s2)
    _print_result(
        "用例② VAGUE 路径（hyde_document 检索，recall_top_k=10 → Top-3）",
        r2["ranked_chunks"],
        r2["confidence"],
        r2["is_high_confidence"],
    )
    print(f"  hyde_document  : {s2['hyde_document'][:60]}...")

    # ════════════════════════════════════════════════════════════
    # 用例③ BROAD：问题过宽，需拆成多条子 Query 覆盖不同知识点
    # ────────────────────────────────────────────────────────────
    # 上游 multi_query_rewrite_node 负责改写；此处直接注入 ≤3 条子 Query
    # （nodes.py：MAX_BROAD_QUERIES=3，超出部分会被截断）。
    #
    # 节点分支：query_type == BROAD 且 rewritten_queries 非空
    #   1) 对每条子 Query 在线程池中调用 retrieve()（asyncio.gather 并行）
    #      - recall_top_k = RECALL_TOP_K_BROAD_PER (4)
    #      - rerank_top_k = RERANK_TOP_K (3)
    #   2) 合并：以 content[:100] 为去重 key，同一内容保留更高分
    #   3) 按 score 降序再截断到最终 Top-3
    #
    # 注意：retrieve() 是同步阻塞（模型推理 + Milvus IO），
    # 节点内用 run_in_executor，避免卡住事件循环。
    # ════════════════════════════════════════════════════════════
    s3 = {
        **BASE,
        "query_type": "BROAD",
        "original_query": "全面介绍商品聚合大模型微调",
        "hyde_document": None,
        "rewritten_queries": [
            "商品聚合多模态大模型的双塔召回架构是什么",
            "LlamaFactory 微调 Qwen VL 的基本步骤",
            "Hard Negative Sampling 在大模型微调中的作用",
        ],
    }
    r3 = await retrieve_node(s3)
    n_sub = len(s3["rewritten_queries"])
    _print_result(
        f"用例③ BROAD 路径（{n_sub} 条子 Query 并行 → 合并去重 → Top-3）",
        r3["ranked_chunks"],
        r3["confidence"],
        r3["is_high_confidence"],
    )
    print("  每路召回 4 条、精排 Top-3，跨路按 content[:100] 去重后取全局 Top-3")

    # ════════════════════════════════════════════════════════════
    # 用例④ 低置信度：故意用不相关 query，验证路由开关
    # ────────────────────────────────────────────────────────────
    # Hybrid 检索是「取最近邻」，集合非空时几乎总会返回候选，
    # 因此不要期望 ranked_chunks == []。
    # 真正空列表仅当：tenant/course 过滤无命中，或集合本身为空。
    #
    # 本用例用 PRECISE 路径 + 乱码式 query：
    #   → 粗排仍可能给出 Top-N「最不相关里的最近邻」
    #   → 精排 CrossEncoder 打分通常很低
    #   → confidence < 0.75 → is_high_confidence=False
    # 下游据此走 Web 搜索或直答兜底，而不是硬套知识库生成。
    # ════════════════════════════════════════════════════════════
    s4 = {
        **BASE,
        "query_type": "PRECISE",
        "original_query": "xyzxyz完全不相关的测试内容abc",
        "hyde_document": None,
        "rewritten_queries": [],
    }
    r4 = await retrieve_node(s4)
    _print_result(
        "用例④ 低置信度（query 与知识库无关）",
        r4["ranked_chunks"],
        r4["confidence"],
        r4["is_high_confidence"],
    )
    # 硬断言：必须落到低置信度分支（与数据是否「碰巧」召回几条无关）
    assert r4["confidence"] < CONFIDENCE_THRESHOLD
    assert r4["is_high_confidence"] is False

    print("\n✅ retrieve_node 四种路径测试通过")


async def main() -> None:
    """脚本入口：串行跑完全部用例（检索含模型加载，首次较慢属正常）。"""
    await test_retrieve()


if __name__ == "__main__":
    # asyncio.run 创建事件循环；retrieve_node 内部再用 executor 跑同步 retrieve()
    asyncio.run(main())
