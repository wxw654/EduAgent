"""generate_rag_node 手动测试：高置信度路径下基于 ranked_chunks 生成带溯源回答。

被测代码：backend/agents/qa/nodes.py → generate_rag_node

节点职责：
  上游 retrieve 判定 is_high_confidence=True 后进入本节点。
  将精排 Top-K chunk 拼成 context，让 LLM 严格基于知识库回答，
  并在正文末尾附加「📚 **参考来源**」；同时写入 answer_mode=rag、
  should_summarize（供 save_memory 消费）。

本脚本特点：
  - 不连 Milvus：直接注入 MOCK_CHUNKS，模拟精排已完成
  - 需要 LLM（qa 场景 streaming）生成真实回答

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n5_generate_rag_node.py

前置：
  - .env.local 已配置 LLM（qa 场景）
  - 网络可达模型服务
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 脚本在 scripts/manual_tests/part_5/ 下，上三级才是项目根
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from langchain_core.messages import HumanMessage

from backend.agents.qa.nodes import generate_rag_node

# ── 共用 State 骨架 ──────────────────────────────────────────────
# generate_rag_node 实际读取：
#   original_query / messages / ranked_chunks / confidence / existing_summary
# 下列字段对齐 QAState，便于与 5_12 / 5_13 等脚本共用习惯
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": False,
}

# ── 模拟精排输出（无需 Milvus）────────────────────────────────────
# 形状与 retrieve_node 返回的 ranked_chunks 一致：
#   {"content": str, "score": float, "metadata": {"source_name": str, ...}}
# score 仅用于日志/structured_output；本节点拼 context 时主要用 content + source_name
MOCK_CHUNKS = [
    {
        "content": (
            "双塔召回模型由用户塔和商品塔组成，分别编码用户特征和商品特征，"
            "通过内积计算相似度，在离线完成商品向量化后可实现毫秒级在线召回。"
        ),
        "score": 0.89,
        "metadata": {"source_name": "sample2.md"},
    },
    {
        "content": (
            "Hard Negative Sampling 从与查询语义相近但标签不同的样本中选取负例，"
            "强迫模型学习细粒度判别能力，显著提升 Recall@K 指标。"
        ),
        "score": 0.82,
        "metadata": {"source_name": "sample2.md"},
    },
]


async def test_generate_rag() -> None:
    """高置信度 RAG：注入 mock chunks → 断言 answer_mode / 来源溯源 / 摘要开关。"""
    print("\n" + "=" * 60)
    print("【generate_rag_node】高置信度 RAG 生成")
    print("=" * 60)

    # 模拟「retrieve 已高置信命中」后的 State：
    #   ranked_chunks      ← 精排 Top-K（本测试用 MOCK，跳过真实检索）
    #   confidence / is_high_confidence ← 路由字段（本节点主要透传到 structured_output）
    #   existing_summary=None ← 无历史摘要；有值时会注入 SystemMessage
    #   messages 仅 1 条 Human → should_trigger_summary 为 False（未满轮数阈值）
    state = {
        **BASE,
        "original_query": "商品聚合大模型的双塔召回是怎么实现的",
        "messages": [
            HumanMessage(content="商品聚合大模型的双塔召回是怎么实现的"),
        ],
        "ranked_chunks": MOCK_CHUNKS,
        "confidence": 0.89,
        "is_high_confidence": True,
        "existing_summary": None,
    }

    result = await generate_rag_node(state)

    print(f"\n输入 ranked_chunks : {len(MOCK_CHUNKS)} 条")
    print(f"输出 answer_mode   : {result['answer_mode']!r}   ← 期望 rag")
    print(f"输出 sources       : {result['sources']}")
    print(f"输出 answer（节选）:\n  {result['answer'][:150]}...")
    print(
        f"should_summarize   : {result['should_summarize']}  "
        f"（消息数未达阈值 → False）"
    )

    # answer_mode 固定为 rag，供图路由 / API 区分生成方式
    assert result["answer_mode"] == "rag"
    # 节点在 LLM 正文后追加参考来源区块，便于学员溯源
    assert "📚 **参考来源**" in result["answer"]
    # metadata.source_name 去重后写入 sources（两条 mock 同属 sample2.md）
    assert "sample2.md" in result["sources"]

    print("\n✅ generate_rag_node 通过")


async def main() -> None:
    """脚本入口：单用例，需可用的 qa LLM。"""
    await test_generate_rag()


if __name__ == "__main__":
    asyncio.run(main())
