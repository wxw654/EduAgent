"""hyde_generate_node 手动测试：VAGUE 路径下用 LLM 生成 HyDE 假设文档。

被测代码：backend/agents/qa/nodes.py → hyde_generate_node

背景（HyDE = Hypothetical Document Embeddings）：
  学员说「没懂」「啥意思」时，原 Query 语义信息不足，直接 embedding 检索效果差。
  本节点让 LLM 先写一段「假设性回答文档」，后续 retrieve 用该文档向量替代原 Query，
  使其更接近知识库 chunk 的表述风格，提高召回命中率。

运行（项目根目录）：
    python scripts/manual_tests/5_12_test_n2_hyde_generate.py

前置：
  - .env.local 已配置 LLM（qa 场景）
  - 网络可达模型服务
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from langchain_core.messages import HumanMessage

from backend.agents.qa.nodes import hyde_generate_node

# 各用例共用的基础 State（不含 messages / original_query）
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": False,
}


async def test_hyde() -> None:
    """VAGUE 场景：模糊追问 → 断言产出足够长的 hyde_document。"""
    print("\n" + "=" * 60)
    print("【hyde_generate_node】VAGUE 路径：用 LLM 生成假设文档")
    print("=" * 60)

    # 场景：用户说「没懂」，节点调 LLM 生成假设性回答文档；
    # 该文档的向量通常比原始模糊 Query 更接近知识库内容。
    state = {
        **BASE,
        "original_query": "Hard Negative Sampling 没懂",
        "messages": [HumanMessage(content="Hard Negative Sampling 没懂")],
    }

    result = await hyde_generate_node(state)
    hyde_doc = result["hyde_document"]

    print(f"\n输入 query        : {state['original_query']}")
    print(f"输出 hyde_document（节选）:\n  {hyde_doc[:200]}...")
    print(f"文档总长度         : {len(hyde_doc)} 字")

    assert "hyde_document" in result
    assert len(hyde_doc) > 20, "假设文档过短，可能 LLM 未正常返回"

    print("\n✅ hyde_generate_node：假设文档已生成")


async def main() -> None:
    await test_hyde()


if __name__ == "__main__":
    asyncio.run(main())
