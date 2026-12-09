"""generate_general_node 手动测试：通用问题直答的两种模式。

被测代码：backend/agents/qa/nodes.py → generate_general_node

节点职责：
  query_type=GENERAL（打招呼、问时间、闲聊等与课程无关）时跳过 RAG，
  直接用 LLM 回答；confidence 固定为 1.0（不涉及知识库匹配）。
  若上游可选联网已写入 web_search_results：
    - 为空 → answer_mode=general，仅用 LLM + current_time
    - 非空 → answer_mode=web_augmented，注入 {web_context}，sources 含 URL

本脚本特点：
  - 不连 Milvus / MCP：直接注入 web_search_results（空列表 or mock）
  - 需要 LLM（qa 场景 streaming）生成真实回答
  - 覆盖 general / web_augmented 两条分支

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n8_generate_general_node.py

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

from backend.agents.qa.nodes import generate_general_node

# ── 共用 State 骨架 ──────────────────────────────────────────────
# generate_general_node 实际读取：
#   original_query / messages / web_search_results
# 下列字段对齐 QAState，便于与 5_12 / 5_13 / 5_14 等脚本共用习惯
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": True,
}


async def test_generate_general() -> None:
    """通用问题直答：分别验证 general 与 web_augmented。"""
    print("\n" + "=" * 60)
    print("【generate_general_node】通用问题直答：两种模式")
    print("=" * 60)

    # 模拟「分类为 GENERAL」后的 State：
    #   messages 仅 1 条 Human → should_trigger_summary 为 False
    #   不问 confidence：本节点写死 structured_output.confidence=1.0
    base_state = {
        **BASE,
        "original_query": "今天是几号",
        "messages": [HumanMessage(content="今天是几号")],
    }

    # ── 模式①：无 Web 结果 → general ────────────────────────────
    # web_search_results=[]（未开联网 / MCP 降级 / 搜索无果）
    # Prompt 中 {web_context} 为空串；回答依赖 _current_datetime_str()
    # 期望：answer_mode=general，confidence=1.0，sources=[]
    s1 = {**base_state, "web_search_results": []}
    r1 = await generate_general_node(s1)
    print(f"\n模式①  无 Web 结果  → answer_mode={r1['answer_mode']!r}   期望 general")
    print(f"  confidence       : {r1['structured_output']['confidence']}   期望 1.0")
    print(f"  answer 预览      : {r1['answer'][:120]!r}...")
    assert r1["answer_mode"] == "general"
    assert r1["structured_output"]["confidence"] == 1.0
    assert r1["sources"] == []

    # ── 模式②：有 Web 结果 → web_augmented ───────────────────────
    # 注入 mock 搜索结果（形状与 web_search_node 产出一致）
    # 期望：answer_mode=web_augmented，sources 含 URL，confidence 仍为 1.0
    s2 = {
        **base_state,
        "original_query": "BGE-M3 最新版本是什么",
        "messages": [HumanMessage(content="BGE-M3 最新版本是什么")],
        "web_search_results": [
            {
                "title": "BGE-M3 GitHub",
                "url": "https://example.com/bge-m3",
                "snippet": "BGE-M3 v1.2 已发布，新增混合检索支持...",
            },
        ],
    }
    r2 = await generate_general_node(s2)
    print(f"\n模式②  有 Web 结果  → answer_mode={r2['answer_mode']!r}   期望 web_augmented")
    print(f"  sources（URL）   : {r2['sources']}")
    print(f"  confidence       : {r2['structured_output']['confidence']}   期望 1.0")
    assert r2["answer_mode"] == "web_augmented"
    assert len(r2["sources"]) > 0
    assert r2["structured_output"]["confidence"] == 1.0

    print("\n✅ generate_general_node 两种模式通过")


async def main() -> None:
    """脚本入口：两种模式串行，需可用的 qa LLM。"""
    await test_generate_general()


if __name__ == "__main__":
    asyncio.run(main())
