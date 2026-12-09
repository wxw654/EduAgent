"""web_search_node 手动测试：MCP 未配置 / 不可用时静默降级。

被测代码：backend/agents/qa/nodes.py → web_search_node

节点职责：
  低置信度 RAG 或 GENERAL+联网时，通过 MCP 调用 web_search 补充互联网结果。
  MCP URL 未配置或调用失败时返回空列表，不抛异常，下游按「无搜索结果」继续。

本脚本特点：
  - 不依赖 Web Search MCP Server 一定在线
  - 验证静默降级：始终返回 list，不中断流程
  - Server 正常时会返回含 title / url / snippet 的结果（情况③，需人工对照）

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n6_web_search_node.py

前置：
  - .env.local 已加载（可选 WEB_SEARCH_MCP_URL）
  - 情况③ 需已启动 web_search MCP Server（见 5.10 节）
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from backend.agents.qa.nodes import web_search_node

# ── 共用 State 骨架 ──────────────────────────────────────────────
# web_search_node 实际读取：original_query
# 下列字段对齐 QAState，便于与 5_12 / 5_13 / 5_14 等脚本共用习惯
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": True,
}


async def test_web_search() -> None:
    """静默降级：未配置或 MCP 不可用时返回 []，且不抛异常。"""
    print("\n" + "=" * 60)
    print("【web_search_node】静默降级验证")
    print("=" * 60)

    state = {**BASE, "original_query": "BGE-M3 向量模型最新进展"}

    # 情况①  WEB_SEARCH_MCP_URL 未配置 → 直接返回 []
    # 情况②  URL 已配置但 Server 未启动 → call_mcp_tool 异常被捕获 → 返回 []
    # 两种情况都不会抛出异常，节点始终正常返回
    result = await web_search_node(state)
    results = result["web_search_results"]

    print(f"\n情况①/②  web_search_results={results!r}")
    print(f"  类型={type(results).__name__}  条数={len(results)}")
    if results:
        # 情况③：Server 正常时会走到这里
        first = results[0]
        print(f"  Top-1 title  : {first.get('title', '')}")
        print(f"  Top-1 url    : {first.get('url', '')}")
        print(f"  Top-1 snippet: {str(first.get('snippet', ''))[:80]}...")
        print("  → 期望：含 title / url / snippet，下游可走 web_augmented")
    else:
        print("  → 期望 []（未配置或 Server 不可用时的静默降级）")

    assert isinstance(results, list)

    print("\n  ℹ️  情况③ Server 正常运行（5.10 节已启动 web_search_server.py）:")
    print("     web_search_results 返回含 title / url / snippet 的列表，≥1 条")
    print("     → generate_direct_node 进入 web_augmented 模式")

    print("\n✅ web_search_node：无论 Server 状态如何，节点均正常返回（不抛异常）")


async def main() -> None:
    await test_web_search()


if __name__ == "__main__":
    asyncio.run(main())
