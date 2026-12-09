import asyncio
from langchain_core.messages import HumanMessage, AIMessage
from backend.agents.qa.nodes import multi_query_rewrite_node
BASE = {
        "student_id": "stu-test-001",
        "tenant_id":  "tenant_default",
        "session_id": "sess-test-001",
        "course_id":  None,
        "enable_web_search": False,
    }

# ── 测试 multi_query_rewrite_node ───────────────────────────
async def test_multi_query():
        print("\n" + "=" * 60)
        print("【multi_query_rewrite_node】BROAD 路径：改写子 Query")
        print("=" * 60)

        # 正常用例：LLM 把宽泛 Query 改写为 ≤3 条具体子 Query
        state = {
            **BASE,
            "original_query": "全面介绍一下商品聚合大模型微调的知识",
            "messages": [HumanMessage(content="全面介绍一下商品聚合大模型微调的知识")],
        }
        r = await multi_query_rewrite_node(state)
        print(f"\n正常用例 - 输入 query  : {state['original_query']}")
        print(f"改写后 rewritten_queries ({len(r['rewritten_queries'])} 条):")
        for i, q in enumerate(r["rewritten_queries"], 1):
            print(f"  [{i}] {q}")
        assert 1 <= len(r["rewritten_queries"]) <= 3
        assert all(len(q) > 3 for q in r["rewritten_queries"])
        print("\n✅ multi_query_rewrite_node 正常用例通过")

        # 兜底用例（代码说明）：LLM 返回空或每行 ≤3 字时的处理
        print("\n兜底逻辑（源码第 483-485 行）：")
        print("  rewritten = [line... for line in raw.split('\\n') if len(line.strip()) > 3]")
        print("  if not rewritten:")
        print("      rewritten = [query]   ← 回退到原始 Query")
        print("  → rewritten_queries = ['全面介绍一下商品聚合大模型微调的知识']")
        print("  → retrieve_node 用原始 Query 按 BROAD 路径检索（每子 Query recall=4）")


asyncio.run(test_multi_query())