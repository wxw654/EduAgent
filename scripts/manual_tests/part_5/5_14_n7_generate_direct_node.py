"""generate_direct_node 手动测试：低置信度直答的两种模式。

被测代码：backend/agents/qa/nodes.py → generate_direct_node

节点职责：
  上游 retrieve 判定低置信度后（可选经 web_search）进入本节点。
  知识库无足够相关内容时，改用 LLM 参数知识回答：
    - web_search_results 为空 → answer_mode=llm_direct，正文末尾追加 ⚠️ 说明
    - web_search_results 非空 → answer_mode=web_augmented，URL 写入 sources
      供前端折叠展示，正文不追加 ⚠️

本脚本特点：
  - 不连 Milvus / MCP：直接注入 web_search_results（空列表 or mock）
  - 需要 LLM（qa 场景 streaming）生成真实回答
  - 覆盖 llm_direct / web_augmented 两条分支

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n7_generate_direct_node.py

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

from backend.agents.qa.nodes import generate_direct_node

# ── 共用 State 骨架 ──────────────────────────────────────────────
# generate_direct_node 实际读取：
#   original_query / messages / web_search_results / confidence / existing_summary
# 下列字段对齐 QAState，便于与 5_12 / 5_13 / 5_14 等脚本共用习惯
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": True,
}


async def test_generate_direct() -> None:
    """低置信度直答：分别验证 llm_direct 与 web_augmented。"""
    print("\n" + "=" * 60)
    print("【generate_direct_node】低置信度直答：两种模式")
    print("=" * 60)

    # 模拟「retrieve 低置信」后的 State：
    #   confidence=0.30     ← 低于阈值，路由到本节点
    #   existing_summary=None ← 无历史摘要；有值时会注入 SystemMessage
    #   messages 仅 1 条 Human → should_trigger_summary 为 False
    base_state = {
        **BASE,
        "original_query": "LlamaFactory 怎么配置 LoRA 微调 Qwen VL",
        "messages": [
            HumanMessage(content="LlamaFactory 怎么配置 LoRA 微调 Qwen VL"),
        ],
        "confidence": 0.30,
        "existing_summary": None,
    }

    # TODO ── 模式①：无 Web 结果 → llm_direct ─────────────────────────
    # web_search_results=[]（未开联网 / MCP 降级 / 搜索无果）
    # 期望：answer_mode=llm_direct，正文末尾追加 ⚠️ 通用知识说明
    s1 = {**base_state, "web_search_results": []}
    r1 = await generate_direct_node(s1)
    print(f"\n模式①  无 Web 结果  → answer_mode={r1['answer_mode']!r}   期望 llm_direct")
    print(f"  ⚠️ 说明已追加     : {'⚠️' in r1['answer']}")
    assert r1["answer_mode"] == "llm_direct"
    assert "⚠️" in r1["answer"]

    # TODO ── 模式②：有 Web 结果 → web_augmented ───────────────────────
    # 注入 mock 搜索结果（形状与 web_search_node 产出一致）
    # 期望：answer_mode=web_augmented，sources 含 URL，正文不拼 ⚠️
    s2 = {
        **base_state,
        "web_search_results": [
            {
                "title": "LlamaFactory 官方文档",
                "url": "https://example.com/llamafactory",
                "snippet": (
                    "LlamaFactory 支持 LoRA、QLoRA 等多种微调方式，"
                    "通过 YAML 配置文件指定模型路径和数据集..."
                ),
            },
        ],
    }
    r2 = await generate_direct_node(s2)
    print(f"\n模式②  有 Web 结果  → answer_mode={r2['answer_mode']!r}   期望 web_augmented")
    print(f"  sources（URL）   : {r2['sources']}")
    assert r2["answer_mode"] == "web_augmented"
    assert len(r2["sources"]) > 0
    assert "⚠️" not in r2["answer"]

    print("\n✅ generate_direct_node 两种模式通过")


async def main() -> None:
    """脚本入口：两种模式串行，需可用的 qa LLM。"""
    await test_generate_direct()


if __name__ == "__main__":
    asyncio.run(main())
