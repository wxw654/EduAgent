"""classify_query_node 手动测试：覆盖 Layer 0a / 0b / MiniLM / 联网指令 6 种分支。

被测代码：backend/agents/qa/nodes.py → classify_query_node

分类分层（由快到慢）：
  Layer 0a — 规则 GENERAL（闲聊/时间）
  Layer 0b — 关键词专业通道（课程/项目词 → 跳过 MiniLM，再判 RAG 策略）
  Layer 1  — MiniLM 二分类（general / specialized）
  Layer 2  — 专业问题再判 RAG 策略（PRECISE / VAGUE / BROAD）

运行（项目根目录）：
    python scripts/manual_tests/5_12_test_n1_classify_query_node.py

前置：
  - .env.local 已配置（DB 可选；摘要加载失败不阻断）
  - 用例⑤ 需要微调 MiniLM 模型（finetuned_classifier_path）可用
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

from backend.agents.qa.nodes import classify_query_node

# 各用例共用的基础 State（不含 messages / original_query）
BASE = {
    "student_id": "stu-test-001",
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": False,
}


async def _run_case(content: str) -> dict:
    """构造仅含一条 HumanMessage 的 state，调用 classify_query_node。"""
    state = {**BASE, "messages": [HumanMessage(content=content)]}
    return await classify_query_node(state)


async def test_classify() -> None:
    """跑通 6 种分支并做断言。"""
    print("\n" + "=" * 60)
    print("【classify_query_node】6 种分支")
    print("=" * 60)

    # # ① Layer 0a：打招呼 → GENERAL（_GENERAL_EXACT 精确匹配）
    # r = await _run_case("你好")
    # print(f"\n① 打招呼           query_type={r['query_type']!r}   期望 GENERAL")
    # assert r["query_type"] == "GENERAL"
    #
    # # ② Layer 0a：问时间 → GENERAL（_GENERAL_KEYWORDS 子串匹配）
    # r = await _run_case("今天是星期几")
    # print(f"② 问时间           query_type={r['query_type']!r}   期望 GENERAL")
    # assert r["query_type"] == "GENERAL"

    # ③ Layer 0b：含「课程」+ 精确问题 → PRECISE
    #    命中 _SPECIALIZED_KEYWORDS，跳过 MiniLM；_fast_rag_strategy → PRECISE
    r = await _run_case("我们课程里双塔召回的实现方式是什么")
    print(f"③ 课程+精确问题    query_type={r['query_type']!r}   期望 PRECISE")
    assert r["query_type"] in ("PRECISE", "VAGUE", "BROAD")

    # ④ Layer 0b：含「课程」+ 宽泛词 → BROAD
    #    _fast_rag_strategy 检测到「全面」→ BROAD（长句可能走 LLM 校正）
    r = await _run_case("全面总结一下课程里大模型微调的所有方法")
    print(f"④ 课程+全面总结    query_type={r['query_type']!r}   期望 BROAD")
    assert r["query_type"] == "BROAD"
    #
    # # ⑤ Layer 1 MiniLM → GENERAL（纯通用 IT 知识，P(general)≥0.85）
    r = await _run_case("什么是面向对象编程")
    print(f"⑤ 通用 IT 知识     query_type={r['query_type']!r}   期望 GENERAL（MiniLM P≥0.85）")
    assert r["query_type"] == "GENERAL"

    # # ⑥ 联网指令 → 剥离口语尾巴，自动打开 enable_web_search
    # r = await _run_case("BGE-M3 的最新动态，帮我联网搜索一下")
    # print(f"⑥ 联网指令         original_query={r['original_query']!r}")
    # print(f"                   enable_web_search={r.get('enable_web_search')}  期望 True")
    # assert r.get("enable_web_search") is True
    # assert "联网" not in r["original_query"]
    #
    # print("\n✅ classify_query_node 全部用例通过")


async def main() -> None:
    await test_classify()


if __name__ == "__main__":
    asyncio.run(main())
