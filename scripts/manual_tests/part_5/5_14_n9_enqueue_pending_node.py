"""enqueue_pending_node 手动测试：低置信度问题入队（纯副作用）。

被测代码：backend/agents/qa/nodes.py → enqueue_pending_node

节点职责：
  仅在 generate_direct 之后触发（知识库不够用时的兜底路径）。
  将 question / confidence 写入 knowledge_pending_queue，
  供教师后台按置信度排序审查、补充知识库。
  ON CONFLICT DO NOTHING：幂等，同一问题重复触发不产生重复记录。
  失败静默（只打 warning），返回 {}，不修改 State，不影响已生成回答。

本脚本特点：
  - 不调用 LLM / Milvus / MCP，只验证入队副作用与返回值
  - student_id 必须是合法 UUID（表列类型 UUID REFERENCES users）
  - 优先从 users 表取 student01，保证外键可写入
  - DB 不可用 / 外键失败 → except 静默，仍返回 {}

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n9_enqueue_pending_node.py

前置：
  - .env.local 已配置数据库（可选；不可用时脚本仍应通过）
  - 建议先跑 scripts/seed_data.py 灌入 student01，便于真实写入队列
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

# 脚本在 scripts/manual_tests/part_5/ 下，上三级才是项目根
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from sqlalchemy import text

from backend.agents.qa.nodes import enqueue_pending_node
from backend.dependencies import AsyncSessionLocal

# ── 共用 State 骨架 ──────────────────────────────────────────────
# enqueue_pending_node 实际读取：
#   tenant_id / student_id / original_query / confidence
# tenant_id 为 VARCHAR，可用 'tenant_default'；
# student_id 为 UUID + FK，必须在测试里解析为合法 UUID（见 resolve_student_id）
BASE = {
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": True,
}


async def resolve_student_id() -> str:
    """解析可写入 knowledge_pending_queue.student_id 的 UUID。

    表定义为 UUID REFERENCES users(id)，假字符串（如 stu-test-001）会触发
    asyncpg DataError；不存在的 UUID 会触发外键失败（节点仍静默返回 {}）。

    优先级：
      1. username='student01'（seed_data 演示账号）
      2. users 表任意一条
      3. 随机 UUID（无用户数据时兜底；可能因 FK 写失败，但仍应返回 {}）
    """
    try:
        async with AsyncSessionLocal() as session:
            sid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username='student01' LIMIT 1")
                )
            ).scalar()
            if sid:
                return str(sid)
            sid = (await session.execute(text("SELECT id FROM users LIMIT 1"))).scalar()
            if sid:
                return str(sid)
    except Exception as e:
        print(f"  resolve_student_id 查库失败（将用随机 UUID）: {e}")
    return str(uuid.uuid4())


async def test_enqueue_pending() -> None:
    """低置信度入队：无论 DB 是否可用，节点都应返回空 dict。"""
    print("\n" + "=" * 60)
    print("【enqueue_pending_node】低置信度问题入队（纯副作用）")
    print("=" * 60)

    student_id = await resolve_student_id()
    print(f"  student_id       : {student_id}")

    # 模拟 generate_direct 之后的 State：
    #   confidence 偏低（如 0.28）→ 图路由走兜底直答，再进入本节点入队
    #   original_query 供教师后台展示「待补知识」问题原文
    state = {
        **BASE,
        "student_id": student_id,
        "original_query": "Qwen VL 微调的最佳学习率应该设多少",
        "confidence": 0.28,
    }

    # DB 可用且 FK 满足时：INSERT knowledge_pending_queue（ON CONFLICT DO NOTHING）
    # DB 不可用 / UUID 非法 / FK 失败：except 静默，只打 warning
    # 两种情况都返回 {}，不写回 State，不影响已生成的回答
    result = await enqueue_pending_node(state)
    print(f"\n返回值  : {result!r}   期望 {{}}（DB 可用写入，不可用静默跳过）")
    assert result == {}

    print("\n✅ enqueue_pending_node 始终返回 {}")


async def main() -> None:
    """脚本入口：仅测入队副作用，不依赖 LLM。"""
    await test_enqueue_pending()


if __name__ == "__main__":
    asyncio.run(main())
