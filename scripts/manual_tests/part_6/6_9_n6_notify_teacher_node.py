# scripts/manual_tests/part_6/6_9_n6_notify_teacher_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点6 —— notify_teacher_node
#
# 目的：
#   验证 notify_teacher_node 能否：
#     1) 开启事务，按 submission_id 更新 exam_submissions
#     2) 将 status 推进为 pending_review，并刷新 updated_at
#     3) 记录完成日志，返回 teacher_notified=True
#     4) 幂等：重复调用仍保持 pending_review，不抛异常
#
# 节点在 Graph 中的位置：
#   节点5 analyze_weak_points → 【节点6 notify_teacher】→ 节点7 teacher_review（HitL 暂停）
#
# exam_submissions.status 状态机（与本节点相关段）：
#   submitted → ai_processing → pending_review → reviewed → published
#                                    ↑
#                              本节点负责推进到此
#
# 本脚本分两段：
#   A. mock 单元自检 —— patch AsyncSessionLocal，验 SQL 参数与返回值（不连 DB）
#      （节点6 逻辑极简，但依赖 DB；mock 段可脱离 PostgreSQL 单独验核心行为）
#   B. 真实 DB 集成 —— 插入 ai_processing 提交记录，调用节点后查库验状态
#
# 前置（仅真实链路需要；mock 自检可跳过）：
#   python scripts/seed_data.py          # 灌入 student01（exam_submissions.student_id 外键）
#   python scripts/seed_standard_exam.py # 灌入标准卷（exam_submissions.exam_id 外键）
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_9_n6_notify_teacher_node.py
#
# 期望输出：
#   === 单元自检（mock SQL + 返回值）=== … PASS
#   === mock 单元自检汇总: 1/1 PASS
#   === DB 集成（status → pending_review）=== … PASS
#   === DB 集成（幂等重复调用）=== … PASS
#   === DB 集成汇总: 2/2 PASS
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点6 从 nodes 导入；patch 时须操作 exam_nodes 模块级引用（见 _patch_session_local）
import backend.agents.exam.nodes as exam_nodes
from backend.agents.exam.nodes import notify_teacher_node  # 本脚本目标节点
from backend.dependencies import AsyncSessionLocal          # 真实 DB 集成段使用
from sqlalchemy import text

# 与 scripts/seed_standard_exam.py 中的 EXAM_ID 保持一致；
# exam_submissions.exam_id 外键指向此试卷。
EXAM_ID = "e0000001-0000-0000-0000-000000000001"
TENANT = "tenant_default"

# 固定测试提交 ID（须为合法 UUID，exam_submissions.id 列为 UUID 类型）；
# 使用 a0000001-... 便于与 exam_id e0000001-... 区分，且可重复运行前幂等清理。
SUBMISSION_ID = "a0000001-0000-0000-0000-000000000001"


# ──────────────────────────────────────────────────────────────
# Mock 夹具：模拟 AsyncSessionLocal 的嵌套上下文管理器
# ──────────────────────────────────────────────────────────────
# notify_teacher_node 内部写法：
#   async with AsyncSessionLocal() as session:      # 外层 __aenter__
#       async with session.begin():                 # 内层 __aenter__（事务）
#           await session.execute(...)
# 因此 Fake 须同时实现：
#   - AsyncSessionLocal 本身可调用（AsyncSessionLocal()），返回 async context manager
#   - session.begin() 返回的对象也为 async context manager
#   - session.execute 记录调用参数供断言


class _FakeSession:
    """
    模拟 SQLAlchemy AsyncSession 的最小子集。

    仅实现 notify_teacher_node 会调用的 execute / begin / 上下文协议；
    不模拟 commit / rollback（节点在 begin() 退出时自动提交）。
    """

    def __init__(self) -> None:
        # 每次 execute 追加 (statement, params)，供 mock 断言 SQL 与绑定参数
        self.calls: list[tuple[object, dict | None]] = []

    async def execute(self, statement, params=None):
        self.calls.append((statement, params))

    def begin(self):
        # begin() 返回 self，使 `async with session.begin()` 复用同一对象
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSessionLocal:
    """
    模拟 AsyncSessionLocal 会话工厂。

    真实用法：async with AsyncSessionLocal() as session
      - AsyncSessionLocal()  — 调用工厂（须实现 __call__）
      - async with ...       — 进入会话上下文（须实现 __aenter__/__aexit__）

    patch 时把整个实例赋给 exam_nodes.AsyncSessionLocal，
    节点内 AsyncSessionLocal() 即调用本实例的 __call__。
    """

    def __init__(self) -> None:
        self.session = _FakeSession()

    def __call__(self):
        # AsyncSessionLocal() 返回自身，供外层 async with 使用
        return self

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *args):
        return False


@contextmanager
def _patch_session_local(fake: _FakeSessionLocal):
    """
    临时替换 nodes.AsyncSessionLocal，退出时还原。

    为何 patch 模块级引用而非节点入参：
      notify_teacher_node 内部直接 `from ... import AsyncSessionLocal` 并在函数体调用，
      测试只能通过替换 exam_nodes.AsyncSessionLocal 注入假会话。
    """
    orig = exam_nodes.AsyncSessionLocal
    try:
        exam_nodes.AsyncSessionLocal = fake
        yield fake.session
    finally:
        exam_nodes.AsyncSessionLocal = orig


async def _self_check_mock_sql_and_return() -> bool:
    """
    场景 A1：patch DB，验 UPDATE 参数与返回值。

    节点 notify_teacher_node 实际只读 state["submission_id"]，不消费
    pre_review_summary / weak_points 等上游字段；因此 mock 输入最小化即可。

    验证点：
      - 恰好调用 execute 一次（单条 UPDATE）
      - SQL 含 pending_review（状态机目标值）
      - 绑定参数 submission_id 与 State 一致
      - 返回 {"teacher_notified": True}（写入 Graph State，供后续节点读取）
    """
    # ── A1-1. 构造假会话并 patch ─────────────────────────────
    fake_local = _FakeSessionLocal()
    with _patch_session_local(fake_local) as session:
        # 最小 State：节点只取 submission_id
        result = await notify_teacher_node({"submission_id": SUBMISSION_ID})

    # ── A1-2. 断言返回值 ─────────────────────────────────────
    ok = result == {"teacher_notified": True} and len(session.calls) == 1

    # ── A1-3. 断言 SQL 与绑定参数 ───────────────────────────
    if ok:
        _stmt, params = session.calls[0]
        sql_text = str(_stmt)
        ok = (
            "pending_review" in sql_text
            and params == {"submission_id": SUBMISSION_ID}
        )

    print("=== 单元自检（mock SQL + 返回值）===")
    print(f"  return   : {result}")
    print(f"  execute  : {len(session.calls)} 次  (期望 1)")
    if session.calls:
        print(f"  params   : {session.calls[0][1]}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _resolve_student_id() -> str | None:
    """
    取 seed_data 灌入的 student01，供 exam_submissions.student_id 外键。

    exam_submissions.student_id REFERENCES users(id)，必须是合法 UUID；
    若 users 表为空，集成段无法插入测试提交记录。
    """
    try:
        async with AsyncSessionLocal() as session:
            sid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username='student01' LIMIT 1")
                )
            ).scalar()
            return str(sid) if sid else None
    except Exception as e:
        print(f"  resolve_student_id 查库失败: {e}")
        return None


async def _fetch_submission_status(submission_id: str) -> str | None:
    """
    读取 exam_submissions.status；记录不存在时返回 None。

    集成测试在调用节点前后各查一次，用于验证状态机是否按预期推进。
  """
    async with AsyncSessionLocal() as session:
        return (
            await session.execute(
                text("SELECT status FROM exam_submissions WHERE id = :id"),
                {"id": submission_id},
            )
        ).scalar()


async def _seed_submission(*, status: str = "ai_processing") -> None:
    """
    为集成测试准备一条提交记录（调用方须已确认 DB 前置满足）。

    清理策略（保证可重复运行）：
      1) DELETE BY id = SUBMISSION_ID       — 清掉上次本脚本留下的记录
      2) DELETE BY (exam_id, student_id)    — 清掉 UNIQUE 约束冲突行
      3) INSERT 新记录，status 由参数指定

    典型初始状态：
      - B1 场景用 ai_processing（模拟节点1~5 跑完、节点6 即将执行）
      - B2 场景用 pending_review（模拟节点6 已执行过，测幂等）
    """
    student_id = await _resolve_student_id()
    if not student_id:
        raise RuntimeError("未找到 student01")

    async with AsyncSessionLocal() as session:
        # 按固定主键清理
        await session.execute(
            text("DELETE FROM exam_submissions WHERE id = :id"),
            {"id": SUBMISSION_ID},
        )
        # 按 UNIQUE(exam_id, student_id) 清理，避免插入冲突
        await session.execute(
            text("""
                DELETE FROM exam_submissions
                WHERE exam_id = :exam_id AND student_id = :sid
            """),
            {"exam_id": EXAM_ID, "sid": student_id},
        )
        # 插入测试用提交记录
        await session.execute(
            text("""
                INSERT INTO exam_submissions
                    (id, tenant_id, exam_id, student_id, status, submitted_at)
                VALUES
                    (:id, :tenant, :exam_id, :sid, :status, NOW())
            """),
            {
                "id": SUBMISSION_ID,
                "tenant": TENANT,
                "exam_id": EXAM_ID,
                "sid": student_id,
                "status": status,
            },
        )
        await session.commit()


async def _can_run_db_tests() -> bool:
    """
    DB 集成前置是否满足。

    须同时存在：
      - users 表中的 student01（外键）
      - exams 表中的标准卷 EXAM_ID（外键）
    任一缺失则跳过集成段，mock 段仍可独立运行。
    """
    student_id = await _resolve_student_id()
    if not student_id:
        return False
    try:
        async with AsyncSessionLocal() as session:
            exam_exists = (
                await session.execute(
                    text("SELECT 1 FROM exams WHERE id = :id"),
                    {"id": EXAM_ID},
                )
            ).scalar()
            return bool(exam_exists)
    except Exception:
        return False


async def _self_check_db_status_update() -> bool:
    """
    场景 B1：真实 DB，ai_processing → pending_review。

    模拟 Graph 执行到节点6 时的典型场景：
      上游节点1~5 已完成（预批改 + 薄弱点分析），
      提交记录仍处于 ai_processing（API 提交时写入），
      节点6 负责将其推进到 pending_review，等待教师 HitL 确认。

    验证点：
      - 调用前 status == ai_processing
      - 调用后 status == pending_review
      - 返回值 teacher_notified == True
    """
    # ── B1-1. 准备夹具：模拟 AI 批改进行中的提交 ────────────
    await _seed_submission(status="ai_processing")

    # ── B1-2. 调用节点6 ─────────────────────────────────────
    # 节点内部核心步骤（见 nodes.py notify_teacher_node）：
    #   ① 开启事务，UPDATE status='pending_review', updated_at=NOW()
    #   ② 记录 notify_teacher.done 日志，返回 teacher_notified=True
    before = await _fetch_submission_status(SUBMISSION_ID)
    result = await notify_teacher_node({"submission_id": SUBMISSION_ID})
    after = await _fetch_submission_status(SUBMISSION_ID)

    # ── B1-3. 断言状态机推进 ─────────────────────────────────
    ok = (
        before == "ai_processing"
        and after == "pending_review"
        and result == {"teacher_notified": True}
    )

    print("=== DB 集成（status → pending_review）===")
    print(f"  before   : {before}  (期望 ai_processing)")
    print(f"  after    : {after}  (期望 pending_review)")
    print(f"  return   : {result}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_db_idempotent() -> bool:
    """
    场景 B2：已是 pending_review 时重复调用，仍应保持 pending_review。

    节点当前实现不校验 UPDATE 的 rowcount，也不检查「当前 status 是否允许推进」；
    因此对已是 pending_review 的记录再次调用，应：
      - 不抛异常
      - status 保持 pending_review
      - 仍返回 teacher_notified=True

    这在 Graph 重试 / 幂等恢复场景下是合理行为。
    """
    # ── B2-1. 准备夹具：模拟节点6 已执行过一次 ──────────────
    await _seed_submission(status="pending_review")

    # ── B2-2. 连续调用两次，观察状态与返回值 ─────────────────
    result1 = await notify_teacher_node({"submission_id": SUBMISSION_ID})
    status1 = await _fetch_submission_status(SUBMISSION_ID)
    result2 = await notify_teacher_node({"submission_id": SUBMISSION_ID})
    status2 = await _fetch_submission_status(SUBMISSION_ID)

    # ── B2-3. 断言幂等 ───────────────────────────────────────
    ok = (
        result1 == {"teacher_notified": True}
        and result2 == {"teacher_notified": True}
        and status1 == "pending_review"
        and status2 == "pending_review"
    )

    print("=== DB 集成（幂等重复调用）===")
    print(f"  第1次 status: {status1}  return: {result1}")
    print(f"  第2次 status: {status2}  return: {result2}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_with_mock() -> None:
    """
    汇总全部 mock 单元自检，不依赖 DB / API Key。

    当前仅 1 个 mock 场景；若后续增加「submission_id 缺失」等边界用例，
    在此列表追加即可。
    """
    checks = [await _self_check_mock_sql_and_return()]
    passed = sum(checks)
    print(f"=== mock 单元自检汇总: {passed}/{len(checks)} PASS ===\n")


async def main() -> None:
    """
    先 mock 自检，再跑 DB 集成（若环境未 seed 则自动跳过集成段）。

    真实链路用途：
      确认节点6 在真实 PostgreSQL 上能正确推进 exam_submissions 状态，
      为后续节点7 teacher_review（HitL interrupt）准备好 pending_review 前置条件。
    """

    # ── ⓪ mock 自检（不依赖 DB）────────────────────────────
    # 即使后面 seed 失败，这一步也能单独证明节点6 的 SQL 与返回值正确。
    await _self_check_with_mock()

    # ── ① 检查 DB 前置 ─────────────────────────────────────
    if not await _can_run_db_tests():
        print("=== DB 集成汇总: 已跳过 ===")
        print("  前置: python scripts/seed_data.py")
        print("        python scripts/seed_standard_exam.py\n")
        return

    # ── ② DB 集成：状态推进 ─────────────────────────────────
    # ai_processing → pending_review
    # ── ③ DB 集成：幂等重复调用 ─────────────────────────────
    # pending_review 保持不变，不抛异常
    checks = [
        await _self_check_db_status_update(),
        await _self_check_db_idempotent(),
    ]
    passed = sum(checks)
    print(f"=== DB 集成汇总: {passed}/{len(checks)} PASS ===\n")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    # （不要在已有事件循环里再 run，例如 Jupyter 里需改用 await main()）
    asyncio.run(main())
