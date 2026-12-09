# scripts/manual_tests/part_6/6_10_n9_publish_results_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点9 —— publish_results_node
#
# 目的：
#   验证 publish_results_node 能否：
#     1) 读取 final_results / submission_id / teacher_id / weak_points
#     2) 开启事务，逐题写入 exam_reviews（先删后插，幂等）
#     3) 更新 exam_submissions —— status='published'，写入薄弱点 JSON
#     4) 汇总得分指标，打完成日志
#     5) 返回 structured_output 供上游 API / 前端展示
#
# 节点在 Graph 中的位置：
#   节点8 apply_teacher_decision → 【节点9 publish_results】→ END
#
# 节点9 消费的 State 字段（由节点8 及上游写入）：
#   submission_id      —— 必填，定位 exam_submissions / exam_reviews 归属
#   final_results      —— 节点8 产出的逐题最终结果（含 final_score / teacher_* 等）
#   teacher_decision   —— 可选，从中取 teacher_id 写入 exam_reviews.reviewed_by
#   weak_points        —— 节点5 产出的薄弱点列表，序列化写入 submission
#   weak_points_summary—— 薄弱点文字摘要，写入 submission
#
# structured_output 返回结构（节点9 写回 State，供 API / 前端展示）：
#   {
#     "submission_id": "...",
#     "final_score": 11,          # sum(final_results[*].final_score)
#     "full_score": 11,           # sum(final_results[*].full_score)
#     "score_rate": 1.0,          # final_score / full_score（full_score=0 时为 0）
#     "weak_points": [...],
#     "weak_points_summary": "..."
#   }
#   同时写回 published=True 标记流水线已完成。
#
# exam_reviews 写入约定（对应 nodes.py publish_results_node）：
#   每题先 DELETE 再 INSERT（同一 submission_id + question_id 唯一），保证重复发布幂等；
#   ai_score 取自 final_results[*].score（AI 原始分）；
#   final_score 取自 final_results[*].final_score（教师改分后的最终分）；
#   ai_raw_result 保存整题 dict 的 JSON，便于事后审计。
#
# 本脚本分三段：
#   A. mock 单元自检 —— patch AsyncSessionLocal，验 SQL 参数与返回值（不连 DB）
#   B. 真实 DB 集成 —— 插入 pending_review 提交记录，调用节点后查库验发布结果
#   C. Graph 集成 —— 串联节点8 → 节点9，验 final_results 到入库发布的衔接
#
# 前置（仅真实链路需要；mock 自检可跳过）：
#   python scripts/seed_data.py          # 灌入 student01 / teacher01
#   python scripts/seed_standard_exam.py # 灌入标准卷题目（exam_reviews.question_id 外键）
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_10_n9_publish_results_node.py
#
# 期望输出：
#   === 单元自检（mock 逐题删插 + 发布）=== … PASS
#   === 单元自检（mock 空 final_results）=== … PASS
#   === 单元自检（mock reviewed_by 写入）=== … PASS
#   === mock 单元自检汇总: 3/3 PASS
#   === DB 集成（发布 + exam_reviews）=== … PASS
#   === DB 集成（幂等重复发布）=== … PASS
#   === DB 集成汇总: 2/2 PASS
#   === Graph 集成（n8 → n9 发布）=== … PASS
#   === Graph 集成汇总: 1/1 PASS
# ─────────────────────────────────────────────────────────────

import asyncio
import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点9 从 nodes 导入；mock 段须 patch exam_nodes.AsyncSessionLocal 拦截 SQL
import backend.agents.exam.nodes as exam_nodes
from backend.agents.exam.nodes import (
    apply_teacher_decision_node,  # Graph 段上游节点（产出 final_results）
    publish_results_node,         # 本脚本目标节点
)
from backend.agents.exam.state import ExamState             # Graph State 类型
from backend.dependencies import AsyncSessionLocal          # DB 段真实会话；mock 段被 patch 替换
from langgraph.checkpoint.memory import MemorySaver         # Graph 段 checkpointer（与生产 graph 一致）
from langgraph.graph import END, START, StateGraph
from sqlalchemy import text                                 # DB 段原生 SQL 查询 / 种子数据

# ── 固定测试 ID（DB 段须与 seed 脚本数据对齐）────────────────
EXAM_ID = "e0000001-0000-0000-0000-000000000001"       # seed_standard_exam.py 标准卷
TENANT = "tenant_default"                              # 多租户标识
SUBMISSION_ID = "a0000001-0000-0000-0000-000000000001" # 固定提交 ID（须为合法 UUID）
STUDENT_ID = "u0000001-0000-0000-0000-000000000001"    # Graph 段 state 需要，节点9 本身不消费

# seed_standard_exam.py 中标准卷前两题（exam_reviews.question_id 外键须为合法 UUID）
Q1_ID = "e0000001-0000-0000-0000-0000000000a1"  # 单选题，AI 满分 5
Q2_ID = "e0000001-0000-0000-0000-0000000000a2"  # 多选题，满分 6，需人工复核

# mock 段用短 id（不连 DB，无外键约束；与 6_10_n8 脚本 mock 题 id 保持一致）
MOCK_Q1 = "q-001"
MOCK_Q2 = "q-002"

# 节点5 产出的薄弱点样例（节点9 原样序列化写入 exam_submissions.weak_points）
WEAK_POINTS = [
    {
        "knowledge_tag": "Java集合",       # 薄弱知识点标签
        "wrong_count": 1,                  # 该知识点错题数
        "question_nos": [2],               # 涉及题号列表
        "suggestion": "复习 HashMap 与 ArrayList 特性",
    }
]
WEAK_POINTS_SUMMARY = "主要薄弱点在 Java 集合相关题目。"


def _mock_final_results() -> list[dict]:
    """
    构造 mock 段用的 final_results（短 question_id，不连 DB）。

    覆盖两种典型题型：
      q-001 —— approve 路径：final_score == AI score，needs_review=False
      q-002 —— modify 路径：含 teacher_score / teacher_comment，needs_review=True

    字段与节点8 产出结构一致，节点9 按字段映射写入 exam_reviews 各列。
    """
    return [
        {
            "question_id": MOCK_Q1,
            "question_no": 1,
            "question_type": "single_choice",
            "knowledge_tag": "Java基础",
            "student_answer": "A",
            "score": 5,              # AI 原始分 → exam_reviews.ai_score
            "ai_feedback": "回答正确",
            "final_score": 5,        # 最终分（approve 路径 = score）
            "full_score": 5,         # 该题满分 → structured_output.full_score 累加
            "needs_review": False,
        },
        {
            "question_id": MOCK_Q2,
            "question_no": 2,
            "question_type": "multi_choice",
            "knowledge_tag": "Java集合",
            "student_answer": "AC",
            "score": 4,              # AI 原始分 4，教师改至 6
            "ai_feedback": "漏选 D",
            "teacher_score": 6,      # 节点8 modify 写入
            "teacher_comment": "核心思路正确，酌情加分",
            "final_score": 6,        # 节点8 合并后的最终分
            "full_score": 6,
            "needs_review": True,    # 曾需人工复核，入库保留标记
        },
    ]


def _db_final_results(*, q2_final_score: int = 6) -> list[dict]:
    """
    构造 DB 段用的 final_results（标准卷真实 question_id，满足外键约束）。

    参数 q2_final_score：
      场景 B1 默认 6（首次发布）；
      场景 B2 第二次发布改为 8，验证幂等更新后库中分数正确。
    """
    return [
        {
            "question_id": Q1_ID,
            "question_no": 1,
            "question_type": "single_choice",
            "knowledge_tag": "Java基础",
            "student_answer": "A",
            "score": 5,
            "ai_feedback": "回答正确",
            "final_score": 5,
            "full_score": 5,
            "needs_review": False,
        },
        {
            "question_id": Q2_ID,
            "question_no": 2,
            "question_type": "multi_choice",
            "knowledge_tag": "Java集合",
            "student_answer": "AC",
            "score": 4,
            "ai_feedback": "漏选 D",
            "teacher_score": q2_final_score,
            "teacher_comment": "核心思路正确，酌情加分",
            "final_score": q2_final_score,
            "full_score": 6,
            "needs_review": True,
        },
    ]


def _base_state(
    *,
    final_results: list[dict] | None = None,
    teacher_id: str | None = "teacher-001",
    weak_points: list | None = None,
) -> dict:
    """
    构造节点9 最小输入 State。

    节点9 实际消费：
      - submission_id（必填）
      - final_results（逐题入库 exam_reviews）
      - teacher_decision.teacher_id（写入 reviewed_by，可为 None）
      - weak_points / weak_points_summary（写入 exam_submissions）

    参数 teacher_id=None 时省略 teacher_decision，模拟无教师介入的边界场景。
    所有 list 字段 deepcopy，避免多测试用例共享引用导致断言互相污染。
    """
    state = {
        "submission_id": SUBMISSION_ID,
        "final_results": copy.deepcopy(final_results if final_results is not None else _mock_final_results()),
        "weak_points": copy.deepcopy(weak_points if weak_points is not None else WEAK_POINTS),
        "weak_points_summary": WEAK_POINTS_SUMMARY,
    }
    if teacher_id is not None:
        # 节点9 只读取 teacher_decision.teacher_id，不消费 action / modifications
        state["teacher_decision"] = {"teacher_id": teacher_id}
    return state


# ──────────────────────────────────────────────────────────────
# Mock 夹具：模拟 AsyncSessionLocal
# ──────────────────────────────────────────────────────────────
# publish_results_node 内部 `async with AsyncSessionLocal() as session` 访问数据库；
# mock 段 patch 模块级 AsyncSessionLocal，使 execute 调用被记录而不真正连库。
#
# _FakeSession 需同时支持：
#   - async with AsyncSessionLocal() as session   → __aenter__ 返回 session
#   - async with session.begin()                  → begin() 返回 self 作为上下文管理器
# 这样节点9 的事务代码路径与生产一致，仅底层 SQL 被拦截。


class _FakeSession:
    """记录每次 session.execute(statement, params) 调用，供断言 SQL 类型与参数。"""

    def __init__(self) -> None:
        # (SQLAlchemy text 对象, 参数字典) 按调用顺序追加
        self.calls: list[tuple[object, dict | None]] = []

    async def execute(self, statement, params=None):
        self.calls.append((statement, params))

    def begin(self):
        # session.begin() 在节点9 中作为 async context manager 使用
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeSessionLocal:
    """
    可调用 + 异步上下文管理器，模拟 AsyncSessionLocal 工厂。

    publish_results_node 用法：async with AsyncSessionLocal() as session
    因此须实现 __call__（可选）与 __aenter__/__aexit__。
    """

    def __init__(self) -> None:
        self.session = _FakeSession()

    def __call__(self):
        return self

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *args):
        return False


@contextmanager
def _patch_session_local(fake: _FakeSessionLocal):
    """
    临时替换 exam_nodes.AsyncSessionLocal，退出 with 块时还原。

    为何 patch 模块级引用：
      publish_results_node 在模块顶部 `from backend.dependencies import AsyncSessionLocal`，
      但运行时通过 exam_nodes.AsyncSessionLocal 访问（与 nodes.py 内部引用一致），
      测试须替换 exam_nodes.AsyncSessionLocal 才能拦截 SQL。

    yield fake.session：
      供断言方读取 .calls 列表，统计 DELETE / INSERT / UPDATE 次数与参数。
    """
    orig = exam_nodes.AsyncSessionLocal
    try:
        exam_nodes.AsyncSessionLocal = fake
        yield fake.session
    finally:
        exam_nodes.AsyncSessionLocal = orig


def _sql_text(stmt: object) -> str:
    """将 SQLAlchemy statement 转为大写字符串，便于子串匹配 SQL 类型。"""
    return str(stmt).upper()


def _count_sql_ops(calls: list[tuple[object, dict | None]]) -> dict[str, int]:
    """
    统计 mock session 中 DELETE / INSERT / UPDATE 各执行几次。

    节点9 对 N 道题的预期调用次数：
      DELETE = N（每题先删）
      INSERT = N（每题再插）
      UPDATE = 1（最后更新 exam_submissions 为 published）
    """
    counts = {"DELETE": 0, "INSERT": 0, "UPDATE": 0}
    for stmt, _ in calls:
        sql = _sql_text(stmt)
        if "DELETE FROM EXAM_REVIEWS" in sql:
            counts["DELETE"] += 1
        elif "INSERT INTO EXAM_REVIEWS" in sql:
            counts["INSERT"] += 1
        elif "UPDATE EXAM_SUBMISSIONS" in sql:
            counts["UPDATE"] += 1
    return counts


# ──────────────────────────────────────────────────────────────
# A. mock 单元自检
# ──────────────────────────────────────────────────────────────


async def _self_check_mock_publish_and_return() -> bool:
    """
    场景 A1：2 题发布 —— 每题 DELETE+INSERT，最后 UPDATE submission，返回值正确。

    对应 nodes.py 步骤②③：
      for r in final_results: DELETE + INSERT exam_reviews
      UPDATE exam_submissions SET status='published'

    验证点：
      - execute 共 5 次（2 DELETE + 2 INSERT + 1 UPDATE）
      - structured_output 汇总分 5+6=11，得分率 1.0
      - UPDATE 参数中 weak_points JSON 与 State 一致
      - published == True
    """
    fake_local = _FakeSessionLocal()
    state = _base_state()

    # ── A1-1. patch 数据库，直接调用节点9 ───────────────────
    with _patch_session_local(fake_local) as session:
        result = await publish_results_node(state)

    # ── A1-2. 统计 SQL 操作次数 ─────────────────────────────
    ops = _count_sql_ops(session.calls)
    output = result.get("structured_output") or {}
    ok = (
        result.get("published") is True
        and output.get("submission_id") == SUBMISSION_ID
        and output.get("final_score") == 11      # q-001(5) + q-002(6)
        and output.get("full_score") == 11
        and output.get("score_rate") == 1.0
        and output.get("weak_points_summary") == WEAK_POINTS_SUMMARY
        and len(output.get("weak_points") or []) == 1
        and ops == {"DELETE": 2, "INSERT": 2, "UPDATE": 1}
    )

    # ── A1-3. 深入断言 UPDATE 语句绑定的薄弱点参数 ───────────
    if ok:
        update_params = next(
            p for stmt, p in session.calls if "UPDATE EXAM_SUBMISSIONS" in _sql_text(stmt)
        )
        ok = (
            update_params["submission_id"] == SUBMISSION_ID
            and json.loads(update_params["weak_points"]) == WEAK_POINTS
            and update_params["weak_points_summary"] == WEAK_POINTS_SUMMARY
        )

    print("=== 单元自检（mock 逐题删插 + 发布）===")
    print(f"  SQL ops  : {ops}  (期望 DELETE=2 INSERT=2 UPDATE=1)")
    print(f"  output   : final_score={output.get('final_score')} score_rate={output.get('score_rate')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_mock_empty_final_results() -> bool:
    """
    场景 A2：final_results 为空 —— 仅 UPDATE submission，得分率为 0。

    边界场景：上游异常导致无逐题结果，节点9 仍应：
      - 跳过 exam_reviews 循环（0 DELETE / 0 INSERT）
      - 仍将 submission 标记为 published
      - structured_output 中 final_score / full_score / score_rate 均为 0
    """
    fake_local = _FakeSessionLocal()
    state = _base_state(final_results=[], weak_points=[])

    with _patch_session_local(fake_local) as session:
        result = await publish_results_node(state)

    ops = _count_sql_ops(session.calls)
    output = result.get("structured_output") or {}
    ok = (
        ops == {"DELETE": 0, "INSERT": 0, "UPDATE": 1}  # 无逐题，仅更新 submission
        and output.get("final_score") == 0
        and output.get("full_score") == 0
        and output.get("score_rate") == 0                 # 避免除零，节点9 返回 0
        and output.get("weak_points") == []
    )

    print("=== 单元自检（mock 空 final_results）===")
    print(f"  SQL ops  : {ops}  (期望仅 UPDATE=1)")
    print(f"  score_rate: {output.get('score_rate')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_mock_reviewed_by() -> bool:
    """
    场景 A3：teacher_decision.teacher_id 写入 exam_reviews.reviewed_by。

    对应 nodes.py INSERT 参数：
      "reviewed_by": teacher_id   # 来自 state["teacher_decision"]["teacher_id"]
      "ai_score": r.get("score")  # AI 原始分，非 final_score

    验证点：
      - 每条 INSERT 的 reviewed_by == teacher_id（含 approve 题也写入）
      - q-002 的 ai_score=4（AI 分）vs final_score=6（教师改分后）
    """
    teacher_id = "teacher-uuid-001"
    fake_local = _FakeSessionLocal()
    state = _base_state(teacher_id=teacher_id)

    with _patch_session_local(fake_local) as session:
        await publish_results_node(state)

    # 提取所有 INSERT 的参数 dict，按 question_id 断言字段映射
    insert_calls = [
        p for stmt, p in session.calls if "INSERT INTO EXAM_REVIEWS" in _sql_text(stmt)
    ]
    ok = len(insert_calls) == 2 and all(p.get("reviewed_by") == teacher_id for p in insert_calls)

    q2_insert = next(p for p in insert_calls if p["question_id"] == MOCK_Q2)
    if ok:
        ok = (
            q2_insert.get("ai_score") == 4          # 映射自 final_results[*].score
            and q2_insert.get("final_score") == 6   # 映射自 final_results[*].final_score
            and q2_insert.get("teacher_score") == 6
            and q2_insert.get("teacher_comment") == "核心思路正确，酌情加分"
            and q2_insert.get("needs_review") is True
        )

    print("=== 单元自检（mock reviewed_by 写入）===")
    print(f"  insert 条数: {len(insert_calls)}  reviewed_by: {insert_calls[0].get('reviewed_by') if insert_calls else None}")
    print(f"  q-002 final_score: {q2_insert.get('final_score') if insert_calls else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_with_mock() -> None:
    """顺序执行 A1~A3 mock 场景，汇总 PASS 数。"""
    checks = [
        await _self_check_mock_publish_and_return(),
        await _self_check_mock_empty_final_results(),
        await _self_check_mock_reviewed_by(),
    ]
    passed = sum(checks)
    print(f"=== mock 单元自检汇总: {passed}/{len(checks)} PASS ===\n")


# ──────────────────────────────────────────────────────────────
# B. 真实 DB 集成
# ──────────────────────────────────────────────────────────────
# DB 段依赖 seed_data.py（users）与 seed_standard_exam.py（exams / questions）。
# _can_run_db_tests() 在 main 入口预检，不满足前置则跳过 B、C 段并打印提示。


async def _resolve_student_id() -> str | None:
    """从 seed 数据解析 student01 的 UUID；查库失败返回 None。"""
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


async def _resolve_teacher_id() -> str | None:
    """从 seed 数据解析 teacher01 的 UUID；写入 reviewed_by 断言用。"""
    try:
        async with AsyncSessionLocal() as session:
            tid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username='teacher01' LIMIT 1")
                )
            ).scalar()
            return str(tid) if tid else None
    except Exception as e:
        print(f"  resolve_teacher_id 查库失败: {e}")
        return None


async def _can_run_db_tests() -> bool:
    """
    预检 DB 段 / Graph 段能否运行。

    须同时满足：
      - users 表存在 student01、teacher01
      - exams 表存在 EXAM_ID 标准卷
      - questions 表存在 Q1_ID、Q2_ID（exam_reviews 外键）
    """
    student_id = await _resolve_student_id()
    teacher_id = await _resolve_teacher_id()
    if not student_id or not teacher_id:
        return False
    try:
        async with AsyncSessionLocal() as session:
            exam_exists = (
                await session.execute(
                    text("SELECT 1 FROM exams WHERE id = :id"),
                    {"id": EXAM_ID},
                )
            ).scalar()
            q_exists = (
                await session.execute(
                    text("SELECT COUNT(*) FROM questions WHERE id IN (:q1, :q2)"),
                    {"q1": Q1_ID, "q2": Q2_ID},
                )
            ).scalar()
            return bool(exam_exists) and int(q_exists or 0) == 2
    except Exception:
        return False


async def _seed_submission(*, status: str = "pending_review") -> None:
    """
    准备测试提交记录，每个 DB / Graph 场景调用前先重置。

    清理策略：
      1) 按固定 SUBMISSION_ID 删除（上次测试残留）
      2) 按 exam_id + student_id 删除（避免 UNIQUE 冲突）
      3) 插入新 submission，默认 status=pending_review（节点6 产出状态）

    exam_reviews 通过 submission_id 外键级联删除，无需单独清理。
    """
    student_id = await _resolve_student_id()
    if not student_id:
        raise RuntimeError("未找到 student01")

    async with AsyncSessionLocal() as session:
        # 清理固定 ID 的残留提交
        await session.execute(
            text("DELETE FROM exam_submissions WHERE id = :id"),
            {"id": SUBMISSION_ID},
        )
        # 清理同卷同生的历史提交（防止 UNIQUE(exam_id, student_id) 冲突）
        await session.execute(
            text("""
                DELETE FROM exam_submissions
                WHERE exam_id = :exam_id AND student_id = :sid
            """),
            {"exam_id": EXAM_ID, "sid": student_id},
        )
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


async def _fetch_submission_published() -> dict | None:
    """查库读取 submission 发布态字段，供 B / C 段断言 status / weak_points / published_at。"""
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                text("""
                    SELECT status, weak_points, weak_points_summary, published_at
                    FROM exam_submissions
                    WHERE id = :id
                """),
                {"id": SUBMISSION_ID},
            )
        ).mappings().first()
        return dict(row) if row else None


async def _fetch_reviews() -> list[dict]:
    """查库读取 exam_reviews 逐题记录，按 question_id 排序便于断言。"""
    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(
                text("""
                    SELECT question_id::text, ai_score, final_score,
                           teacher_score, teacher_comment, reviewed_by::text,
                           needs_review, ai_raw_result
                    FROM exam_reviews
                    WHERE submission_id = :id
                    ORDER BY question_id
                """),
                {"id": SUBMISSION_ID},
            )
        ).mappings().all()
        return [dict(r) for r in rows]


async def _self_check_db_publish() -> bool:
    """
    场景 B1：真实 DB 发布 —— exam_reviews 逐题入库 + submission 变为 published。

    与 mock 段 A1 的区别：
      - 不 patch AsyncSessionLocal，真实写入 PostgreSQL
      - 使用标准卷 UUID 作为 question_id（满足外键）
      - 发布后 SELECT 验库，而非统计 execute 次数

    模拟节点8 已产出 final_results，节点9 负责落库发布。
    """
    teacher_id = await _resolve_teacher_id()
    await _seed_submission(status="pending_review")

    state = _base_state(
        final_results=_db_final_results(),
        teacher_id=teacher_id,
        weak_points=WEAK_POINTS,
    )

    # ── B1-1. 调用节点9 并查库 ───────────────────────────────
    result = await publish_results_node(state)
    submission = await _fetch_submission_published()
    reviews = await _fetch_reviews()
    output = result.get("structured_output") or {}

    q1 = next((r for r in reviews if r["question_id"] == Q1_ID), None)
    q2 = next((r for r in reviews if r["question_id"] == Q2_ID), None)

    # PostgreSQL JSONB 字段读回可能是 str，需 json.loads 再比较
    weak_points_db = submission.get("weak_points") if submission else None
    if isinstance(weak_points_db, str):
        weak_points_db = json.loads(weak_points_db)

    # ── B1-2. 综合断言：返回值 + submission 状态 + 逐题 review ─
    ok = (
        result.get("published") is True
        and submission is not None
        and submission.get("status") == "published"
        and submission.get("published_at") is not None
        and submission.get("weak_points_summary") == WEAK_POINTS_SUMMARY
        and weak_points_db == WEAK_POINTS
        and len(reviews) == 2
        and q1 is not None
        and q2 is not None
        and q1.get("final_score") == 5
        and q2.get("final_score") == 6
        and q2.get("teacher_score") == 6
        and q2.get("needs_review") is True
        and str(q2.get("reviewed_by")) == teacher_id
        and output.get("final_score") == 11
        and output.get("full_score") == 11
    )

    print("=== DB 集成（发布 + exam_reviews）===")
    print(f"  status   : {submission.get('status') if submission else None}  (期望 published)")
    print(f"  reviews  : {len(reviews)} 条  (期望 2)")
    print(f"  output   : {output}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_db_idempotent() -> bool:
    """
    场景 B2：重复发布 —— 先删后插，仍保持每题 1 行，分数可更新。

    验证 nodes.py「先 DELETE 再 INSERT」幂等策略：
      第一次发布 q2.final_score=6 → 库中 2 行
      第二次发布 q2.final_score=8 → 仍 2 行（非 4 行），q2 分数更新为 8

    对应生产场景：教师重复点击「发布」或 Graph 重试不应产生重复 review 记录。
    """
    teacher_id = await _resolve_teacher_id()
    await _seed_submission(status="pending_review")

    state_v1 = _base_state(
        final_results=_db_final_results(q2_final_score=6),
        teacher_id=teacher_id,
    )
    state_v2 = _base_state(
        final_results=_db_final_results(q2_final_score=8),
        teacher_id=teacher_id,
    )

    # 连续两次发布同一 submission
    await publish_results_node(state_v1)
    await publish_results_node(state_v2)

    reviews = await _fetch_reviews()
    q2 = next((r for r in reviews if r["question_id"] == Q2_ID), None)

    ok = len(reviews) == 2 and q2 is not None and q2.get("final_score") == 8

    print("=== DB 集成（幂等重复发布）===")
    print(f"  reviews  : {len(reviews)} 条  (期望仍为 2)")
    print(f"  q2 final : {q2.get('final_score') if q2 else None}  (期望 8)")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


# ──────────────────────────────────────────────────────────────
# C. Graph 集成：n8 apply_teacher_decision → n9 publish_results
# ──────────────────────────────────────────────────────────────
# Graph 段拓扑：START → apply_teacher_decision → publish_results → END
#
# 与 mock 段 A 的区别：
#   - final_results 不由测试直接构造，而由节点8 从 pre_review_summary + teacher_decision 合并
#   - 节点9 从 Graph State 读取节点8 写回的 final_results 后入库
# 与 DB 段 B 的区别：
#   - 多验一层 n8→n9 的 State 传递（teacher_comment 等字段经节点8 写入 final_results）


def _pre_review_summary() -> dict:
    """
    构造 Graph 段用的 pre_review_summary（节点4 产出格式）。

    节点8 读取 by_question 合并 teacher_decision，产出 final_results；
    字段须含 question_type / knowledge_tag 等，节点9 INSERT 时需要。
    """
    return {
        "by_question": [
            {
                "question_id": Q1_ID,
                "question_no": 1,
                "question_type": "single_choice",
                "knowledge_tag": "Java基础",
                "score": 5,
                "full_score": 5,
                "comment": "正确",
            },
            {
                "question_id": Q2_ID,
                "question_no": 2,
                "question_type": "multi_choice",
                "knowledge_tag": "Java集合",
                "score": 4,
                "full_score": 6,
                "comment": "漏选",
            },
        ],
        "total_score": 9,
        "full_score": 11,
        "needs_review_count": 1,
    }


def _build_apply_publish_graph():
    """
    构造 apply_teacher_decision → publish_results 最小测试图。

    拓扑：START → apply_teacher_decision → publish_results → END

    checkpointer=MemorySaver()：
      与生产 graph.py 一致；本段无 interrupt，但保持 compile 配置相同。

    生产环境 graph.py 还包含节点1~7，本脚本只隔离测 n8→n9 衔接。
    """
    builder = StateGraph(ExamState)
    builder.add_node("apply_teacher_decision", apply_teacher_decision_node)
    builder.add_node("publish_results", publish_results_node)
    builder.add_edge(START, "apply_teacher_decision")
    builder.add_edge("apply_teacher_decision", "publish_results")
    builder.add_edge("publish_results", END)
    return builder.compile(checkpointer=MemorySaver())


async def _self_check_graph_apply_to_publish() -> bool:
    """
    场景 C1：Graph 串联 n8 modify → n9，验 State 传递与 DB 发布。

    流程：
      1) graph_state 携带 pre_review_summary + teacher_decision(action=modify)
      2) 节点8 合并改分 → 写回 final_results（q2 final_score=6, teacher_comment 更新）
      3) 节点9 读取 final_results → 入库 exam_reviews + 发布 submission
      4) 查库断言 q2 的 final_score 与 teacher_comment 来自节点8 合并结果

    与 mock 段区别：final_results 由节点8 动态产出，非测试直接构造。
    """
    teacher_id = await _resolve_teacher_id()
    await _seed_submission(status="pending_review")

    graph = _build_apply_publish_graph()
    config = {"configurable": {"thread_id": "test-n9-graph-001"}}
    graph_state = {
        "submission_id": SUBMISSION_ID,
        "student_id": STUDENT_ID,
        "pre_review_summary": _pre_review_summary(),
        "weak_points": WEAK_POINTS,
        "weak_points_summary": WEAK_POINTS_SUMMARY,
        # 模拟节点7 interrupt resume 后写入的 teacher_decision
        "teacher_decision": {
            "action": "modify",
            "modifications": [
                {"question_id": Q2_ID, "new_score": 6, "comment": "Graph 路径教师改分"},
            ],
            "teacher_id": teacher_id,
        },
    }

    # ── C1-1. 一次 ainvoke 走完 n8 → n9 ─────────────────────
    final = await graph.ainvoke(graph_state, config=config)
    reviews = await _fetch_reviews()
    submission = await _fetch_submission_published()
    q2 = next((r for r in reviews if r["question_id"] == Q2_ID), None)

    # ── C1-2. 断言 Graph 终态 + DB 落库一致 ─────────────────
    ok = (
        final.get("published") is True
        and (final.get("structured_output") or {}).get("final_score") == 11
        and submission is not None
        and submission.get("status") == "published"
        and q2 is not None
        and q2.get("final_score") == 6
        and q2.get("teacher_comment") == "Graph 路径教师改分"  # 节点8 写入 → 节点9 入库
    )

    print("=== Graph 集成（n8 → n9 发布）===")
    print(f"  published: {final.get('published')}")
    print(f"  q2       : final_score={q2.get('final_score') if q2 else None}"
          f" comment={q2.get('teacher_comment') if q2 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def main() -> None:
    """
    测试入口：A（mock）→ 预检 → B（DB）→ C（Graph）。

    mock 段始终运行；DB / Graph 段依赖 seed 数据，
    _can_run_db_tests() 不满足时跳过并打印前置命令提示。
    """
    # ── A. mock 自检（不依赖 DB，patch AsyncSessionLocal）──
    await _self_check_with_mock()

    if not await _can_run_db_tests():
        print("=== DB 集成汇总: 已跳过 ===")
        print("  前置: python scripts/seed_data.py")
        print("        python scripts/seed_standard_exam.py\n")
        print("=== Graph 集成汇总: 已跳过（依赖 DB）===\n")
        return

    # ── B. DB 集成（真实 PostgreSQL 写入 + 查库断言）────────
    db_checks = [
        await _self_check_db_publish(),
        await _self_check_db_idempotent(),
    ]
    db_passed = sum(db_checks)
    print(f"=== DB 集成汇总: {db_passed}/{len(db_checks)} PASS ===\n")

    # ── C. Graph 集成（n8 → n9 串联 + DB 验发布结果）────────
    graph_checks = [await _self_check_graph_apply_to_publish()]
    graph_passed = sum(graph_checks)
    print(f"=== Graph 集成汇总: {graph_passed}/{len(graph_checks)} PASS ===\n")


if __name__ == "__main__":
    asyncio.run(main())
