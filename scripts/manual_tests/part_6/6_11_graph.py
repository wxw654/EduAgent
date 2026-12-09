# scripts/manual_tests/part_6/6_11_graph.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改完整 Graph（9 节点线性链 + 节点7 interrupt 恢复）
#
# 目的：
#   验证 build_exam_graph() 编译的全链路能否：
#     1) 从 Word 解析 → 加载题目 → 三轨批改 → 汇总 → 薄弱点分析
#     2) notify_teacher 将 submission 推进到 pending_review
#     3) teacher_review interrupt 暂停，MemorySaver 持久化 State
#     4) Command(resume=decision) 恢复后 apply_teacher_decision → publish_results
#     5) 最终写入 exam_reviews，submission 变为 published
#
# Graph 拓扑（与 backend/agents/exam/graph.py 一致）：
#   START → parse_word → load_questions_meta → run_three_tracks
#        → aggregate_results → analyze_weak_points → notify_teacher
#        → teacher_review（interrupt）→ apply_teacher_decision → publish_results → END
#
# 本脚本分两个端到端场景：
#   A. approve 路径 —— 教师直接确认 AI 预批改，验发布入库
#   B. modify 路径  —— 教师改分后发布，验 exam_reviews 分数更新
#
# 前置（须全部满足，否则跳过 DB 集成并打印提示）：
#   python scripts/seed_data.py           # student01 / teacher01
#   python scripts/seed_standard_exam.py  # 标准卷 5 题
#   backend/agents/exam/student_answer.docx  # 样例答卷
#   .env.local 配置 DEEPSEEK_API_KEY（简答/代码轨走 LLM）
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_11_graph.py
#
# 期望输出：
#   === 端到端（approve + interrupt 暂停态）=== … PASS
#   === 端到端（approve 发布入库）=== … PASS
#   === 端到端（modify 改分发布）=== … PASS
#   === 全链路 Graph 集成汇总: 3/3 PASS ===
# ─────────────────────────────────────────────────────────────

import asyncio
import json
import sys
import uuid
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from langgraph.types import Command
from sqlalchemy import text

from backend.agents.exam.graph import build_exam_graph
from backend.core.memory import build_config
from backend.dependencies import AsyncSessionLocal

# ── 固定测试 ID（与 seed 脚本对齐）────────────────────────────
EXAM_ID = "e0000001-0000-0000-0000-000000000001"
TENANT = "tenant_default"
Q2_ID = "e0000001-0000-0000-0000-0000000000a2"  # 多选题，常用于 modify 改分

DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

graph = build_exam_graph()


# ──────────────────────────────────────────────────────────────
# 前置检查与 DB 辅助
# ──────────────────────────────────────────────────────────────


async def _resolve_user_id(username: str) -> str | None:
    """从 seed 数据解析用户 UUID。"""
    try:
        async with AsyncSessionLocal() as session:
            uid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username = :name LIMIT 1"),
                    {"name": username},
                )
            ).scalar()
            return str(uid) if uid else None
    except Exception as e:
        print(f"  resolve_user_id({username}) 失败: {e}")
        return None


async def _can_run_tests() -> tuple[bool, str]:
    """
    预检能否跑全链路集成。

    须同时满足：docx 存在、student01/teacher01、标准卷、questions 外键。
    """
    if not DOCX.is_file():
        return False, f"缺少样例答卷: {DOCX}"

    student_id = await _resolve_user_id("student01")
    teacher_id = await _resolve_user_id("teacher01")
    if not student_id or not teacher_id:
        return False, "users 表缺少 student01 或 teacher01"

    try:
        async with AsyncSessionLocal() as session:
            exam_exists = (
                await session.execute(
                    text("SELECT 1 FROM exams WHERE id = :id"),
                    {"id": EXAM_ID},
                )
            ).scalar()
            q_count = (
                await session.execute(
                    text("SELECT COUNT(*) FROM questions WHERE exam_id = :id"),
                    {"id": EXAM_ID},
                )
            ).scalar()
            if not exam_exists:
                return False, f"exams 表缺少标准卷 {EXAM_ID}"
            if int(q_count or 0) < 5:
                return False, f"questions 不足 5 题（当前 {q_count}）"
    except Exception as e:
        return False, f"数据库不可用: {e}"

    return True, ""


async def _prepare_submission(*, student_id: str, submission_id: str) -> None:
    """
    清理并插入新的 exam_submissions 记录。

    清理 exam_reviews（FK）→ exam_submissions，避免 UNIQUE(exam_id, student_id) 冲突。
    """
    async with AsyncSessionLocal() as session:
        async with session.begin():
            await session.execute(
                text("""
                    DELETE FROM exam_reviews
                    WHERE submission_id IN (
                        SELECT id FROM exam_submissions
                        WHERE exam_id = :exam_id AND student_id = :student_id
                    )
                """),
                {"exam_id": EXAM_ID, "student_id": student_id},
            )
            await session.execute(
                text("DELETE FROM exam_submissions WHERE id = :id"),
                {"id": submission_id},
            )
            await session.execute(
                text("""
                    DELETE FROM exam_submissions
                    WHERE exam_id = :exam_id AND student_id = :student_id
                """),
                {"exam_id": EXAM_ID, "student_id": student_id},
            )
            await session.execute(
                text("""
                    INSERT INTO exam_submissions
                        (id, exam_id, student_id, tenant_id, status, submitted_at)
                    VALUES
                        (:id, :exam_id, :student_id, :tenant, 'ai_processing', NOW())
                """),
                {
                    "id": submission_id,
                    "exam_id": EXAM_ID,
                    "student_id": student_id,
                    "tenant": TENANT,
                },
            )


async def _fetch_submission(submission_id: str) -> dict | None:
    """查 submission 状态与薄弱点字段。"""
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                text("""
                    SELECT status, weak_points, weak_points_summary, published_at
                    FROM exam_submissions
                    WHERE id = :id
                """),
                {"id": submission_id},
            )
        ).mappings().first()
        return dict(row) if row else None


async def _fetch_reviews(submission_id: str) -> list[dict]:
    """查 exam_reviews 逐题记录。"""
    async with AsyncSessionLocal() as session:
        rows = (
            await session.execute(
                text("""
                    SELECT question_id::text, question_type,
                           ai_score, final_score, teacher_score,
                           teacher_comment, reviewed_by::text, needs_review
                    FROM exam_reviews
                    WHERE submission_id = :id
                    ORDER BY question_id
                """),
                {"id": submission_id},
            )
        ).mappings().all()
        return [dict(r) for r in rows]


def _build_initial_state(
    *,
    submission_id: str,
    student_id: str,
) -> dict:
    """构造 Graph 启动时的最小 initial_state。"""
    return {
        "messages": [],
        "word_file_path": str(DOCX),
        "exam_id": EXAM_ID,
        "submission_id": submission_id,
        "student_id": student_id,
        "tenant_id": TENANT,
        "session_id": submission_id,  # 与 build_config 一致，一次提交一条检查点链
        "teacher_decision": None,
        "fallback_used": False,
        "sandbox_skipped": False,
    }


def _print_pre_review_summary(summary: dict) -> None:
    """打印 AI 预批改摘要。"""
    print(f"  AI 预评总分 : {summary.get('total_score')} / {summary.get('full_score')}")
    print(f"  得分率      : {summary.get('score_rate')}")
    print(f"  需复核题数  : {summary.get('needs_review_count')}")
    by_q = summary.get("by_question") or []
    print(f"  逐题条数    : {len(by_q)}")
    for q in by_q[:3]:
        review = " [需复核]" if q.get("needs_review") else ""
        print(
            f"    第{q.get('question_no')}题 [{q.get('question_type')}] "
            f"{q.get('score')}/{q.get('full_score')}{review}"
        )
    if len(by_q) > 3:
        print(f"    ... 共 {len(by_q)} 题")


def _assert_pause_state(result: dict, snapshot, submission: dict | None) -> bool:
    """断言 interrupt 暂停时的 Graph State 与 DB 状态。"""
    summary = result.get("pre_review_summary") or {}
    by_q = summary.get("by_question") or []

    paused = bool(snapshot.next) or bool(snapshot.tasks)
    parsed_ok = len(result.get("parsed_questions") or []) >= 1
    summary_ok = (
        summary.get("full_score", 0) > 0
        and len(by_q) >= 1
        and summary.get("total_score") is not None
    )
    notified_ok = result.get("teacher_notified") is True
    not_resumed = result.get("teacher_decision") is None
    weak_ok = "weak_points_summary" in result
    db_pending = submission is not None and submission.get("status") == "pending_review"

    return (
        paused
        and parsed_ok
        and summary_ok
        and notified_ok
        and not_resumed
        and weak_ok
        and db_pending
    )


def _assert_published_state(
    result: dict,
    submission: dict | None,
    reviews: list[dict],
    *,
    expected_review_count: int,
    teacher_id: str | None = None,
) -> bool:
    """断言 approve 路径发布后的终态。"""
    output = result.get("structured_output") or {}
    final = result.get("final_results") or []

    weak_points_db = submission.get("weak_points") if submission else None
    if isinstance(weak_points_db, str):
        try:
            weak_points_db = json.loads(weak_points_db)
        except json.JSONDecodeError:
            weak_points_db = None

    total_from_final = sum(r.get("final_score", 0) for r in final)
    total_from_output = output.get("final_score", 0)

    reviewed_ok = True
    if teacher_id and reviews:
        reviewed_ok = all(
            str(r.get("reviewed_by") or "") == teacher_id for r in reviews
        )

    return (
        result.get("published") is True
        and output.get("published") is True
        and submission is not None
        and submission.get("status") == "published"
        and submission.get("published_at") is not None
        and len(final) == expected_review_count
        and len(reviews) == expected_review_count
        and total_from_final == total_from_output
        and output.get("full_score", 0) > 0
        and reviewed_ok
        and isinstance(weak_points_db, list)
    )


# ──────────────────────────────────────────────────────────────
# 场景 A：approve 全链路（含 interrupt 暂停态断言）
# ──────────────────────────────────────────────────────────────


async def _self_check_full_graph_approve() -> tuple[bool, bool]:
    """
    场景 A：完整 Graph approve 路径。

    返回 (pause_ok, publish_ok)：
      1) 第一次 ainvoke 跑到 interrupt，断言暂停态 State + DB pending_review
      2) Command(resume=approve) 恢复，断言 published + exam_reviews 入库
    """
    student_id = await _resolve_user_id("student01")
    teacher_id = await _resolve_user_id("teacher01")
    if not student_id or not teacher_id:
        return False, False

    submission_id = str(uuid.uuid4())
    await _prepare_submission(student_id=student_id, submission_id=submission_id)

    config = build_config(student_id, submission_id)
    initial_state = _build_initial_state(
        submission_id=submission_id,
        student_id=student_id,
    )

    # ── A-1. 第一次 ainvoke：跑到 interrupt ───────────────────
    print("  [1/2] 第一次 ainvoke → interrupt 暂停...")
    result1 = await graph.ainvoke(initial_state, config=config)
    snapshot = await graph.aget_state(config)
    submission_pending = await _fetch_submission(submission_id)

    pause_ok = _assert_pause_state(result1, snapshot, submission_pending)
    summary = result1.get("pre_review_summary") or {}
    question_count = len(summary.get("by_question") or [])

    print("=== 端到端（approve + interrupt 暂停态）===")
    _print_pre_review_summary(summary)
    print(f"  parsed_questions : {len(result1.get('parsed_questions') or [])}")
    print(f"  teacher_notified : {result1.get('teacher_notified')}")
    print(f"  snapshot.next    : {snapshot.next}")
    print(f"  DB status        : {submission_pending.get('status') if submission_pending else None}")
    print(f"  结果             : {'PASS' if pause_ok else 'FAIL'}\n")

    if not pause_ok:
        return pause_ok, False

    # ── A-2. 第二次 ainvoke：approve 恢复并发布 ─────────────
    decision = {
        "action": "approve",
        "modifications": [],
        "teacher_id": teacher_id,
    }
    print("  [2/2] Command(resume=approve) → 发布...")
    result2 = await graph.ainvoke(Command(resume=decision), config=config)

    submission = await _fetch_submission(submission_id)
    reviews = await _fetch_reviews(submission_id)
    publish_ok = _assert_published_state(
        result2,
        submission,
        reviews,
        expected_review_count=question_count,
        teacher_id=teacher_id,
    )

    output = result2.get("structured_output") or {}
    print("=== 端到端（approve 发布入库）===")
    print(f"  published        : {result2.get('published')}")
    print(f"  final_results    : {len(result2.get('final_results') or [])} 题")
    print(f"  structured_output: final={output.get('final_score')} / full={output.get('full_score')}")
    print(f"  exam_reviews     : {len(reviews)} 条")
    print(f"  DB status        : {submission.get('status') if submission else None}")
    print(f"  结果             : {'PASS' if publish_ok else 'FAIL'}\n")

    return pause_ok, publish_ok


# ──────────────────────────────────────────────────────────────
# 场景 B：modify 全链路（教师改分后发布）
# ──────────────────────────────────────────────────────────────


async def _self_check_full_graph_modify() -> bool:
    """
    场景 B：完整 Graph modify 路径。

    优先改 Q2（多选题）；若答卷未包含 Q2，则改 pre_review 中第一道需复核题。
    验证 exam_reviews 中对应题的 final_score / teacher_score / teacher_comment。
    """
    student_id = await _resolve_user_id("student01")
    teacher_id = await _resolve_user_id("teacher01")
    if not student_id or not teacher_id:
        return False

    submission_id = str(uuid.uuid4())
    await _prepare_submission(student_id=student_id, submission_id=submission_id)

    config = build_config(student_id, submission_id)
    initial_state = _build_initial_state(
        submission_id=submission_id,
        student_id=student_id,
    )

    # ── B-1. 第一次 ainvoke：暂停 ───────────────────────────
    print("  [1/2] 第一次 ainvoke → interrupt 暂停...")
    result1 = await graph.ainvoke(initial_state, config=config)
    by_q = (result1.get("pre_review_summary") or {}).get("by_question") or []
    if not by_q:
        print("=== 端到端（modify 改分发布）===")
        print("  预批改无题目，跳过 modify 场景")
        print("  结果             : FAIL\n")
        return False

    # 选取改分目标：优先 Q2，否则第一道需复核题，否则第一题
    target = next((q for q in by_q if q.get("question_id") == Q2_ID), None)
    if target is None:
        target = next((q for q in by_q if q.get("needs_review")), by_q[0])

    qid = target["question_id"]
    old_score = target.get("score", 0)
    full_score = target.get("full_score", old_score)
    new_score = min(full_score, old_score + 1) if old_score < full_score else full_score
    modify_comment = "Graph 全链路测试：教师调高分数"

    # ── B-2. modify 恢复 ─────────────────────────────────────
    decision = {
        "action": "modify",
        "modifications": [
            {"question_id": qid, "new_score": new_score, "comment": modify_comment},
        ],
        "teacher_id": teacher_id,
    }
    print(f"  [2/2] modify 题 {target.get('question_no')} "
          f"{old_score} → {new_score} ...")
    result2 = await graph.ainvoke(Command(resume=decision), config=config)

    reviews = await _fetch_reviews(submission_id)
    submission = await _fetch_submission(submission_id)
    modified = next((r for r in reviews if r["question_id"] == qid), None)

    final_results = result2.get("final_results") or []
    fr = next((r for r in final_results if r.get("question_id") == qid), None)

    ok = (
        result2.get("published") is True
        and submission is not None
        and submission.get("status") == "published"
        and modified is not None
        and modified.get("final_score") == new_score
        and modified.get("teacher_score") == new_score
        and modified.get("teacher_comment") == modify_comment
        and str(modified.get("reviewed_by")) == teacher_id
        and fr is not None
        and fr.get("final_score") == new_score
        and fr.get("teacher_comment") == modify_comment
    )

    print("=== 端到端（modify 改分发布）===")
    print(f"  改分题目         : 第{target.get('question_no')}题 ({qid[:8]}...)")
    print(f"  AI 分 → 最终分   : {old_score} → {new_score}")
    print(f"  DB final_score   : {modified.get('final_score') if modified else None}")
    print(f"  DB teacher_comment: {modified.get('teacher_comment') if modified else None}")
    print(f"  结果             : {'PASS' if ok else 'FAIL'}\n")
    return ok


# ──────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────


async def main() -> None:
    """全链路 Graph 集成入口。"""
    ok, reason = await _can_run_tests()
    if not ok:
        print("=== 全链路 Graph 集成汇总: 已跳过 ===")
        print(f"  原因: {reason}")
        print("  前置:")
        print("    python scripts/seed_data.py")
        print("    python scripts/seed_standard_exam.py")
        print(f"    确认存在 {DOCX}")
        print("    .env.local 配置 DEEPSEEK_API_KEY\n")
        return

    print("=" * 60)
    print("全链路 Graph 集成测试（9 节点 + interrupt 恢复）")
    print("=" * 60)
    print(f"  样例答卷 : {DOCX.name}")
    print(f"  标准卷   : {EXAM_ID}")
    print()

    pause_ok, publish_ok = await _self_check_full_graph_approve()
    modify_ok = await _self_check_full_graph_modify()
    checks = [pause_ok, publish_ok, modify_ok]
    passed = sum(checks)
    print(f"=== 全链路 Graph 集成汇总: {passed}/{len(checks)} PASS ===\n")


if __name__ == "__main__":
    asyncio.run(main())
