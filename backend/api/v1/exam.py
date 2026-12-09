# backend/api/v1/exam.py
#
# 试卷批改 API — 核心步骤
#
# ── LangGraph 九节点（详见 backend/agents/exam/graph.py）────────────
#
#   阶段一 · 数据准备
#     [1] parse_word           解析 .docx，提取题号 + 学员答案
#     [2] load_questions_meta  从 DB 加载题目元数据，合并 Word 答案
#
#   阶段二 · AI 批改
#     [3] run_three_tracks     三轨并行：客观规则 / 简答 LLM / 代码 LLM
#     [4] aggregate_results    合并三轨，计算总分、得分率、需复核题数
#
#   阶段三 · 薄弱点分析
#     [5] analyze_weak_points  分析失分知识点（有标签规则 / 无标签 LLM）
#
#   阶段四 · Human-in-the-Loop
#     [6] notify_teacher       状态 → pending_review
#     [7] teacher_review       interrupt 暂停，等待教师决策
#     [8] apply_teacher_decision  合并教师修改，产出 final_results
#
#   阶段五 · 发布
#     [9] publish_results      写入 DB，状态 → published
#
# ── API 交互流程 ────────────────────────────────────────────────────
#
#   学员  POST /submit                          上传 .docx，202 立即返回
#         ↓ 后台异步执行节点 1~6，节点 7 interrupt 暂停（State 存 MemorySaver）
#   教师  GET  /pending-reviews                 待审列表
#         GET  /submissions/{id}/review         AI 预批改详情
#         POST /submissions/{id}/confirm        approve / modify，恢复图执行节点 8~9
#   学员  GET  /my-submissions/{id}             轮询状态，published 后返回完整结果
#
# ── 提交状态流转 ────────────────────────────────────────────────────
#
#   ai_processing → pending_review → published
#   （批改失败回滚为 submitted，允许学员重提）

import asyncio
import os
import tempfile
import uuid

from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException, status
from pydantic import BaseModel
from langgraph.types import Command
from sqlalchemy import text

from backend.agents.exam.graph import build_exam_graph
from backend.dependencies import get_current_user, AsyncSessionLocal
from backend.core.memory import build_config
from backend.core.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

# 模块级编译图（只执行一次，避免每次请求重新编译）
_graph = build_exam_graph()

# 持有 background task 引用，防止 asyncio GC 回收未完成的任务
_background_tasks: set[asyncio.Task] = set()


@router.post("/submit", status_code=202)
async def submit_exam(
    exam_id: str      = Form(...),
    file:    UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """
    学员提交作答 Word 试卷，触发 AI 三轨批改（异步后台）。

    输入：
        exam_id (Form): 试卷 ID，对应 exams 表主键
        file (UploadFile): 学员作答 .docx 文件
        current_user (dict): JWT 鉴权注入，含 user_id / tenant_id

    输出（202 Accepted）：
        {
            "submission_id": str,   # 本次提交 UUID
            "status": "ai_processing",
            "message": str
        }

    处理逻辑：
        1. 校验文件后缀必须为 .docx
        2. 生成 submission_id，将上传文件写入系统临时目录
        3. 校验 exam_id 在当前 tenant 下存在，否则 400
        4. 查重：同一学员同一试卷若已有 pending_review / reviewed / published 记录 → 409
           ai_processing / submitted 状态允许重提（删旧记录后新建）
        5. INSERT exam_submissions，status = ai_processing
        6. 构造 ExamState 初始值，build_config 绑定 MemorySaver thread_id
        7. asyncio.create_task 后台调用 _graph.ainvoke
           - 自动执行节点 1~6（解析 → 批改 → 薄弱点 → 通知教师）
           - 节点 7 teacher_review interrupt 暂停，State 持久化到 MemorySaver
        8. 后台任务 done callback：失败时将 status 回滚为 submitted；无论成败清理临时文件
        9. 立即返回 202，不等待批改完成
    """
    if not (file.filename or "").endswith(".docx"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="仅支持 .docx 格式",
        )

    submission_id = str(uuid.uuid4())
    student_id    = current_user["user_id"]
    tmp_path      = os.path.join(tempfile.gettempdir(), f"{submission_id}.docx")

    # 把上传文件保存到临时目录
    content = await file.read()
    with open(tmp_path, "wb") as f:
        f.write(content)

    # ── 验证试卷 ID 是否存在 ─────────────────────────────────────
    async with AsyncSessionLocal() as session:
        exam_row = (await session.execute(
            text("SELECT id FROM exams WHERE id = :exam_id AND tenant_id = :tenant_id"),
            {"exam_id": exam_id, "tenant_id": current_user["tenant_id"]},
        )).fetchone()

    if not exam_row:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"试卷 ID 不存在（{exam_id}）。"
                "本地开发环境请先运行 python scripts/seed_data.py。"
            ),
        )

    # ── 检查是否已有提交记录（同一学员同一试卷只能有一份）────────
    existing_id: str | None = None
    async with AsyncSessionLocal() as session:
        row = (await session.execute(
            text("""
                SELECT id, status FROM exam_submissions
                WHERE exam_id = :exam_id AND student_id = :student_id
            """),
            {"exam_id": exam_id, "student_id": student_id},
        )).fetchone()

    if row:
        _existing_id, _existing_status = str(row[0]), row[1]
        if _existing_status in ("pending_review", "reviewed", "published"):
            # 已有待确认或已发布的结果，拒绝重新提交
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="该试卷已有待确认或已发布的批改结果，无法重新提交。",
            )
        # ai_processing 或 submitted 状态：允许重提（删旧记录）
        existing_id = _existing_id

    # ── 写入提交记录 ─────────────────────────────────────────────
    async with AsyncSessionLocal() as session:
        async with session.begin():
            if existing_id:
                await session.execute(
                    text("DELETE FROM exam_submissions WHERE id = :id"),
                    {"id": existing_id},
                )
            await session.execute(
                text("""
                    INSERT INTO exam_submissions
                        (id, tenant_id, exam_id, student_id, status, submitted_at)
                    VALUES
                        (:id, :tenant_id, :exam_id, :student_id, 'ai_processing', NOW())
                """),
                {
                    "id":         submission_id,
                    "tenant_id":  current_user["tenant_id"],
                    "exam_id":    exam_id,
                    "student_id": student_id,
                },
            )

    config = build_config(current_user["user_id"], submission_id)

    initial_state = {
        "messages":           [],
        "student_id":         current_user["user_id"],
        "tenant_id":          current_user["tenant_id"],
        "session_id":         submission_id,
        "exam_id":            exam_id,
        "submission_id":      submission_id,
        "word_file_path":     tmp_path,
        "parsed_questions":   [],
        "objective_results":  [],
        "subjective_results": [],
        "code_results":       [],
        "pre_review_summary": {},
        "weak_points":        [],
        "weak_points_summary": "",
        "teacher_decision":   None,
        "final_results":      [],
        "structured_output":  None,
        "fallback_used":      False,
        "teacher_notified":   False,
        "published":          False,
    }

    # ── 后台任务的 done callback ──────────────────────────────
    def _on_task_done(t: asyncio.Task):
        _background_tasks.discard(t)   # 从 set 移除，允许 GC
        task_failed = not t.cancelled() and t.exception() is not None

        if task_failed:
            logger.error(
                "exam.background_task_failed",
                submission_id=submission_id,
                error=str(t.exception()),
                exc_info=t.exception(),
            )

        async def _cleanup():
            if task_failed:
                # 批改失败时，把状态回滚为 submitted，允许学员重新提交
                try:
                    async with AsyncSessionLocal() as db_sess:
                        async with db_sess.begin():
                            await db_sess.execute(
                                text("""
                                    UPDATE exam_submissions
                                    SET status = 'submitted', updated_at = NOW()
                                    WHERE id = :sid AND status = 'ai_processing'
                                """),
                                {"sid": submission_id},
                            )
                except Exception as db_err:
                    logger.warning(
                        "exam.status_reset_failed",
                        submission_id=submission_id,
                        error=str(db_err),
                    )
            # 无论成败都清理临时文件
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        cleanup_task = asyncio.ensure_future(_cleanup())
        _background_tasks.add(cleanup_task)
        cleanup_task.add_done_callback(_background_tasks.discard)

    # ── 启动后台批改任务 ──────────────────────────────────────
    # graph.ainvoke 会在 teacher_review_node 处 interrupt，自动返回
    # 此时 task 完成，_on_task_done 被调用；图状态存在 MemorySaver 里等待恢复
    task = asyncio.create_task(_graph.ainvoke(initial_state, config=config))
    _background_tasks.add(task)
    task.add_done_callback(_on_task_done)

    logger.info(
        "exam.submitted",
        submission_id=submission_id,
        student_id=current_user["user_id"],
        exam_id=exam_id,
    )

    return {
        "submission_id": submission_id,
        "status":        "ai_processing",
        "message":       "试卷已提交，AI 正在批改中，完成后等待教师确认。",
    }


@router.get("/my-submissions")
async def list_my_submissions(
    current_user: dict = Depends(get_current_user),
):
    """
    学员查询自己的试卷提交记录列表。

    输入：
        current_user (dict): JWT 鉴权注入，含 user_id

    输出（200）：
        {
            "items": [
                {
                    "submission_id": str,
                    "exam_id": str,
                    "exam_title": str,
                    "status": str,          # ai_processing / pending_review / published 等
                    "submitted_at": str|null  # ISO 8601
                },
                ...
            ]
        }

    处理逻辑：
        1. 按 student_id 查询 exam_submissions，LEFT JOIN exams 取试卷标题
        2. 按 submitted_at 降序，最多返回 20 条
        3. 组装 items 列表返回（不含逐题批改详情）
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT es.id AS submission_id, e.title AS exam_title,
                       es.exam_id, es.status, es.submitted_at
                FROM exam_submissions es
                LEFT JOIN exams e ON e.id = es.exam_id
                WHERE es.student_id = :student_id
                ORDER BY es.submitted_at DESC
                LIMIT 20
            """),
            {"student_id": current_user["user_id"]},
        )
        rows = result.mappings().all()

    return {
        "items": [
            {
                "submission_id": str(r["submission_id"]),
                "exam_id":       str(r["exam_id"]),
                "exam_title":    r["exam_title"] or "",
                "status":        r["status"],
                "submitted_at":  r["submitted_at"].isoformat() if r["submitted_at"] else None,
            }
            for r in rows
        ]
    }


@router.get("/my-submissions/{submission_id}")
async def get_my_submission(
    submission_id: str,
    current_user:  dict = Depends(get_current_user),
):
    """
    学员查询单份提交的批改状态与结果（支持轮询）。

    输入：
        submission_id (path): 提交记录 UUID
        current_user (dict): JWT 鉴权注入，含 user_id

    输出（200）— 未发布（status != published）：
        {
            "submission_id": str,
            "status": str   # ai_processing / pending_review / submitted 等
        }

    输出（200）— 已发布（status = published）：
        {
            "submission_id": str,
            "status": "published",
            "pre_review_summary": {
                "total_score": int,
                "full_score": int,
                "score_rate": float,
                "by_question": [
                    {
                        "question_id", "question_no", "question_type",
                        "full_score", "score", "final_score",
                        "student_answer", "correct_answer",
                        "ai_feedback", "teacher_comment",
                        "needs_review", "point_results", "quality_feedback"
                    }, ...
                ]
            },
            "weak_points": list,
            "weak_points_summary": str
        }

    错误：
        404 — 记录不存在或不属于当前学员

    处理逻辑：
        1. 按 submission_id + student_id 查 exam_submissions
        2. 未发布：只返回 status，前端继续轮询
        3. 已发布：JOIN exam_reviews + questions 读取逐题结果
           - final_score 优先取 teacher 覆盖分，否则用 ai_score
           - ai_raw_result 解析出 point_results / quality_feedback
           - 累加 total_score / full_score，计算 score_rate
        4. weak_points / weak_points_summary 从 exam_submissions 字段读取
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT id, status, weak_points, weak_points_summary
                FROM exam_submissions
                WHERE id = :sid AND student_id = :student_id
            """),
            {"sid": submission_id, "student_id": current_user["user_id"]},
        )
        row = result.mappings().fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="提交记录不存在")

    # 未发布：只返回状态，让学员继续轮询
    if row["status"] != "published":
        return {"submission_id": submission_id, "status": row["status"]}

    # 已发布：从 exam_reviews 读取完整结果
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT er.question_id, er.question_type, er.knowledge_tag,
                       er.student_answer, er.ai_score, er.ai_feedback,
                       er.teacher_score, er.teacher_comment, er.final_score,
                       er.needs_review, er.ai_raw_result,
                       q.question_no, q.content, q.correct_answer, q.score AS full_score
                FROM exam_reviews er
                JOIN questions q ON q.id = er.question_id
                WHERE er.submission_id = :sid
                ORDER BY q.question_no
            """),
            {"sid": submission_id},
        )
        reviews = result.mappings().all()

    by_question      = []
    total_score      = 0
    full_score_total = 0

    for r in reviews:
        import json as _json
        raw = r["ai_raw_result"] or {}
        if isinstance(raw, str):
            try:
                raw = _json.loads(raw)
            except Exception:
                raw = {}
        final = r["final_score"] if r["final_score"] is not None else r["ai_score"]
        by_question.append({
            "question_id":       str(r["question_id"]),
            "question_no":       r["question_no"],
            "question_type":     r["question_type"],
            "full_score":        r["full_score"],
            "score":             r["ai_score"],
            "final_score":       final,
            "student_answer":    r["student_answer"] or "",
            "correct_answer":    r["correct_answer"] or "",
            "ai_feedback":       r["ai_feedback"] or "",
            "teacher_comment":   r["teacher_comment"] or "",
            "needs_review":      r["needs_review"],
            "point_results":     raw.get("point_results", []),
            "quality_feedback":  raw.get("quality_feedback", []),
        })
        total_score      += final or 0
        full_score_total += r["full_score"] or 0

    weak_points         = row["weak_points"] if isinstance(row["weak_points"], list) else []
    weak_points_summary = row["weak_points_summary"] or ""

    return {
        "submission_id": submission_id,
        "status":        "published",
        "pre_review_summary": {
            "total_score": total_score,
            "full_score":  full_score_total,
            "score_rate":  round(total_score / full_score_total, 4) if full_score_total else 0,
            "by_question": by_question,
        },
        "weak_points":         weak_points,
        "weak_points_summary": weak_points_summary,
    }



@router.get("/submissions/{submission_id}/review")
async def get_submission_review(
    submission_id: str,
    current_user:  dict = Depends(get_current_user),
):
    """
    教师获取某份提交的 AI 预批改详情（图在节点 7 interrupt 暂停时的 State）。

    输入：
        submission_id (path): 提交记录 UUID
        current_user (dict): JWT 鉴权注入（教师账号）

    输出（200）：
        {
            "submission_id": str,
            "student_id": str,
            "pre_review_summary": {
                "total_score", "full_score", "score_rate",
                "needs_review_count", "by_question": [...]
            },
            "weak_points": list,
            "weak_points_summary": str
        }

    错误：
        404 — thread_id 找不到 / State 为空 / 批改尚未跑到 interrupt

    处理逻辑：
        1. _get_thread_id(submission_id) 从 DB 拼出 MemorySaver thread_id
        2. _graph.aget_state(config) 读取 LangGraph 暂停快照
        3. 从 State 提取 pre_review_summary / weak_points / weak_points_summary
        4. 不查 exam_reviews 表（此时结果尚未 publish 入库）
    """
    config = {"configurable": {"thread_id": await _get_thread_id(submission_id)}}

    try:
        state_snapshot = await _graph.aget_state(config)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"找不到该提交记录的批改状态：{e}")

    if not state_snapshot or not state_snapshot.values:
        raise HTTPException(status_code=404, detail="批改尚未完成或记录不存在")

    sv = state_snapshot.values
    return {
        "submission_id":       submission_id,
        "student_id":          sv.get("student_id", ""),
        "pre_review_summary":  sv.get("pre_review_summary", {}),
        "weak_points":         sv.get("weak_points", []),
        "weak_points_summary": sv.get("weak_points_summary", ""),
    }

# ── 辅助函数：从 DB 获取 thread_id ───────────────────────────

async def _get_thread_id(submission_id: str) -> str:
    """
    辅助函数：从 DB 获取 student_id，拼出 MemorySaver 的 thread_id。

    输入：
        submission_id (str): 提交记录 UUID

    输出：
        str — build_thread_id(student_id, submission_id)
              查不到时降级为 "student_unknown_session_{submission_id}"

    处理逻辑：
        1. 查 exam_submissions.student_id
        2. 调用 build_thread_id 生成与 submit 时一致的 thread_id
        3. 异常或空结果时打 warning 并返回降级 ID
    """
    from backend.core.memory import build_thread_id
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(
                text("SELECT student_id FROM exam_submissions WHERE id = :sid"),
                {"sid": submission_id},
            )
            row = result.fetchone()
            if row:
                return build_thread_id(str(row[0]), submission_id)
    except Exception as e:
        logger.warning("exam.get_thread_id_failed", submission_id=submission_id, error=str(e))
    return f"student_unknown_session_{submission_id}"


@router.get("/pending-reviews")
async def get_pending_reviews(
    current_user: dict = Depends(get_current_user),
):
    """
    教师获取当前租户下所有待确认的提交列表。

    输入：
        current_user (dict): JWT 鉴权注入，含 tenant_id

    输出（200）：
        {
            "items": [
                {
                    "submission_id": str,
                    "student_name": str,
                    "exam_title": str,
                    "submitted_at": str|null,
                    "pre_review": {
                        "total_score": int,
                        "full_score": int,
                        "needs_review_count": int
                    },
                    "weak_points": list   # 最多前 3 条，供列表摘要展示
                },
                ...
            ],
            "total": int
        }

    处理逻辑：
        1. 查 exam_submissions WHERE tenant_id + status = pending_review
           JOIN users 取学员名，JOIN exams 取试卷标题
        2. 对每条记录尝试 _graph.aget_state 读取 MemorySaver 中的预批改摘要
           - 成功：填充 pre_review 分数与 weak_points
           - 失败：使用默认零值，打 warning 不中断列表
        3. weak_points 截断为前 3 条，减少列表 payload
        4. 按 submitted_at 降序返回
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT
                    es.id           AS submission_id,
                    es.student_id,
                    u.username      AS student_name,
                    e.title         AS exam_title,
                    es.submitted_at
                FROM exam_submissions es
                JOIN users u ON u.id = es.student_id
                JOIN exams e ON e.id = es.exam_id
                WHERE es.tenant_id = :tenant_id
                  AND es.status    = 'pending_review'
                ORDER BY es.submitted_at DESC
            """),
            {"tenant_id": current_user["tenant_id"]},
        )
        rows = result.mappings().all()

    items = []
    for row in rows:
        submission_id = str(row["submission_id"])
        pre_review    = {"total_score": 0, "full_score": 0, "needs_review_count": 0}
        weak_points   = []

        # 从 MemorySaver 读取 AI 预批改结果（图暂停时保存的 State）
        try:
            thread_id = await _get_thread_id(submission_id)
            config    = {"configurable": {"thread_id": thread_id}}
            snapshot  = await _graph.aget_state(config)
            if snapshot and snapshot.values:
                sv         = snapshot.values
                summary    = sv.get("pre_review_summary", {})
                pre_review = {
                    "total_score":        summary.get("total_score", 0),
                    "full_score":         summary.get("full_score", 0),
                    "needs_review_count": summary.get("needs_review_count", 0),
                }
                weak_points = sv.get("weak_points", [])
        except Exception as _e:
            logger.warning("exam.pending_review_state_read_failed",
                           submission_id=submission_id, error=str(_e))

        items.append({
            "submission_id": submission_id,
            "student_name":  row["student_name"],
            "exam_title":    row["exam_title"],
            "submitted_at":  row["submitted_at"].isoformat() if row["submitted_at"] else None,
            "pre_review":    pre_review,
            "weak_points":   weak_points[:3],  # 列表只显示前3条
        })

    return {"items": items, "total": len(items)}


class ConfirmRequest(BaseModel):
    """教师确认请求体"""
    action:        str           # "approve" 直接采纳 AI 分；"modify" 按 modifications 覆盖
    modifications: list[dict] = []  # modify 时：[{question_id, new_score, comment}, ...]


@router.post("/submissions/{submission_id}/confirm")
async def confirm_review(
    submission_id: str,
    req:           ConfirmRequest,
    current_user:  dict = Depends(get_current_user),
):
    """
    教师确认批改结果，恢复 LangGraph interrupt，执行节点 8~9 并发布。

    输入：
        submission_id (path): 提交记录 UUID
        req (ConfirmRequest):
            action: "approve" | "modify"
            modifications: modify 时的逐题修改列表
                [{ "question_id": str, "new_score": int, "comment": str }, ...]
        current_user (dict): JWT 鉴权注入，含 user_id（写入 teacher_id）

    输出（200）：
        {
            "submission_id": str,
            "status": "published",
            "final_score": int,
            "full_score": int,
            "score_rate": float,
            "weak_points": list,
            "weak_points_summary": str
        }

    错误：
        400 — action 不是 approve / modify
        500 — 图恢复或 publish 失败

    处理逻辑：
        1. 校验 action ∈ {approve, modify}
        2. _get_thread_id 定位 MemorySaver 中暂停的图实例
        3. 构造 teacher_decision = {action, modifications, teacher_id}
        4. _graph.ainvoke(Command(resume=decision)) 从节点 7 继续：
           - 节点 8 apply_teacher_decision：深拷贝预批改，modify 时按 question_id 覆盖分/评语
           - 节点 9 publish_results：事务写入 exam_reviews，status → published
        5. 从 result.structured_output 提取最终分数与薄弱点返回
    """
    if req.action not in ("approve", "modify"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="action 只能为 approve 或 modify",
        )

    thread_id = await _get_thread_id(submission_id)
    config    = {"configurable": {"thread_id": thread_id}}

    decision = {
        "action":        req.action,
        "modifications": req.modifications,
        "teacher_id":    current_user["user_id"],
    }

    try:
        # Command(resume=decision) 让图从 teacher_review_node 的 interrupt() 处继续
        result = await _graph.ainvoke(Command(resume=decision), config=config)
    except Exception as e:
        logger.error("exam.confirm_failed", submission_id=submission_id, error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"发布失败：{e}",
        )

    structured = result.get("structured_output", {}) or {}

    logger.info(
        "exam.published",
        submission_id=submission_id,
        teacher_id=current_user["user_id"],
        final_score=structured.get("final_score", 0),
    )

    return {
        "submission_id":       submission_id,
        "status":              "published",
        "final_score":         structured.get("final_score", 0),
        "full_score":          structured.get("full_score", 0),
        "score_rate":          structured.get("score_rate", 0),
        "weak_points":         structured.get("weak_points", []),
        "weak_points_summary": structured.get("weak_points_summary", ""),
    }
