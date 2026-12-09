# =============================================================================
# backend/api/v1/resume.py
# -----------------------------------------------------------------------------
# 简历审查 HTTP 接口层：上传 PDF → 后台跑 LangGraph 流水线 → 轮询/列表/删除。
#
# 架构（异步受理 + 后台执行）：
#
#   客户端 POST /upload（PDF）
#       │
#       ▼
#   ① 校验格式/大小 → 写临时 PDF → INSERT resume_reviews（status=processing）
#   ② asyncio.create_task(graph.ainvoke)  ──→  立即返回 202 + review_id
#       │
#       ▼（后台，约 30–60 秒）
#   LangGraph 8 节点：extract → 六维 → 诊断 → 总结 → save_results
#       │
#       ▼
#   resume_reviews.status 变为 done / failed
#       │
#       ▼
#   客户端 GET /reviews/{review_id} 轮询结果
#
# 路由挂载：backend/api/router.py → prefix="/api/v1/resume"
#
# 鉴权：所有接口 Depends(get_current_user)，student 只能操作自己的记录。
# =============================================================================

import asyncio
import os
import tempfile
import threading
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import text

from backend.agents.resume.graph import build_resume_graph
from backend.core.logger import get_logger
from backend.dependencies import AsyncSessionLocal, get_current_user

router = APIRouter()
logger = get_logger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# 模块级基础设施
# ═══════════════════════════════════════════════════════════════════════════

# 线程本地存储：每个 OS 线程持有独立的 LangGraph 编译实例。
# 原因：uvicorn 多 worker / 线程池下，共享同一图对象可能有并发隐患；
#       threading.local() 保证「同一线程内复用、线程间隔离」。
_graph_local = threading.local()


def _get_graph():
    """获取当前线程的 LangGraph 图实例（懒编译，首次调用时 build）。

    Returns:
        已 compile 的 LangGraph 图，支持 ainvoke / astream。
    """
    if not hasattr(_graph_local, "graph"):
        _graph_local.graph = build_resume_graph()
    return _graph_local.graph


# 后台 Task 强引用集合：防止 create_task 返回的 Task 在无引用时被 GC 提前回收，
# 导致审查中途静默消失、DB 永远卡在 processing。
_background_tasks: set[asyncio.Task] = set()

# 审查超时阈值（秒）：GET 查询 processing 时，若 updated_at 距今超过此值，
# 主动标记 failed，兜底「后台任务崩溃但无 done_callback」的情况。
RESUME_REVIEW_TIMEOUT_SECONDS = 15 * 60  # 15 分钟


async def _mark_review_failed(review_id: str, error_msg: str) -> None:
    """将仍处于 processing 的审查记录标记为 failed（幂等）。

    WHERE status = 'processing' 保证：
      - 已成功 done 的记录不会被误改
      - 重复调用（回调 + 超时兜底）安全

    Args:
        review_id: resume_reviews 主键 UUID
        error_msg: 写入 error_msg 列的失败原因（截断至 1000 字符）
    """
    async with AsyncSessionLocal() as session:
        await session.execute(
            text("""
                UPDATE resume_reviews
                SET status = 'failed', error_msg = :error_msg, updated_at = NOW()
                WHERE id = :review_id AND status = 'processing'
            """),
            {"review_id": review_id, "error_msg": error_msg[:1000]},
        )
        await session.commit()


# ═══════════════════════════════════════════════════════════════════════════
# POST /upload —— 上传 PDF，触发异步审查
# ═══════════════════════════════════════════════════════════════════════════

@router.post("/upload", status_code=202)
async def upload_resume(
    file: UploadFile = File(...),
    current_user: dict = Depends(get_current_user),
):
    """上传 PDF 简历，后台启动 LangGraph 审查，立即返回 review_id。

    HTTP 202 Accepted：请求已接受，处理尚未完成；客户端应轮询 GET /reviews/{id}。

    流程：
      1. 校验扩展名（仅 .pdf）与大小（≤20MB）
      2. 写入系统临时目录（save_results 节点完成后也会尝试清理）
      3. INSERT resume_reviews，status='processing'
      4. 组装 ResumeState 初始片段，create_task 后台 ainvoke
      5. 注册 done_callback：清理临时文件、失败时 mark failed

    Args:
        file: multipart 上传的 PDF 文件
        current_user: JWT 解析结果，含 user_id / tenant_id / role

    Returns:
        {"review_id": str, "status": "processing", "message": str}

    Raises:
        HTTPException 400: 非 PDF 或空文件
        HTTPException 413: 超过 20MB
    """
    # ── 步骤 0：格式校验 ──
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="仅支持 PDF 格式")

    review_id = str(uuid.uuid4())
    student_id = current_user["user_id"]
    tenant_id = current_user["tenant_id"]

    # ── 步骤 1：读取并校验文件大小 ──
    # await file.read()：异步读上传流，避免大文件阻塞事件循环
    MAX_PDF_SIZE = 20 * 1024 * 1024  # 20MB
    file_bytes = await file.read()
    if len(file_bytes) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail="文件过大，最大支持 20MB")
    if not file_bytes:
        raise HTTPException(status_code=400, detail="上传文件为空")

    # 暂存到 OS 临时目录；文件名带 review_id 避免并发上传冲突
    tmp_path = os.path.join(tempfile.gettempdir(), f"{review_id}_upload.pdf")
    with open(tmp_path, "wb") as f:
        f.write(file_bytes)
    logger.info("upload_resume.file_saved", review_id=review_id, tmp_path=tmp_path)

    # ── 步骤 2：写入 DB 初始记录 ──
    # pdf_minio_path 为占位路径（本地模式未实际上传 MinIO；生产可在此接对象存储）
    async with AsyncSessionLocal() as session:
        await session.execute(
            text("""
                INSERT INTO resume_reviews (id, tenant_id, student_id, pdf_minio_path, status)
                VALUES (:id, :tenant_id, :student_id, :pdf_minio_path, 'processing')
            """),
            {
                "id": review_id,
                "tenant_id": tenant_id,
                "student_id": student_id,
                "pdf_minio_path": f"resumes/{student_id}/{review_id}.pdf",
            },
        )
        await session.commit()

    # ── 步骤 3：组装 LangGraph 初始 State ──
    # 字段须与 backend/agents/resume/state.py ResumeState 一致；
    # 各节点运行后会 merge 对应字段（raw_text / structured / issues 等）。
    initial_state = {
        "messages": [],
        "student_id": student_id,
        "tenant_id": tenant_id,
        "review_id": review_id,
        "pdf_minio_path": "",
        "pdf_local_path": tmp_path,
        "raw_text": "",
        "page_count": 0,
        "structured": None,
        "dimension_scores": [],
        "weighted_score": 0.0,
        "issues": [],
        "summary": None,
        "fallback_used": False,
        "structured_output": None,
    }

    def _on_task_done(t: asyncio.Task):
        """后台 Task 完成回调（同步函数，由 asyncio 在 Task 结束时调用）。

        职责：
          1. 从 _background_tasks 移除强引用
          2. 删除临时 PDF（若 save_results 未删或中途失败）
          3. 取消/异常 → 异步调用 _mark_review_failed
        """
        _background_tasks.discard(t)

        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

        mark_failed_msg = None
        if t.cancelled():
            # 典型场景：服务热重载 / 进程退出导致 Task 被取消
            mark_failed_msg = "审查任务被服务重启中断，请重试。"
            logger.warning("resume.background_task_cancelled", review_id=review_id)
        else:
            exc = t.exception()
            if exc:
                mark_failed_msg = f"审查任务执行失败：{exc}"
                logger.error(
                    "resume.background_task_failed",
                    review_id=review_id,
                    error=str(exc),
                    exc_info=exc,
                )

        if mark_failed_msg:
            # done_callback 在事件循环线程执行，可 create_task 调度异步写库
            try:
                loop = asyncio.get_running_loop()
                loop.create_task(_mark_review_failed(review_id, mark_failed_msg))
            except RuntimeError:
                # 事件循环已关闭（进程 shutdown）：无法写库，靠 GET 超时兜底
                pass

    # ── 步骤 4：后台启动图，立即返回 ──
    graph = _get_graph()
    task = asyncio.create_task(graph.ainvoke(initial_state))
    _background_tasks.add(task)
    task.add_done_callback(_on_task_done)
    logger.info("upload_resume.task_started", review_id=review_id)

    return {
        "review_id": review_id,
        "status": "processing",
        "message": "简历已上传，正在审查中，预计 30-60 秒完成。",
    }


# ═══════════════════════════════════════════════════════════════════════════
# GET /reviews/{review_id} —— 查询单条审查状态/结果
# ═══════════════════════════════════════════════════════════════════════════

@router.get("/reviews/{review_id}")
async def get_review(
    review_id: str,
    current_user: dict = Depends(get_current_user),
):
    """查询审查进度或完整结果。

    响应 status 分支：
      - processing : 仍在审查；若超时则主动 mark failed 并返回 failed
      - failed     : 含 error_msg
      - done       : 含 weighted_score / dimension_scores / issues / summary
      - 404        : 记录不存在或不属于当前 student

    Args:
        review_id: 上传接口返回的 UUID
        current_user: JWT 解析结果；WHERE student_id 保证只能查自己的记录

    Returns:
        按 status 不同字段略有差异的 dict（见上文分支说明）
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT id, status, scores, issues, summary, error_msg, created_at, updated_at
                FROM resume_reviews
                WHERE id = :review_id AND student_id = :student_id
            """),
            {"review_id": review_id, "student_id": current_user["user_id"]},
        )
        row = result.mappings().fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="审查记录不存在")

    # ── 分支 A：仍在处理中 ──
    if row["status"] == "processing":
        # 超时兜底：后台 Task 静默死亡时，避免前端无限轮询
        last_ts = row["updated_at"] or row["created_at"]
        if isinstance(last_ts, datetime):
            elapsed = (datetime.now(timezone.utc) - last_ts).total_seconds()
            if elapsed >= RESUME_REVIEW_TIMEOUT_SECONDS:
                timeout_msg = "审查任务超时或被中断，请重新上传后重试。"
                await _mark_review_failed(review_id, timeout_msg)
                return {
                    "review_id": review_id,
                    "status": "failed",
                    "error_msg": timeout_msg,
                }
        return {"review_id": review_id, "status": "processing"}

    # ── 分支 B：已失败 ──
    if row["status"] == "failed":
        return {
            "review_id": review_id,
            "status": "failed",
            "error_msg": row.get("error_msg") or "审查任务失败，请重新上传。",
        }

    # ── 分支 C：已完成 ──
    # asyncpg 通常已将 JSONB 反序列化为 dict/list；兼容少数环境下仍为 str 的情况
    def _to_dict(v):
        if v is None:
            return {}
        if isinstance(v, (dict, list)):
            return v
        import json as _json
        return _json.loads(v)

    scores_data = _to_dict(row["scores"])
    return {
        "review_id": review_id,
        "status": "done",
        "weighted_score": scores_data.get("weighted_score", 0),
        "dimension_scores": scores_data.get("dimension_scores", []),
        "issues": (
            _to_dict(row["issues"])
            if not isinstance(row["issues"], list)
            else row["issues"]
        ),
        "summary": _to_dict(row["summary"]),
    }


# ═══════════════════════════════════════════════════════════════════════════
# DELETE /reviews/{review_id} —— 删除单条记录
# ═══════════════════════════════════════════════════════════════════════════

@router.delete("/reviews/{review_id}", status_code=204)
async def delete_review(
    review_id: str,
    current_user: dict = Depends(get_current_user),
):
    """删除本人的一条审查记录。

    HTTP 204 No Content：成功时无响应体。
    WHERE student_id 保证只能删自己的；rowcount=0 视为 404。

    Args:
        review_id: 要删除的记录 UUID
        current_user: JWT 解析结果
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                DELETE FROM resume_reviews
                WHERE id = :review_id AND student_id = :student_id
            """),
            {"review_id": review_id, "student_id": current_user["user_id"]},
        )
        await session.commit()

    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail="记录不存在")


# ═══════════════════════════════════════════════════════════════════════════
# GET /reviews —— 列出本人历史审查（摘要）
# ═══════════════════════════════════════════════════════════════════════════

@router.get("/reviews")
async def list_reviews(current_user: dict = Depends(get_current_user)):
    """列出当前学员的历史审查记录摘要（最近 50 条，按创建时间倒序）。

    每条仅含 review_id / status / created_at / weighted_score；
    完整结果需调 GET /reviews/{review_id}。

    Returns:
        {"items": [...], "total": int}
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT id, status, created_at,
                       (scores::jsonb ->> 'weighted_score')::float AS weighted_score
                FROM resume_reviews
                WHERE student_id = :student_id
                ORDER BY created_at DESC
                LIMIT 50
            """),
            {"student_id": current_user["user_id"]},
        )
        rows = result.mappings().all()

    items = [
        {
            "review_id": row["id"],
            "status": row["status"],
            "created_at": row["created_at"].isoformat() if row["created_at"] else None,
            "weighted_score": row["weighted_score"],
        }
        for row in rows
    ]
    return {"items": items, "total": len(items)}
