# backend/api/v1/interview.py
# ─────────────────────────────────────────────────────────────
# 模拟面试 Agent — HTTP API 层
#
# 【本文件职责】
#   对接前端：创建会话、同步/流式对话、查报告、列历史。
#   不写面试业务逻辑；每轮把增量 State 交给 compiled graph，
#   由 LangGraph + MemorySaver 按 thread_id 续上面试。
#
# 【与图的关系】
#   图拓扑见 agents/interview/graph.py：
#     START → load_context → check_stage
#                               ├─(FINISHED)→ generate_report → save_report → save_memory → END
#                               └─(其他)   → evaluate_answer → generate_response → save_memory → END
#   本文件只负责：鉴权 / 会话归属校验 / 拼 initial_state 或增量 / 从结果里抽回复与报告。
#
# 【接口一览】
#   POST /sessions                      创建会话，同步跑首轮，返回开场白
#   POST /sessions/{id}/chat            学员发消息，同步等面试官回复
#   POST /sessions/{id}/chat/stream     同上，SSE 边生成边推 token（语音交互）
#   GET  /sessions/{id}/report          取已结束会话的五维评估报告
#   GET  /sessions                      当前学员最近 50 条面试记录
#
# 【跨请求状态】
#   MemorySaver 用 thread_id = build_thread_id(student_id, session_id) 做检查点 key。
#   首轮必须传全量 22 字段；后续轮次只传 messages + 身份字段，其余由 checkpointer 恢复。
# ─────────────────────────────────────────────────────────────

import json
import uuid

from fastapi import APIRouter, Depends, HTTPException
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from sqlalchemy import text

from backend.agents.interview.graph import build_interview_graph
from backend.agents.interview.state import InterviewStage
from backend.core.logger import get_logger
from backend.core.memory import build_thread_id, build_config
from backend.dependencies import AsyncSessionLocal, get_current_user

router = APIRouter()
logger = get_logger(__name__)

# 模块级单例：导入时 compile 一次图，所有请求共用。
# 必须挂 checkpointer，否则下一轮 HTTP 读不到 current_stage / question_bank 等字段。
_graph = build_interview_graph()


class StartSessionRequest(BaseModel):
    """创建面试会话的请求体。"""
    target_position:  str                  # 目标岗位（必填，决定出题方向）
    resume_review_id: str | None = None    # 简历审查记录 ID（可选；有则项目深挖会读简历）


class ChatRequest(BaseModel):
    """学员发送一轮消息的请求体。"""
    message: str                           # 学员这一轮发的文本（自我介绍 / 答题 / 反问 / 结束语）


@router.post("/sessions", status_code=201)
async def start_session(
    req: StartSessionRequest,                            # 请求体：岗位 + 可选简历 ID
    current_user: dict = Depends(get_current_user),      # 依赖注入：当前登录用户
):
    """
    创建新面试会话，同步跑首轮图，返回面试官开场白。

    请求：{target_position, resume_review_id?}
    响应：201 + {session_id, target_position, status, message}

    核心步骤：
        1. 从 JWT 取 student_id / tenant_id，生成 session_id，拼 thread_id
        2. 往 interview_sessions 插一条 in_progress 行（报告稍后由 save_report 回写）
        3. 构造全量 initial_state（22 字段）。首轮 MemorySaver 里还没有检查点，缺字段会崩
        4. ainvoke 跑一遍图：load_context 初始化题库/简历 → 热身开场白 → save_memory
        5. 从结果 messages 里抽最后一条 AI 消息作为开场白返回
    """
    student_id = current_user["user_id"]                 # 学员 ID
    tenant_id  = current_user["tenant_id"]               # 租户 ID（多租户隔离）
    session_id = str(uuid.uuid4())                       # API 层生成的会话 ID（对外暴露）
    thread_id  = build_thread_id(student_id, session_id) # MemorySaver / 摘要表共用的检查点 key

    # 1. 写入初始会话记录。status=in_progress，报告列此时为空
    async with AsyncSessionLocal() as session:
        await session.execute(
            text("""
                INSERT INTO interview_sessions
                    (id, tenant_id, student_id, session_id, thread_id,
                     target_position, resume_review_id, status)
                VALUES
                    (:id, :tenant_id, :student_id, :session_id, :thread_id,
                     :target_position, :resume_review_id, 'in_progress')
            """),
            {
                "id":               str(uuid.uuid4()),   # 表主键（与对外 session_id 分开）
                "tenant_id":        tenant_id,
                "student_id":       student_id,
                "session_id":       session_id,
                "thread_id":        thread_id,
                "target_position":  req.target_position,
                "resume_review_id": req.resume_review_id,
            },
        )
        await session.commit()

    # 2. 首轮必须传全量 State。total_turn_count=0 会让 load_context 走初始化分支
    initial_state = {
        "messages":            [HumanMessage(content="[开始面试]")],  # 特殊触发消息，不当作学员作答
        "student_id":          student_id,
        "tenant_id":           tenant_id,
        "session_id":          session_id,
        "target_position":     req.target_position,
        "resume_review_id":    req.resume_review_id,
        "resume_projects":     [],                       # 首轮由 load_context 按 resume_review_id 覆盖
        "resume_skills":       [],
        "current_stage":       InterviewStage.WARMUP.value,  # 从热身开始
        "stage_turn_count":    0,
        "total_turn_count":    0,                        # 0 → load_context 走首轮初始化
        "max_turns":           40,
        "question_bank":       [],                       # 首轮由 load_context 填 LLM 题 + DB 题
        "current_question":    None,
        "projects_asked":      [],
        "last_answer_quality": "adequate",
        "followup_count":      0,
        "existing_summary":    None,
        "should_summarize":    False,
        "report":              None,
        "fallback_used":       False,
        "structured_output":   None,
    }

    # 3. 同步跑首轮图，等开场白生成完再返回（创建接口不走 SSE）
    config  = build_config(student_id, session_id)        # 带 thread_id 的运行配置
    result  = await _graph.ainvoke(initial_state, config=config)
    messages     = result.get("messages", [])
    opening_msg  = _get_last_ai_message(messages)          # 热身节点生成的欢迎 + 请自我介绍

    logger.info("interview.session_started", session_id=session_id,
                target_position=req.target_position)

    return {
        "session_id":      session_id,
        "target_position": req.target_position,
        "status":          "in_progress",
        "message":         opening_msg,
    }


@router.post("/sessions/{session_id}/chat")
async def chat(
    session_id: str,
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    学员发送一条消息，同步等面试官生成回应。

    MemorySaver 通过 thread_id 自动恢复上一轮 State，本接口只需传入增量。

    请求：{message}
    响应：{session_id, reply, current_stage, total_turns, is_finished, report_summary?}

    核心步骤：
        1. 按 session_id + tenant_id + student_id 校验会话归属，防止越权
        2. 只传 messages（新 HumanMessage）+ 身份字段；其余字段由 checkpointer 恢复
        3. ainvoke 跑一遍图（出题 / 追问 / 切阶段 / 或生成报告）
        4. 抽最后一条 AI 回复；若已 FINISHED，附带报告摘要供前端直接展示
    """
    student_id = current_user["user_id"]
    tenant_id  = current_user["tenant_id"]

    # 验证会话归属：必须同时匹配会话、租户、学员，三者缺一即 404
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT session_id FROM interview_sessions
                WHERE session_id = :session_id
                  AND tenant_id  = :tenant_id
                  AND student_id = :student_id
            """),
            {"session_id": session_id, "tenant_id": tenant_id, "student_id": student_id},
        )
        if not result.fetchone():
            raise HTTPException(status_code=404, detail="面试会话不存在")

    config = build_config(student_id, session_id)

    # 只传增量。messages 用 add_messages reducer，会追加而不是覆盖历史
    # 身份字段显式带上，防止检查点异常丢失时后续节点读不到 student_id
    state_update = {
        "messages":   [HumanMessage(content=req.message)],
        "student_id": student_id,
        "session_id": session_id,
        "tenant_id":  tenant_id,
    }

    result = await _graph.ainvoke(state_update, config=config)

    current_stage = result.get("current_stage", InterviewStage.WARMUP.value)
    total_turns   = result.get("total_turn_count", 0)
    is_finished   = current_stage == InterviewStage.FINISHED.value
    reply         = _get_last_ai_message(result.get("messages", []))

    response = {
        "session_id":    session_id,
        "reply":         reply,
        "current_stage": current_stage,
        "total_turns":   total_turns,
        "is_finished":   is_finished,
    }

    # 结束轮次图已跑完 generate_report + save_report，这里把摘要摊平给前端
    if is_finished:
        report = result.get("report") or {}
        response["report_summary"] = {
            "overall_score": report.get("overall_score", 0),
            "strengths":     report.get("strengths", []),
            "improvements":  report.get("improvements", []),
        }

    return response


@router.get("/sessions/{session_id}/report")
async def get_report(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    读取已结束面试的完整五维评估报告。

    报告由 generate_report_node 生成、save_report_node 写入 interview_sessions。
    面试进行中调用会 400；会话不存在或不属于当前学员会 404。

    响应：
        session_id / target_position / overall_score
        dimensions / strengths / improvements / overall_comment
        recommended_topics / next_step_advice

    核心步骤：
        1. 按 session_id + student_id 查会话行（含 JSONB report 列）
        2. 不存在 → 404；status 不是 finished → 400（报告尚未落库）
        3. report 列兼容 dict（驱动已解析）和 JSON 字符串两种形态
        4. 把 JSON 摊平成前端需要的扁平字段返回
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT session_id, target_position, status,
                       overall_score, report, finished_at
                FROM interview_sessions
                WHERE session_id = :session_id
                  AND student_id = :student_id
            """),
            {"session_id": session_id, "student_id": current_user["user_id"]},
        )
        row = result.mappings().fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="面试记录不存在")

    if row["status"] != "finished":
        raise HTTPException(status_code=400, detail="面试尚未结束，报告生成中")

    # JSONB 列：asyncpg / 部分驱动已反序列化为 dict，也有场景仍是字符串
    report = (
        row["report"]
        if isinstance(row["report"], dict)
        else (json.loads(row["report"]) if row["report"] else {})
    )

    return {
        "session_id":         session_id,
        "target_position":    row["target_position"],
        "overall_score":      row["overall_score"],
        "dimensions":         report.get("dimensions", []),
        "strengths":          report.get("strengths", []),
        "improvements":       report.get("improvements", []),
        "overall_comment":    report.get("overall_comment", ""),
        "recommended_topics": report.get("recommended_topics", []),
        "next_step_advice":   report.get("next_step_advice", ""),
    }


@router.get("/sessions")
async def list_sessions(current_user: dict = Depends(get_current_user)):
    """
    列出当前学员最近 50 条面试会话（含进行中和已结束）。

    按 created_at 倒序。finished_at / created_at 转 ISO 字符串，方便前端直接渲染。
    不返回完整 report，详情走 GET /sessions/{id}/report。

    响应：{items: [...], total}
    """
    async with AsyncSessionLocal() as session:
        result = await session.execute(
            text("""
                SELECT session_id, target_position, overall_score,
                       status, finished_at, created_at
                FROM interview_sessions
                WHERE student_id = :student_id
                ORDER BY created_at DESC
                LIMIT 50
            """),
            {"student_id": current_user["user_id"]},
        )
        rows = result.mappings().all()

    items = [
        {
            "session_id":      row["session_id"],
            "target_position": row["target_position"],
            "overall_score":   row["overall_score"],
            "status":          row["status"],
            "finished_at":     row["finished_at"].isoformat() if row["finished_at"] else None,
            "created_at":      row["created_at"].isoformat() if row["created_at"] else None,
        }
        for row in rows
    ]

    return {"items": items, "total": len(items)}


@router.post("/sessions/{session_id}/chat/stream")
async def chat_stream(
    session_id: str,
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    SSE 流式对话，适配语音交互（边生成边推 token）。

    业务与 POST /chat 相同，只是把 generate_response 节点的 LLM token 实时转发给前端。
    check_stage / evaluate_answer 等节点的模型输出不对外暴露。

    请求：{message}
    响应：text/event-stream，每条 data 为 JSON——
          type=token  面试官回复的一个片段
          type=done   流结束，带完整 reply + 阶段 / 轮数 / 是否结束 / 可选报告摘要
          type=error  图执行异常

    核心步骤：
        1. 校验会话归属（session_id + tenant_id）
        2. 只传增量 State（同 /chat）
        3. astream_events(v2) 过滤 on_chat_model_stream + generate_response，逐 token yield
        4. 流结束后 aget_state 读检查点，组装 done 事件（含完整回复兜底）
        5. 异常时推 error 事件，不把堆栈暴露给前端
    """
    student_id = current_user["user_id"]
    tenant_id  = current_user["tenant_id"]

    # 流式接口同样要验归属，避免用别人的 session_id 偷听/续聊
    async with AsyncSessionLocal() as db:
        result = await db.execute(
            text("SELECT session_id FROM interview_sessions WHERE session_id = :sid AND tenant_id = :tid"),
            {"sid": session_id, "tid": tenant_id},
        )
        if not result.fetchone():
            raise HTTPException(status_code=404, detail="面试会话不存在")

    config = build_config(student_id, session_id)
    state_update = {
        "messages":   [HumanMessage(content=req.message)],
        "student_id": student_id,
        "session_id": session_id,
        "tenant_id":  tenant_id,
    }

    async def event_generator():
        """异步生成器：把图事件转成 SSE data 帧。"""
        try:
            # version="v2" 是 LangGraph 事件格式版本；v1 字段结构不同，不要混用
            async for event in _graph.astream_events(state_update, config=config, version="v2"):
                evt  = event["event"]
                node = event.get("metadata", {}).get("langgraph_node", "")

                # 只转发面试官出话节点的 token。评估 / 出题 / 报告节点的流不给前端
                if evt == "on_chat_model_stream" and node == "generate_response":
                    chunk = event["data"].get("chunk")
                    if chunk and chunk.content:
                        yield {
                            "data": json.dumps(
                                {"type": "token", "content": chunk.content},
                                ensure_ascii=False,      # 中文不转 \\uXXXX，语音/前端更好拼
                            )
                        }

            # 流结束后读检查点拿最终 State（astream_events 本身不返回合并后的 state）
            final         = await _graph.aget_state(config)
            state         = final.values if final else {}
            current_stage = state.get("current_stage", InterviewStage.WARMUP.value)
            total_turns   = state.get("total_turn_count", 0)
            is_finished   = current_stage == InterviewStage.FINISHED.value
            reply         = _get_last_ai_message(state.get("messages", []))

            done_payload: dict = {
                "type":          "done",
                "reply":         reply,                  # 完整回复，前端可用来校正拼接误差
                "current_stage": current_stage,
                "total_turns":   total_turns,
                "is_finished":   is_finished,
            }
            if is_finished:
                report = state.get("report") or {}
                done_payload["report_summary"] = {
                    "overall_score": report.get("overall_score", 0),
                    "strengths":     report.get("strengths", []),
                    "improvements":  report.get("improvements", []),
                }

            yield {"data": json.dumps(done_payload, ensure_ascii=False)}

        except Exception as e:
            logger.error("interview.chat_stream_error", error=str(e), exc_info=True)
            yield {
                "data": json.dumps(
                    {"type": "error", "message": "流式输出异常，请重试"},
                    ensure_ascii=False,
                )
            }

    return EventSourceResponse(event_generator())


def _get_last_ai_message(messages: list) -> str:
    """
    从消息列表末尾往前找最后一条面试官（AIMessage）文本。

    兼容两种 content：
        - str：直接返回
        - list：多模态片段，拼接各 dict 的 text 字段
    找不到 AI 消息时返回兜底文案（首轮图异常时避免前端空白）。
    """
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content
            if isinstance(content, list):
                return "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in content
                )
            return str(content)
    return "面试已开始，请等待面试官回应..."
