# backend/api/v1/qa.py
"""
智能问答（QA）HTTP 接口层。

职责：
  - 对外暴露非流式 / SSE 流式问答、会话历史查询
  - 组装 LangGraph 初始状态与 thread_id，委托 agents/qa 执行
  - 不负责检索、分类、生成等业务逻辑（均在 graph / nodes 内完成）

路由前缀由 router.py 挂载为：/api/v1/qa
鉴权：所有接口均依赖 get_current_user（Bearer JWT）
"""

import json
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage

from backend.agents.qa.graph import build_qa_graph
from backend.core.memory import build_thread_id
from backend.dependencies import get_current_user
from backend.core.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


# ── 请求 / 响应模型 ───────────────────────────────────────────

class ChatRequest(BaseModel):
    """
    问答请求体（/chat 与 /chat/stream 共用）。

    session_id + JWT 中的 user_id → build_thread_id → MemorySaver 多轮记忆 key。
    course_id 非空时，Milvus 检索会限定到该课程范围。
    enable_web_search 影响图内条件边：低置信度 / GENERAL 时可先走 web_search。
    """

    session_id:        str        = Field(..., description="会话 ID")
    course_id:         str | None = Field(None, description="课程 ID（可选，限定检索范围）")
    message:           str        = Field(..., min_length=1, max_length=2000)
    enable_web_search: bool       = Field(False, description="低置信度时是否先走 Web Search 再给 LLM")


class ChatResponse(BaseModel):
    """
    非流式问答完整响应。

    answer_mode 取值：
      - rag            ：检索置信度达标，严格基于知识库
      - web_augmented  ：联网搜索有结果后注入生成
      - llm_direct     ：知识库不足且未联网（或联网无结果）时 LLM 兜底
      - general        ：闲聊 / 非专业问题，跳过 RAG
    """

    session_id:    str
    answer:        str
    answer_mode:   str        # "rag" / "web_augmented" / "llm_direct" / "general"
    confidence:    float      # 检索精排置信度 [0, 1]；闲聊路径通常为 0
    sources:       list[str]  # RAG 为文档名；联网为 URL；直答可为空
    fallback_used: bool       # 是否触发了降级策略（如 LLM 故障兜底）


class SessionMessage(BaseModel):
    """单条会话消息（历史接口用）。created_at 当前未从 checkpoint 回填，占位为空串。"""

    role:       str   # "user" / "assistant"
    content:    str
    created_at: str


class HistoryResponse(BaseModel):
    """会话历史：消息列表 + DB 中的滚动摘要 + 用户轮次数。"""

    session_id:  str
    messages:    list[SessionMessage]
    summary:     str | None   # qa_sessions.summary；无记录时为 None
    total_turns: int          # 用户消息条数（一轮 = 用户一次提问）


# ── 接口 1：非流式问答 ─────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    智能问答：发送消息，同步等待整张图跑完，返回完整 JSON。

    流程：
      1. 编译 QA 图（含 MemorySaver checkpointer）
      2. 用 user_id + session_id 构造 thread_id，加载/续写多轮状态
      3. ainvoke 跑完 classify → retrieve/generate → save_memory
      4. 从终态抽取 answer / answer_mode / confidence / sources
    """
    # 每次请求重新 build：图本身轻量，checkpointer 通过 get_memory_saver 单例共享
    graph     = build_qa_graph()
    # thread_id 是 MemorySaver 的分区键，同一学员同一会话共享对话历史
    thread_id = build_thread_id(current_user["user_id"], req.session_id)

    # 初始状态只写入本轮必要字段；历史 messages 由 checkpointer 按 thread_id 合并
    # （messages 使用 add_messages reducer，不会覆盖旧轮次）
    initial_state = {
        "messages":            [HumanMessage(content=req.message)],
        "student_id":          current_user["user_id"],
        "tenant_id":           current_user["tenant_id"],   # 多租户隔离（Milvus / DB）
        "session_id":          req.session_id,
        "course_id":           req.course_id,
        "query_type":          "PRECISE",     # 占位初始值，classify_query_node 内部会动态覆盖
        "enable_web_search":   req.enable_web_search,
        "web_search_results":  [],            # 每轮重置，防止上轮搜索结果污染本轮 sources
    }
    # LangGraph 约定：checkpointer 通过 configurable.thread_id 定位检查点
    config: dict = {"configurable": {"thread_id": thread_id}}

    try:
        # 同步跑完整条 DAG，result 为终态 dict（含 answer、answer_mode 等）
        result = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        logger.error("chat.invoke_error", error=str(e), exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"code": "AGENT_ERROR", "message": str(e)},
        )
    print(f'response: {result}')  # 调试输出；生产环境可改为 logger.debug
    return ChatResponse(
        session_id=req.session_id,
        answer=result.get("answer", ""),
        answer_mode=result.get("answer_mode", "llm_direct"),
        confidence=result.get("confidence", 0.0),
        sources=result.get("sources", []),
        fallback_used=result.get("fallback_used", False),
    )


# ── 接口 2：SSE 流式问答 ───────────────────────────────────────

@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    智能问答流式接口（SSE），入参与 /chat 相同。

    事件帧类型（data 为 JSON 字符串）：
      - progress ：节点开始时的阶段提示（前端可展示「理解问题中...」等）
      - token    ：生成节点 LLM 的增量文本
      - meta     ：流结束后的 answer_mode / confidence / sources
      - done     ：正常结束标记
      - error    ：异常时推送，随后关闭流

    实现要点：用 astream_events(v2) 订阅图内事件，只对生成节点做 token 推送，
    避免把分类/检索等中间 LLM 调用也刷到前端。
    """
    graph     = build_qa_graph()
    thread_id = build_thread_id(current_user["user_id"], req.session_id)

    initial_state = {
        "messages":            [HumanMessage(content=req.message)],
        "student_id":          current_user["user_id"],
        "tenant_id":           current_user["tenant_id"],
        "session_id":          req.session_id,
        "course_id":           req.course_id,
        "query_type":          "PRECISE",
        "enable_web_search":   req.enable_web_search,
        "web_search_results":  [],            # 每轮重置，防止上轮搜索结果污染本轮 sources
    }
    config: dict = {"configurable": {"thread_id": thread_id}}

    # 只对这三个「最终回答」节点做 token 级流式推送
    # （HyDE / Multi-Query 等中间 LLM 不向前端吐字）
    _GENERATE_NODES = {"generate_rag", "generate_direct", "generate_general"}

    # 节点 on_chain_start 时推送的进度文案（与图拓扑中的节点 id 对应）
    _PROGRESS_LABELS = {
        "classify_query":      "理解问题中...",
        "hyde_generate":       "理解问题中...",
        "multi_query_rewrite": "改写查询中...",
        "retrieve":            "召回相关文档...",
        "web_search":          "搜索互联网...",
        "generate_general":    "思考中...",
    }

    async def event_generator():
        """
        SSE 异步生成器：边跑图边 yield 帧。

        元数据（answer_mode / confidence / sources）在生成节点 on_chain_end 时收集，
        全部 token 推完后再发 meta + done，保证前端先拼答案再渲染脚注。
        """
        # 默认值：若某路径未写入对应字段，meta 仍能给出合理兜底
        answer_mode = "llm_direct"
        confidence  = 0.0
        sources: list[str] = []

        try:
            # version="v2"：事件结构含 event / name / data / metadata
            async for event in graph.astream_events(
                initial_state, config=config, version="v2"
            ):
                evt  = event["event"]
                # langgraph_node：当前事件所属图节点名；非图内事件可能为空串
                node = event.get("metadata", {}).get("langgraph_node", "")

                # ── 节点开始：推送进度提示 ──────────────────────
                if evt == "on_chain_start" and node in _PROGRESS_LABELS:
                    yield {
                        "data": json.dumps(
                            {"type": "progress", "stage": _PROGRESS_LABELS[node]},
                            ensure_ascii=False,
                        )
                    }

                # ── LLM 实时 token（仅最终生成节点）─────────────
                elif evt == "on_chat_model_stream" and node in _GENERATE_NODES:
                    chunk = event["data"].get("chunk")
                    # chunk.content 可能是 str；空 chunk（如仅含 tool_calls）跳过
                    if chunk and chunk.content:
                        yield {
                            "data": json.dumps(
                                {"type": "token", "content": chunk.content},
                                ensure_ascii=False,
                            )
                        }

                # ── 生成节点结束：从节点输出捕获元数据 ───────────
                elif evt == "on_chain_end" and node in _GENERATE_NODES:
                    output = event["data"].get("output", {})
                    if isinstance(output, dict):
                        # 各 generate_* 节点返回的部分 state 更新
                        _mode = output.get("answer_mode")
                        if _mode:
                            answer_mode = _mode
                        _srcs = output.get("sources")
                        if _srcs is not None:
                            sources = _srcs
                        # confidence 可能在顶层，也可能包在 structured_output 里
                        _conf = (output.get("structured_output") or {}).get("confidence")
                        if _conf is not None:
                            confidence = _conf

        except Exception as e:
            logger.error("chat_stream.error", error=str(e), exc_info=True)
            # 推送错误帧后 return，不再发 meta/done，前端可据此降级到 /chat
            yield {
                "data": json.dumps(
                    {"type": "error", "message": "流式输出异常，请使用普通接口重试"},
                    ensure_ascii=False,
                )
            }
            return

        # ── 元数据帧（流结束后一次性推送）──────────────────────
        yield {
            "data": json.dumps(
                {
                    "type":        "meta",
                    "session_id":  req.session_id,
                    "answer_mode": answer_mode,
                    "confidence":  confidence,
                    "sources":     sources,
                },
                ensure_ascii=False,
            )
        }
        # 显式结束标记，便于前端关闭 EventSource / 收起 loading
        yield {"data": json.dumps({"type": "done"})}

    return EventSourceResponse(event_generator())


# ── 接口 3：会话历史 ───────────────────────────────────────────

@router.get("/sessions/{session_id}/history", response_model=HistoryResponse)
async def get_session_history(
    session_id: str,
    current_user: dict = Depends(get_current_user),
):
    """
    获取会话历史消息与摘要。

    数据来自两处（互不阻塞，单侧失败仅打日志、另一侧仍返回）：
      ① DB qa_sessions.summary —— save_memory_node 写入的滚动摘要
      ② MemorySaver checkpoint —— 图状态中的 messages 列表
    """
    # 局部导入：历史接口调用频率相对低，避免模块顶层强依赖 DB / 消息类型
    from sqlalchemy import text as sa_text
    from langchain_core.messages import HumanMessage as LCHuman, AIMessage as LCAi
    from backend.dependencies import AsyncSessionLocal

    student_id = current_user["user_id"]
    # 必须与 /chat 使用同一套 thread_id 规则，否则读不到对应检查点
    thread_id  = build_thread_id(student_id, session_id)

    # ── ① 从 DB 读摘要 ────────────────────────────────────────
    # 摘要由 save_memory 在对话轮次过多时压缩写入；无会话行时 summary=None
    summary = None
    try:
        async with AsyncSessionLocal() as db_session:
            result = await db_session.execute(
                sa_text(
                    "SELECT summary FROM qa_sessions "
                    "WHERE thread_id = :tid AND student_id = :sid"
                ),
                {"tid": thread_id, "sid": student_id},
            )
            row = result.fetchone()
            if row:
                summary = row[0]
    except Exception as e:
        # DB 故障不阻断历史消息返回
        logger.warning("get_history.db_error", error=str(e))

    # ── ② 从 MemorySaver 读消息历史 ──────────────────────────
    # aget_state 读取该 thread_id 最新检查点；无历史时 state.values 可能为空
    messages: list[SessionMessage] = []
    total_turns = 0
    try:
        graph  = build_qa_graph()
        config = {"configurable": {"thread_id": thread_id}}
        state  = await graph.aget_state(config)
        if state and state.values:
            for msg in state.values.get("messages", []):
                # 兼容不同 LangChain 版本的内容取法：优先 .text，否则 .content
                content = (
                    msg.text
                    if hasattr(msg, "text") and not callable(msg.text)
                    else str(msg.content)
                )
                # 只映射人类 / AI 消息；系统消息等中间态不暴露给前端
                if isinstance(msg, LCHuman):
                    messages.append(SessionMessage(role="user", content=content, created_at=""))
                elif isinstance(msg, LCAi):
                    messages.append(SessionMessage(role="assistant", content=content, created_at=""))
            # 一轮对话按「用户提问」计数
            total_turns = sum(1 for m in messages if m.role == "user")
    except Exception as e:
        logger.warning("get_history.checkpoint_error", error=str(e))

    return HistoryResponse(
        session_id=session_id,
        messages=messages,
        summary=summary,
        total_turns=total_turns,
    )
