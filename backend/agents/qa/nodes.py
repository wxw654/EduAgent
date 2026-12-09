# backend/agents/qa/nodes.py
"""
QA Agent 的 LangGraph 节点实现。

本模块定义问答流水线中的全部节点函数。每个节点接收 QAState，返回要合并进
State 的字典（部分节点为纯副作用，返回空 dict）。

整体处理流程概览：
  classify_query
      ├─ GENERAL (+ 可选联网) → generate_general / web_search → generate_general
      ├─ PRECISE              → retrieve
      ├─ VAGUE                → hyde_generate → retrieve
      └─ BROAD                → multi_query_rewrite → retrieve
  retrieve 后按置信度分流：
      ├─ 高置信度 → generate_rag → save_memory
      └─ 低置信度 → [可选 web_search] → generate_direct → enqueue_pending → save_memory

设计要点：
  - 分类采用「规则 → MiniLM → LLM」分层，尽量少调大模型以控制延迟与成本
  - 检索（BGE-M3 / Milvus）为同步阻塞调用，一律用 run_in_executor 丢到线程池
  - 记忆摘要在 classify 时加载、在 save_memory 时写回，保持多轮连贯
"""

import asyncio
import uuid

from sqlalchemy import text
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from backend.agents.qa.state import QAState
from backend.agents.qa.prompts import (
    HYDE_PROMPT,
    MULTI_QUERY_REWRITE_PROMPT,
    RAG_ANSWER_PROMPT,
    DIRECT_ANSWER_PROMPT,
    GENERAL_ANSWER_PROMPT,
    RAG_STRATEGY_PROMPT,
    SYSTEM_PROMPT,
)
from backend.core.llm_factory import get_llm
from backend.core.memory import (
    trim_messages_to_window,
    should_trigger_summary,
    compress_to_summary,
    build_thread_id,
)
from backend.config import get_settings
from backend.core.logger import get_logger
from backend.core.query_classifier import get_query_classifier

logger = get_logger(__name__)

# ── 检索相关常量 ───────────────────────────────────────────────
# 不同 query_type 的召回量不同：模糊问题需要更多候选；宽泛问题拆成多路后每路少取一些
MAX_BROAD_QUERIES        = 3   # BROAD 分支最多并行的子 Query 数（过多会拉高延迟）
RECALL_TOP_K_PRECISE     = 8   # PRECISE：直接检索召回数
RECALL_TOP_K_VAGUE       = 10  # VAGUE：HyDE 语义扩充后多召回些，提高命中率
RECALL_TOP_K_BROAD_PER   = 4   # BROAD：每个子 Query 的召回数（多路合并后再精排截断）
RERANK_TOP_K             = 3   # 精排后保留的最终 chunk 数（喂给 LLM 的上下文条数）


# ──────────────────────────────────────────────────────────────
# 通用工具函数
# ──────────────────────────────────────────────────────────────

def _get_message_content(msg) -> str:
    """
    统一获取消息文本内容。

    LangChain 不同版本/消息类型上，文本可能在 .text 或 .content 上；
    .content 还可能是 list（多模态）。此处做兼容，保证后续 Prompt 拼接始终是 str。
    """
    # 优先用非可调用的 .text（部分消息对象提供）
    if hasattr(msg, "text") and not callable(getattr(msg, "text", None)):
        return msg.text
    if isinstance(msg.content, str):
        return msg.content
    # content 为 list 等复杂结构时，退化为字符串化
    return str(msg.content)


def _format_history_for_prompt(messages: list) -> str:
    """
    把最近几轮对话格式化为 Prompt 可用的纯文本。

    仅保留 Human / AI 轮次；AI 回答截断到 200 字，避免历史把 Prompt 撑得过长。
    """
    lines = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            lines.append(f"学员：{_get_message_content(msg)}")
        elif isinstance(msg, AIMessage):
            # AI 回答截断，避免 Prompt 过长、干扰当前问题
            lines.append(f"AI：{_get_message_content(msg)[:200]}...")
    return "\n".join(lines) if lines else "（无历史对话）"


_WEEKDAYS_CN = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]


def _current_datetime_str() -> str:
    """
    返回格式化的当前时间字符串，供注入 Prompt 使用。

    闲聊问「今天几号 / 星期几 / 现在几点」时，LLM 依赖该字段给出准确时间，
    而不是模型训练数据里的过时日期。
    """
    from datetime import datetime
    now = datetime.now()
    weekday = _WEEKDAYS_CN[now.weekday()]  # weekday(): 0=周一 … 6=周日
    return now.strftime(f"%Y年%m月%d日 {weekday} %H:%M")


def _build_system_content(summary: str | None = None) -> str:
    """
    构建注入了当前时间的 SystemMessage 内容，所有生成节点共用。

    Args:
        summary: 会话历史学习摘要；非空时追加进 System，帮助 LLM 保持多轮上下文连贯。

    Returns:
        完整的 system 文本（人设 + 当前时间 + 可选摘要）。
    """
    content = SYSTEM_PROMPT + f"\n\n【当前时间】{_current_datetime_str()}"
    if summary:
        content += f"\n\n【学员历史学习摘要】\n{summary}"
    return content


# ──────────────────────────────────────────────────────────────
# 联网请求自动识别
# 用户口语里常夹带「可以联网搜索」等指令，需从问题正文中剥离，并置 enable_web_search
# ──────────────────────────────────────────────────────────────

_WEB_SEARCH_HINTS = (
    "联网", "联网查询", "联网搜索", "上网查", "上网搜", "网上搜",
    "搜索一下", "可以搜索", "帮我搜", "百度一下", "谷歌一下",
)


def _extract_query_and_web_flag(raw: str) -> tuple[str, bool]:
    """
    检测用户消息是否含联网请求指令。

    返回 (清洗后的问题, 是否自动启用联网)。

    联网指令部分会被正则去掉，防止被 LLM 当作问题内容处理。
    例："AI是什么，如果不知道可以联网搜索"
      → ("AI是什么", True)
    """
    import re
    # 先用关键词粗判是否提到联网意图
    needs_web = any(h in raw for h in _WEB_SEARCH_HINTS)
    if not needs_web:
        return raw, False
    # 从句末剥离「如果不知道…可以联网搜索」一类尾巴；若剥空则回退到原文
    clean = re.sub(
        r'[，,。.？?！!\s]*(?:如果不知道|不知道的话|不清楚|你可以)'
        r'?\s*(?:可以)?(?:联网|上网|网上)'
        r'?(?:查询|搜索|搜一下|查一查|百度|谷歌).*$',
        '',
        raw,
    ).strip()
    return (clean or raw), True


# ──────────────────────────────────────────────────────────────
# 规则集（Layer 0）：零成本、毫秒级的 Query 预分类
# 命中则跳过 MiniLM / LLM，降低延迟与费用
# ──────────────────────────────────────────────────────────────

# 整句精确匹配：打招呼、感谢、自我介绍类寒暄
_GENERAL_EXACT = {
    "你好", "hi", "hello", "嗨", "hey",
    "谢谢", "谢谢你", "感谢", "thanks", "thank you",
    "你是谁", "你叫什么", "你叫什么名字", "你是什么",
    "你能做什么", "你有什么功能", "你能帮我做什么",
    "再见", "拜拜", "bye",
}

# 子串匹配：时间/天气/笑话等闲聊；命中 → GENERAL，跳过 RAG
_GENERAL_KEYWORDS = (
    "你是谁", "你叫什么", "你能做什么", "你有什么功能",
    "介绍一下你自己", "自我介绍",
    "今天天气", "天气怎么样",
    "讲个笑话", "说个故事",
    "今天是", "今天几号", "今天是几号", "今天是星期",
    "现在是", "现在几点", "现在时间", "当前时间", "当前日期",
    "几月几号", "星期几", "是几月", "几号了", "日期是", "今天日期",
)

# 命中即确认为专业问题，跳过 MiniLM，直接进 Layer 2（RAG 策略判定）
_SPECIALIZED_KEYWORDS = (
    "课程", "实战", "项目", "案例", "老师", "章节",
    "作业", "课堂", "培训", "我们学的", "课程项目",
    "第几章", "第几节", "训练营",
)

# 短句模糊表达 → VAGUE（适合 HyDE）
_VAGUE_QUERY_HINTS = (
    "没懂", "不懂", "不太懂", "讲讲", "解释一下",
    "啥意思", "什么意思", "看不懂",
)

# 宽泛/对比/全景类表达 → BROAD（适合 Multi-Query）
_BROAD_QUERY_HINTS = (
    "全面", "系统", "总结", "梳理", "路线",
    "对比", "区别", "全景", "有哪些",
)


def _rule_classify_general(query: str) -> bool:
    """规则层：是否为闲聊/时间/打招呼类（→ GENERAL，跳过知识库检索）。"""
    q = query.strip().lower()
    if q in _GENERAL_EXACT:
        return True
    return any(kw in q for kw in _GENERAL_KEYWORDS)


def _rule_classify_specialized(query: str) -> bool:
    """规则层：是否含课程/项目信号词（→ 专业路径，跳过 MiniLM）。"""
    q = query.lower()
    return any(kw in q for kw in _SPECIALIZED_KEYWORDS)


def _fast_rag_strategy(query: str) -> str:
    """
    规则快判 RAG 策略（通常 < 1ms，不调 LLM）。

    Returns:
        "VAGUE" | "BROAD" | "PRECISE"
        - 极短且含模糊词 → VAGUE
        - 含宽泛/对比词 → BROAD
        - 其余默认 PRECISE（最常见、延迟最低的路径）
    """
    q = query.strip().lower()
    # 极短模糊问法（如「没懂」）才走 VAGUE，避免长句误伤
    if len(q) <= 6 and any(kw in q for kw in _VAGUE_QUERY_HINTS):
        return "VAGUE"
    if any(kw in q for kw in _BROAD_QUERY_HINTS):
        return "BROAD"
    return "PRECISE"


async def _determine_rag_strategy(query: str) -> str:
    """
    LLM 精判 RAG 策略。

    仅在规则已判为 VAGUE/BROAD 且问题较长时调用，用于校正规则误判。
    temperature=0 保证标签输出稳定；解析失败或异常时兜底为 PRECISE。
    """
    try:
        llm = get_llm("qa", temperature=0)
        resp = await llm.ainvoke([
            HumanMessage(content=RAG_STRATEGY_PROMPT.format(query=query))
        ])
        label = _get_message_content(resp).strip().upper()
        if label in ("PRECISE", "VAGUE", "BROAD"):
            return label
    except Exception as e:
        logger.warning("classify_query.rag_strategy_failed", error=str(e))
    return "PRECISE"   # 兜底：最保守策略（直接检索，不额外走 HyDE / Multi-Query）


async def _determine_rag_strategy_fast(query: str) -> str:
    """
    两阶段策略判定，在延迟与准确率之间折中：

    ① 规则快判 → 若为 PRECISE，直接返回（不调 LLM）
    ② 规则判为 VAGUE/BROAD 且问题较长（≥18 字）→ LLM 校正（避免长句误判）
    ③ 规则判为 VAGUE/BROAD 且问题极短 → 直接相信规则（短句规则更可靠）
    """
    strategy = _fast_rag_strategy(query)
    if strategy == "PRECISE":
        return strategy
    if len(query.strip()) >= 18:
        return await _determine_rag_strategy(query)
    return strategy


# TODO 节点1：classify_query — Query 类型判断（含历史摘要加载）
async def classify_query_node(state: QAState) -> dict:
    """
    作用：图的入口节点：决定后续走 GENERAL / PRECISE / VAGUE / BROAD

    Query 分类节点，决定走哪条处理路径。

    同时负责从 DB 加载当前会话的历史摘要（合并了早期独立的 load_memory 节点，
    减少一次图跳转）。

    分类分层（由快到慢）：
      Layer 0a — 规则 GENERAL（闲聊/时间）
      Layer 0b — 关键词专业通道（课程/项目词 → 跳过 MiniLM）
      Layer 1  — MiniLM 二分类（general / specialized）
      Layer 2  — 专业问题再判 RAG 策略（PRECISE / VAGUE / BROAD）

    返回字段中的 query_type：
      GENERAL  → 跳过 RAG，直接 LLM 回答
      PRECISE  → 直接向量检索
      VAGUE    → 先 HyDE 再检索
      BROAD    → 先 Multi-Query 改写再并行检索
    """
    # ── 取最后一条 HumanMessage 作为原始输入 ─────────────────
    # messages 可能含多轮历史，分类只看最新用户问题
    # TODO 1.从状态里取输入数据
    messages = state.get("messages", [])
    raw_query = ""
    # todo 1.1 数据预处理：从最近的用户的输入，取出文本
    for msg in reversed(messages): # 首先把历史消息列表，倒置，只需取第一条HumanMessage,就是用户的最新输入
        if isinstance(msg, HumanMessage):
            raw_query = _get_message_content(msg)
            # 输出：'我们课程里双塔召回的实现方式是什么'
            break

    # todo 1.2 ── 联网指令识别：剥离口语指令，必要时打开 enable_web_search ──
    # 如何判断用户有联网的意图呢?业务规则字典+正则表达式模版
    original_query, auto_web = _extract_query_and_web_flag(raw_query)
    # 输出：auto_web->False
    # todo 1.3── 从 DB 加载历史摘要（供后续生成节点注入 SystemMessage）──
    existing_summary: str | None = None
    # 输出：None
    try:
        from backend.dependencies import AsyncSessionLocal
        # thread_id 由 student_id + session_id 组成，与 checkpointer / qa_sessions 对齐
        thread_id = build_thread_id(state["student_id"], state["session_id"])
        async with AsyncSessionLocal() as db:
            row = (await db.execute(
                text("SELECT summary FROM qa_sessions WHERE thread_id = :tid"),
                {"tid": thread_id},
            )).fetchone()
            existing_summary = row[0] if row else None
    except Exception as e:
        # 摘要加载失败不阻断问答主流程
        logger.warning("classify_query.load_memory_failed", error=str(e))

    # todo 1.4 各分支共用的基础 State 增量；后续按分类结果补上 query_type
    _base: dict = {
        "original_query":    original_query,
        "existing_summary":  existing_summary,
        "rewritten_queries": [],   # 清空，避免上一轮 BROAD 残留
        "hyde_document":     None, # 清空，避免上一轮 VAGUE 残留
    }
    # 用户口头要求联网，且前端未显式打开开关时，自动打开
    if auto_web and not state.get("enable_web_search", False):
        _base["enable_web_search"] = True
        logger.info("classify_query.auto_web_enabled", query=original_query[:50])
    # TODO 三层分类的入口
    # ──todo Layer 0a：规则 → GENERAL（闲聊/时间/打招呼）───────────
    if _rule_classify_general(original_query):
        logger.info("classify_query.general_by_rule", query=original_query[:50])
        return {**_base, "query_type": "GENERAL"}

    # ── Layer 0b：关键词快速通道 → 专业（课程/项目词）──────────
    # 明确是课程相关时，跳过 MiniLM，只做 RAG 策略判定
    if _rule_classify_specialized(original_query):
        logger.info("classify_query.specialized_by_keyword", query=original_query[:50])
        strategy = await _determine_rag_strategy_fast(original_query)
        logger.info("classify_query.rag_strategy", strategy=strategy)
        return {**_base, "query_type": strategy}

    # ── Layer 1：MiniLM 二分类（CPU 推理，线程池避免阻塞事件循环）──
    # 实现方式：异步里调用同步，在异步函数里，使用线程池执行同步
    loop = asyncio.get_running_loop()
    label, confidence = await loop.run_in_executor(
        None, get_query_classifier().classify, original_query
    )

    if label == "general":
        logger.info(
            "classify_query.general_by_minilm",
            query=original_query[:50],
            confidence=round(confidence, 4),
        )
        return {**_base, "query_type": "GENERAL"}

    # ── Layer 2：MiniLM → 专业，再判检索策略 ──────────────────
    logger.info(
        "classify_query.specialized_by_minilm",
        query=original_query[:50],
        confidence=round(confidence, 4),
    )
    strategy = await _determine_rag_strategy_fast(original_query)
    logger.info("classify_query.rag_strategy", strategy=strategy)
    return {**_base, "query_type": strategy}

# TODO 节点2：hyde_generate — HyDE 假设文档生成（VAGUE 分支）
async def hyde_generate_node(state: QAState) -> dict:
    """
    HyDE：
        Hypothetical Document Embeddings

    作用：
        针对模糊 Query，让 LLM 先生成一段假设性回答文档，用该文档的向量代替原始 Query 向量去检索。
        假设文档更接近知识库 chunk 的表述风格。

    适用场景：
        学员说「没懂」「啥意思」等，原 Query 语义信息不足，直接 embedding 检索效果差；

    参数temperature=0.3：
        需一定多样性（覆盖更多语义），又不能太随机（避免跑题）。
    """
    # TODO 1.从状态里取数据
    query    = state["original_query"]
    messages = state.get("messages", [])

    # TODO 2.处理节点核心逻辑
    # todo 最近约 3 轮（6 条消息），帮助 HyDE 理解「没懂」指的是上文哪段内容
    history_text = _format_history_for_prompt(messages[-6:])

    prompt = HYDE_PROMPT.format(history=history_text, query=query)

    llm = get_llm("qa", temperature=0.3)
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    hyde_doc = _get_message_content(response).strip()

    logger.info(
        "hyde_generate.done",
        query=query[:50],
        hyde_doc_length=len(hyde_doc),
    )

    return {"hyde_document": hyde_doc}

# TODO节点3：multi_query_rewrite — Multi-Query 改写（BROAD 分支）
async def multi_query_rewrite_node(state: QAState) -> dict:
    """
    作用：
        把一个宽泛问题拆成多个具体子问题，后续并行检索再合并
    输入：
        宽泛/极短 Query
    输出：
        改写为若干具体子 Query

    """
    query    = state["original_query"]
    messages = state.get("messages", [])

    # 取上一轮 AI 回答，用于推断「没懂 / 概括下」所指对象
    last_ai_text = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            last_ai_text = _get_message_content(msg)
            break

    prompt = MULTI_QUERY_REWRITE_PROMPT.format(
        last_answer=last_ai_text[:500] if last_ai_text else "（无上一轮回答）",
        query=query,
    )

    llm = get_llm("qa", temperature=0.3)
    response = await llm.ainvoke([HumanMessage(content=prompt)])

    # 解析：约定每行一个子 Query；去掉序号前缀（"1. " "①" "- " 等）
    # 过滤过短行，并截断到 MAX_BROAD_QUERIES，控制并行检索成本
    raw = _get_message_content(response).strip()
    print(f'raw: {raw}')
    rewritten = [line.lstrip("0123456789.-）)、 ").strip()
                 for line in raw.split("\n") if line.strip() and len(line.strip()) > 3][:MAX_BROAD_QUERIES]

    if not rewritten:
        rewritten = [query]   # 改写失败时回退到原始 Query，保证检索仍可执行

    logger.info(
        "multi_query_rewrite.done",
        original=query,
        count=len(rewritten),
        queries=rewritten,
    )

    return {"rewritten_queries": rewritten}

# TODO 节点4：retrieve — 混合召回 + 精排
async def retrieve_node(state: QAState) -> dict:
    """
    统一出口：ranked_chunks / confidence / is_high_confidence
    调用 retrieve() Pipeline 完成检索与精排，直接输出 ranked_chunks。

    三条路径：
      PRECISE → 用 original_query 直接检索
      VAGUE   → 用 hyde_document 替代 original_query（语义扩充）
      BROAD   → 对所有 rewritten_queries 并行检索，结果合并去重

    retrieve() 是同步函数（BGE-M3 CPU 推理 + Milvus 阻塞 IO），
    必须用 run_in_executor 包装，避免阻塞 asyncio 事件循环。
    """
    from backend.core.reranker import retrieve, RankedDocument
    # TODO 1. 从状态里取数据
    query_type     = state.get("query_type", "PRECISE").upper()
    tenant_id      = state["tenant_id"]          # 多租户隔离
    course_id      = state.get("course_id")      # 可选：限制在某门课的知识库
    original_query = state["original_query"]

    # TODO 2. 获取当前异步函数的事件循环，将检索模块的核心实现的同步函数，放到线程池里执行
    loop = asyncio.get_running_loop()

    # ── BROAD：并行多 Query 检索，合并去重 ───────────────────────
    if query_type == "BROAD" and state.get("rewritten_queries"):
        broad_queries = state["rewritten_queries"][:MAX_BROAD_QUERIES]

        async def retrieve_one(sub_query: str) -> tuple[list, float]:
            # 每个子 Query 独立召回 + 精排，再在外层按内容去重
            return await loop.run_in_executor(
                None,
                lambda: retrieve(
                    sub_query,
                    tenant_id,
                    course_id,
                    recall_top_k=RECALL_TOP_K_BROAD_PER,
                    rerank_top_k=RERANK_TOP_K,
                ),
            )

        results = await asyncio.gather(*[retrieve_one(q) for q in broad_queries])

        # 合并去重：content 前 100 字符为 key，同一内容保留最高分
        seen: dict[str, RankedDocument] = {}
        for ranked_docs, _ in results:
            for doc in ranked_docs:
                key = doc.content[:100]
                if key not in seen or doc.score > seen[key].score:
                    seen[key] = doc

        # 跨子 Query 合并后再按分数截断到最终 Top-K
        merged = sorted(seen.values(), key=lambda x: x.score, reverse=True)[:RERANK_TOP_K]

    # ── PRECISE / VAGUE：单路检索 ─────────────────────────────────
    else:
        if query_type == "VAGUE" and state.get("hyde_document"):
            # HyDE：用假设文档做 query embedding，召回量略大
            query_text = state["hyde_document"]
            recall_top_k = RECALL_TOP_K_VAGUE
        else:
            #TODO  PRECISE，或 VAGUE 但 HyDE 失败：退回原始问题
            query_text = original_query
            recall_top_k = RECALL_TOP_K_PRECISE

        # TODO 精确类型的问题，直接进行检索
        merged, _ = await loop.run_in_executor(
            None,
            lambda: retrieve(
                query_text,
                tenant_id,
                course_id,
                recall_top_k=recall_top_k,
                rerank_top_k=RERANK_TOP_K,
            ),
        )

    # ── 转换 RankedDocument → dict，写入 State（便于序列化 / 前端展示）──
    ranked_chunks = [
        {
            "content": doc.content,
            "score": doc.score,
            "metadata": doc.metadata,
        }
        for doc in merged
    ]

    # 精排 confidence 路由：取 Top-1 的 BGE-Reranker 概率分
    # ≥ 0.75 → 高置信度，走 generate_rag；< 0.75 → 低置信度，走 Web / 直答兜底
    confidence = ranked_chunks[0]["score"] if ranked_chunks else 0.0
    is_high_confidence = confidence >= 0.75

    logger.info(
        "retrieve.done",
        query_type=query_type,
        ranked=len(ranked_chunks),
        confidence=round(confidence, 4),
        is_high_confidence=is_high_confidence,
    )

    return {
        "ranked_chunks": ranked_chunks,
        "confidence": confidence,
        "is_high_confidence": is_high_confidence,
    }

# TODO 节点5：generate_rag — 高置信度 RAG 生成
async def generate_rag_node(state: QAState) -> dict:
    """
    作用：
        严格基于知识库 chunk 回答，并附参考来源
    输入：
        精排后的 Top-K 文档
    处理：
        1）拼成 context，让 LLM 严格基于知识库内容回答。
        2）回答末尾附加 参考来源；
        3）支持历史摘要注入以保持多轮连贯性。
        注意：最后一条 HumanMessage 已写入 RAG_ANSWER_PROMPT 的 {query}，
        历史窗口故意排除它，避免同一问题在上下文中重复出现。
    输出：
        LLM推理
    """
    # TODO 1.从状态里读取数据
    ranked_chunks = state.get("ranked_chunks", [])
    query         = state["original_query"]
    messages      = state.get("messages", [])
    summary       = state.get("existing_summary")
    # TODO 2.处理节点自己业务逻辑
    # todo 2.1构建知识库上下文与去重后的来源列表
    context_parts = [] # 保存文本
    sources = [] # 保存文本的溯源信息
    for i, chunk in enumerate(ranked_chunks, 1):
        context_parts.append(f"【参考{i}】\n{chunk['content']}")
        source_name = chunk.get("metadata", {}).get("source_name", "课程文档")
        if source_name not in sources:
            sources.append(source_name)

    context_text = "\n\n".join(context_parts)

    # todo 2.2SystemMessage：人设 + 当前时间 + 可选历史摘要
    llm_messages = [SystemMessage(content=_build_system_content(summary))]

    # todo 2.3 注入历史对话窗口（排除最后一条 HumanMessage）
    windowed = trim_messages_to_window(messages[:-1], window_size=10)
    for msg in windowed:
        if not isinstance(msg, SystemMessage):
            llm_messages.append(msg)

    # todo 2.3 封装PROMT
    rag_prompt = RAG_ANSWER_PROMPT.format(context=context_text, query=query)
    llm_messages.append(HumanMessage(content=rag_prompt))

    # todo 2.4 streaming=True：配合 API 层 token 流式输出
    llm = get_llm("qa", streaming=True)
    response = await llm.ainvoke(llm_messages)
    answer_text = _get_message_content(response).strip()

    # 正文后附参考来源，便于学员溯源
    sources_text = "\n".join([f"  • {s}" for s in sources])
    final_answer = f"{answer_text}\n\n📚 **参考来源**\n{sources_text}"

    logger.info(
        "generate_rag.done",
        answer_length=len(final_answer),
        sources=sources,
        confidence=round(state.get("confidence", 0), 4),
    )

    return {
        "answer":      final_answer,
        "sources":     sources,
        "answer_mode": "rag",
        # 追加 AI 消息，供 checkpointer / 后续轮次使用
        "messages":    [AIMessage(content=final_answer)],
        # 是否触发摘要压缩：由对话轮数阈值决定，save_memory 节点消费
        "should_summarize": should_trigger_summary(messages[:-1]),
        "structured_output": {
            "answer":      final_answer,
            "sources":     sources,
            "confidence":  state.get("confidence", 0),
            "answer_mode": "rag",
        },
    }

# TODO 节点6：web_search — Web 搜索补充（低置信度 / GENERAL+联网 共用）
async def web_search_node(state: QAState) -> dict:
    """
    作用：
      1. 知识库置信度不足且用户开启联网 → 补充互联网信息后走 generate_direct
      2. GENERAL 且用户要求联网 → 搜索后走 generate_general

    MCP Server 未配置或调用失败时返回空列表，后续节点按「无搜索结果」逻辑继续。
    """
    from backend.mcp.client import call_mcp_tool

    # TODO 1.读取本地的配置文件信息---->MCP服务
    settings = get_settings()

    # 未配置 MCP URL：直接跳过，不报错
    if not settings.web_search_mcp_url:
        return {"web_search_results": []}

    try:
        results = await call_mcp_tool(
            server_url=settings.web_search_mcp_url,
            tool_name="web_search",
            arguments={
                "query":       state["original_query"],
                "max_results": 3,
            },
            timeout=10.0,
        )
        count = len(results or [])
        logger.info("web_search.done", count=count)
        return {"web_search_results": results or []}
    except Exception as e:
        logger.warning("web_search.failed", error=str(e))
        return {"web_search_results": []}

# TODO 节点7：generate_direct — 低置信度 LLM 直答（可含 Web 补充）
async def generate_direct_node(state: QAState) -> dict:
    """
    低置信度 LLM 直答节点。

    知识库无足够相关内容时，改用 LLM 参数知识回答：
      - 有 Web 搜索结果 → 注入为上下文，answer_mode=web_augmented
      - 无搜索结果     → 回答末尾追加 ⚠️ 提示，answer_mode=llm_direct

    Web 来源 URL 放在 sources 字段给前端折叠展示，不拼进正文，避免干扰阅读。
    """
    # TODO 1. 从状态里取数据
    query    = state["original_query"]
    messages = state.get("messages", [])
    summary  = state.get("existing_summary")

    # TODO 2. 封装系统提示词
    llm_messages = [SystemMessage(content=_build_system_content(summary))]

    # TODO 3.获取短期记忆（固定的滑动窗口）
    # 与 RAG 路径一致：历史窗口排除当前问题，问题写在 DIRECT_ANSWER_PROMPT 里
    windowed = trim_messages_to_window(messages[:-1], window_size=10)
    for msg in windowed:
        if not isinstance(msg, SystemMessage):
            llm_messages.append(msg)

    # ── Web 搜索结果注入（若上一节点有产出）────────────────────
    web_results = state.get("web_search_results") or []
    web_context = ""
    web_sources: list[str] = []
    if web_results:
        snippets = "\n".join(
            f"  [{i + 1}] {r.get('title', '')}（{r.get('url', '')}）\n {r.get('snippet', '')[:300]}"
            for i, r in enumerate(web_results)
        )
        web_context = f"\n\n【Web 搜索补充参考】\n{snippets}"
        web_sources = [r.get("url", "") for r in web_results if r.get("url")]

    direct_prompt = DIRECT_ANSWER_PROMPT.format(query=query) + web_context
    llm_messages.append(HumanMessage(content=direct_prompt))

    # TODO LLM+PROMPT推理答案
    llm = get_llm("qa", streaming=True)
    response = await llm.ainvoke(llm_messages)
    answer_text = _get_message_content(response).strip()

    if web_sources:
        # URL 通过 sources 传给前端，由 UI 折叠面板展示，不拼进正文
        final_answer = answer_text
        answer_mode  = "web_augmented"
    else:
        # 无外部依据时明确告知学员：回答来自通用知识，非课程知识库
        final_answer = (
            f"{answer_text}\n\n"
            f"⚠️ **说明**：以上为 AI 基于通用知识的回答，课程知识库中暂无相关内容。"
            f"建议以教师讲解为准，或联系教师补充相关资料。"
        )
        answer_mode = "llm_direct"

    logger.info(
        "generate_direct.done",
        answer_length=len(final_answer),
        confidence=round(state.get("confidence", 0), 4),
        web_sources=len(web_sources),
    )

    return {
        "answer":      final_answer,
        "sources":     web_sources,
        "answer_mode": answer_mode,
        "messages":    [AIMessage(content=final_answer)],
        "should_summarize": should_trigger_summary(messages),
        "structured_output": {
            "answer":      final_answer,
            "sources":     web_sources,
            "confidence":  state.get("confidence", 0),
            "answer_mode": answer_mode,
        },
    }

# TODO 节点8：generate_general — 通用问题直答（跳过 RAG）
async def generate_general_node(state: QAState) -> dict:
    """
    通用问题直答节点（query_type=GENERAL）。

    适用于：打招呼、问时间、闲聊等与课程无关的问题。
    联网模式下若 web_search_results 非空，注入搜索结果以提供时效性信息
    （如天气、新闻）；confidence 固定为 1.0（不涉及知识库匹配）。
    """
    query       = state["original_query"]
    messages    = state.get("messages", [])
    web_results = state.get("web_search_results") or []

    # 可选：把 Web 结果格式化进 Prompt（GENERAL_ANSWER_PROMPT 的 {web_context}）
    web_context = ""
    web_sources: list[str] = []
    if web_results:
        snippets = "\n".join(
            f"  [{i + 1}] {r.get('title', '')}（{r.get('url', '')}）\n"
            f"      {r.get('snippet', '')[:300]}"
            for i, r in enumerate(web_results)
        )
        web_context = f"【Web 搜索结果】\n{snippets}\n\n"
        web_sources = [r.get("url", "") for r in web_results if r.get("url")]

    history_text = _format_history_for_prompt(messages[-6:])
    prompt = GENERAL_ANSWER_PROMPT.format(
        query=query,
        history=history_text,
        current_time=_current_datetime_str(),  # 回答「今天几号」等依赖此字段
        web_context=web_context,
    )

    llm = get_llm("qa", streaming=True)
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    answer_text = _get_message_content(response).strip()

    answer_mode = "web_augmented" if web_sources else "general"

    logger.info(
        "generate_general.done",
        answer_length=len(answer_text),
        web_sources=len(web_sources),
    )

    return {
        "answer":      answer_text,
        "sources":     web_sources,
        "answer_mode": answer_mode,
        "messages":    [AIMessage(content=answer_text)],
        "should_summarize": should_trigger_summary(messages),
        "structured_output": {
            "answer":      answer_text,
            "sources":     web_sources,
            "confidence":  1.0,
            "answer_mode": answer_mode,
        },
    }

# TODO 节点9：enqueue_pending — 低置信度问题入队（纯副作用）
async def enqueue_pending_node(state: QAState) -> dict:
    """
    作用：供教师后台审查、补充知识库；失败不影响已生成的回答
    将低置信度问题写入 knowledge_pending_queue，供教师审查补充知识库。

    触发时机：仅 generate_direct 之后（知识库不够用时的兜底路径）。
    写入字段：
      - question / confidence：便于教师按置信度排序优先补课
      - status 固定 'pending'：后台审核通过后由其他流程改状态

    ON CONFLICT DO NOTHING：幂等写入，同一问题重复触发不会产生重复记录。
    失败静默，不影响已生成的回答。返回 {} 不修改 State。
    """
    from backend.dependencies import AsyncSessionLocal

    try:
        async with AsyncSessionLocal() as session:
            async with session.begin():
                # 幂等插入：依赖表上唯一约束；冲突则忽略，避免重复入队
                await session.execute(
                    text("""
                        INSERT INTO knowledge_pending_queue
                            (id, tenant_id, question, student_id, confidence, status)
                        VALUES (:id, :tenant_id, :question, :student_id, :confidence, 'pending')
                        ON CONFLICT DO NOTHING
                    """),
                    {
                        "id":         str(uuid.uuid4()),
                        "tenant_id":  state["tenant_id"],
                        "question":   state["original_query"],
                        "student_id": state["student_id"],
                        "confidence": state.get("confidence", 0.0),
                    },
                )
        logger.info(
            "enqueue_pending.done",
            question=state["original_query"][:50],
            confidence=state.get("confidence", 0),
        )
    except Exception as e:
        # 入队失败只打日志：学员侧回答已经生成，不应因队列写失败而报错
        logger.warning("enqueue_pending.failed", error=str(e))

    return {}

# TODO 节点10：save_memory — 记忆保存（纯副作用）
async def save_memory_node(state: QAState) -> dict:
    """
    作用：条件触发摘要压缩，并 UPSERT 到 qa_sessions
    记忆保存节点：条件触发摘要压缩 + 写回 qa_sessions 表。

    should_summarize=True（对话超过阈值轮数）时先压缩历史再写库。
    两步均失败静默，不中断流程。返回 {} 不修改 State。

    压缩后的 summary 会在下一轮 classify_query 时再次加载进 existing_summary。
    """
    from backend.dependencies import AsyncSessionLocal

    messages   = state.get("messages", [])
    student_id = state["student_id"]
    session_id = state["session_id"]
    tenant_id  = state["tenant_id"]
    thread_id  = build_thread_id(student_id, session_id)
    summary    = state.get("existing_summary")

    # ── 条件触发摘要压缩 ─────────────────────────────────────────
    # 仅当生成节点标记 should_summarize=True 时执行，避免每轮都调 LLM 压缩
    if state.get("should_summarize", False):
        msgs_to_compress = trim_messages_to_window(messages, window_size=10)

        try:
            # 在已有摘要基础上增量压缩，保留长期学习上下文
            summary = await compress_to_summary(
                messages=msgs_to_compress,
                existing_summary=summary,
            )
            logger.info("save_memory.summary_compressed", thread_id=thread_id)
        except Exception as e:
            logger.warning("save_memory.compress_failed", error=str(e))

        # ── UPSERT 到 qa_sessions 表（仅在触发摘要压缩时写回）────────
        # 新会话首次插入；同 thread_id 冲突则更新 summary 并递增 version
        try:
            async with AsyncSessionLocal() as session:
                async with session.begin():
                    await session.execute(
                        text("""
                            INSERT INTO qa_sessions
                                (id, tenant_id, student_id, thread_id, summary, summary_version)
                            VALUES (:id, :tenant_id, :student_id, :thread_id, :summary, 1)
                            ON CONFLICT (thread_id) DO UPDATE
                                SET summary         = EXCLUDED.summary,
                                    summary_version = qa_sessions.summary_version + 1,
                                    updated_at      = NOW()
                        """),
                        {
                            "id":         str(uuid.uuid4()),
                            "tenant_id":  tenant_id,
                            "student_id": student_id,
                            "thread_id":  thread_id,
                            "summary":    summary,
                        },
                    )
        except Exception as e:
            logger.warning("save_memory.db_write_failed", error=str(e))

    return {}

# ──────────────────────────────────────────────────────────────
# 本地手动调试入口（python -m backend.agents.qa.nodes）
# 下方大量用例默认注释；按需解开某一段并保证 DB / MCP / 向量库可用
# ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # messages = [SystemMessage(content="你是一个专家"),
    #             HumanMessage(content="你是谁"),
    #             AIMessage(content="我叫张三")]
    #
    # print(_format_history_for_prompt(messages))
    # print(_current_datetime_str())
    # _build_system_content()
    # print(_extract_query_and_web_flag(raw="什么是AI, 如果不知道可以联网搜索"))
    # print(_rule_classify_general(query="你好"))
    # print(_rule_classify_specialized(query="AI课程怎么样"))
    # print(_fast_rag_strategy(query="全面的帮我概括下"))
    import asyncio
    # print(asyncio.run(_determine_rag_strategy(query="Transformer模型的架构组成部分是什么")))
    # 测试下规则下：判断问题为GENERAL
    # state = {"messages": [HumanMessage(content="模型训练的时候是怎么计算梯度的"),
    #                       AIMessage(content="反向传播的算法")],
    #          "original_query":"给我概括下",
    #          "student_id":"stu_001",
    #          "session_id":"sess_001"}
    # result = asyncio.run(classify_query_node(state))
    # result = asyncio.run(hyde_generate_node(state))
    # result = asyncio.run(multi_query_rewrite_node(state))
    # print(f'result: {result}')
    # results = asyncio.run(retrieve_node(state))
    # state.update(results)
    # results2 = asyncio.run(generate_rag_node(state))
    # print(results2)
    # 一定开启mcp server服务（new_main.py运行）
    # results3 = asyncio.run(web_search_node(state))
    # # print(f'results3={results3}')
    # state = {"query_type":"PRECISE",
    #          "original_query":"什么是AI",
    #          "tenant_id":"tenant_default",}
    # #
    # web_search_results = {'web_search_results': [{'title': '人工智能',
    #                                              'url': 'https:www.123.com',
    #                                              'snippet': '人工智能',
    #                                              'content': '人工智能（AI）让机器像人一样智能，代替人类工作'}]}
    # state.update(web_search_results)
    # # results4 = asyncio.run(generate_direct_node(state))
    # # print(results4)
    # results5 = asyncio.run(generate_general_node(state))
    # print(results5)
    # state = {"query_type": "PRECISE",
    #          "original_query": "什么是AI",
    #          "tenant_id": "tenant_default", }
    # # state.update(web_search_results)
    # state = {"query_type": "PRECISE",
    #          "original_query": "AI和JAVA有什么区别和联系",
    #          "tenant_id": "tenant_default",
    #          "student_id":"1efe1246-e355-4714-8b1b-bd4e7c8bce51", #必须在users库中出现
    #          "confidence": 0.74}
    #
    # asyncio.run(enqueue_pending_node(state))
    state = {"messages": [HumanMessage(content="模型训练的时候是怎么计算梯度的"),
                          AIMessage(content="反向传播的算法")],
             "original_query": "给我概括下",
             "student_id":"1efe1246-e355-4714-8b1b-bd4e7c8bce51",
             "tenant_id": "tenant_default",
             "session_id": "sess_001",
             "existing_summary":"这是我们给大家演示的最最新的摘要"}
    result5 = asyncio.run(save_memory_node(state))
    print("*"*80)
    print(result5)
