# backend/agents/interview/nodes.py
# ─────────────────────────────────────────────────────────────
# 模拟面试 Agent — LangGraph 节点实现
#
# 【本文件职责】
#   实现 graph.py 中注册的全部节点函数。每个节点：
#     1. 从 InterviewState 读取所需字段
#     2. 执行业务逻辑（查库 / 调 LLM / 纯规则）
#     3. 返回 dict，由 LangGraph 合并回 State（未返回的字段保持不变）
#
# 【图拓扑（与 graph.py 一致）】
#   START → load_context → check_stage
#                             ├─(FINISHED)→ generate_report → save_report → save_memory → END
#                             └─(其他)   → evaluate_answer → generate_response → save_memory → END
#
# 【面试阶段顺序】
#   WARMUP（破冰）→ TECH_BASE（技术基础）→ PROJECT（项目深挖）→ CLOSING（反问）→ FINISHED
#
# 【节点一览】
#   load_context_node      每轮入口：首轮初始化 State/题库/简历；每轮刷新摘要
#   check_stage_node       纯规则：判断是否推进阶段 / 强制结束
#   evaluate_answer_node   评估上轮回答质量（追问/换题的依据）
#   generate_response_node 按阶段分派生成面试官回复
#   generate_report_node   FINISHED 后生成五维度结构化报告
#   save_report_node       报告落库，会话 status=finished
#   save_memory_node       按需压缩摘要并 UPSERT 到 interview_sessions
#
# 【约定】
#   - 节点失败尽量降级（空题库、默认质量 ADEQUATE、保守报告），不抛死整场面试
#   - DB 访问用 AsyncSessionLocal，各查询独立 session，便于 asyncio.gather 并行
# ─────────────────────────────────────────────────────────────

import asyncio
import json
import uuid

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from sqlalchemy import text

from backend.agents.interview.state import (
    InterviewState, InterviewStage, AnswerQuality, InterviewReport,
)
from backend.agents.interview.prompts import (
    SYSTEM_PROMPT, WARMUP_PROMPT, INTRO_EVAL_TECH_FIRST_PROMPT,
    TECH_BASE_PROMPT, PROJECT_PROMPT, CLOSING_PROMPT,
    STAGE_TRANSITION_PROMPTS, EVALUATE_ANSWER_PROMPT,
    EVALUATE_THINK_PROMPT, GENERATE_REPORT_PROMPT,
    TECH_BASE_GENERATE_PROMPT,
)

from backend.core.llm_factory import get_llm, get_structured_llm
from backend.core.memory import (
    build_thread_id, should_trigger_summary,
    compress_to_summary, trim_messages_to_window,
)
from backend.core.logger import get_logger
from backend.dependencies import AsyncSessionLocal

logger = get_logger(__name__)  # 本模块结构化日志器（事件名.动作 风格）

# TODO 全局常量
DEFAULT_MAX_TURNS = 40                   # 一场面试总轮数上限（防无限进行；逼近时强制 FINISHED）
MAX_FOLLOWUP_PER_QUESTION = 2            # 同一道题 / 同一项目最多追问次数

# TODO 各阶段「最少 / 最多」轮数（check_stage_node 用）
#   min：达到后才允许按「内容条件」推进
#   max：达到后强制推进，避免某一阶段卡死
STAGE_MIN_TURNS = {
    InterviewStage.WARMUP.value:    1,   # 热身至少 1 轮（学员完成自我介绍即可推进）
    InterviewStage.TECH_BASE.value: 6,   # 技术环节至少 6 轮
    InterviewStage.PROJECT.value:   2,   # 项目环节至少 2 轮
    InterviewStage.CLOSING.value:   2,   # 反问环节至少 2 轮
}
STAGE_MAX_TURNS = {
    InterviewStage.WARMUP.value:    4,   # 热身最多 4 轮（避免卡住）
    InterviewStage.TECH_BASE.value: 12,  # 技术环节最多 12 轮
    InterviewStage.PROJECT.value:   14,  # 项目环节最多 14 轮
    InterviewStage.CLOSING.value:   4,   # 反问环节最多 4 轮
}


# TODO 工具函数（消息文本提取 / LLM 动态出题）

def _msg_text(msg: BaseMessage) -> str:
    """安全提取消息文本，兼容 str 和 list（多模态）content。"""
    content = msg.content                 # 取出消息内容（可能是 str 或 list）
    if isinstance(content, list):         # 多模态消息：content 是片段列表
        return "".join(                   # 把各片段的文本拼起来
            p.get("text", "") if isinstance(p, dict) else str(p)  # dict 取 text 字段，否则 str()，图片等非文本p.get("text","")
            for p in content
        )
    return str(content)                   # 普通字符串直接返回


async def _generate_questions_by_llm(target_position: str, count: int = 8) -> list:
    """
    根据目标岗位用 LLM 动态生成技术面试题，作为 DB 题库的替代/补充。

    参数：target_position（岗位，决定出题方向）、count（题数，默认 8）
    返回：题目字典列表，每项 = {id, content, difficulty, tags, asked}；失败返回 []。
    """
    try:                                            # 出题失败不应让整个加载崩，包 try
        llm = get_llm("interview", temperature=0.3) # 取模型（温度 0.3，出题略有多样性）
        prompt = TECH_BASE_GENERATE_PROMPT.format(  # 拼出题 Prompt
            position=target_position,               # 填岗位
            count=count,                            # 填题数
        )
        response = await llm.ainvoke([HumanMessage(content=prompt)])  # 调大模型
        text = _msg_text(response).strip()          # 安全取出回复文本

        # 兼容 LLM 有时用 ```json ... ``` 包裹输出：把里面以 [ 开头的那段抠出来
        if "```" in text:
            parts = text.split("```")               # 按围栏切开
            for part in parts:
                stripped = part.strip()
                if stripped.startswith("json"):     # 去掉可能的 "json" 语言标记
                    stripped = stripped[4:].strip()
                if stripped.startswith("["):        # 找到以 [ 开头的题目数组
                    text = stripped
                    break

        questions_raw = json.loads(text)            # 解析成 Python 列表
        result = []                                 # 收集规整后的题目
        for i, q in enumerate(questions_raw):       # 逐题处理
            if not isinstance(q, dict) or not q.get("content"):  # 跳过格式不对/无题干的
                continue
            result.append({                         # 规整成统一结构
                "id":         f"llm_{i}",           # LLM 题用 llm_0/llm_1... 当 id
                "content":    q["content"],         # 题干
                "difficulty": q.get("difficulty", "medium"),     # 难度（缺省 medium）
                "tags":       q.get("tags", [target_position]),  # 标签（缺省用岗位名）
                "asked":      False,                # 初始都没问过
            })
        logger.info("generate_questions_llm.done", count=len(result), position=target_position)
        return result                               # 返回题库
    except Exception as e:                          # 出题失败（LLM 报错/JSON 解析失败等）
        logger.warning("generate_questions_llm.failed", error=str(e))
        return []                                   # 返回空，让 load_context 降级到纯 DB 题库


# TODO 节点 1：load_context — 每轮入口（上下文加载 / 首轮初始化）
async def load_context_node(state: InterviewState) -> dict:
    """
    上下文加载节点（每轮第一个执行）。

    读取 state：
        student_id / session_id        定位会话（拼 thread_id）
        total_turn_count               判断是否首轮（==0 即首轮）
        resume_review_id               首轮用它读简历联动数据（可为空）
        target_position                首轮用它生成/查询题库
        resume_projects / resume_skills 首轮的兜底初始值
    返回（合并进 state）：
        首轮：current_stage / 各计数 / question_bank / resume_projects / resume_skills
              / existing_summary 等一整套初始化
        非首轮：只刷新 existing_summary

    核心步骤：
        1. 校验 student_id / session_id，缺一即返回空；拼 thread_id 定位会话
        2. 用 total_turn_count == 0 判断是否首轮
        3. 首轮：写入热身阶段等默认状态，再 gather 并行四路 I/O
           （简历 / DB 题库 / LLM 出题 / 历史摘要）
                - LLM 题优先、DB 题兜底；
                - 有简历则覆盖项目/技能；
                - 写入题库与摘要
        4. 非首轮：只刷新 existing_summary，不重初始化阶段/计数/题库
        5. 返回 updates，由图框架合并进 state
    """
    # ── Step 1：定位这场面试 ─────────────────────────────────
    student_id = state.get("student_id") or ""       # 谁在面试
    session_id = state.get("session_id") or ""       # 哪一场
    if not student_id or not session_id:             # 缺 ID → 无法定位，降级返回空（不抛错）
        logger.error("load_context.missing_ids", state_keys=list(state.keys()))
        return {}
    thread_id = build_thread_id(student_id, session_id)  # 拼会话 key，后面查摘要用
    # 输出：'student_4870f266-7372-4aca-87e6-2d96a70d98b8_session_b896c684-7ea7-4d14-bce2-7bd15775ab5f'
    # total_turn_count 缺失或为 0 → 首轮（要初始化）；>0 → 续面（只刷新摘要）
    is_first_turn = state.get("total_turn_count", 0) == 0
    updates: dict = {}                               # 本节点要写回 state 的字段，最后一次性 return

    # ── Step 2：三个内部查询（各自独立 session，失败返回空，不拖垮面试）──

    async def _fetch_resume(resume_review_id: str) -> dict:
        # 简历审查 Agent 写过的结构化数据 → 只取项目 / 技能，给 PROJECT 阶段用
        try:
            async with AsyncSessionLocal() as s:
                result = await s.execute(
                    text("SELECT structured_data FROM resume_reviews WHERE id = :id"),
                    {"id": resume_review_id},
                )
                row = result.mappings().fetchone()
            if row and row["structured_data"]:       # 有数据才解析
                raw = row["structured_data"]
                structured = raw if isinstance(raw, dict) else json.loads(raw)  # 兼容 dict / JSON 字符串
                return {
                    "resume_projects": structured.get("projects", []),
                    "resume_skills":   structured.get("skills_list", []),
                }
        except Exception as e:
            logger.warning("load_context.resume_load_failed", error=str(e))
        return {}                                    # 没读到 / 读失败 → 空，后面用 state 兜底

    async def _fetch_questions(target: str) -> list:
        # 静态题库兜底：本岗位 + general，medium 优先，同难度随机，最多 20 道
        try:
            async with AsyncSessionLocal() as s:
                result = await s.execute(
                    text("""
                        SELECT id, content, difficulty, tags
                        FROM interview_questions
                        WHERE (target_position = :target OR target_position = 'general')
                          AND is_active = TRUE
                        ORDER BY
                            CASE difficulty
                                WHEN 'medium' THEN 1
                                WHEN 'easy'   THEN 2
                                ELSE 3
                            END,
                            RANDOM()
                        LIMIT 20
                    """),
                    {"target": target},
                )
                rows = result.mappings().all()
            return [                                 # 规整成和 LLM 题相同的结构
                {
                    "id":         str(r["id"]),
                    "content":    r["content"],
                    "difficulty": r["difficulty"],
                    "tags":       r["tags"] if isinstance(r["tags"], list) else (r["tags"] or []),
                    "asked":      False,             # 还没问过；TECH_BASE 选题靠这个跳过
                }
                for r in rows
            ]
        except Exception as e:
            logger.warning("load_context.question_bank_failed", error=str(e))
            return []                                # 表挂了也不影响，后面可纯靠 LLM 题

    async def _fetch_summary() -> str | None:
        # 读本会话已压缩的历史摘要，给后续节点当「更早的上下文」
        try:
            async with AsyncSessionLocal() as s:
                result = await s.execute(
                    text("SELECT summary FROM interview_sessions WHERE thread_id = :tid"),
                    {"tid": thread_id},
                )
                row = result.mappings().fetchone()
            return row["summary"] if row else None   # 没有行 / 还没压缩过 → None
        except Exception as e:
            logger.warning("load_context.summary_load_failed", error=str(e))
            return None

    # ── Step 3：首轮初始化整套状态；非首轮只刷新摘要 ─────────
    if is_first_turn:
        updates.update({                             # 先写默认值，保证后续节点不会读到 None
            "current_stage":       InterviewStage.WARMUP.value,   # 从破冰开始
            "stage_turn_count":    0,                # 本阶段轮数
            "total_turn_count":    0,                # 整场轮数
            "followup_count":      0,                # 同一题追问次数
            "projects_asked":      [],               # 已深挖过的项目
            "last_answer_quality": AnswerQuality.ADEQUATE.value,  # 还没有上一题，给中性值
            "max_turns":           DEFAULT_MAX_TURNS,# 上限 40 轮
            "report":              None,             # 报告要等 FINISHED 才生成
            "should_summarize":    False,            # 首轮不压缩
            "resume_projects":     state.get("resume_projects") or [],  # 先用调用方传入的，下面可能覆盖
            "resume_skills":       state.get("resume_skills") or [],
        })

        resume_review_id = state.get("resume_review_id")  # 有 ID 才查简历表
        target = state.get("target_position", "")         # 岗位：同时给 DB 筛选和 LLM 出题

        async def _noop_resume():                    # 没简历 ID 时的占位协程（gather 需要四路都是 awaitable）
            return {}

        # TODO 四路并行：简历 / DB 题库 / LLM 出题 / 摘要；总耗时 ≈ 最慢一路（通常是 LLM）
        resume_coro    = _fetch_resume(resume_review_id) if resume_review_id else _noop_resume()
        questions_coro = _fetch_questions(target)
        llm_q_coro     = _generate_questions_by_llm(target)
        summary_coro   = _fetch_summary()

        resume_data, db_questions, llm_questions, existing_summary = await asyncio.gather(
            resume_coro, questions_coro, llm_q_coro, summary_coro
        )

        # 组题库：LLM 题在前（更贴岗位）；LLM 失败则纯用 DB 题
        if llm_questions:
            question_bank = llm_questions + (db_questions if db_questions else [])
        else:
            question_bank = db_questions

        if resume_data:                              # DB 读到简历 → 覆盖上面的兜底空列表
            updates["resume_projects"] = resume_data.get("resume_projects", [])
            updates["resume_skills"]   = resume_data.get("resume_skills", [])
            logger.info("load_context.resume_loaded", projects=len(updates["resume_projects"]))

        updates["question_bank"]    = question_bank     # TECH_BASE 从这里选题
        updates["existing_summary"] = existing_summary  # 断线重连时可能已有旧摘要
        logger.info("load_context.question_bank_loaded", count=len(question_bank))
    else:
        # 续面：阶段 / 题库 / 计数已经在 state 里，重初始化会把进度清掉
        updates["existing_summary"] = await _fetch_summary()  # 只拿最新摘要（上一轮可能刚压缩过）

    return updates                                   # LangGraph 浅合并进 state，没出现的字段保持原值


# TODO 节点 2：check_stage — 阶段推进（纯规则，不调 LLM）
async def check_stage_node(state: InterviewState) -> dict:
    """
    作用：阶段推进节点（纯逻辑，不调 LLM）：判断当前阶段是否要推进 / 强制结束。

    读取 state：
        current_stage / stage_turn_count / total_turn_count / max_turns / messages
        （TECH_BASE 还看 question_bank，PROJECT 还看 resume_projects/projects_asked）
    返回（写回 state）：
        推进时：{current_stage: 新阶段, stage_turn_count:0, followup_count:0, current_question:None}
        不推进：{}（空 dict，什么都不改）

    阶段推进条件：
        WARMUP → TECH_BASE: turns >= 1（学员完成自我介绍）
        TECH_BASE → PROJECT: stage_turns >= 6 或题库问完
        PROJECT → CLOSING:   stage_turns >= 2 或项目全覆盖
        任意 → FINISHED(强制): total_turns >= max-2 或发送结束关键词
        CLOSING → FINISHED:  stage_turns >= 2

    核心步骤：
        1. 读当前阶段 / 阶段轮数 / 总轮数 / 上限 / 消息；已是 FINISHED 则返回空
        2. 从后往前找学员最后一条消息，用于检测结束关键词
        3. 强制结束：总轮数 ≥ max-2 或命中关键词 → 直接切 FINISHED（可跳过收尾）
        4. CLOSING 单独处理：满 2 轮进 FINISHED，否则不动
        5. 常规阶段：到上限强制推进；到下限再看内容条件（_check_advance_condition）
        6. 推进则切下一阶段并清零轮数/追问/当前题；否则返回 {} 保持不变
    """
    # ── Step 1：读推进所需的状态 ─────────────────────────────
    current_stage = state.get("current_stage", InterviewStage.WARMUP.value)  # 缺省当热身
    stage_turns   = state.get("stage_turn_count", 0)    # 本阶段已走几轮
    total_turns   = state.get("total_turn_count", 0)    # 整场已走几轮
    max_turns     = state.get("max_turns", DEFAULT_MAX_TURNS)  # 整场上限（默认 40）
    messages      = state.get("messages", [])           # 用来找学员最后一句话

    if current_stage == InterviewStage.FINISHED.value:  # 已经结束 → 不动，交给后面生成报告
        return {}

    # ── Step 2：倒序找学员最后一条消息（检测「结束面试」关键词用）──
    latest_student_msg = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):               # 从后往前第一条 Human 就是最新回答
            latest_student_msg = _msg_text(msg)
            break

    # ── Step 3：强制结束？轮数将满 或 学员主动喊停 → 直接 FINISHED（跳过 CLOSING）──
    force_end_keywords = ["结束面试", "不想继续", "面试结束", "结束吧", "到此为止"]
    is_forced_end = (
        total_turns >= max_turns - 2                    # 提前 2 轮收尾，留出生成报告的空间
        or any(kw in latest_student_msg for kw in force_end_keywords)
    )
    if is_forced_end:
        logger.info("check_stage.forced_to_finished", reason="keyword_or_max_turns")
        return {"current_stage": InterviewStage.FINISHED.value}

    # ── Step 4：反问阶段单独处理（不再走下面的常规推进）────────
    if current_stage == InterviewStage.CLOSING.value:
        if stage_turns >= STAGE_MIN_TURNS[InterviewStage.CLOSING.value]:  # 满 2 轮 → FINISHED
            logger.info("check_stage.advance", from_stage="closing", to_stage="finished")
            return {"current_stage": InterviewStage.FINISHED.value}
        return {}                                       # 还没满 2 轮 → 继续 closing

    # ── Step 5：常规阶段（WARMUP / TECH_BASE / PROJECT）──────
    stage_min = STAGE_MIN_TURNS.get(current_stage, 2)   # 不到下限 → 不允许推进
    stage_max = STAGE_MAX_TURNS.get(current_stage, 10)  # 到上限 → 强制推进（防卡死）

    should_advance = False
    if stage_turns >= stage_max:                        # 到上限 → 强制推进
        should_advance = True
    elif stage_turns >= stage_min:                      # 到下限 → 再看内容条件（题问完 / 项目挖完等）
        should_advance = _check_advance_condition(current_stage, state, latest_student_msg)

    if should_advance:                                  # 推进 → 切下一阶段，并清零本阶段相关字段
        next_stage = _next_stage(current_stage)
        logger.info("check_stage.advance", from_stage=current_stage, to_stage=next_stage)
        return {
            "current_stage":    next_stage,             # WARMUP→TECH_BASE→PROJECT→CLOSING
            "stage_turn_count": 0,                      # 新阶段从 0 轮起算
            "followup_count":   0,                      # 追问次数清零
            "current_question": None,                   # 清掉旧题，让新阶段重新选题
        }

    return {}                                           # 不推进 → 返回空，阶段保持不变


def _check_advance_condition(stage: str, state: InterviewState, latest_msg: str) -> bool:
    """判断当前阶段「内容上」是否满足推进条件（轮数已达下限后才调用）。"""
    if stage == InterviewStage.WARMUP.value:
        # WARMUP min=1，学员发任意消息即视为完成自我介绍，立即推进
        return True

    if stage == InterviewStage.TECH_BASE.value:
        bank = state.get("question_bank", [])                       # 取题库
        asked_count = sum(1 for q in bank if q.get("asked", False)) # 数已问过的题
        return asked_count >= min(8, len(bank))   # 至少问过 8 道题（或题库全问完）

    if stage == InterviewStage.PROJECT.value:
        projects       = state.get("resume_projects", [])           # 简历项目
        projects_asked = state.get("projects_asked", [])            # 已深挖的项目名
        if not projects:
            return True   # 无简历项目，直接推进
        return len(projects_asked) >= len(projects)  # 所有项目都深挖过

    return False                                                    # 其它阶段不在这里判断


def _next_stage(current: str) -> str:
    """返回下一个阶段的枚举值字符串（按固定顺序往后走一格）。"""
    order = [                                                       # 阶段固定顺序
        InterviewStage.WARMUP.value,
        InterviewStage.TECH_BASE.value,
        InterviewStage.PROJECT.value,
        InterviewStage.CLOSING.value,
        InterviewStage.FINISHED.value,
    ]
    # TODO 状态机阶段转换的逻辑
    try:
        idx = order.index(current)    # 找当前阶段位置
        return order[idx + 1] if idx + 1 < len(order) else InterviewStage.FINISHED.value  # 下一个；到尾就 FINISHED
    except ValueError:                                             # current 不在表里（异常）
        return InterviewStage.CLOSING.value                        # 兜底切到 closing


def _get_last_student_answer(messages: list) -> str:
    """提取消息列表中最后一条学员（Human）消息的文本。"""
    for msg in reversed(messages):                                 # 从后往前找
        if isinstance(msg, HumanMessage):
            return _msg_text(msg)
    return ""                                                      # 没有学员消息就返回空串


# TODO 节点 3：evaluate_answer — 评估上轮回答质量
async def evaluate_answer_node(state: InterviewState) -> dict:
    """
    作用：评估学员上一轮回答质量（EXCELLENT / ADEQUATE / WEAK / NO_ANSWER）。

    读取 state：
        total_turn_count / current_stage  判断是否跳过评估
        messages                          取学员最后一条回答
        current_question                  取当前题干（评估时作上下文）
        stage_turn_count                  用于 +1
    返回（写回 state）：
        last_answer_quality  本轮质量标签（给 generate_response 决定追问/换题）
        total_turn_count / stage_turn_count  各 +1（轮次真实发生）

    首轮和热身阶段不评估，直接返回 ADEQUATE。

    核心步骤：
        1. 读总轮数 / 当前阶段 / 消息列表
        2. 首轮或热身跳过评估：质量记 ADEQUATE，计数照常 +1
        3. 取学员最后一条回答；空内容或「不知道/不清楚/没学过」→ 直接 NO_ANSWER
        4. 取当前题干，回答截到 800 字，控制 token
        5. 两步 LLM：先 Think 写判断依据，再注入主评估 prompt 打标签（温度 0）
        6. 解析 EXCELLENT / WEAK / NO_ANSWER，对不上或失败兜底 ADEQUATE；计数各 +1
    """
    # ── Step 1：读评估所需的状态 ─────────────────────────────
    total_turns   = state.get("total_turn_count", 0)    # 整场已走几轮
    current_stage = state.get("current_stage", InterviewStage.WARMUP.value)
    messages      = state.get("messages", [])           # 用来取学员最后一条回答

    # ── Step 2：能跳过 LLM 的两种情况（计数照常 +1，给后续节点当「本轮已发生」）──
    if total_turns == 0 or current_stage == InterviewStage.WARMUP.value:
        return {                                        # 首轮 / 热身 → 不评估，中性标签 ADEQUATE
            "last_answer_quality": AnswerQuality.ADEQUATE.value,
            "total_turn_count":    total_turns + 1,
            "stage_turn_count":    state.get("stage_turn_count", 0) + 1,
        }

    student_answer = _get_last_student_answer(messages)
    if not student_answer.strip() or student_answer.strip() in ["不知道", "不清楚", "没学过"]:
        return {                                        # 空答 / 明确不会 → 直接 NO_ANSWER，省一次 LLM
            "last_answer_quality": AnswerQuality.NO_ANSWER.value,
            "total_turn_count":    total_turns + 1,
            "stage_turn_count":    state.get("stage_turn_count", 0) + 1,
        }

    # ── Step 3：准备题干和回答（回答截到 800 字，控制 token）──
    current_q     = state.get("current_question") or {}
    question_text = current_q.get("content", "上一个问题")  # 没题干时用占位，避免 prompt 空字段
    answer_text   = student_answer[:800]

    # TODO ── Step 4：Think — 先让 LLM 写判断依据（失败不致命，reasoning_trace 保持空）──
    reasoning_trace = ""
    try:
        # todo 1.THINK(把问题+回复，输入LLM，进行推理总结)
        think_prompt = EVALUATE_THINK_PROMPT.format(question=question_text, answer=answer_text)
        think_llm  = get_llm("qa", temperature=0)         # 温度 0：评估要稳定，不要随机发挥
        think_resp = await think_llm.ainvoke([HumanMessage(content=think_prompt)])
        reasoning_trace = _msg_text(think_resp).strip()
        logger.debug("evaluate_think.done", stage=current_stage)
    except Exception as e:
        logger.warning("evaluate_think.failed", error=str(e))

    # TODO ── Step 5：主评估 — 把推理贴到 prompt 末尾，打出质量标签 ──
    # todo 2.PROMPT =THINK_PROMPT +QUESTION+ANSER ,输入LLM进行评估
    think_context = f"\n\n【评估前分析】\n{reasoning_trace}" if reasoning_trace else ""
    prompt = EVALUATE_ANSWER_PROMPT.format(question=question_text, answer=answer_text) + think_context

    try:
        llm = get_llm("qa", temperature=0)
        response = await llm.ainvoke([HumanMessage(content=prompt)])
        quality_str = _msg_text(response).strip().lower()  # 转小写，用 in 匹配（容忍多余空格/换行）

        if "excellent" in quality_str or "优秀" in quality_str:
            quality = AnswerQuality.EXCELLENT.value
        elif "weak" in quality_str or "较弱" in quality_str:
            quality = AnswerQuality.WEAK.value
        elif "no_answer" in quality_str or "未作答" in quality_str:
            quality = AnswerQuality.NO_ANSWER.value
        else:
            quality = AnswerQuality.ADEQUATE.value        # 对不上 / 措辞模糊 → 按基本及格
    except Exception as e:                                # LLM 挂了 → 同样兜底 ADEQUATE
        logger.warning("evaluate_answer.failed", error=str(e))
        quality = AnswerQuality.ADEQUATE.value

    logger.info(
        "evaluate_answer.done",
        stage=current_stage,
        quality=quality,
        total_turns=total_turns + 1,
    )

    return {                                            # 标签给 generate_response 决定追问 / 换题
        "last_answer_quality": quality,
        "total_turn_count":    total_turns + 1,
        "stage_turn_count":    state.get("stage_turn_count", 0) + 1,
    }


# TODO 节点 4：generate_response — 按阶段生成面试官回复
async def generate_response_node(state: InterviewState) -> dict:
    """
    作用：分派主函数：
                根据当前阶段调用对应子函数生成面试官回应。

    读取 state：
        current_stage    决定分派到哪个 _respond_*
        stage_turn_count 判断是否刚切换阶段（==1 → 插过渡语）
        messages         传给子函数 + 判断是否触发摘要
    返回（写回 state）：
        messages          面试官这一轮的回复（AIMessage）
        should_summarize  本轮是否要触发摘要压缩
        以及各 _respond_* 子函数返回的字段（如 current_question / projects_asked / followup_count）

    PROJECT/CLOSING 阶段刚切换时（stage_turns==1）插入静态过渡语；
    TECH_BASE 的过渡（介绍评价+第一题）由 _respond_tech_base 内部处理。

    核心步骤：
        1. 读当前阶段 / 阶段轮数 / 消息列表
        2. 刚切阶段（stage_turns==1）且非热身/技术基础时，取静态过渡语
        3. 按阶段分派到 _respond_warmup / tech_base / project / closing；FINISHED 用兜底文案
        4. 有过渡语则拼到回复开头
        5. 回复写入 AIMessage；should_trigger_summary 判断是否压缩；带回子函数 updates
    """
    # ── Step 1：读分派所需的状态 ─────────────────────────────
    current_stage = state.get("current_stage", InterviewStage.WARMUP.value)
    stage_turns   = state.get("stage_turn_count", 0)    # ==1 表示刚切进本阶段
    messages      = state.get("messages", [])           # 传给子函数 + 判断要不要压缩摘要

    # ── Step 2：刚切阶段？PROJECT / CLOSING 插静态过渡语（TECH_BASE 的过渡在子函数里自己处理）──
    transition_prefix = ""
    if stage_turns == 1 and current_stage not in (
        InterviewStage.WARMUP.value, InterviewStage.TECH_BASE.value
    ):
        transition_prefix = STAGE_TRANSITION_PROMPTS.get(current_stage, "")

    # ── Step 3：按阶段分派，子函数返回 (回复文本, 要写回的 updates) ──
    if current_stage == InterviewStage.WARMUP.value:
        response_text, updates = await _respond_warmup(state)
    elif current_stage == InterviewStage.TECH_BASE.value:
        response_text, updates = await _respond_tech_base(state)
    elif current_stage == InterviewStage.PROJECT.value:
        response_text, updates = await _respond_project(state)
    elif current_stage == InterviewStage.CLOSING.value:
        response_text, updates = await _respond_closing(state)
    else:                                               # FINISHED 等未覆盖阶段 → 兜底文案，等生成报告
        response_text = "感谢您参加本次模拟面试，请稍等，正在生成评估报告..."
        updates = {}

    # ── Step 4：拼回复并带回公共字段 ─────────────────────────
    if transition_prefix:                               # 有过渡语 → 接到回复开头
        response_text = transition_prefix + "\n\n" + response_text

    updates["messages"]         = [AIMessage(content=response_text)]  # 面试官本轮发言（追加进 messages）
    updates["should_summarize"] = should_trigger_summary(messages)   # True → 后面 save_memory 会压缩摘要

    logger.info(
        "generate_response.done",
        stage=current_stage,
        response_length=len(response_text),
    )

    return updates                                      # 含各 _respond_* 带回的 current_question / projects_asked 等


# TODO generate_response 辅助：拼 Prompt / 分阶段子函数
def _build_system_with_summary(state: InterviewState) -> str:
    """构建包含历史摘要的 System Prompt（有摘要就追加，让面试官"记得"早前对话）。"""
    position = state.get("target_position", "软件工程师")  # 岗位
    system   = SYSTEM_PROMPT.format(position=position)    # 渲染系统提示词
    summary  = state.get("existing_summary")              # 历史摘要（可能为空）
    if summary:                                           # 有摘要才追加
        system += f"\n\n【学员面试历史摘要】\n{summary}"
    return system


def _build_messages(
    system: str,            # System Prompt 文本
    history: list,          # 完整对话历史
    current_prompt: str,    # 本轮要让 LLM 做的"任务描述"
    window: int = 10,       # 滑动窗口大小（保留最近几条历史）
) -> list:
    """
    构建发送给 LLM 的消息列表：
        [SystemMessage] + 滑动窗口历史（排除最后一条学员消息）+ current_prompt
    """
    result = [SystemMessage(content=system)]             # 第一条永远是 System
    # history[:-1] 排除最后一条学员消息（它已在 evaluate_answer 处理过，且 current_prompt 已涵盖）
    windowed = trim_messages_to_window(history[:-1], window_size=window)  # 截取最近 window 条
    for msg in windowed:
        if not isinstance(msg, SystemMessage):           # 跳过历史里的 System（避免重复）
            result.append(msg)
    result.append(HumanMessage(content=current_prompt))  # 末尾追加本轮任务描述
    return result


async def _respond_warmup(state: InterviewState) -> tuple[str, dict]:
    """破冰热身阶段：只生成欢迎开场白，邀请自我介绍（WARMUP 仅 1 轮）。"""
    messages = state.get("messages", [])                 # 对话历史
    position = state.get("target_position", "软件工程师") # 岗位
    system   = _build_system_with_summary(state)         # 带摘要的 System Prompt

    prompt = WARMUP_PROMPT["opening"].format(position=position)  # 开场白 Prompt
    llm = get_llm("interview", temperature=0.7)          # 温度0.7，开场白更自然
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=4))  # 调 LLM
    return _msg_text(response).strip(), {}               # 返回(回复文本, 空updates)


async def _respond_tech_base(state: InterviewState) -> tuple[str, dict]:
    """
    技术基础阶段：出题或追问。

    读取 state：
        last_answer_quality  上轮质量（EXCELLENT 才追问）
        followup_count       当前题已追问次数（上限 2）
        current_question     当前题（None 表示要出新题）
        question_bank        题库（按 asked 标记选下一题）
        stage_turn_count     ==1 表示刚从 WARMUP 切来
        target_position      岗位
    返回 (回复文本, updates)，updates 可能含：
        question_bank（标记 asked）/ current_question / followup_count
    """
    messages       = state.get("messages", [])           # 对话历史
    quality        = state.get("last_answer_quality", AnswerQuality.ADEQUATE.value)  # 上轮质量
    followup_count = state.get("followup_count", 0)      # 当前题已追问次数
    current_q      = state.get("current_question")       # 当前题
    bank           = state.get("question_bank", [])      # 题库
    stage_turns    = state.get("stage_turn_count", 0)    # 本阶段轮数
    position       = state.get("target_position", "软件工程师")  # 岗位
    system         = _build_system_with_summary(state)   # 带摘要的 System Prompt
    updates: dict  = {}                                  # 收集要写回的字段

    #TODO ── 路径1·特殊：刚从 WARMUP 推进而来（stage_turns==1，尚无 current_question）──
    if stage_turns == 1 and current_q is None:
        unasked = [q for q in bank if not q.get("asked", False)]  # 未问过的题
        if not unasked:                                  # 题库空：给一句兜底
            return ("感谢你的自我介绍！接下来我们开始技术基础环节。", {})

        first_q  = unasked[0]                            # 取第一道题
        new_bank = [                                     # 把这道题标记成 asked=True（生成新list）
            {**q, "asked": True} if q["id"] == first_q["id"] else q
            for q in bank
        ]
        updates["question_bank"]    = new_bank           # 写回更新后的题库
        updates["current_question"] = first_q            # 设为当前题
        updates["followup_count"]   = 0                  # 追问计数清零

        intro_text = _get_last_student_answer(messages)  # 学员的自我介绍文本
        prompt = INTRO_EVAL_TECH_FIRST_PROMPT.format(    # 过渡 Prompt：评价介绍 + 问第一题
            intro=intro_text[:500],
            position=position,
            first_question=first_q["content"],
        )
        llm = get_llm("interview", temperature=0.5)      # 温度0.5
        response = await llm.ainvoke(_build_messages(system, messages, prompt, window=4))
        return _msg_text(response).strip(), updates

    # ── 判断是否追问当前题：只有回答 EXCELLENT 且没追问满 2 次才追问 ──
    should_followup = (
        current_q is not None
        and followup_count < MAX_FOLLOWUP_PER_QUESTION
        and quality == AnswerQuality.EXCELLENT.value     # 技术环节门槛高：仅 EXCELLENT
    )

    if should_followup:                                  # 路径2·追问当前题
        tech_stack_str = ", ".join(current_q.get("tags", []))  # 把标签拼成技术栈串
        prompt = TECH_BASE_PROMPT["followup"].format(
            question=current_q["content"],
            answer=_get_last_student_answer(messages)[:600],
            quality=quality,
            tech_stack=tech_stack_str,
        )
        updates["followup_count"] = followup_count + 1   # 追问次数 +1
    else:                                                # 路径3·出下一道题
        unasked = [q for q in bank if not q.get("asked", False)]  # 未问过的题
        if not unasked:                                  # 题问完了 → 提示进入项目环节
            return (
                "好的，基础技术问题我们就聊到这里，接下来我想了解一下你的项目经历。",
                {"current_question": None},              # 清空当前题
            )

        next_q = unasked[0]                              # 取下一道题
        new_bank = [                                     # 标记成 asked=True
            {**q, "asked": True} if q["id"] == next_q["id"] else q
            for q in bank
        ]
        updates["question_bank"]    = new_bank           # 写回题库
        updates["current_question"] = next_q             # 设为当前题
        updates["followup_count"]   = 0                  # 追问计数清零

        prev_question = current_q["content"] if current_q else ""  # 上一题题干
        prev_answer   = _get_last_student_answer(messages)[:600]    # 上一题回答
        prompt = TECH_BASE_PROMPT["ask_with_feedback"].format(     # 反馈上题 + 问下题
            question=prev_question,
            answer=prev_answer,
            quality=quality,
            next_question=next_q["content"],
        )

    llm = get_llm("interview", temperature=0.4)          # 温度0.4
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=8))  # window=8
    return _msg_text(response).strip(), updates          # 返回(回复文本, updates)


async def _respond_project(state: InterviewState) -> tuple[str, dict]:
    """
    项目深挖阶段：基于简历项目针对性追问。

    读取 state：
        last_answer_quality  上轮质量（EXCELLENT 或 ADEQUATE 都可追问，门槛比技术环节低）
        followup_count       当前项目已追问次数（上限 2）
        resume_projects      简历项目列表
        projects_asked       已深挖过的项目名
        current_question     当前正在深挖的项目（动态构造的 dict）
        target_position      岗位
    返回 (回复文本, updates)，updates 可能含：
        followup_count / current_question / projects_asked
    """
    messages       = state.get("messages", [])           # 对话历史
    quality        = state.get("last_answer_quality", AnswerQuality.ADEQUATE.value)  # 上轮质量
    followup_count = state.get("followup_count", 0)      # 当前项目已追问次数
    projects       = state.get("resume_projects", [])    # 简历项目
    projects_asked = state.get("projects_asked", [])     # 已深挖的项目名
    current_q      = state.get("current_question")       # 当前项目（dict）
    position       = state.get("target_position", "工程师")  # 岗位
    system         = _build_system_with_summary(state)   # 带摘要的 System Prompt
    updates: dict  = {}                                  # 收集要写回的字段

    if projects:                                         # 有简历联动
        # 找下一个还没深挖过的项目
        next_project = None
        for p in projects:
            if p.get("name") not in projects_asked:
                next_project = p
                break

        # 项目环节追问门槛更低：EXCELLENT 或 ADEQUATE 均可追问
        should_followup = (
            current_q is not None
            and followup_count < MAX_FOLLOWUP_PER_QUESTION
            and quality in (AnswerQuality.EXCELLENT.value, AnswerQuality.ADEQUATE.value)
        )

        if should_followup:                              # 路径1·追问当前项目
            tech_stack_str = ", ".join(current_q.get("tech_stack", []))  # 技术栈串
            prompt = PROJECT_PROMPT["followup_with_feedback"].format(
                project_name=current_q.get("project_name", ""),
                question=current_q["content"],
                answer=_get_last_student_answer(messages)[:600],
                quality=quality,
                tech_stack=tech_stack_str,
                question_num=followup_count + 1,
            )
            updates["followup_count"] = followup_count + 1   # 追问次数 +1

        elif next_project:                               # 路径2·切到新项目，问第1问
            tech_stack_str = ", ".join(next_project.get("tech_stack", []))
            highlights_str = "\n".join(                  # 把亮点拼成多行
                f"- {h}" for h in next_project.get("highlights", [])
            ) or "（无量化数据）"

            prompt = PROJECT_PROMPT["new_project"].format(
                project_name=next_project["name"],
                project_role=next_project.get("role", "开发者"),
                tech_stack=tech_stack_str,
                highlights=highlights_str,
                description=next_project.get("description", "")[:200],
            )
            updates["current_question"] = {              # 动态构造当前项目 dict（非题库题）
                "content":      f"项目深挖：{next_project['name']}",
                "project_name": next_project["name"],
                "tech_stack":   next_project.get("tech_stack", []),
            }
            updates["projects_asked"] = projects_asked + [next_project["name"]]  # 记入已深挖
            updates["followup_count"] = 0                # 新项目追问计数清零

        else:                                            # 路径3·所有项目都深挖完 → 综合题
            prompt = PROJECT_PROMPT["synthesis"].format(position=position)

    else:                                                # 路径4·无简历联动
        # 基于学员自述出项目题（或架构设计题）
        prompt = PROJECT_PROMPT["no_resume"].format(
            position=position,
            answer=_get_last_student_answer(messages)[:400],
        )

    llm = get_llm("interview", temperature=0.5)          # 温度0.5
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=10))  # window=10
    return _msg_text(response).strip(), updates          # 返回(回复文本, updates)


async def _respond_closing(state: InterviewState) -> tuple[str, dict]:
    """
    反问收尾阶段：开放学员提问。

    读取 state：
        stage_turn_count  ≤1 发提问邀请，>1 回应学员的具体问题
        messages          取学员的提问
        target_position   回应时带上岗位上下文
    返回 (回复文本, {})——本阶段不更新状态字段。
    """
    messages    = state.get("messages", [])              # 对话历史
    stage_turns = state.get("stage_turn_count", 0)       # 本阶段轮数
    position    = state.get("target_position", "工程师")  # 岗位
    system      = _build_system_with_summary(state)      # 带摘要的 System Prompt

    if stage_turns <= 1:                                 # 刚进 CLOSING：邀请学员提问
        prompt = CLOSING_PROMPT["opening"]
    else:                                                # 学员已提问：回应其问题
        last_answer = _get_last_student_answer(messages) # 学员的提问
        prompt = CLOSING_PROMPT["respond_question"].format(
            question=last_answer[:300],
            position=position,
        )

    llm = get_llm("interview", temperature=0.6)          # 温度0.6，回应更灵活
    response = await llm.ainvoke(_build_messages(system, messages, prompt, window=4))  # window=4
    return _msg_text(response).strip(), {}               # 返回(回复文本, 空updates)


# TODO 节点 5：generate_report — FINISHED 后生成五维度评估报告
async def generate_report_node(state: InterviewState) -> dict:
    """
    作用：基于完整对话记录和历史摘要，生成五维度结构化评估报告。

    读取 state：
        messages           完整对话（取最近 40 条格式化）
        existing_summary   历史摘要（早期对话压缩，作全局视角）
        target_position    岗位
        total_turn_count   总轮数（写进 Prompt 和 structured_output）
        session_id         写进 structured_output
    返回（写回 state）：
        report             五维度报告 dict（给 save_report 存库）
        messages           面试结束通知（AIMessage）
        structured_output  给 API 层直接读的摘要数据

    核心步骤：
        1. 读 messages / existing_summary / target_position
        2. 取最近 40 条学员/面试官消息，拼成「角色：内容」文本
        3. 拼双层 Prompt：历史摘要作全局视角，近期对话截到 4000 字，带上岗位和总轮数
        4. 用 InterviewReport schema 调 LLM，失败则等 1 秒重试一次
        5. 两次都失败则写入保守默认报告（60 分 + 通用建议）
        6. 写回 report（存库）、结束通知 AIMessage、structured_output（给 API）
    """
    # ── Step 1：读生成报告所需的状态 ─────────────────────────
    messages  = state.get("messages", [])                # 完整对话
    summary   = state.get("existing_summary", "")        # 早期对话的压缩摘要（可能为空）
    position  = state.get("target_position", "软件工程师")

    # ── Step 2：近期对话格式化成「角色：内容」（只取最近 40 条人/AI，控制 token）──
    recent_messages = [
        msg for msg in messages[-40:]
        if isinstance(msg, (HumanMessage, AIMessage))    # 丢掉 SystemMessage 等无关类型
    ]
    conversation_text = "\n".join([
        f"{'面试官' if isinstance(m, AIMessage) else '学员'}：{_msg_text(m)}"
        for m in recent_messages
    ])

    # ── Step 3：双层 Prompt — 摘要看全局，近期对话看细节 ────
    prompt = GENERATE_REPORT_PROMPT.format(
        position=position,
        history_summary=summary or "（无历史摘要）",      # 没摘要时给占位，避免 prompt 空字段
        conversation=conversation_text[:4000],          # 再截 4000 字，防超上下文
        total_turns=state.get("total_turn_count", 0),
    )

    # ── Step 4：按 InterviewReport schema 调 LLM；失败等 1 秒重试一次 ──
    structured_llm = get_structured_llm("interview", InterviewReport)
    report_dict = None
    for attempt in range(2):                             # function_calling 偶发返回 None → 判空后重试
        try:
            result: InterviewReport = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT.format(position=position)),
                HumanMessage(content=prompt),
            ])
            if result is None:
                raise ValueError("structured output returned None")
            report_dict = result.model_dump()            # Pydantic → dict，后面存库 / 给 API
            break
        except Exception as e:
            if attempt == 0:                             # 第一次失败 → 等 1 秒再试
                logger.warning("generate_report.retry", error=str(e))
                await asyncio.sleep(1)
            else:
                logger.warning("generate_report.failed", error=str(e))

    # ── Step 5：两次都失败 → 写保守默认报告，保证前端仍能展示 ──
    if report_dict is None:
        report_dict = {
            "dimensions":         [],
            "overall_score":      60,                    # 保守默认分，提示生成有误
            "strengths":          ["参与了完整的模拟面试流程"],
            "improvements":       ["建议深化技术基础知识", "加强项目经历的量化描述"],
            "overall_comment":    "感谢参加本次模拟面试，请参考各维度建议持续提升。",
            "recommended_topics": [],
            "next_step_advice":   "建议针对薄弱点系统复习，1-2周后再次模拟面试。",
        }

    # ── Step 6：拼结束通知，三路写回 ─────────────────────────
    overall_score = report_dict.get("overall_score", 0)
    closing_message = (
        f"好的，本次模拟面试到这里就结束了，感谢你的参与！\n\n"
        f"下面是你的整体表现总结：\n\n"
        f"**综合评分：{overall_score} / 100**\n\n"
        f"详细的各维度分析和改进建议可以在面试记录中查看。"
    )

    logger.info(
        "generate_report.done",
        overall_score=overall_score,
        dimensions=len(report_dict.get("dimensions", [])),
    )

    return {
        "report":   report_dict,                          # → save_report 存库
        "messages": [AIMessage(content=closing_message)], # → 追加进对话，给前端展示
        "structured_output": {                            # → API 层直接读，不必再拆 state
            "session_id":  state["session_id"],
            "report":      report_dict,
            "total_turns": state.get("total_turn_count", 0),
        },
    }


# TODO 节点 6：save_report — 报告落库，会话标记 finished
async def save_report_node(state: InterviewState) -> dict:
    """
    将 InterviewReport 写入 interview_sessions，更新 status=finished。

    读取 state：
        student_id / session_id  拼 thread_id 定位会话行
        report                   7.9 生成的报告 dict
    返回：{}（不改 state，只落库）

    核心步骤：
        1. 用 student_id / session_id 拼 thread_id，定位 interview_sessions 行
        2. 从 state 取 report（没有则空 dict）
        3. UPDATE 写入报告 JSON、综合分、status=finished、结束/更新时间
        4. 成功 commit；失败 rollback 并记日志，不抛异常以免阻断流程
        5. 返回 {}，不改 state
    """
    # ── Step 1：定位会话行（行已在 POST /sessions 插过，这里只 UPDATE）──
    thread_id = build_thread_id(state["student_id"], state["session_id"])
    report    = state.get("report", {})                  # 没有报告 → 空 dict，仍把会话标成 finished

    # ── Step 2：写入报告 JSON + 综合分，并标记 finished ────────
    async with AsyncSessionLocal() as session:
        try:
            await session.execute(
                text("""
                    UPDATE interview_sessions
                    SET report        = :report,
                        overall_score = :overall_score,
                        status        = 'finished',
                        finished_at   = NOW(),
                        updated_at    = NOW()
                    WHERE thread_id = :thread_id
                """),
                {
                    "report":        json.dumps(report, ensure_ascii=False),  # dict→JSON，中文不转义
                    "overall_score": report.get("overall_score", 0),          # 综合分单独一列，方便列表筛选
                    "thread_id":     thread_id,
                },
            )
            await session.commit()
            logger.info("save_report.done", thread_id=thread_id)
        except Exception as e:                           # 失败 → 回滚 + 记日志，不抛，避免阻断收尾
            await session.rollback()
            logger.error("save_report.db_failed", error=str(e))

    return {}                                            # 不改 state，只落库


# TODO 节点 7：save_memory — 按需摘要压缩 + UPSERT 会话行
async def save_memory_node(state: InterviewState) -> dict:
    """
    按需触发摘要压缩，将最新摘要 UPSERT 到 interview_sessions。

    读取 state：
        messages / student_id / session_id / tenant_id / target_position / resume_review_id
        existing_summary   现有摘要（压缩时与之合并）
        should_summarize   是否触发压缩
    返回：{}（不改 state，只落库）

    ON CONFLICT (thread_id) 需要表上有 UNIQUE(thread_id) 约束。

    核心步骤：
        1. 读消息 / 学员/会话/租户 ID，拼 thread_id，带上 existing_summary
        2. should_summarize 为 True 时调 compress_to_summary 合并压缩；失败则沿用旧摘要
        3. 按 thread_id UPSERT：不存在则插入 in_progress 行，存在则只更新 summary / updated_at
        4. 成功 commit；失败 rollback 并记日志，不抛异常
        5. 返回 {}，不改 state；下一轮由 load_context 再读回摘要
    """
    # ── Step 1：读本轮要落库的会话身份和现有摘要 ──────────────
    messages   = state.get("messages", [])
    student_id = state["student_id"]
    session_id = state["session_id"]
    tenant_id  = state["tenant_id"]
    thread_id  = build_thread_id(student_id, session_id) # 和 load_context / save_report 用同一把 key
    summary    = state.get("existing_summary")           # 压缩失败时继续用这份旧摘要

    # ── Step 2：该压缩？把近期对话和旧摘要合成新摘要（失败不改 summary）──
    if state.get("should_summarize", False):             # 由 generate_response 根据消息长度置位
        try:
            summary = await compress_to_summary(messages, summary)
        except Exception as e:
            logger.warning("save_memory.compress_failed", error=str(e))

    # ── Step 3：按 thread_id UPSERT — 没有行就插入 in_progress，有行只更新摘要 ──
    async with AsyncSessionLocal() as session:
        try:
            await session.execute(
                text("""
                    INSERT INTO interview_sessions
                        (id, tenant_id, student_id, session_id, thread_id,
                         target_position, resume_review_id, summary, status)
                    VALUES
                        (:id, :tenant_id, :student_id, :session_id, :thread_id,
                         :target_position, :resume_review_id, :summary, 'in_progress')
                    ON CONFLICT (thread_id) DO UPDATE
                        SET summary    = EXCLUDED.summary,
                            updated_at = NOW()
                """),
                {
                    "id":               str(uuid.uuid4()),              # 仅首次插入用；冲突时忽略
                    "tenant_id":        tenant_id,
                    "student_id":       student_id,
                    "session_id":       session_id,
                    "thread_id":        thread_id,
                    "target_position":  state.get("target_position", ""),
                    "resume_review_id": state.get("resume_review_id"),
                    "summary":          summary,
                },
            )
            await session.commit()
        except Exception as e:                           # 失败 → 回滚 + 记日志，不抛，下一轮仍可继续
            await session.rollback()
            logger.warning("save_memory.db_failed", error=str(e))

    return {}                                            # 不改 state；下一轮 load_context 再把摘要读回来