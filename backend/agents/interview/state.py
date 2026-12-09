# backend/agents/interview/state.py
# ─────────────────────────────────────────────────────────────
# 模拟面试 Agent — 共享状态定义
#
# 【本文件职责】
#   只声明「图在跑的时候手里拿着什么数据」，不写节点逻辑。
#   LangGraph 的 StateGraph(InterviewState) 用这里的 TypedDict 当整张图的共享状态。
#   每个节点返回的 dict 会 merge 进这份 State；没返回的字段保持原值。
#
# 【谁读写这些字段】
#   API 层（首轮 invoke 前）写入：
#     messages / student_id / tenant_id / session_id / target_position / resume_review_id
#   节点层（每轮图执行中）读写：
#     current_stage / 各类计数 / question_bank / last_answer_quality / report 等
#   MemorySaver（跨 HTTP 请求）持久化：
#     整份 State 按 thread_id 存取，因此多轮面试能接上上一轮
#
# 【本文件三块】
#   1. 枚举：面试阶段 InterviewStage、回答质量 AnswerQuality
#   2. Pydantic 模型：单维度评估 DimensionEval、终态报告 InterviewReport
#   3. 工作流 State：InterviewState（22 个字段，整张图共享）
#
# 【和其它文件的关系】
#   graph.py   用 InterviewState 建图，用 InterviewStage.FINISHED 做条件路由
#   nodes.py   读写本文件里的字段，用 AnswerQuality 驱动追问/换题
#   prompts.py 不直接依赖本文件，但报告 Prompt 的五维结构与 InterviewReport 对齐
# ─────────────────────────────────────────────────────────────

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field
from enum import Enum


# TODO ── 1. 枚举：阶段状态机 + 回答质量标签 ─────────────────────────
# 两个 Enum 都继承 str，取值可直接当普通字符串写入 State / 落库，
# 比较时用 Xxx.YYY.value，避免 Enum 对象和 str 混用。

class InterviewStage(str, Enum):
    """
    面试的五个阶段（状态机的状态取值）。

    推进由 check_stage_node 按固定顺序做，节点不调 LLM：
        WARMUP → TECH_BASE → PROJECT → CLOSING → FINISHED

    各阶段最少轮数（达到后才允许按内容条件推进）：
        WARMUP    ≥ 1   学员完成自我介绍
        TECH_BASE ≥ 6   或题库基本问完
        PROJECT   ≥ 2   或简历项目都深挖过
        CLOSING   ≥ 2   再进入 FINISHED

    任意阶段都可能被强制切到 FINISHED：
        总轮数接近 max_turns，或学员说「结束面试」等。
    """
    WARMUP    = "warmup"      # 热身：欢迎开场，邀请自我介绍
    TECH_BASE = "tech_base"   # 技术基础：按题库问答，质量决定追问或换题
    PROJECT   = "project"     # 项目深挖：有简历按项目追问，无简历改问设计题
    CLOSING   = "closing"     # 反问收尾：先邀请提问，再回应学员的问题
    FINISHED  = "finished"    # 终态：本轮不再出题，走 generate_report 路径


class AnswerQuality(str, Enum):
    """
    学员单次回答的质量标签（evaluate_answer_node 写入，generate_response 读取）。

    只影响「同一题继续追问」还是「换下一题」，不直接切阶段。
    阶段推进是 check_stage_node 的纯规则，跟本枚举无关。

    追问门槛（同一题 / 同一项目最多 2 次，见 nodes.MAX_FOLLOWUP_PER_QUESTION）：
        TECH_BASE：仅 EXCELLENT 才追问
        PROJECT  ：EXCELLENT / ADEQUATE 都可追问
        WEAK / NO_ANSWER：直接换题，并给一句轻描淡写的过渡
    """
    EXCELLENT = "excellent"   # 优秀：有技术细节 / 量化结果 / 原理说明
    ADEQUATE  = "adequate"    # 基本及格：方向对但缺深度（默认兜底值）
    WEAK      = "weak"        # 较弱：方向偏或太表面
    NO_ANSWER = "no_answer"   # 未作答：明说不知道，或内容为空


# TODO ── 2. Pydantic 数据模型：终态五维报告 ─────────────────────────
# 给 generate_report_node 做 structured output：LLM 按 schema 填字段，
# 再 model_dump() 成 dict 写入 InterviewState.report，最后由 save_report_node 落库。
# 权重约定（与 prompts.GENERATE_REPORT_PROMPT 一致）：
#   技术深度 35% / 项目经验 25% / 表达逻辑 20% / 抗压 10% / 整体印象 10%

class DimensionEval(BaseModel):
    """
    单个评估维度的打分结果。

    InterviewReport.dimensions 里通常有 5 条，对应上面的五维。
    score 约定 0–100；highlights / weaknesses 可空，避免模型硬编造。
    """
    dimension:  str       = Field(description="评估维度名称，如「技术深度」「项目经验」")
    score:      int       = Field(description="该维度得分，0-100")
    comment:    str       = Field(description="1-2 句评语，要能对应真实面试表现")
    highlights: list[str] = Field(default_factory=list, description="该维度的亮点列举")
    weaknesses: list[str] = Field(default_factory=list, description="该维度的薄弱点列举")


class InterviewReport(BaseModel):
    """
    整场面试的五维度评估报告（FINISHED 后才生成）。

    生成位置：generate_report_node 用 get_structured_llm(InterviewReport)
    写入位置：State.report = report.model_dump()
    落库位置：save_report_node 写入 interview_reports，并把会话标成 finished

    overall_score 应为五维加权平均，不是再让模型另估一个总分。
    """
    dimensions:         list[DimensionEval]  # 五条 DimensionEval，顺序不强制
    overall_score:      int       = Field(description="综合得分 0-100（五维度加权平均）")
    strengths:          list[str] = Field(description="2-3 条核心优势（必须来自真实面试表现）")
    improvements:       list[str] = Field(description="2-3 条重点提升方向")
    overall_comment:    str       = Field(description="2-3 句综合评语")
    recommended_topics: list[str] = Field(description="建议重点复习的 3-5 个知识点")
    next_step_advice:   str       = Field(description="下一步备考建议（1-2 句）")


# TODO ── 3. 工作流 State：整张图共享的 22 个字段 ─────────────────────
# TypedDict 而不是 Pydantic：LangGraph 要的是「可 merge 的字典」，
# messages 上的 Annotated[..., add_messages] 是 reducer——
# 节点返回新消息时自动追加，而不是整表覆盖。
# 其余字段默认 reducer = 覆盖写（节点返回了就替换，没返回就保留）。

class InterviewState(TypedDict):
    """
    模拟面试 Agent 完整 State（22 个字段，跨轮由 MemorySaver 按 thread_id 持久化）。

    生命周期：
        首轮  API 填身份/岗位/简历 ID → load_context 初始化阶段/题库/简历
        中间轮 MemorySaver 读回整份 State → 各节点增量更新 → 再写回
        终态  generate_report 填 report → save_report 落库 → save_memory 写摘要
    """

    # todo ── 请求上下文（API 首轮写入，之后只读）────────────────────
    messages:         Annotated[list[BaseMessage], add_messages]
    # 对话消息列表。add_messages 让节点返回的新 Human/AI 消息自动追加。
    # check_stage / evaluate_answer / generate_response / generate_report 都会读。

    student_id:       str           # 学员 ID。和 session_id 一起拼 thread_id，缺一则 load_context 直接返回空
    tenant_id:        str           # 租户 ID，多租户隔离；save_memory 落库时原样写入
    session_id:       str           # 会话 ID（API 层生成）。同一场面试全程不变
    target_position:  str           # 目标岗位。决定 LLM 出题方向、DB 题库过滤、各阶段 Prompt 里的 {position}

    # todo ── 简历联动（第 4 章简历 Agent 的产物，可为空）────────────
    resume_review_id: Optional[str]
    # 关联的简历审查记录 ID。非空时 load_context 才去 resume_reviews 读结构化数据。
    # 为空：项目阶段不按简历追问，改问系统设计题。

    resume_projects:  list[dict]
    # 简历项目列表。每项通常含名称 / 角色 / 技术栈 / 亮点。
    # load_context 首轮从 structured_data.projects 填入；
    # check_stage 用来判断「项目是否都深挖过」；generate_response 用来选下一个项目。

    resume_skills:    list[str]
    # 简历技能列表（structured_data.skills_list）。目前主要随项目一起加载，供 Prompt 侧参考。

    # todo ── 面试阶段控制（check_stage / evaluate_answer 维护）──────
    current_stage:    str
    # 当前阶段，取值必须是 InterviewStage 的 value（warmup / tech_base / ...）。
    # load_context 首轮写成 warmup；check_stage 按规则改写；
    # graph._route_after_check_stage 只看它是不是 finished，决定走报告还是对话。

    stage_turn_count: int
    # 当前阶段已进行的轮数。evaluate_answer 每轮 +1；
    # check_stage 一旦切阶段就清 0。和 STAGE_MIN/MAX_TURNS 比较，决定能否推进。

    total_turn_count: int
    # 跨阶段累计总轮数。== 0 表示首轮（load_context 走完整初始化）；
    # evaluate_answer 每轮 +1；逼近 max_turns 时 check_stage 强制 FINISHED。

    max_turns:        int
    # 一场面试总轮数上限，load_context 首轮写成 DEFAULT_MAX_TURNS（40）。
    # 防止对话无限进行；check_stage 在 total_turn_count >= max_turns - 2 时收尾。

    # todo ── 题目管理（load_context 初始化，generate_response 更新）──
    question_bank:    list[dict]
    # 技术基础题库。每项 = {id, content, difficulty, tags, asked}。
    # 首轮优先用 LLM 按岗位生成，DB 题（interview_questions）兜底/追加。
    # asked=True 表示已问过；check_stage 用「是否基本问完」作为 TECH_BASE 推进条件。

    current_question: Optional[dict]
    # 当前正在问或正在追问的那一题 / 那个项目。
    # TECH_BASE 里是题库中的一题；PROJECT 里是某个 resume_projects 项。
    # 切阶段或换题时由 check_stage / generate_response 置 None 或换成下一题。

    projects_asked:   list[str]
    # 已经深挖过的项目名称。防止同一项目反复问。
    # 项目全部出现在这个列表里，且 PROJECT 阶段轮数达标，即可推进到 CLOSING。

    # todo ── 回答质量追踪（evaluate_answer 写，generate_response 读）─
    last_answer_quality: str
    # 上一条学员回答的质量标签，取值 AnswerQuality.value。
    # 首轮初始化为 adequate（中性兜底）；评估失败时也回落到 adequate。

    followup_count:      int
    # 当前这道题 / 这个项目已经追问了几次。上限 2。
    # 换题、换项目、切阶段时清 0；追问成功则 +1。

    # todo ── 记忆管理（load_context 读库，save_memory 写库）─────────
    existing_summary:    Optional[str]
    # 历史对话摘要，存在 interview_sessions.summary。
    # 长对话压缩后，后续 Prompt 只带摘要 + 最近窗口，避免 messages 无限变长。

    should_summarize:    bool
    # 本轮是否需要触发摘要压缩。save_memory 看到 True 才调用 compress_to_summary。
    # 通常由 should_trigger_summary（消息长度 / 轮数）决定。

    # todo ── 评估结果（仅 FINISHED 路径填写）───────────────────────
    report:              Optional[dict]
    # 五维报告的 dict 形态，即 InterviewReport.model_dump()。
    # generate_report 写入；save_report 落库；未结束时保持 None。

    # todo ── 降级与 API 回传 ────────────────────────────────────────
    fallback_used:       bool
    # 是否用过兜底逻辑。例如 structured output 失败时生成一份保守报告，并标 True，
    # 方便监控「这场面试的报告不是模型原生产出」。

    structured_output:   Optional[dict]
    # 给 API 层直接读的结构化结果（如报告摘要），避免接口再解析 messages。
    # 对话轮次通常为 None；出报告后可放精简后的分数 / 评语。
