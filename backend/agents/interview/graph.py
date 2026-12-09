# backend/agents/interview/graph.py
# ─────────────────────────────────────────────────────────────
# 模拟面试 Agent — LangGraph 状态图组装
#
# 【本文件职责】
#   只负责「把节点连成图并编译」，不写业务逻辑。
#   节点实现见 nodes.py；State 字段见 state.py；Prompt 见 prompts.py。
#
# 【运行时数据流】
#   API 每收到学员一条消息，就带着 InterviewState + thread_id 调一次 compiled graph。
#   checkpointer（MemorySaver）按 thread_id 把上一轮 State 读回来，本轮结束后再写回去，
#   因此多轮面试可以跨 HTTP 请求持续进行。
#
# 【图拓扑】
#   START → load_context → check_stage
#                             ├─(FINISHED)→ generate_report → save_report → save_memory → END
#                             └─(其他)   → evaluate_answer → generate_response → save_memory → END
#
# 【核心步骤】每收到学员一条消息，整图跑一遍：
#
#   每轮必走
#     1. load_context     加载上下文。首轮初始化阶段/题库/简历；非首轮只刷新摘要
#     2. check_stage      纯规则判断：推进阶段，或强制结束（轮数到顶 / 学员说结束）
#     然后按 current_stage 分两条路
#
#   路径 A · 还在面试（大多数轮次）
#     3. evaluate_answer     评估上轮质量（excellent/adequate/weak/no_answer），总轮数和阶段轮数各 +1
#                            首轮和热身跳过评估。质量只影响追问还是换题，不直接切阶段
#     4. generate_response   按当前阶段生成面试官下一句话：
#                            热身     → 欢迎 + 请自我介绍
#                            技术基础 → 评自我介绍后出第一题；之后按质量追问或换题
#                            项目深挖 → 有简历按项目追问，无简历改问设计题
#                            反问收尾 → 先邀请提问，再回应学员的问题
#     5. save_memory         需要时压缩对话摘要，UPSERT 到 interview_sessions
#
#   路径 B · 已进入 FINISHED
#     3. generate_report     用近期对话 + 历史摘要生成五维评估报告
#     4. save_report         报告写入数据库，会话标记 finished
#     5. save_memory         同样落摘要（两条路径共用）
#
#   阶段推进（check_stage，固定顺序）
#     热身 → 技术基础 → 项目深挖 → 反问收尾 → 结束
#     热身 → 技术基础：至少 1 轮（学员完成自我介绍）
#     技术基础 → 项目：至少 6 轮，或题库基本问完
#     项目 → 反问：    至少 2 轮，或简历项目都深挖过
#     反问 → 结束：    至少 2 轮
#     任意 → 结束：    总轮数接近上限，或学员说「结束面试」等
#     追问门槛：技术基础仅 excellent；项目深挖 excellent/adequate 均可；同一题/项目最多 2 次
#
# 【条件路由唯一入口】
#   check_stage 之后看 current_stage 是否已是 FINISHED：
#     - 是：走报告路径（本轮不再出题）
#     - 否：走对话路径（继续面试）
# ─────────────────────────────────────────────────────────────

from langgraph.graph import StateGraph, START, END

from backend.agents.interview.state import InterviewState, InterviewStage
from backend.agents.interview.nodes import (
    load_context_node,       # 每轮入口：首轮初始化 / 非首轮刷新摘要
    check_stage_node,        # 纯规则：判断是否推进阶段或强制结束
    evaluate_answer_node,    # 评估上轮回答质量（追问 / 换题的依据）
    generate_response_node,  # 按当前阶段生成面试官回复
    generate_report_node,    # FINISHED 后生成五维度结构化报告
    save_report_node,        # 报告落库，会话 status=finished
    save_memory_node,        # 按需压缩摘要并 UPSERT 到 interview_sessions
)
from backend.core.memory import get_memory_saver

# TODO check_stage 之后的条件路由函数。
def _route_after_check_stage(state: InterviewState) -> str:
    """
    check_stage 之后的条件路由函数。

    LangGraph 会把本函数的返回值当作「边的名字」，再对照
    add_conditional_edges 里的 mapping 跳到对应节点。

    读取 state：
        current_stage  由 check_stage_node 刚写回（可能已切到 FINISHED）
    返回：
        "generate_report"  已结束 → 走报告路径
        "evaluate_answer"  仍在面试中 → 走正常对话路径

    注意：
        这里只看「现在是不是 FINISHED」，不负责判断要不要结束。
        结束与否已经在 check_stage_node 里用轮数 / 关键词 / 内容条件算完了。
    """
    if state.get("current_stage") == InterviewStage.FINISHED.value:
        return "generate_report"
    return "evaluate_answer"

# TODO 构建并编译模拟面试 Agent 的 LangGraph 状态图。
def build_interview_graph():
    """
    构建并编译模拟面试 Agent 的 LangGraph 状态图。

    返回：
        已 compile 的图。调用方用 thread_id 作为 checkpointer 的会话键，
        每轮 invoke / ainvoke 一次即可续上面试。

    图拓扑：
        START → load_context → check_stage
                                   ├─(finished)→ generate_report → save_report → save_memory → END
                                   └─(else)    → evaluate_answer → generate_response → save_memory → END

    核心步骤（每轮 invoke 一次）：
        1. load_context      首轮初始化 / 非首轮刷新摘要
        2. check_stage       推进阶段或强制结束
        路径 A（未结束）：evaluate_answer → generate_response → save_memory
        路径 B（已结束）：generate_report → save_report → save_memory

    编译要点：
        必须挂 checkpointer。没有它，下一轮 HTTP 请求读不到上一轮的
        current_stage / question_bank / followup_count 等字段，面试会从头开始。
    """
    # StateGraph 的泛型参数 = 整张图共享的状态结构（TypedDict）
    builder = StateGraph(InterviewState)

    # ── 注册节点 ──────────────────────────────────────────────
    # add_node(名字, 函数)：名字供边引用；函数签名 (state) -> dict
    # 返回的 dict 会 merge 进 State；没返回的字段保持原值
    builder.add_node("load_context",      load_context_node)
    builder.add_node("check_stage",       check_stage_node)
    builder.add_node("evaluate_answer",   evaluate_answer_node)
    builder.add_node("generate_response", generate_response_node)
    builder.add_node("generate_report",   generate_report_node)
    builder.add_node("save_report",       save_report_node)
    builder.add_node("save_memory",       save_memory_node)

    # ── 固定边：每轮必走的入口 ────────────────────────────────
    # START 是 LangGraph 内置起点；每轮 invoke 都从这里进入
    builder.add_edge(START,          "load_context")   # 先加载 / 刷新上下文
    builder.add_edge("load_context", "check_stage")    # 再决定本轮走哪条路径

    # ── 条件分支：唯一分叉点 ──────────────────────────────────
    # 第三个参数是「路由函数返回值 → 节点名」映射
    # 路由函数返回 "generate_report" 或 "evaluate_answer"（见 _route_after_check_stage）
    builder.add_conditional_edges(
        "check_stage",
        _route_after_check_stage,
        {
            "generate_report": "generate_report",  # 已结束：生成报告
            "evaluate_answer": "evaluate_answer",  # 未结束：评估回答并继续出题
        },
    )

    # ── 正常对话路径 ──────────────────────────────────────────
    # 评估质量 → 按阶段生成下一句面试官话术 → 摘要落库 → 本轮结束
    builder.add_edge("evaluate_answer",   "generate_response")
    builder.add_edge("generate_response", "save_memory")
    builder.add_edge("save_memory",       END)

    # ── 报告生成路径 ──────────────────────────────────────────
    # 五维打分 → 报告写入 DB 并标记 finished → 同样走 save_memory → END
    # save_report 不改 State，只落库；save_memory 两条路径共用，避免漏写摘要
    builder.add_edge("generate_report", "save_report")
    builder.add_edge("save_report",     "save_memory")

    # ── 编译 ──────────────────────────────────────────────────
    # "interview" 是 MemorySaver 的命名空间，与简历 / QA 等 Agent 的检查点隔离
    checkpointer = get_memory_saver("interview")
    return builder.compile(checkpointer=checkpointer)
