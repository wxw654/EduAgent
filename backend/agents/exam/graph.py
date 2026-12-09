# backend/agents/exam/graph.py
#
# 试卷批改 Agent 状态图（9 节点线性链 + 节点 7 中断恢复）
#
# START
#   → [1] parse_word          解析 Word，提取题号与学员答案
#   → [2] load_questions_meta 加载 DB 题目元数据，合并学员答案
#   → [3] run_three_tracks    三轨并行批改（客观规则 / 简答 LLM / 代码 LLM）
#   → [4] aggregate_results   合并三轨，计算总分与需复核题数
#   → [5] analyze_weak_points 分析知识薄弱点（有标签规则 / 无标签 LLM）
#   → [6] notify_teacher      更新提交状态为 pending_review
#   → [7] teacher_review      interrupt 暂停，等待教师 approve / modify
#   → [8] apply_teacher_decision 合并教师修改，产出 final_results
#   → [9] publish_results     写入 DB 并发布给学员
# END

from langgraph.graph import StateGraph, START, END

from backend.agents.exam.state import ExamState
from backend.agents.exam.nodes import (
    parse_word_node,
    load_questions_meta_node,
    run_three_tracks_node,
    aggregate_results_node,
    analyze_weak_points_node,
    notify_teacher_node,
    teacher_review_node,
    apply_teacher_decision_node,
    publish_results_node,
)
from backend.core.memory import get_memory_saver


def build_exam_graph():
    """
    构建并编译试卷批改 Agent 的 LangGraph 状态图。

    核心步骤（按执行顺序）：

    阶段一 · 数据准备
        1. parse_word
           - 读取 word_file_path，线程池解析 .docx
           - 提取各题 question_no + student_answer
           - 失败降级：返回空列表，不中断整张图

        2. load_questions_meta
           - 按 exam_id 从 DB 加载题目与得分点
           - 以 DB 题目为主，按题号合并 Word 答案
           - 输出完整 parsed_questions（题型、标准答案、知识点标签等）

    阶段二 · AI 批改
        3. run_three_tracks（asyncio.gather 三轨并行，单轨失败不影响其他轨）
           - 客观题（单选/多选/判断）→ 规则引擎
           - 简答题 → Think + 结构化 LLM
           - 代码题 → LLM 质量评估

        4. aggregate_results
           - 合并三轨结果，按题号排序
           - 计算总分 / 满分 / 得分率 / 需复核题数
           - 生成 pre_review_summary

    阶段三 · 薄弱点分析
        5. analyze_weak_points
           - 筛选失分题；全对则返回表扬文案
           - 有 knowledge_tag → 规则聚合
           - 无标签 → LLM 推断知识点
           - 合并排序，输出 weak_points + weak_points_summary

    阶段四 · Human-in-the-Loop
        6. notify_teacher
           - exam_submissions.status → pending_review

        7. teacher_review（interrupt + MemorySaver）
           - 组装展示数据，interrupt() 暂停图执行
           - 等待教师 POST /confirm 传入 approve 或 modify 决策

        8. apply_teacher_decision
           - 深拷贝预批改结果，默认 final_score = AI 分
           - modify 时按 question_id 覆盖分数 / 评语
           - 产出 final_results

    阶段五 · 发布结果
        9. publish_results
           - 事务写入 exam_reviews（先删后插，幂等）
           - exam_submissions.status → published，写入薄弱点 JSON
           - 返回 structured_output 供 API / 前端展示
    """
    builder = StateGraph(ExamState)

    # ── 注册节点 ──────────────────────────────────────────────
    builder.add_node("parse_word",             parse_word_node)             # 节点1：解析 Word
    builder.add_node("load_questions_meta",    load_questions_meta_node)    # 节点2：加载题目元数据
    builder.add_node("run_three_tracks",       run_three_tracks_node)       # 节点3：三轨并行批改
    builder.add_node("aggregate_results",      aggregate_results_node)      # 节点4：汇总预批改结果
    builder.add_node("analyze_weak_points",    analyze_weak_points_node)    # 节点5：薄弱点分析
    builder.add_node("notify_teacher",         notify_teacher_node)         # 节点6：通知教师待审
    builder.add_node("teacher_review",         teacher_review_node)         # 节点7：教师确认（中断点）
    builder.add_node("apply_teacher_decision", apply_teacher_decision_node) # 节点8：合并教师修改
    builder.add_node("publish_results",        publish_results_node)        # 节点9：发布最终结果

    # ── 固定边（线性链）──────────────────────────────────────
    builder.add_edge(START,                    "parse_word")
    builder.add_edge("parse_word",             "load_questions_meta")
    builder.add_edge("load_questions_meta",    "run_three_tracks")
    builder.add_edge("run_three_tracks",       "aggregate_results")
    builder.add_edge("aggregate_results",      "analyze_weak_points")
    builder.add_edge("analyze_weak_points",    "notify_teacher")
    builder.add_edge("notify_teacher",         "teacher_review")
    builder.add_edge("teacher_review",         "apply_teacher_decision")
    builder.add_edge("apply_teacher_decision", "publish_results")
    builder.add_edge("publish_results",        END)

    # ── 编译，绑定 MemorySaver（支持节点7 interrupt 恢复）────
    checkpointer = get_memory_saver("exam")
    return builder.compile(checkpointer=checkpointer)
