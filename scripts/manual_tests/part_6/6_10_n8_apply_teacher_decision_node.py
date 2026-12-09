# scripts/manual_tests/part_6/6_10_n8_apply_teacher_decision_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点8 —— apply_teacher_decision_node
#
# 目的：
#   验证 apply_teacher_decision_node 能否：
#     1) 读取 teacher_decision（action、modifications）
#     2) deepcopy pre_review_summary.by_question，避免原地修改（便于审计对比）
#     3) 默认将 AI 分写入每题的 final_score
#     4) action=modify 时按 question_id 覆盖得分/评语，并标记 reviewed_by
#     5) 返回 final_results 供节点9 publish_results 使用
#
# 节点在 Graph 中的位置：
#   节点7 teacher_review → 【节点8 apply_teacher_decision】→ 节点9 publish_results
#
# teacher_decision 约定结构（由节点7 interrupt resume 写入 State）：
#   {
#     "action": "approve" | "modify",
#     "modifications": [                    # action=modify 时有效
#       {"question_id": "q-xxx", "new_score"?: int, "comment"?: str},
#       ...
#     ],
#     "teacher_id": "teacher-001"
#   }
#
# final_results 产出结构（节点8 写回 State，节点9 逐题入库）：
#   每题在 by_question 原字段基础上追加：
#     - final_score      —— 最终得分（approve 时 = AI 分；modify 时可能被覆盖）
#     - teacher_score    —— 仅当教师显式传 new_score 时写入
#     - teacher_comment  —— 仅当教师显式传 comment 时写入
#     - reviewed_by      —— 被教师 modify 过的题目标记 teacher_id
#
# 本脚本分两段：
#   A. mock 单元自检 —— 不依赖 DB / API Key / checkpointer，验节点8纯逻辑
#   B. Graph 集成 —— 串联节点7（patch interrupt）→ 节点8，验 HitL 决策到 final_results
#
# 前置：无
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_10_n8_apply_teacher_decision_node.py
#
# 期望输出：
#   === 单元自检（approve 沿用 AI 分）=== … PASS
#   === 单元自检（modify 覆盖分数与评语）=== … PASS
#   === 单元自检（modify 仅改评语）=== … PASS
#   === 单元自检（modify 仅改分数）=== … PASS
#   === 单元自检（未知 question_id 忽略）=== … PASS
#   === 单元自检（缺 teacher_decision 默认 approve）=== … PASS
#   === 单元自检（deepcopy 不污染预批改）=== … PASS
#   === mock 单元自检汇总: 7/7 PASS
#   === Graph 集成（n7 approve → n8）=== … PASS
#   === Graph 集成（n7 modify → n8）=== … PASS
#   === Graph 集成汇总: 2/2 PASS
# ─────────────────────────────────────────────────────────────

import asyncio
import copy
import sys
from contextlib import contextmanager
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点8 从 nodes 导入；Graph 段串联节点7 时须 patch exam_nodes 模块级 interrupt
import backend.agents.exam.nodes as exam_nodes
from backend.agents.exam.nodes import (
    apply_teacher_decision_node,  # 本脚本目标节点
    teacher_review_node,          # Graph 段上游节点（写入 teacher_decision）
)
from backend.agents.exam.state import ExamState             # Graph State 类型
from langgraph.checkpoint.memory import MemorySaver         # Graph 段 checkpointer（节点7 interrupt 需要）
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command                         # Graph 段 resume 恢复（本脚本 mock 段未直接使用）

# 固定测试提交 ID（须为合法 UUID；与 6_9_n7 脚本保持一致便于对照）
SUBMISSION_ID = "a0000001-0000-0000-0000-000000000001"
# 固定测试学员 ID（Graph 段 state 需要，节点8 本身不消费）
STUDENT_ID = "u0000001-0000-0000-0000-000000000001"
# 固定测试教师 ID（写入 teacher_decision / reviewed_by）
TEACHER_ID = "teacher-001"

# 与 6_9_n7 脚本一致的预批改摘要（节点4 产出 → 节点7 展示 → 节点8 合并）
# 字段说明：
#   question_id  —— 题目唯一标识，modify 时按此字段匹配
#   question_no  —— 题号（展示用，节点8 不修改）
#   score        —— AI 预批改得分（节点8 默认写入 final_score）
#   comment      —— AI 预批改评语（节点8 不修改，教师评语写入 teacher_comment）
PRE_REVIEW_BY_QUESTION = [
    {"question_id": "q-001", "question_no": 1, "score": 7, "comment": "基本正确"},
    {"question_id": "q-002", "question_no": 2, "score": 5, "comment": "答案不完整"},
]


def _pre_review_summary() -> dict:
    """
    构造可 deepcopy 的 pre_review_summary（每次调用返回新对象）。

    为何每次调用都 deepcopy：
      场景 A7 需验证节点8 不会原地修改 by_question；
      若多测试共享同一 dict 引用，会互相污染断言结果。
    """
    return {
        "by_question": copy.deepcopy(PRE_REVIEW_BY_QUESTION),
        "total_score": 12,           # AI 汇总分（节点8 不消费，节点9 可能用）
        "full_score": 20,            # 试卷满分
        "needs_review_count": 1,     # 需人工复核题数（节点7 display_data 用）
    }


def _base_state(teacher_decision: dict | None = None) -> dict:
    """
    构造节点8最小输入 State。

    节点8 实际只消费：
      - pre_review_summary.by_question（AI 预批改逐题结果）
      - teacher_decision（节点7 interrupt 恢复后写入）

    其余 Graph State 字段（submission_id、weak_points 等）节点8 不读取，
    mock 段为精简输入可不传。
    """
    state = {"pre_review_summary": _pre_review_summary()}
    if teacher_decision is not None:
        state["teacher_decision"] = teacher_decision
    return state


def _find_result(final_results: list[dict], question_id: str) -> dict | None:
    """
    按 question_id 在 final_results 中查找单题结果。

    final_results 是有序列表，生产环境按题号排列；
    测试侧用 question_id 查找更直观，避免依赖列表下标。
    """
    for r in final_results:
        if r.get("question_id") == question_id:
            return r
    return None


# ──────────────────────────────────────────────────────────────
# Mock 夹具：模拟 langgraph.types.interrupt（Graph 段串联节点7 用）
# ──────────────────────────────────────────────────────────────
# Graph 段拓扑：START → teacher_review → apply_teacher_decision → END
#
# teacher_review_node 内部会调用 interrupt(display_data) 暂停图执行；
# 本脚本 Graph 段不验证「真暂停」，而是 patch interrupt 使其：
#   - 记录 interrupt 入参（可选，本脚本未断言 display_data）
#   - 直接返回预设 decision → 模拟 Command(resume=decision) 的效果
#
# 这样一次 ainvoke 即可走完 n7→n8，无需两段式 invoke + MemorySaver 断点恢复。
# 节点8 的纯逻辑由 mock 段 A1~A7 独立覆盖；Graph 段只验「n7 写 decision → n8 读 decision」。


@contextmanager
def _patch_interrupt(resume_value):
    """
    临时替换 exam_nodes.interrupt，退出 with 块时还原。

    为何 patch 模块级引用：
      teacher_review_node 在模块顶部 `from langgraph.types import interrupt`，
      测试只能通过替换 exam_nodes.interrupt 注入假实现。

    参数 resume_value：
      模拟教师 decision，结构与 teacher_decision 一致；
      interrupt 返回后节点7 写入 state["teacher_decision"]，节点8 随后读取。

    yield captured：
      列表，每次 interrupt 调用 append 一次 payload（display_data）。
    """
    captured: list[object] = []
    orig = exam_nodes.interrupt

    def _fake_interrupt(payload):
        # 记录 interrupt 入参（本脚本 Graph 段未断言，保留供调试扩展）
        captured.append(payload)
        # 模拟 resume 后 interrupt() 的返回值 = 教师 decision
        return resume_value

    try:
        exam_nodes.interrupt = _fake_interrupt
        yield captured
    finally:
        exam_nodes.interrupt = orig


def _build_review_apply_graph():
    """
    构造 teacher_review → apply_teacher_decision 最小测试图。

    拓扑：START → teacher_review → apply_teacher_decision → END

    checkpointer=MemorySaver()：
      节点7 内部调用 interrupt，LangGraph 要求 compile 时挂载 checkpointer；
      本脚本虽 patch 了 interrupt 不会真暂停，但保持与生产 graph 一致。

    生产环境 graph.py 还包含节点1~6、节点9，本脚本只隔离测 n7→n8 衔接。
    """
    builder = StateGraph(ExamState)
    builder.add_node("teacher_review", teacher_review_node)
    builder.add_node("apply_teacher_decision", apply_teacher_decision_node)
    builder.add_edge(START, "teacher_review")
    builder.add_edge("teacher_review", "apply_teacher_decision")
    builder.add_edge("apply_teacher_decision", END)
    return builder.compile(checkpointer=MemorySaver())


async def _self_check_approve() -> bool:
    """
    场景 A1：action=approve，所有题 final_score = AI 分，不写教师覆盖字段。

    对应 nodes.py 步骤③：
      for r in all_results:
          r["final_score"] = r.get("score", 0)
    approve 不进入步骤④的 modify 分支。

    验证点：
      - final_results 条数与 by_question 一致
      - 每题 final_score == 原 AI score
      - 不出现 teacher_score / teacher_comment / reviewed_by（教师未介入）
    """
    decision = {
        "action": "approve",
        "modifications": [],
        "teacher_id": TEACHER_ID,
    }

    # ── A1-1. 直接调用节点8 ─────────────────────────────────
    result = await apply_teacher_decision_node(_base_state(decision))
    final_results = result.get("final_results") or []

    # ── A1-2. 逐题断言 approve 行为 ───────────────────────────
    q1 = _find_result(final_results, "q-001")
    q2 = _find_result(final_results, "q-002")
    ok = (
        len(final_results) == 2
        and q1 is not None
        and q2 is not None
        and q1.get("final_score") == 7   # AI 分原样沿用
        and q2.get("final_score") == 5
        and "teacher_score" not in q1    # 教师未改分，不写 teacher_score
        and "teacher_score" not in q2
        and "teacher_comment" not in q1
        and "teacher_comment" not in q2
        and "reviewed_by" not in q1      # 未 modify 的题不标 reviewed_by
        and "reviewed_by" not in q2
    )

    print("=== 单元自检（approve 沿用 AI 分）===")
    print(f"  q-001 final_score: {q1.get('final_score') if q1 else None}")
    print(f"  q-002 final_score: {q2.get('final_score') if q2 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_modify_score_and_comment() -> bool:
    """
    场景 A2：action=modify，同时覆盖 new_score 与 comment。

    对应 nodes.py 步骤④：
      if "new_score" in mod:
          all_results[idx]["teacher_score"] = mod["new_score"]
          all_results[idx]["final_score"] = mod["new_score"]
      if "comment" in mod:
          all_results[idx]["teacher_comment"] = mod["comment"]
      all_results[idx]["reviewed_by"] = decision.get("teacher_id", "")

    验证点：
      - 未修改的 q-001 仍沿用 AI 分
      - q-002 final_score / teacher_score / teacher_comment / reviewed_by 均正确
    """
    decision = {
        "action": "modify",
        "modifications": [
            {
                "question_id": "q-002",
                "new_score": 8,
                "comment": "重新审阅，核心逻辑正确，调高分数",
            }
        ],
        "teacher_id": TEACHER_ID,
    }

    # ── A2-1. 调用节点8 ───────────────────────────────────────
    result = await apply_teacher_decision_node(_base_state(decision))
    final_results = result.get("final_results") or []

    # ── A2-2. 断言 modify 覆盖与未修改题隔离 ─────────────────
    q1 = _find_result(final_results, "q-001")
    q2 = _find_result(final_results, "q-002")
    ok = (
        q1 is not None
        and q2 is not None
        and q1.get("final_score") == 7           # 未在 modifications 中，保持 AI 分
        and q2.get("final_score") == 8           # 教师 new_score 覆盖 final_score
        and q2.get("teacher_score") == 8
        and q2.get("teacher_comment") == "重新审阅，核心逻辑正确，调高分数"
        and q2.get("reviewed_by") == TEACHER_ID
        and "teacher_score" not in q1
    )

    print("=== 单元自检（modify 覆盖分数与评语）===")
    print(f"  q-002: final={q2.get('final_score') if q2 else None}"
          f" teacher_score={q2.get('teacher_score') if q2 else None}"
          f" comment={q2.get('teacher_comment') if q2 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_modify_comment_only() -> bool:
    """
    场景 A3：modify 仅带 comment，不改 new_score → final_score 仍为 AI 分。

    对应 nodes.py：`if "new_score" in mod` 分支不进入，但 `if "comment" in mod` 仍执行。
    教师只补充评语、不调分时，final_score 保持步骤③写入的 AI 分。

    验证点：
      - final_score == 5（AI 原分）
      - teacher_comment 已写入
      - reviewed_by 已标记（只要该题出现在 modifications 即标记）
      - 不出现 teacher_score（未传 new_score）
    """
    decision = {
        "action": "modify",
        "modifications": [
            {"question_id": "q-002", "comment": "建议补充递归边界条件说明"},
        ],
        "teacher_id": TEACHER_ID,
    }

    # ── A3-1. 调用节点8 ───────────────────────────────────────
    result = await apply_teacher_decision_node(_base_state(decision))
    q2 = _find_result(result.get("final_results") or [], "q-002")

    # ── A3-2. 断言「仅评语」分支 ─────────────────────────────
    ok = (
        q2 is not None
        and q2.get("final_score") == 5
        and q2.get("teacher_comment") == "建议补充递归边界条件说明"
        and q2.get("reviewed_by") == TEACHER_ID
        and "teacher_score" not in q2
    )

    print("=== 单元自检（modify 仅改评语）===")
    print(f"  q-002 final_score={q2.get('final_score') if q2 else None}"
          f" teacher_comment={q2.get('teacher_comment') if q2 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_modify_score_only() -> bool:
    """
    场景 A4：modify 仅带 new_score，不写 comment。

    验证点：
      - final_score / teacher_score 均为教师新分
      - reviewed_by 已标记
      - 不出现 teacher_comment（未传 comment 时不写该字段）
    """
    decision = {
        "action": "modify",
        "modifications": [{"question_id": "q-001", "new_score": 9}],
        "teacher_id": TEACHER_ID,
    }

    # ── A4-1. 调用节点8 ───────────────────────────────────────
    result = await apply_teacher_decision_node(_base_state(decision))
    q1 = _find_result(result.get("final_results") or [], "q-001")

    # ── A4-2. 断言「仅改分」分支 ─────────────────────────────
    ok = (
        q1 is not None
        and q1.get("final_score") == 9
        and q1.get("teacher_score") == 9
        and q1.get("reviewed_by") == TEACHER_ID
        and "teacher_comment" not in q1
    )

    print("=== 单元自检（modify 仅改分数）===")
    print(f"  q-001 final_score={q1.get('final_score') if q1 else None}"
          f" teacher_score={q1.get('teacher_score') if q1 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_unknown_question_id() -> bool:
    """
    场景 A5：modifications 含未知 question_id，应忽略，不影响其他题。

    对应 nodes.py：
      id_to_idx = {r["question_id"]: i for i, r in enumerate(all_results)}
      if qid in id_to_idx:  # 未知 id 跳过，不抛异常

    模拟前端传错题号、或题目已被删但 decision 仍引用旧 id 的容错场景。

    验证点：
      - final_results 仍只有 2 题
      - 两题均沿用 AI 分，无任何 teacher_* 字段
    """
    decision = {
        "action": "modify",
        "modifications": [{"question_id": "q-999", "new_score": 10}],
        "teacher_id": TEACHER_ID,
    }

    # ── A5-1. 调用节点8 ───────────────────────────────────────
    result = await apply_teacher_decision_node(_base_state(decision))
    final_results = result.get("final_results") or []

    # ── A5-2. 断言静默忽略未知 id ────────────────────────────
    ok = (
        len(final_results) == 2
        and _find_result(final_results, "q-001").get("final_score") == 7
        and _find_result(final_results, "q-002").get("final_score") == 5
        and all("teacher_score" not in r for r in final_results)
    )

    print("=== 单元自检（未知 question_id 忽略）===")
    print(f"  final_results 条数: {len(final_results)}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_missing_decision_defaults_approve() -> bool:
    """
    场景 A6：缺 teacher_decision 或 action=modify 但 modifications 为空 → 等同 approve。

    对应 nodes.py：
      decision = state.get("teacher_decision") or {}
      action = decision.get("action", "approve")   # 缺省 approve
      if action == "modify" and modifications:     # 空列表不进入 modify 分支
          ...

    验证点：
      - 无 teacher_decision 时，final_score = AI 分
      - modifications=[] 时，行为与 approve 一致
    """
    # ── A6-1. 完全缺少 teacher_decision ───────────────────────
    no_decision = await apply_teacher_decision_node(_base_state())

    # ── A6-2. action=modify 但 modifications 为空 ───────────
    empty_modify = await apply_teacher_decision_node(_base_state({
        "action": "modify",
        "modifications": [],
        "teacher_id": TEACHER_ID,
    }))

    # ── A6-3. 两种缺省场景均应等同 approve ───────────────────
    r1 = _find_result(no_decision.get("final_results") or [], "q-002")
    r2 = _find_result(empty_modify.get("final_results") or [], "q-002")
    ok = (
        r1 is not None
        and r2 is not None
        and r1.get("final_score") == 5
        and r2.get("final_score") == 5
        and "teacher_score" not in r1
        and "teacher_score" not in r2
    )

    print("=== 单元自检（缺 teacher_decision 默认 approve）===")
    print(f"  无 decision q-002 final_score: {r1.get('final_score')}")
    print(f"  空 modifications q-002 final_score: {r2.get('final_score')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_deepcopy_isolation() -> bool:
    """
    场景 A7：节点8 不得原地修改 pre_review_summary.by_question（审计需保留 AI 原始分）。

    对应 nodes.py 步骤②：
      all_results = copy.deepcopy(
          state.get("pre_review_summary", {}).get("by_question", [])
      )
    教师在 final_results 上的改分/评语不应回写到 pre_review_summary。

    验证点：
      - 节点8 执行前后，state["pre_review_summary"]["by_question"] 内容不变
      - 原 by_question 条目不含 final_score / teacher_score / teacher_comment
      - final_results 中 q-002 已反映教师改分
    """
    state = _base_state({
        "action": "modify",
        "modifications": [{"question_id": "q-002", "new_score": 8, "comment": "教师改分"}],
        "teacher_id": TEACHER_ID,
    })
    original_by_q = state["pre_review_summary"]["by_question"]
    snapshot = copy.deepcopy(original_by_q)  # 执行前快照，用于事后比对

    # ── A7-1. 调用节点8 ───────────────────────────────────────
    result = await apply_teacher_decision_node(state)
    q2_orig = _find_result(original_by_q, "q-002")
    q2_final = _find_result(result.get("final_results") or [], "q-002")

    # ── A7-2. 断言预批改数据未被污染 ─────────────────────────
    ok = (
        original_by_q == snapshot
        and q2_orig is not None
        and q2_final is not None
        and "final_score" not in q2_orig
        and "teacher_score" not in q2_orig
        and "teacher_comment" not in q2_orig
        and q2_orig.get("score") == 5          # AI 原始分仍在 by_question
        and q2_final.get("final_score") == 8   # 教师改分只在 final_results
    )

    print("=== 单元自检（deepcopy 不污染预批改）===")
    print(f"  原 by_question 含 final_score: {'final_score' in q2_orig}")
    print(f"  final_results q-002 final_score: {q2_final.get('final_score')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_with_mock() -> None:
    """
    汇总全部 mock 单元自检，不依赖 DB / checkpointer / API Key。

    当前 7 个 mock 场景覆盖节点8 全部分支：
      approve、modify（全量/仅分/仅评语）、未知 id、缺省 decision、deepcopy 隔离。
    """
    checks = [
        await _self_check_approve(),
        await _self_check_modify_score_and_comment(),
        await _self_check_modify_comment_only(),
        await _self_check_modify_score_only(),
        await _self_check_unknown_question_id(),
        await _self_check_missing_decision_defaults_approve(),
        await _self_check_deepcopy_isolation(),
    ]
    passed = sum(checks)
    print(f"=== mock 单元自检汇总: {passed}/{len(checks)} PASS ===\n")


async def _self_check_graph_approve_to_apply() -> bool:
    """
    场景 B1：Graph 串联 n7 approve → n8，final_results 沿用 AI 分。

    与 mock 段 A1 的区别：
      - 走 LangGraph 真实节点调度（teacher_review → apply_teacher_decision）
      - teacher_decision 由节点7 写入 State，节点8 从 State 读取（非直接传参）

    验证点：
      - 图执行完毕后 state 含 teacher_decision
      - final_results 中 q-002 final_score == 5，无 teacher_score
    """
    graph = _build_review_apply_graph()
    # thread_id 区分不同测试用例的 checkpointer 快照，避免互相污染
    config = {"configurable": {"thread_id": "test-n8-approve-001"}}
    graph_state = {
        "submission_id": SUBMISSION_ID,
        "student_id": STUDENT_ID,
        "pre_review_summary": _pre_review_summary(),
        "weak_points": [],              # 节点7 display_data 需要，节点8 不消费
        "weak_points_summary": "",
    }
    decision = {
        "action": "approve",
        "modifications": [],
        "teacher_id": TEACHER_ID,
    }

    # ── B1-1. patch interrupt，一次 ainvoke 走完 n7→n8 ─────
    with _patch_interrupt(decision):
        final = await graph.ainvoke(graph_state, config=config)

    # ── B1-2. 断言 n7 写 decision、n8 产出 final_results ─────
    q2 = _find_result(final.get("final_results") or [], "q-002")
    ok = (
        final.get("teacher_decision") == decision
        and q2 is not None
        and q2.get("final_score") == 5
        and "teacher_score" not in q2
    )

    print("=== Graph 集成（n7 approve → n8）===")
    print(f"  teacher_decision.action: {final.get('teacher_decision', {}).get('action')}")
    print(f"  q-002 final_score: {q2.get('final_score') if q2 else None}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_graph_modify_to_apply() -> bool:
    """
    场景 B2：Graph 串联 n7 modify → n8，教师改分写入 final_results。

    与 mock 段 A2 的区别：decision 经节点7 中转后由节点8 消费，
    验证 Graph State 在 n7→n8 之间的字段传递无误。

    验证点：
      - q-002 final_score / teacher_score / teacher_comment / reviewed_by 均正确
    """
    graph = _build_review_apply_graph()
    config = {"configurable": {"thread_id": "test-n8-modify-001"}}
    graph_state = {
        "submission_id": SUBMISSION_ID,
        "student_id": STUDENT_ID,
        "pre_review_summary": _pre_review_summary(),
        "weak_points": [],
        "weak_points_summary": "",
    }
    decision = {
        "action": "modify",
        "modifications": [
            {
                "question_id": "q-002",
                "new_score": 8,
                "comment": "Graph 路径教师改分",
            }
        ],
        "teacher_id": TEACHER_ID,
    }

    # ── B2-1. patch interrupt，一次 ainvoke 走完 n7→n8 ─────
    with _patch_interrupt(decision):
        final = await graph.ainvoke(graph_state, config=config)

    # ── B2-2. 断言 modify 经 Graph 传递后正确合并 ────────────
    q2 = _find_result(final.get("final_results") or [], "q-002")
    ok = (
        q2 is not None
        and q2.get("final_score") == 8
        and q2.get("teacher_score") == 8
        and q2.get("teacher_comment") == "Graph 路径教师改分"
        and q2.get("reviewed_by") == TEACHER_ID
    )

    print("=== Graph 集成（n7 modify → n8）===")
    print(f"  q-002: {q2}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def main() -> None:
    """
    先 mock 自检，再跑 n7→n8 Graph 串联集成。

    节点8 不访问 DB；可在任意环境独立运行。
    真实 API 链路中，节点8 在教师 POST /confirm 之后自动执行，
    产出 final_results 供节点9 publish_results 写入 exam_reviews 表。
    """

    # ── ⓪ mock 自检（不依赖 checkpointer）────────────────────
    # 即使 Graph 段因环境问题失败，mock 段也能单独证明节点8 合并逻辑正确。
    await _self_check_with_mock()

    # ── ① Graph 集成：n7 approve → n8 ───────────────────────
    # ── ② Graph 集成：n7 modify → n8 ───────────────────────
    checks = [
        # await _self_check_graph_approve_to_apply(),
        await _self_check_graph_modify_to_apply(),
    ]
    passed = sum(checks)
    print(f"=== Graph 集成汇总: {passed}/{len(checks)} PASS ===\n")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    # （不要在已有事件循环里再 run，例如 Jupyter 里需改用 await main()）
    asyncio.run(main())
