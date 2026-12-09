# scripts/manual_tests/part_6/6_9_n7_teacher_review_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点7 —— teacher_review_node
#
# 目的：
#   验证 teacher_review_node 能否：
#     1) 从 state 组装 display_data（提交信息、预批改摘要、薄弱点等）
#     2) 调用 interrupt(display_data) 暂停图执行（需 MemorySaver checkpointer）
#     3) 等待 Command(resume=decision) 后恢复，写入 teacher_decision
#     4) resume 载荷非法时兜底为 approve
#     5) 返回 teacher_decision 供节点8 apply_teacher_decision 使用
#
# 节点在 Graph 中的位置：
#   节点6 notify_teacher → 【节点7 teacher_review（HitL interrupt）】→ 节点8 apply_teacher_decision
#
# HitL 机制简述（与 exam.py / review_hitl.py 一致）：
#   interrupt(display_data) 做两件事：
#     - 把 display_data 暴露给外部（教师 GET /submissions/{id}/review 可读 State）
#     - 冻结图执行，State 自动保存到 MemorySaver checkpointer
#   恢复方式：
#     graph.ainvoke(Command(resume=decision), config=config)
#   decision 约定结构：
#     { "action": "approve"|"modify", "modifications": [...], "teacher_id": "..." }
#
# 本脚本分两段：
#   A. mock 单元自检 —— patch interrupt，验 display_data 组装与返回值（不依赖 checkpointer）
#      （节点7 无 DB 依赖；mock 段可脱离 MemorySaver 单独验核心逻辑）
#   B. Graph 集成 —— MemorySaver + Command(resume=...) 验完整 interrupt/恢复流程
#
# 前置：无（不依赖 DB / API Key / seed 脚本）
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_9_n7_teacher_review_node.py
#
# 期望输出：
#   === 单元自检（display_data 组装）=== … PASS
#   === 单元自检（approve 决策写回）=== … PASS
#   === 单元自检（modify 决策写回）=== … PASS
#   === 单元自检（非法 resume 兜底 approve）=== … PASS
#   === mock 单元自检汇总: 4/4 PASS
#   === Graph 集成（interrupt 暂停 + approve 恢复）=== … PASS
#   === Graph 集成（modify 恢复）=== … PASS
#   === Graph 集成（非法 resume 兜底）=== … PASS
#   === Graph 集成汇总: 3/3 PASS
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点7 从 nodes 导入；patch 时须操作 exam_nodes 模块级引用（见 _patch_interrupt）
import backend.agents.exam.nodes as exam_nodes
from backend.agents.exam.nodes import teacher_review_node  # 本脚本目标节点
from backend.agents.exam.state import ExamState             # Graph State 类型
from langgraph.checkpoint.memory import MemorySaver         # interrupt 断点持久化（Graph 段必需）
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command                         # resume 恢复图执行

# 固定测试提交 ID（须为合法 UUID；与 6_9_n6 脚本保持一致便于对照）
SUBMISSION_ID = "a0000001-0000-0000-0000-000000000001"
# 固定测试学员 ID（节点7 会写入 display_data 供教师端展示）
STUDENT_ID = "u0000001-0000-0000-0000-000000000001"

# 模拟节点6 完成后、节点7 执行前的典型 State 片段。
# 节点7 实际只读以下字段（其余 Graph State 字段本节点不消费）：
#   - submission_id / student_id          → display_data 标识
#   - pre_review_summary                  → AI 预批改摘要（节点4 产出）
#   - weak_points / weak_points_summary   → 薄弱点分析（节点5 产出）
BASE_STATE = {
    "submission_id": SUBMISSION_ID,
    "student_id": STUDENT_ID,
    "pre_review_summary": {
        "by_question": [
            {"question_id": "q-001", "score": 7, "comment": "基本正确"},
            {"question_id": "q-002", "score": 5, "comment": "答案不完整"},
        ],
        "total_score": 12,
        "full_score": 20,
        "needs_review_count": 1,
    },
    "weak_points": [
        {
            "tag": "递归算法",
            "wrong_count": 1,
            "total_count": 2,
            "question_nos": [2],
            "suggestion": "建议补充递归练习",
        }
    ],
    "weak_points_summary": "学员对递归理解薄弱，建议补充练习",
}

# 与 nodes.py teacher_review_node 中 message 字段保持一致，用于断言 display_data
EXPECTED_MESSAGE = "请检查 AI 预批改结果和知识薄弱点分析，确认无误后点击发布。"


def _expected_display_data(state: dict) -> dict:
    """
    构造期望的 display_data，与 nodes.py teacher_review_node 组装逻辑镜像。

    测试侧单独维护一份「期望结构」，避免 mock 断言与节点实现漂移；
    若节点改了 display_data 字段，此处与 nodes.py 应同步更新。
    """
    return {
        "submission_id": state["submission_id"],
        "student_id": state["student_id"],
        "pre_review_summary": state.get("pre_review_summary", {}),
        "weak_points": state.get("weak_points", []),
        "weak_points_summary": state.get("weak_points_summary", ""),
        "message": EXPECTED_MESSAGE,
    }


# ──────────────────────────────────────────────────────────────
# Mock 夹具：模拟 langgraph.types.interrupt
# ──────────────────────────────────────────────────────────────
# teacher_review_node 内部写法：
#   display_data = { ... }           # ① 从 state 组装
#   teacher_decision = interrupt(display_data)  # ② 暂停并等待 resume
#   return {"teacher_decision": teacher_decision}
#
# 真实 interrupt() 会：
#   - 把 display_data 挂到 Graph 的 interrupt 队列
#   - 抛 GraphInterrupt，图在 checkpointer 处冻结
#   - resume 后 interrupt() 的返回值 = Command(resume=...) 传入的 decision
#
# mock 段无法/无需真暂停，因此用假 interrupt：
#   - 记录入参 payload → 断言 display_data 组装是否正确
#   - 直接返回预设 resume_value → 模拟教师 decision


@contextmanager
def _patch_interrupt(resume_value):
    """
    临时替换 exam_nodes.interrupt，退出 with 块时还原。

    为何 patch 模块级引用而非节点入参：
      teacher_review_node 在模块顶部 `from langgraph.types import interrupt`，
      并在函数体内直接调用 interrupt(display_data)；
      测试只能通过替换 exam_nodes.interrupt 注入假实现。

    参数 resume_value：
      模拟 Command(resume=...) 传入的值；可为合法 decision dict，
      或非法值（如 str）用于测兜底逻辑。

    yield captured：
      列表，每次 interrupt 调用 append 一次 payload（display_data）。
    """
    captured: list[object] = []
    orig = exam_nodes.interrupt

    def _fake_interrupt(payload):
        # 记录 interrupt 入参，供 display_data 断言
        captured.append(payload)
        # 模拟 resume 后 interrupt() 的返回值
        return resume_value

    try:
        exam_nodes.interrupt = _fake_interrupt
        yield captured
    finally:
        exam_nodes.interrupt = orig


def _build_review_graph():
    """
    构造只含 teacher_review_node 的最小测试图（与 review_hitl.py 一致）。

    拓扑：START → teacher_review → END
    checkpointer=MemorySaver() 是 interrupt 工作的前提：
      无 checkpointer 时 interrupt 无法保存断点，resume 会失败。

    生产环境 graph.py 还包含节点8/9，本脚本只隔离测节点7。
    """
    builder = StateGraph(ExamState)
    builder.add_node("teacher_review", teacher_review_node)
    builder.add_edge(START, "teacher_review")
    builder.add_edge("teacher_review", END)
    return builder.compile(checkpointer=MemorySaver())


async def _self_check_mock_display_data() -> bool:
    """
    场景 A1：patch interrupt，验 display_data 字段与 state 一致。

    节点 teacher_review_node 在调用 interrupt 前组装 display_data；
    mock 段不验证「真暂停」，只验步骤①的组装逻辑。

    验证点：
      - interrupt 恰好被调用 1 次
      - 入参 display_data 与 _expected_display_data(BASE_STATE) 完全一致
    """
    decision = {"action": "approve", "modifications": [], "teacher_id": "teacher-001"}

    # ── A1-1. patch interrupt 并调用节点 ────────────────────
    with _patch_interrupt(decision) as captured:
        await teacher_review_node(BASE_STATE)

    # ── A1-2. 断言 interrupt 入参 ───────────────────────────
    ok = len(captured) == 1 and captured[0] == _expected_display_data(BASE_STATE)

    print("=== 单元自检（display_data 组装）===")
    if captured:
        dd = captured[0]
        print(f"  submission_id       : {dd.get('submission_id')}")
        print(f"  weak_points 条数    : {len(dd.get('weak_points') or [])}")
        print(f"  weak_points_summary : {dd.get('weak_points_summary')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_mock_approve_return() -> bool:
    """
    场景 A2：教师 approve，decision 原样写回 teacher_decision。

    模拟教师点击「确认发布、不修改任何题目」：
      action=approve, modifications=[]

    验证点：
      - 节点返回 {"teacher_decision": decision}（写入 Graph State，供节点8 读取）
    """
    decision = {
        "action": "approve",
        "modifications": [],
        "teacher_id": "teacher-001",
    }

    # ── A2-1. 调用节点，interrupt 直接返回 approve decision ──
    with _patch_interrupt(decision):
        result = await teacher_review_node(BASE_STATE)

    # ── A2-2. 断言返回值 ─────────────────────────────────────
    ok = result == {"teacher_decision": decision}

    print("=== 单元自检（approve 决策写回）===")
    print(f"  return   : {result}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_mock_modify_return() -> bool:
    """
    场景 A3：教师 modify，modifications 完整保留。

    模拟教师修改 q-002 分数并追加评语：
      action=modify, modifications=[{question_id, new_score, comment}, ...]

    验证点：
      - teacher_decision.action == "modify"
      - modifications 条数与内容正确（节点8 apply_teacher_decision 依赖此结构）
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
        "teacher_id": "teacher-001",
    }

    # ── A3-1. 调用节点 ───────────────────────────────────────
    with _patch_interrupt(decision):
        result = await teacher_review_node(BASE_STATE)

    # ── A3-2. 断言 modify 结构与 modifications 内容 ──────────
    td = result.get("teacher_decision", {})
    ok = (
        result.get("teacher_decision") == decision
        and td.get("action") == "modify"
        and len(td.get("modifications", [])) == 1
        and td["modifications"][0]["question_id"] == "q-002"
        and td["modifications"][0]["new_score"] == 8
    )

    print("=== 单元自检（modify 决策写回）===")
    print(f"  action        : {td.get('action')}")
    print(f"  modifications : {td.get('modifications')}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_mock_invalid_resume_fallback() -> bool:
    """
    场景 A4：interrupt 返回非 dict 时，兜底为 approve。

    对应 nodes.py 步骤④：
      if not isinstance(teacher_decision, dict):
          teacher_decision = {"action": "approve", "modifications": [], "teacher_id": ""}

    模拟异常场景：前端/接口传错 resume 载荷、或 Command(resume="...") 类型错误。
    兜底目的：避免节点8 apply_teacher_decision 因类型错误崩溃。
    """
    # ── A4-1. interrupt 返回非法字符串 ───────────────────────
    with _patch_interrupt("bad-payload"):
        result = await teacher_review_node(BASE_STATE)

    # ── A4-2. 断言兜底结构 ───────────────────────────────────
    td = result.get("teacher_decision", {})
    ok = (
        td.get("action") == "approve"
        and td.get("modifications") == []
        and td.get("teacher_id") == ""
    )

    print("=== 单元自检（非法 resume 兜底 approve）===")
    print(f"  teacher_decision: {td}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_graph_approve_flow() -> bool:
    """
    场景 B1：Graph + MemorySaver，interrupt 真暂停后 approve 恢复。

    与 mock 段区别：此处不 patch interrupt，走 LangGraph 真实 HitL 流程：
      第一次 ainvoke  → 图在 interrupt() 处冻结
      第二次 ainvoke(Command(resume=...))  → 从断点继续，节点执行完毕

    验证点：
      - 第一次 ainvoke 后图处于暂停（snapshot.next 或 snapshot.tasks 非空）
      - aget_state 可读 pre_review_summary / weak_points（State 已持久化）
      - 暂停时 teacher_decision 尚未写入（节点未执行完）
      - Command(resume=approve) 后 teacher_decision 与 decision 一致
    """
    graph = _build_review_graph()
    # thread_id 区分不同测试用例的 checkpointer 快照，避免互相污染
    config = {"configurable": {"thread_id": "test-n7-approve-001"}}

    # TODO ── B1-1. 第一次 invoke：图运行至 interrupt 并暂停 ───────
    paused = await graph.ainvoke(BASE_STATE, config=config)
    snapshot = await graph.aget_state(config)

    # ── B1-2. 断言暂停态：图未跑完，State 已保存 ─────────────
    paused_ok = bool(snapshot.next) or bool(snapshot.tasks)
    state_ok = (
        snapshot.values.get("submission_id") == SUBMISSION_ID
        and snapshot.values.get("pre_review_summary") == BASE_STATE["pre_review_summary"]
        and snapshot.values.get("weak_points") == BASE_STATE["weak_points"]
    )
    # 节点在 interrupt 处暂停，return 尚未执行，teacher_decision 应为 None
    not_resumed_yet = paused.get("teacher_decision") is None

    # TODO ── B1-3. 第二次 invoke：Command(resume=approve) 恢复 ────
    decision = {
        "action": "approve",
        "modifications": [],
        "teacher_id": "teacher-001",
    }
    final = await graph.ainvoke(Command(resume=decision), config=config)  # Command()恢复工作流
    td = final.get("teacher_decision", {})
    resume_ok = td == decision

    ok = paused_ok and state_ok and not_resumed_yet and resume_ok

    print("=== Graph 集成（interrupt 暂停 + approve 恢复）===")
    print(f"  paused next/tasks : next={snapshot.next} tasks={len(snapshot.tasks)}")
    print(f"  暂停时 teacher_decision: {paused.get('teacher_decision')}")
    print(f"  恢复后 teacher_decision: {td}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_graph_modify_flow() -> bool:
    """
    场景 B2：Graph 路径下 modify 恢复，modifications 写入 teacher_decision。

    与 B1 相同的两段式 invoke，仅 resume 载荷改为 modify。
    验证 Graph 层 Command(resume=...) 能正确穿透到节点返回值。
    """
    graph = _build_review_graph()
    config = {"configurable": {"thread_id": "test-n7-modify-001"}}

    # ── B2-1. 第一次 invoke：触发 interrupt 暂停 ─────────────
    await graph.ainvoke(BASE_STATE, config=config)

    # ── B2-2. 第二次 invoke：教师修改 q-002 分数 ───────────────
    # todo 模拟：1）前端教师进行复核的程序，2）后端接收教师确认的信息
    decision = {
        "action": "modify",
        "modifications": [
            {
                "question_id": "q-002",
                "new_score": 8,
                "comment": "重新审阅，核心逻辑正确，调高分数",
            }
        ],
        "teacher_id": "teacher-001",
    }
    final = await graph.ainvoke(Command(resume=decision), config=config)
    td = final.get("teacher_decision", {})

    # ── B2-3. 断言 modify 决策结构 ───────────────────────────
    mods = td.get("modifications") or []
    ok = (
        td.get("action") == "modify"
        and len(mods) == 1
        and mods[0].get("question_id") == "q-002"
        and mods[0].get("new_score") == 8
    )

    print("=== Graph 集成（modify 恢复）===")
    print(f"  teacher_decision: {td}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_graph_invalid_resume_fallback() -> bool:
    """
    场景 B3：Graph 路径下非法 resume 载荷，仍兜底 approve。

    与 A4 相同兜底逻辑，但走真实 Command(resume=...) 通道，
    确认 LangGraph resume 机制 + 节点兜底配合正常。
    """
    graph = _build_review_graph()
    config = {"configurable": {"thread_id": "test-n7-fallback-001"}}

    # ── B3-1. 暂停图 ─────────────────────────────────────────
    await graph.ainvoke(BASE_STATE, config=config)

    # ── B3-2. 传入非法 resume 载荷（非 dict）─────────────────
    final = await graph.ainvoke(Command(resume="not-a-dict"), config=config)
    td = final.get("teacher_decision", {})

    # ── B3-3. 断言兜底 approve ───────────────────────────────
    ok = (
        td.get("action") == "approve"
        and td.get("modifications") == []
        and td.get("teacher_id") == ""
    )

    print("=== Graph 集成（非法 resume 兜底）===")
    print(f"  teacher_decision: {td}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_with_mock() -> None:
    """
    汇总全部 mock 单元自检，不依赖 DB / checkpointer / API Key。

    当前 4 个 mock 场景；若后续增加「state 缺字段时用默认空值」等边界用例，
    在此列表追加即可。
    """
    checks = [
        await _self_check_mock_display_data(),
        await _self_check_mock_approve_return(),
        await _self_check_mock_modify_return(),
        await _self_check_mock_invalid_resume_fallback(),
    ]
    passed = sum(checks)
    print(f"=== mock 单元自检汇总: {passed}/{len(checks)} PASS ===\n")


async def main() -> None:
    """
    先 mock 自检，再跑 Graph interrupt/恢复集成。

    节点7 不访问 DB；Graph 段仅依赖 MemorySaver，可在任意环境独立运行。
    真实 API 链路中，等价操作为：
      POST submit → 图暂停 → GET /submissions/{id}/review → POST /confirm
    """

    # ── ⓪ mock 自检（不依赖 checkpointer）────────────────────
    # 即使 Graph 段因环境问题失败，mock 段也能单独证明节点7 组装与写回逻辑正确。
    await _self_check_with_mock()

    # ── ① Graph 集成：interrupt 暂停 + approve 恢复 ──────────
    # ── ② Graph 集成：modify 恢复 ────────────────────────────
    # ── ③ Graph 集成：非法 resume 兜底 ───────────────────────
    checks = [
        await _self_check_graph_approve_flow(), # 教师认可AI的结果
        await _self_check_graph_modify_flow(), # 教师不认可AI的结果，进行修改
        await _self_check_graph_invalid_resume_fallback(),
    ]
    passed = sum(checks)
    print(f"=== Graph 集成汇总: {passed}/{len(checks)} PASS ===\n")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    # （不要在已有事件循环里再 run，例如 Jupyter 里需改用 await main()）
    asyncio.run(main())
