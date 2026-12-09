# scripts/manual_tests/part_6/6_9_n5_analyze_weak_points_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点5 —— analyze_weak_points_node
#
# 目的：
#   验证 analyze_weak_points_node 能否：
#     1) 筛失分题（score < full_score）；全对则返回表扬文案
#     2) 双路径：有 knowledge_tag → 规则聚合（零 LLM）
#     3) 无标签失分题 → LLM 推断知识点（mock 或真实 API）
#     4) 合并两路：规则优先；LLM 补新标签或覆盖 suggestion
#     5) 按 wrong_count 降序；total_count 取整卷该标签题目数
#
# 本脚本分两段：
#   A. mock 单元自检 —— 不依赖 DB / API Key，验节点5纯逻辑
#      （全对表扬、规则聚合、total_count、排序、LLM 合并/失败兜底）
#   B. 真实链路 1→2→3→4→5 —— 用样例 Word + 标准卷 seed，看端到端薄弱点
#
# 前置（仅真实链路需要；mock 自检可跳过）：
#   python scripts/seed_standard_exam.py
#   配置 DEEPSEEK_API_KEY（仅当存在无标签失分题且走 LLM 时需要）
#
# 依赖样例文件：
#   backend/agents/exam/student_answer.docx
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_9_n5_analyze_weak_points_node.py
#
# 期望输出：
#   === 单元自检（全对表扬）=== … PASS
#   === 单元自检（有标签规则聚合）=== … PASS
#   === 单元自检（total_count 整卷计数）=== … PASS
#   === 单元自检（双路径合并 + mock LLM）=== … PASS
#   === 单元自检（LLM 失败兜底）=== … PASS
#   [parse_word] … → [analyze_weak_points] weak_points / summary
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包与 docx。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点1~5 均从 nodes 导入；本脚本重点验节点5，前四节点只负责灌入真实 pre_review_summary
import backend.agents.exam.nodes as exam_nodes  # 用于 monkey-patch get_structured_llm
from backend.agents.exam.nodes import (
    parse_word_node,           # 节点1：解析学员答卷 Word → parsed_questions
    load_questions_meta_node,  # 节点2：DB 元数据与 Word 作答按题号合并
    run_three_tracks_node,     # 节点3：按题型分轨并行批改 → 三路 results
    aggregate_results_node,    # 节点4：合并三轨 → pre_review_summary
    analyze_weak_points_node,  # 节点5：薄弱点分析（本脚本目标）
)
# WeakPoint / WeakPointsReport：LLM 结构化输出 schema，mock 时构造假报告
from backend.agents.exam.state import WeakPoint, WeakPointsReport

# 固定样例答卷路径（与 nodes 同目录下的测试用 Word）
DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

# 与 scripts/seed_standard_exam.py 中的 EXAM_ID 保持一致；
# 若未先执行 seed，DB 查不到题目，合并后会得到 0 题（不是节点 bug）。
EXAM_ID = "e0000001-0000-0000-0000-000000000001"

# 提交记录 ID：节点5 日志与 State 需要；mock 自检时仅作占位
SUBMISSION_ID = "s0000001-0000-0000-0000-000000000001"


class FakeStructuredLLM:
    """
    模拟 get_structured_llm 返回的结构化 LLM 实例。

    真实链路中 get_structured_llm("exam_subjective", WeakPointsReport) 会
    返回能 ainvoke → WeakPointsReport 的 LangChain 封装；单元自检用本类替代，
    避免调用真实 API，同时可控地模拟成功 / 失败两种路径。
    """

    def __init__(self, report: WeakPointsReport | None = None, *, fail: bool = False):
        # report：ainvoke 成功时返回的 WeakPointsReport（含 weak_points + overall_summary）
        self.report = report
        # fail=True 时 ainvoke 抛异常，用于验节点内 LLM 失败兜底逻辑
        self.fail = fail

    async def ainvoke(self, messages):
        """与 LangChain structured LLM 接口一致；messages 在 mock 中不解析。"""
        if self.fail:
            raise RuntimeError("模拟 LLM 失败")
        return self.report


@contextmanager
def _patch_structured_llm(fake: FakeStructuredLLM):
    """
    临时替换 nodes.get_structured_llm，退出时还原。

    为何 patch 模块级函数而非节点入参：
      analyze_weak_points_node 内部直接调用 get_structured_llm，
      测试只能通过替换 exam_nodes 上的引用注入假 LLM。
    """
    orig = exam_nodes.get_structured_llm
    try:
        exam_nodes.get_structured_llm = lambda *a, **k: fake
        yield
    finally:
        exam_nodes.get_structured_llm = orig


def _base_state(by_question: list[dict]) -> dict:
    """
    构造节点5最小输入 State。

    节点5 实际只消费：
      - submission_id（日志用）
      - pre_review_summary.by_question（逐题批改结果，含 score / full_score / knowledge_tag 等）
    其余 Graph State 字段（exam_id、三轨 results 等）本节点不读。
    """
    return {
        "submission_id": SUBMISSION_ID,
        "pre_review_summary": {"by_question": by_question},
    }


def _print_weak_points(result: dict, title: str = "薄弱点分析 weak_points") -> None:
    """
    打印节点5 写出的 weak_points 列表与整体 weak_points_summary。

    result 字段含义（与 analyze_weak_points_node 写出一致）：
      weak_points         — 按 wrong_count 降序的薄弱点列表
      weak_points_summary — 整体文字总结（全对表扬 / LLM overall_summary / 失败兜底）
    每条 weak_point：
      tag          — 知识点标签（来自 DB knowledge_tag 或 LLM 推断）
      wrong_count  — 该标签下失分题数量
      total_count  — 整卷该标签题目总数（含答对题，用于算错题占比）
      question_nos — 失分题题号列表
      suggestion   — 复习建议（规则默认文案或 LLM 覆盖）
    """
    print(f"=== {title} ===")
    print(f"  weak_points_summary: {result.get('weak_points_summary', '')}")
    wps = result.get("weak_points") or []
    print(f"  weak_points ({len(wps)} 个，应按 wrong_count 降序):")
    for wp in wps:
        nos = wp.get("question_nos") or []
        print(
            f"    [{wp.get('tag')}] "
            f"错{wp.get('wrong_count')}/{wp.get('total_count')}题 "
            f"题号={nos}"
        )
        # suggestion 可能较长，打印时截断 80 字便于终端阅读
        sug = (wp.get("suggestion") or "")[:80]
        if sug:
            print(f"      suggestion: {sug}")
    print()


async def _self_check_all_correct() -> bool:
    """
    场景 A1：全卷答对 → 空 weak_points + 固定表扬文案。

    节点逻辑：wrong_questions 为空时直接 return，不调 LLM。
    期望 weak_points_summary == "本次试卷全部答对，表现优秀！"
    """
    by_question = [
        {"question_no": 1, "score": 5, "full_score": 5, "knowledge_tag": "Java基础"},
        {"question_no": 2, "score": 6, "full_score": 6, "knowledge_tag": "Java集合"},
    ]
    result = await analyze_weak_points_node(_base_state(by_question))
    ok = (
        result["weak_points"] == []
        and result["weak_points_summary"] == "本次试卷全部答对，表现优秀！"
    )
    print("=== 单元自检（全对表扬）===")
    print(f"  weak_points={len(result['weak_points'])}  summary={result['weak_points_summary']!r}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_tagged_aggregation() -> bool:
    """
    场景 A2：仅有标签失分题 → 纯规则聚合，不调 LLM。

    构造 4 题：
      第1、3题 Java基础 失分 → 同标签聚合 wrong_count=2，题号 [1,3]
      第2题 Java集合 满分 → 不计入失分
      第4题 Spring IOC 部分失分 → wrong_count=1
    验证点：
      - 仅 2 个薄弱点（Java基础、Spring IOC）
      - wrong_count 降序：Java基础(2) 排在 Spring IOC(1) 前
      - question_nos、total_count、默认 suggestion 含标签名
    """
    by_question = [
        {"question_no": 1, "score": 0, "full_score": 5,
         "knowledge_tag": "Java基础", "question_type": "single_choice"},
        {"question_no": 2, "score": 6, "full_score": 6,
         "knowledge_tag": "Java集合", "question_type": "multi_choice"},  # 满分，非失分
        {"question_no": 3, "score": 0, "full_score": 4,
         "knowledge_tag": "Java基础", "question_type": "judge"},
        {"question_no": 4, "score": 3, "full_score": 10,
         "knowledge_tag": "Spring IOC", "question_type": "short_answer"},
    ]
    result = await analyze_weak_points_node(_base_state(by_question))
    wps = result["weak_points"]

    java_wp = next((w for w in wps if w["tag"] == "Java基础"), None)
    spring_wp = next((w for w in wps if w["tag"] == "Spring IOC"), None)

    ok = (
        len(wps) == 2
        and wps[0]["tag"] == "Java基础"  # wrong_count=2 排前
        and wps[1]["tag"] == "Spring IOC"
        and java_wp
        and java_wp["wrong_count"] == 2
        and sorted(java_wp["question_nos"]) == [1, 3]
        and java_wp["total_count"] == 2
        and "Java基础" in java_wp["suggestion"]
        and spring_wp
        and spring_wp["wrong_count"] == 1
        and spring_wp["question_nos"] == [4]
    )

    print("=== 单元自检（有标签规则聚合）===")
    for wp in wps:
        print(
            f"  {wp['tag']}: wrong={wp['wrong_count']}/{wp['total_count']} "
            f"nos={wp['question_nos']}"
        )
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_total_count_full_paper() -> bool:
    """
    场景 A3：total_count 应统计整卷该标签题目数，不只是失分题。

    构造 2 题同标签 Java基础：
      第1题失分（0/5）→ 计入 wrong_count
      第3题答对（4/4）→ 不计 wrong_count，但计入 total_count
    期望：wrong_count=1, total_count=2（整卷该标签共 2 题）
    """
    by_question = [
        {"question_no": 1, "score": 0, "full_score": 5, "knowledge_tag": "Java基础"},
        {"question_no": 3, "score": 4, "full_score": 4, "knowledge_tag": "Java基础"},  # 答对
    ]
    result = await analyze_weak_points_node(_base_state(by_question))
    java_wp = result["weak_points"][0]
    ok = java_wp["wrong_count"] == 1 and java_wp["total_count"] == 2

    print("=== 单元自检（total_count 整卷计数）===")
    print(f"  Java基础: wrong={java_wp['wrong_count']} total={java_wp['total_count']} (期望 1/2)")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_dual_path_merge() -> bool:
    """
    场景 A4：有标签 + 无标签失分题并存 → mock LLM 验双路径合并。

    失分题分布：
      第1、3题 有标签 Java基础 → 规则路径聚合
      第5题 无标签代码题 → 触发 LLM 路径（此处用 FakeStructuredLLM 替代）

    mock LLM 返回两条薄弱点：
      Java基础：故意填 wrong_count=99 等错误值 → 规则优先，最终结果应以规则为准
      算法-递归：新标签 → LLM 补充进 final_weak_points

    合并规则（见 nodes.py ⑤）：
      - 标签已存在于 tagged_weak：保留规则的 wrong_count / question_nos / total_count，
        但 LLM 的 suggestion 可覆盖默认「建议重点复习…」
      - 标签不存在：整条 LLM weak_point 追加
      - 最终按 wrong_count 降序
    """
    by_question = [
        {"question_no": 1, "score": 0, "full_score": 5,
         "knowledge_tag": "Java基础", "question_type": "single_choice"},
        {"question_no": 3, "score": 0, "full_score": 4,
         "knowledge_tag": "Java基础", "question_type": "judge"},
        {"question_no": 5, "score": 2, "full_score": 10,
         "knowledge_tag": "", "question_type": "code",
         "content": "斐波那契递归实现", "ai_feedback": "边界条件处理有误"},
    ]
    mock_report = WeakPointsReport(
        weak_points=[
            WeakPoint(
                tag="Java基础",
                wrong_count=99,  # 规则优先，此值不应出现在最终结果
                total_count=99,
                question_nos=[99],
                suggestion="请重点复习 final 与基本类型默认值。",
            ),
            WeakPoint(
                tag="算法-递归",
                wrong_count=1,
                total_count=1,
                question_nos=[5],
                suggestion="建议练习递归边界与记忆化。",
            ),
        ],
        overall_summary="整体表现尚可，需加强基础与递归。",
    )

    with _patch_structured_llm(FakeStructuredLLM(mock_report)):
        result = await analyze_weak_points_node(_base_state(by_question))

    wps = result["weak_points"]
    java_wp = next(w for w in wps if w["tag"] == "Java基础")
    algo_wp = next(w for w in wps if w["tag"] == "算法-递归")

    ok = (
        len(wps) == 2
        and wps[0]["tag"] == "Java基础"  # wrong_count=2 应排在 算法-递归(1) 前
        and wps[1]["tag"] == "算法-递归"
        and java_wp["wrong_count"] == 2
        and sorted(java_wp["question_nos"]) == [1, 3]
        and java_wp["suggestion"] == "请重点复习 final 与基本类型默认值。"
        and algo_wp["wrong_count"] == 1
        and algo_wp["question_nos"] == [5]
        and "整体表现尚可" in result["weak_points_summary"]
    )

    print("=== 单元自检（双路径合并 + mock LLM）===")
    print(f"  Java基础 suggestion: {java_wp['suggestion'][:50]}")
    print(f"  算法-递归 nos={algo_wp['question_nos']}")
    print(f"  summary: {result['weak_points_summary'][:60]}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_llm_failure_fallback() -> bool:
    """
    场景 A5：无标签失分题且 LLM 调用失败 → 兜底 summary，不抛异常。

    节点内 except 分支会写：
      weak_points = []（规则路径也无有标签失分题）
      weak_points_summary 含「薄弱点推断失败」提示教师人工判断
  """
    by_question = [
        {"question_no": 5, "score": 0, "full_score": 10,
         "knowledge_tag": "", "question_type": "code",
         "content": "代码题", "ai_feedback": "未通过"},
    ]
    with _patch_structured_llm(FakeStructuredLLM(fail=True)):
        result = await analyze_weak_points_node(_base_state(by_question))

    ok = (
        result["weak_points"] == []
        and "薄弱点推断失败" in result["weak_points_summary"]
    )

    print("=== 单元自检（LLM 失败兜底）===")
    print(f"  summary: {result['weak_points_summary']}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")
    return ok


async def _self_check_with_mock() -> None:
    """
    汇总全部 mock 单元自检，不依赖 DB / API Key。

    五个场景覆盖节点5 主分支：
      全对 / 纯规则 / total_count / 双路径合并 / LLM 失败兜底
    """
    checks = [
        await _self_check_all_correct(),
        await _self_check_tagged_aggregation(),
        await _self_check_total_count_full_paper(),
        await _self_check_dual_path_merge(),
        await _self_check_llm_failure_fallback(),
    ]
    passed = sum(checks)
    print(f"=== mock 单元自检汇总: {passed}/{len(checks)} PASS ===\n")


async def main() -> None:
    """
    先做 mock 自检，再串联节点1→2→3→4→5，打印真实薄弱点分析结果。

    真实链路用途：
      确认节点5 能吃下节点4 产出的 pre_review_summary.by_question，
      且 weak_points 排序、total_count 与整卷标签分布一致。
    """

    # ── ⓪ mock 自检（不依赖 DB / API Key）────────────────────
    # 即使后面 seed / LLM 失败，这一步也能单独证明节点5 核心逻辑正确。
    await _self_check_with_mock()

    # ── ① 调用 parse_word_node（节点1）──────────────────────────
    # 真实 Graph 里 State 至少含 word_file_path；这里用 dict 模拟最小输入。
    # 输出 parsed_questions：题号 / 题头 / 学员作答（代码题带 is_code）。
    parse_result = await parse_word_node({"word_file_path": str(DOCX)})
    parsed = parse_result["parsed_questions"]
    print(f"[parse_word] {len(parsed)} 题\n")

    # ── ② 调用 load_questions_meta_node（节点2）────────────────
    # 按 exam_id 从 DB 取标准卷元数据，与 Word 作答按题号合并。
    # 合并后才有 knowledge_tag（薄弱点规则路径依赖）、full_score 等字段。
    meta = await load_questions_meta_node({
        "exam_id": EXAM_ID,
        "parsed_questions": parsed,
    })
    questions = meta["parsed_questions"]
    print(f"[load_questions_meta] {len(questions)} 题\n")

    # ── ③ 调用 run_three_tracks_node（节点3）───────────────────
    # 三轨并行批改，产出 objective_results / subjective_results / code_results。
    # 每条 result 含 score / full_score / ai_feedback 等，供节点4 汇总。
    tracks = await run_three_tracks_node({"parsed_questions": questions})

    # ── ④ 调用 aggregate_results_node（节点4）──────────────────
    # 合并三轨 → pre_review_summary.by_question（按题号升序）。
    # 节点5 的输入即此 summary；尤其需要每题的 score、full_score、knowledge_tag。
    agg = await aggregate_results_node({
        "objective_results": tracks["objective_results"],
        "subjective_results": tracks["subjective_results"],
        "code_results": tracks["code_results"],
    })
    summary = agg["pre_review_summary"]
    by_q = summary.get("by_question") or []

    # 统计失分题及有/无标签分布，便于判断节点5 会走哪条路径
    wrong = [r for r in by_q if r.get("score", 0) < r.get("full_score", 1)]
    tagged_wrong = [r for r in wrong if r.get("knowledge_tag")]
    untagged_wrong = [r for r in wrong if not r.get("knowledge_tag")]
    print(
        f"[aggregate_results] 共{len(by_q)}题 失分{len(wrong)}题 "
        f"(有标签{len(tagged_wrong)} / 无标签{len(untagged_wrong)})\n"
    )

    # ── ⑤ 调用 analyze_weak_points_node（节点5）──────────────
    # 输入：节点4 写出的 pre_review_summary（完整 summary，不只 by_question）
    # 节点内部核心步骤（见 nodes.py analyze_weak_points_node）：
    #   ① 筛失分题 score < full_score；无失分 → 表扬文案
    #   ② 拆双路径：tagged（有 knowledge_tag）/ untagged（无标签）
    #   ③ 路径1 规则：按标签聚合 wrong_count、question_nos；total_count 扫整卷
    #   ④ 路径2 LLM：仅 untagged 失分题；附已有标签 hint 防重复推断
    #   ⑤ 合并：规则优先；LLM 覆盖 suggestion 或补新标签；wrong_count 降序
    # 有 untagged_wrong 时需 DEEPSEEK_API_KEY；否则仅规则路径，零 LLM 调用。
    weak_result = await analyze_weak_points_node({
        "submission_id": SUBMISSION_ID,
        "pre_review_summary": summary,
    })
    _print_weak_points(weak_result)

    # ── ⑥ 端到端一致性抽查 ───────────────────────────────────
    # 不硬编码期望薄弱点内容（依赖真实作答与 LLM），只验结构性约束：
    #   - 全对时：空列表 + 固定表扬
    #   - 有失分时：weak_points 按 wrong_count 降序
    #   - 每条 total_count 等于整卷同标签题目数
    wps = weak_result.get("weak_points") or []
    if not wrong:
        e2e_ok = (
            wps == []
            and weak_result.get("weak_points_summary") == "本次试卷全部答对，表现优秀！"
        )
        print(f"全对表扬检查: {'PASS' if e2e_ok else 'FAIL'}")
    else:
        counts = [wp.get("wrong_count", 0) for wp in wps]
        sorted_ok = counts == sorted(counts, reverse=True)
        print(f"wrong_count 降序检查: {'PASS' if sorted_ok else 'FAIL'}  counts={counts}")
        for wp in wps:
            tag = wp.get("tag")
            tc = wp.get("total_count", 0)
            # 在整卷 by_question 中手工数同标签题数，与节点输出的 total_count 对比
            actual = sum(
                1 for r in by_q
                if (r.get("knowledge_tag") or "").strip() == tag
            )
            tc_ok = tc == actual
            print(
                f"  total_count [{tag}]: {tc} (整卷计数={actual}) "
                f"{'PASS' if tc_ok else 'FAIL'}"
            )


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    # （不要在已有事件循环里再 run，例如 Jupyter 里需改用 await main()）
    asyncio.run(main())
