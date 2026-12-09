# scripts/manual_tests/part_6/6_9_n4_aggregate_results_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点4 —— aggregate_results_node
#
# 目的：
#   验证 aggregate_results_node 能否：
#     1) 合并三轨结果（objective + subjective + code）
#     2) 按题号排序，保证展示顺序与试卷一致
#     3) 计算汇总指标：总分 / 满分 / 得分率 / 需复核题数
#     4) 写出 pre_review_summary（供后续 HitL 展示）
#
# 本脚本分两段：
#   A. mock 单元自检 —— 不依赖 DB / API Key，专门验节点4纯逻辑
#      （乱序合并排序、汇总算术、空三轨防除零）
#   B. 真实链路 1→2→3→4 —— 用样例 Word + 标准卷 seed，看端到端汇总
#
# 前置（仅真实链路需要；mock 自检可跳过）：
#   python scripts/seed_standard_exam.py
#   （写入固定 exam_id=e0000001-... 的 5 道标准题 + 简答得分点）
#   配置 DEEPSEEK_API_KEY（简答/代码轨走 LLM；客观轨纯规则可不配）
#
# 依赖样例文件：
#   backend/agents/exam/student_answer.docx
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_9_n4_aggregate_results_node.py
#
# 期望输出：
#   === 单元自检（mock 乱序三轨）=== … PASS
#   === 单元自检（空三轨防除零）=== … PASS
#   [parse_word] N 题
#   [load_questions_meta] N 题
#   [run_three_tracks] 客观/简答/代码 各 N 题
#   === 预批改汇总 pre_review_summary ===
#     total_score / full_score / score_rate / needs_review_count
#     按题号列出 by_question
#   题号升序检查: PASS
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包与 docx。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

# 节点1~4 均从 nodes 导入；本脚本重点验节点4，前三节点只负责灌入真实三轨结果
from backend.agents.exam.nodes import (
    parse_word_node,          # 节点1：解析学员答卷 Word → parsed_questions
    load_questions_meta_node, # 节点2：DB 元数据与 Word 作答按题号合并
    run_three_tracks_node,    # 节点3：按题型分轨并行批改 → 三路 results
    aggregate_results_node,   # 节点4：合并三轨 → pre_review_summary（本脚本目标）
)

# 固定样例答卷路径（与 nodes 同目录下的测试用 Word）
DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

# 与 scripts/seed_standard_exam.py 中的 EXAM_ID 保持一致；
# 若未先执行 seed，DB 查不到题目，合并后会得到 0 题（不是节点 bug）。
EXAM_ID = "e0000001-0000-0000-0000-000000000001"


def _print_summary(summary: dict, title: str = "预批改汇总 pre_review_summary") -> None:
    """
    打印 pre_review_summary 的汇总指标与按题明细。

    summary 字段含义（与 aggregate_results_node 写出一致）：
      total_score        — 各题 score 之和（实得分）
      full_score         — 各题 full_score 之和（卷面满分）
      score_rate         — total_score / full_score，保留 4 位小数；满分 0 时为 0.0
      needs_review_count — needs_review=True 的题目数（后续 HitL 优先展示）
      by_question        — 合并后按题号升序的逐题结果列表
    """
    print(f"=== {title} ===")
    # 四个汇总指标：一眼核对算术是否合理（如 score ≤ full、rate ∈ [0,1]）
    print(f"  total_score       : {summary.get('total_score')}")
    print(f"  full_score        : {summary.get('full_score')}")
    print(f"  score_rate        : {summary.get('score_rate')}")
    print(f"  needs_review_count: {summary.get('needs_review_count')}")
    print()

    # by_question：节点4 已按 question_no 排序；打印时应看到 1、2、3… 递增
    by_q = summary.get("by_question") or []
    print(f"  by_question ({len(by_q)} 题，应按题号升序):")
    for r in by_q:
        # needs_review=True 时后续人工复核节点会优先展示
        review = " [需复核]" if r.get("needs_review") else ""
        print(
            f"    第{r.get('question_no')}题 "
            f"[{r.get('question_type', '?')}] "
            f"{r.get('score')}/{r.get('full_score')}"
            f"{review}"
        )
    print()


async def _self_check_with_mock() -> None:
    """
    用不依赖 DB/LLM 的乱序 mock 三轨结果，自检节点4核心逻辑：
      - 合并三轨列表（objective + subjective + code）
      - 按 question_no 升序排序（输入故意打乱，输出必须有序）
      - 总分 / 满分 / 得分率 / 需复核题数算术正确
      - 空 State 时防除零（full_score=0 → score_rate=0.0）

    为何单独做 mock：
      真实链路还依赖 seed + API Key；节点4 本身是纯汇总，应能脱离上游单独验。
    """
    # ── A1. 构造乱序三轨 ─────────────────────────────────────
    # 故意打乱题号：客观轨先给第3题再给第1题；简答第5；代码第2。
    # 节点合并顺序是 objective→subjective→code，若不排序会得到 [3,1,5,2]；
    # 正确实现排序后必须是 [1, 2, 3, 5]。
    objective = [
        {"question_no": 3, "question_type": "judge",
         "score": 2, "full_score": 2, "needs_review": False},   # 判断题满分
        {"question_no": 1, "question_type": "single_choice",
         "score": 0, "full_score": 2, "needs_review": False},   # 单选错题
    ]
    subjective = [
        {"question_no": 5, "question_type": "short_answer",
         "score": 6, "full_score": 10, "needs_review": True},   # 简答部分分 + 需复核
    ]
    code = [
        {"question_no": 2, "question_type": "code",
         "score": 8, "full_score": 10, "needs_review": False},  # 代码题大部分分
    ]

    # ── A2. 调用节点4（仅喂三轨字段，模拟节点3的输出）────────
    # 真实 Graph 里 State 还会有 exam_id / submission_id 等；
    # 节点4 只用 state.get("xxx_results", [])，缺字段时默认 []，此处最小输入即可。
    result = await aggregate_results_node({
        "objective_results": objective,
        "subjective_results": subjective,
        "code_results": code,
    })
    # 节点返回 {"pre_review_summary": {...}}，不是直接返回 summary 本体
    summary = result["pre_review_summary"]

    # ── A3. 断言排序 + 算术 ──────────────────────────────────
    # 从 by_question 抽出题号序列，用于核对升序
    nos = [r["question_no"] for r in summary["by_question"]]
    # 手工验算：
    #   得分：第1题0 + 第2题8 + 第3题2 + 第5题6 = 16
    #   满分：2 + 10 + 2 + 10 = 24
    #   得分率：round(16/24, 4) = 0.6667（与节点内 round 一致）
    #   需复核：仅第5题 needs_review=True → 1
    expected = {
        "nos": [1, 2, 3, 5],
        "total_score": 16,
        "full_score": 24,
        "score_rate": round(16 / 24, 4),
        "needs_review_count": 1,
    }
    # 五项全部相等才算 PASS；任一失败打印 FAIL，便于定位是排序还是算术问题
    ok = (
        nos == expected["nos"]
        and summary["total_score"] == expected["total_score"]
        and summary["full_score"] == expected["full_score"]
        and summary["score_rate"] == expected["score_rate"]
        and summary["needs_review_count"] == expected["needs_review_count"]
    )

    print("=== 单元自检（mock 乱序三轨）===")
    print(f"  题号顺序 : {nos}  (期望 {expected['nos']})")
    print(
        f"  汇总     : score={summary['total_score']}/{summary['full_score']}"
        f" rate={summary['score_rate']}"
        f" review={summary['needs_review_count']}"
    )
    print(f"  期望     : score={expected['total_score']}/{expected['full_score']}"
          f" rate={expected['score_rate']}"
          f" review={expected['needs_review_count']}")
    print(f"  结果     : {'PASS' if ok else 'FAIL'}\n")

    # ── A4. 空三轨防除零 ─────────────────────────────────────
    # 传入空 dict：三轨都走 .get(..., []) → 合并结果 []。
    # 此时 full_score=0，若直接 total/full 会 ZeroDivisionError；
    # 节点内用 `if full_score > 0 else 0.0` 兜底，score_rate 必须是 0.0。
    empty = await aggregate_results_node({})
    empty_ok = (
        empty["pre_review_summary"]["total_score"] == 0
        and empty["pre_review_summary"]["full_score"] == 0
        and empty["pre_review_summary"]["score_rate"] == 0.0
        and empty["pre_review_summary"]["by_question"] == []
    )
    print("=== 单元自检（空三轨防除零）===")
    print(f"  score_rate={empty['pre_review_summary']['score_rate']}  (期望 0.0)")
    print(f"  结果     : {'PASS' if empty_ok else 'FAIL'}\n")


async def main() -> None:
    """
    先做 mock 自检，再串联节点1→2→3→4，打印真实预批改汇总。

    真实链路用途：
      确认节点4 能吃下节点3 的真实结构（字段名 / 嵌套），
      且 by_question 题号顺序与试卷一致，供后续 HitL / 薄弱点节点使用。
    """

    # ── ⓪ mock 自检（不依赖 DB / API Key）────────────────────
    # 即使后面 seed / LLM 失败，这一步也能单独证明节点4 算术与排序正确。
    await _self_check_with_mock()

    # todo ── ① 调用 parse_word_node（节点1）──────────────────────────
    # 真实 Graph 里 State 至少含 word_file_path；这里用 dict 模拟最小输入。
    # 输出 parsed_questions：题号 / 题头 / 学员作答（代码题带 is_code）。
    # 解析失败时节点降级返回 []，不抛异常，因此下面 len 可能为 0。
    parse_result = await parse_word_node({"word_file_path": str(DOCX)})
    parsed = parse_result["parsed_questions"]
    print(f"[parse_word] {len(parsed)} 题\n")

    # todo ── ② 调用 load_questions_meta_node（节点2）────────────────
    # 按 exam_id 从 DB 取标准卷元数据，与 Word 作答按题号合并。
    # 合并后才有 question_type / full_score / correct_answer / scoring_points，
    # 三轨分轨依赖这些字段；缺 seed 时 questions 为空，下面三轨无产出。
    meta = await load_questions_meta_node({
        "exam_id": EXAM_ID,
        "parsed_questions": parsed,
    })
    questions = meta["parsed_questions"]
    print(f"[load_questions_meta] {len(questions)} 题\n")

    # todo ── ③ 调用 run_three_tracks_node（节点3）───────────────────
    # 输入：节点2 合并后的 parsed_questions。
    # 节点内部会：
    #   a) 按 question_type 拆成客观 / 简答 / 代码三份列表
    #   b) asyncio.gather 并行跑三轨（单轨失败 → 该轨结果 []）
    #   c) 返回 objective_results / subjective_results / code_results
    # 每条 result 通常含：question_no / question_type / score / full_score /
    #   confidence / needs_review / ai_feedback / is_correct（客观题）等。
    # 注意：三轨列表各自内部未必按全局题号排好，所以才需要节点4 统一排序。
    tracks = await run_three_tracks_node({"parsed_questions": questions})
    obj = tracks["objective_results"]   # 客观：单选 / 多选 / 判断
    sub = tracks["subjective_results"]  # 简答：short_answer
    code = tracks["code_results"]       # 代码：code
    print(
        f"[run_three_tracks] 客观={len(obj)} 简答={len(sub)} 代码={len(code)}"
        f" 合计={len(obj) + len(sub) + len(code)}\n"
    )

    # todo ── ④ 调用 aggregate_results_node（节点4）──────────────────
    # 输入：三轨各自的 results 列表（与节点3 输出字段名一一对应）。
    # 节点内部核心步骤（见 nodes.py aggregate_results_node）：
    #   ① 合并：objective + subjective + code → all_results
    #   ② 排序：key=question_no，保证与试卷展示顺序一致
    #   ③ 汇总：sum(score) / sum(full_score) / score_rate / needs_review_count
    #   ④ 写出：pre_review_summary = {..., by_question: all_results}
    # by_question 会继续被节点5（薄弱点分析）等消费。
    agg = await aggregate_results_node({
        "objective_results": obj,
        "subjective_results": sub,
        "code_results": code,
    })
    summary = agg["pre_review_summary"]
    _print_summary(summary)

    # ── ⑤ 端到端一致性抽查 ───────────────────────────────────
    # 只做「题号是否升序」检查：不硬编码期望分数（真实批改分依赖 LLM/作答）。
    # 若 FAIL，说明节点4 未排序，或上游某条 result 缺少 question_no。
    nos = [r.get("question_no", 0) for r in summary.get("by_question", [])]
    sorted_ok = nos == sorted(nos)
    print(f"题号升序检查: {'PASS' if sorted_ok else 'FAIL'}  nos={nos}")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    # （不要在已有事件循环里再 run，例如 Jupyter 里需改用 await main()）
    asyncio.run(main())
