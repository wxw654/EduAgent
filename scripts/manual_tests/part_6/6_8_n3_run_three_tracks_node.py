# scripts/manual_tests/part_6/6_8_n3_run_three_tracks_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点3 —— run_three_tracks_node
#
# 目的：
#   验证 run_three_tracks_node 能否按题型分轨、三轨并行批改：
#     第一轨 客观题 —— single_choice / multi_choice / judge → 规则引擎
#     第二轨 简答题 —— short_answer → Think + 结构化 LLM（需 API Key）
#     第三轨 代码题 —— code → LLM 质量评估（需 API Key）
#   任一轨异常不应拖垮其他轨（节点内部 gather(return_exceptions=True)）。
#
# 前置（必须先灌库，否则节点2 合并为 0 题，三轨无输入）：
#   python scripts/seed_standard_exam.py
#   （写入固定 exam_id=e0000001-... 的 5 道标准题 + 简答得分点）
#   配置 DEEPSEEK_API_KEY（简答/代码轨走 LLM；客观轨纯规则可不配）
#
# 依赖样例文件：
#   backend/agents/exam/student_answer.docx
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_8_n3_run_three_tracks_node.py
#
# 期望输出：
#   [parse_word] N 题
#   [load_questions_meta] N 题
#   === 客观题轨 / 简答题轨 / 代码题轨 ===
#     第X题 [题型] score/full_score [可选 conf / 需复核]
#   三轨合计产出 N 题结果
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包与 docx。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

from backend.agents.exam.nodes import (
    parse_word_node,
    load_questions_meta_node,
    run_three_tracks_node,
)

# 固定样例答卷路径（与 nodes 同目录下的测试用 Word）
DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

# 与 scripts/seed_standard_exam.py 中的 EXAM_ID 保持一致；
# 若未先执行 seed，DB 查不到题目，合并后会得到 0 题（不是节点 bug）。
EXAM_ID = "e0000001-0000-0000-0000-000000000001"


def _print_track(name: str, results: list) -> None:
    """打印单轨批改结果摘要（题号 / 题型 / 得分 / 置信度 / 复核标记 / 反馈）。"""
    print(f"=== {name} ({len(results)} 题) ===")
    for r in results:
        # needs_review=True 时后续 HitL 节点会优先展示给人工
        review = " [需复核]" if r.get("needs_review") else ""
        conf = r.get("confidence")
        # 客观轨可能无 confidence；LLM 轨通常有 0~1 浮点
        conf_s = f" conf={conf:.2f}" if isinstance(conf, (int, float)) else ""
        print(
            f"  第{r.get('question_no')}题 "
            f"[{r.get('question_type')}] "
            f"{r.get('score')}/{r.get('full_score')}"
            f"{conf_s}{review}"
        )
        # 反馈可能很长，截断便于终端阅读
        fb = r.get("ai_feedback") or ""
        if fb:
            print(f"    feedback: {fb[:120]}")
        # 客观题常有明确对错；简答/代码多为部分分，is_correct 可能为 None
        if r.get("is_correct") is not None:
            print(f"    is_correct: {r['is_correct']}")
    print()


async def main() -> None:
    """串联节点1→2→3，打印三轨各自的批改产出。"""

    # ── ① 调用 parse_word_node（节点1）──────────────────────────
    # 真实 Graph 里 State 至少含 word_file_path；这里用 dict 模拟最小输入。
    # 输出 parsed_questions：题号 / 题头 / 学员作答（代码题带 is_code）。
    parse_result = await parse_word_node({"word_file_path": str(DOCX)})
    parsed = parse_result["parsed_questions"]
    print(f"[parse_word] {len(parsed)} 题\n")

    # ── ② 调用 load_questions_meta_node（节点2）────────────────
    # 按 exam_id 从 DB 取标准卷元数据，与 Word 作答按题号合并。
    # 合并后才有 question_type / full_score / correct_answer / scoring_points，
    # 三轨分轨依赖这些字段；缺 seed 时 questions 为空，下面三轨无产出。
    meta = await load_questions_meta_node({
        "exam_id": EXAM_ID,
        "parsed_questions": parsed,
    })
    questions = meta["parsed_questions"]
    print(f"[load_questions_meta] {len(questions)} 题\n")

    # ── ③ 调用 run_three_tracks_node（节点3）───────────────────
    # 输入：节点2 合并后的 parsed_questions。
    # 节点内部会：
    #   a) 按 question_type 拆成客观 / 简答 / 代码三份列表
    #   b) asyncio.gather 并行跑三轨（单轨失败 → 该轨结果 []）
    #   c) 返回 objective_results / subjective_results / code_results
    # 每条 result 通常含：question_no / question_type / score / full_score /
    #   confidence / needs_review / ai_feedback / is_correct（客观题）等。
    result = await run_three_tracks_node({"parsed_questions": questions})

    # ── ④ 分轨打印 + 合计 ─────────────────────────────────────
    _print_track("客观题轨", result["objective_results"])
    _print_track("简答题轨", result["subjective_results"])
    _print_track("代码题轨", result["code_results"])

    total = (
        len(result["objective_results"])
        + len(result["subjective_results"])
        + len(result["code_results"])
    )
    # 正常 seed 样例下合计应等于合并后题数；某轨失败时该轨为 0，合计会偏少
    print(f"三轨合计产出 {total} 题结果")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    asyncio.run(main())
