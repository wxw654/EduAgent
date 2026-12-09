# scripts/manual_tests/part_6/6_4_n2_load_questions_meta_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点2 —— load_questions_meta_node
#
# 目的：
#   验证 load_questions_meta_node 能否：
#     1) 按 exam_id 从 DB 加载标准卷题目元数据（题型/满分/标准答案/得分点等）
#     2) 与节点1（parse_word）解析出的学员答案按题号合并
#   合并原则：以 DB 题目列表为主键；Word 缺题时 student_answer 为空串。
#
# 前置（必须先灌库，否则合并结果为 0 题）：
#   python scripts/seed_standard_exam.py
#   （写入固定 exam_id=e0000001-... 的 5 道标准题 + 简答得分点）
#
# 依赖样例文件：
#   backend/agents/exam/student_answer.docx
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_4_n2_load_questions_meta_node.py
#
# 期望输出：
#   [parse_word] 解析出 5 题
#   [load_questions_meta] 合并后共 5 题
#   第X题 [题型] 满分N
#     knowledge_tag / content / student_answer / correct_answer
#     （简答题还会打印 scoring_points）
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 backend 包与 docx。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

from backend.agents.exam.nodes import parse_word_node, load_questions_meta_node

# 固定样例答卷路径（与 nodes 同目录下的测试用 Word）
DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

# 与 scripts/seed_standard_exam.py 中的 EXAM_ID 保持一致；
# 若未先执行 seed，DB 查不到题目，合并后会得到 0 题（不是节点 bug）。
EXAM_ID = "e0000001-0000-0000-0000-000000000001"


async def main() -> None:
    """串联节点1→节点2，打印合并后的完整题目字段。"""

    # ── ① 调用 parse_word_node（节点1）──────────────────────────
    # 真实 Graph 里 State 至少含 word_file_path；这里用 dict 模拟最小输入。
    # 输出 parsed_questions：每题通常含 question_no / header_text / student_answer
    # （代码题额外带 is_code=True）。本脚本只把学员答案交给节点2做合并。
    parse_result = await parse_word_node({"word_file_path": str(DOCX)})
    parsed = parse_result["parsed_questions"]
    print(f"[parse_word] 解析出 {len(parsed)} 题\n")

    # ── ② 调用 load_questions_meta_node（节点2）────────────────
    # 输入：exam_id + 节点1 的 parsed_questions。
    # 节点内部会：
    #   a) SELECT questions WHERE exam_id=...
    #   b) SELECT scoring_points（is_active=TRUE）并按 question_id 聚合
    #   c) 以 DB 题号为主，挂载 Word 中同题号的 student_answer
    # 输出覆盖写回 parsed_questions，字段比节点1更完整（见下方打印注释）。
    result = await load_questions_meta_node({
        "exam_id": EXAM_ID,
        "parsed_questions": parsed,
    })
    questions = result["parsed_questions"]

    # ── ③ 汇总 + 逐题打印关键字段 ─────────────────────────────
    # 若此处为 0：优先检查是否已 seed；不是 Word 解析失败（上面已有题数）。
    print(f"[load_questions_meta] 合并后共 {len(questions)} 题\n")

    # 合并后每题 dict 通常含：
    #   question_id    — DB 主键（UUID 字符串）
    #   question_no    — 题号（与 Word 按此对齐）
    #   question_type  — single_choice / multi_choice / judge / short_answer / code
    #   content        — 题干（来自 DB，非 Word 题头）
    #   student_answer — 学员作答（来自 Word；缺题则为 ""）
    #   correct_answer — 标准答案（简答常为空，靠得分点批改）
    #   scoring_points — [{id, desc, score}, ...]，主要给简答题用
    #   full_score     — 该题满分（questions.score）
    #   knowledge_tag  — 知识点标签（薄弱点分析用）
    for q in questions:
        print(f"第{q['question_no']}题 [{q['question_type']}] 满分{q['full_score']}")
        print(f"  knowledge_tag : {q.get('knowledge_tag') or '(无)'}")
        # content / 答案可能很长，这里截断便于终端阅读
        print(f"  content       : {(q.get('content') or '')[:60]}...")
        print(f"  student_answer: {(q.get('student_answer') or '')[:80]}")
        print(f"  correct_answer: {(q.get('correct_answer') or '')[:80]}")
        # 仅简答题一般有得分点；客观/代码题列表多为空，不打印
        sps = q.get("scoring_points") or []
        if sps:
            print(f"  scoring_points ({len(sps)}):")
            for sp in sps:
                print(f"    - [{sp['score']}分] {sp['desc']}")
        print()


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    asyncio.run(main())
