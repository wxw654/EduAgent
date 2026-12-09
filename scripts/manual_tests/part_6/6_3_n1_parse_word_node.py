# scripts/manual_tests/part_6/6_3_n1_parse_word_node.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Graph 节点1 —— parse_word_node
#
# 目的：
#   验证 parse_word_node 能否正确解析学员答卷 Word（.docx），
#   提取题号、题头原文、学员作答；代码题额外带 is_code 标记。
#
# 依赖样例文件：
#   backend/agents/exam/student_answer.docx
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_6/6_3_n1_parse_word_node.py
#
# 期望输出：
#   共 N 题
#   第X题 / 第X题 [代码]
#     题头: ...
#     作答: ...
# ─────────────────────────────────────────────────────────────

import asyncio
import sys
from pathlib import Path

# 本文件路径：.../EduAgent/scripts/manual_tests/part_6/本文件.py
# parents[0]=part_6 → [1]=manual_tests → [2]=scripts → [3]=EduAgent（项目根）
# 注意：若写成 parents[2]，ROOT 会落在 scripts/，导致找不到 docx。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))  # 让 "from backend.xxx" 能解析到项目包

from backend.agents.exam.nodes import parse_word_node

# 固定样例答卷路径（与 nodes 同目录下的测试用 Word）
DOCX = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"


async def main() -> None:
    """调用节点1，打印解析出的每道题。"""

    # ── 调用 parse_word_node ──
    # 真实 Graph 里 State 至少含 word_file_path；这里用 dict 模拟最小输入。
    # 节点内部会：取路径 → 线程池跑 _sync_parse_word → 返回 parsed_questions。
    # 解析失败时节点降级返回 []，不抛异常，因此下面 len 可能为 0。
    result = await parse_word_node({"word_file_path": str(DOCX)})
    questions = result["parsed_questions"]

    # ── 汇总 ──
    print(f"共 {len(questions)} 题\n")

    # ── 逐题打印关键字段 ──
    # 每题 dict 通常含：
    #   question_no    — 题号（int）
    #   header_text    — 题目行原文（如「第1题 final 关键字...」）
    #   student_answer — 学员作答（客观题短文本 / 简答长文 / 代码字符串）
    #   is_code        — 仅代码题存在，值为 True（由 ``` 围栏识别）
    for q in questions:
        tag = " [代码]" if q.get("is_code") else ""
        print(f"第{q['question_no']}题{tag}")
        print(f"  题头: {q.get('header_text', '')}")
        print(f"  作答: {q.get('student_answer', '')}\n")


if __name__ == "__main__":
    # 节点是 async 的，用 asyncio.run 起事件循环
    asyncio.run(main())
