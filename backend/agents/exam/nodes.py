# backend/agents/exam/nodes.py
"""
试卷批改 Agent 的全部 LangGraph 节点实现。

整体流水线（与 graph.py 一一对应）：
    1. parse_word              —— 解析学员 Word 作答文件
    2. load_questions_meta     —— 从 DB 加载题目元数据并与作答合并
    3. run_three_tracks        —— 三轨并行批改（客观 / 简答 / 代码）
    4. aggregate_results       —— 汇总预批改分数与需复核题数
    5. analyze_weak_points     —— 知识薄弱点双路径分析
    6. notify_teacher          —— 提交状态改为 pending_review
    7. teacher_review          —— HitL 暂停，等待教师确认
    8. apply_teacher_decision  —— 合并教师修改到最终分数
    9. publish_results         —— 写入 exam_reviews 并发布给学员

设计要点：
    - 客观题走规则引擎（零 LLM 成本）；简答/代码走 LLM。
    - 任一步失败尽量降级，不阻断整卷流水线。
    - teacher_review 使用 interrupt + MemorySaver，支持人工复核后恢复。
"""

import asyncio
import copy
import json
import re
import uuid

from docx import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt
from sqlalchemy import text

from backend.agents.exam.state import (
    ExamState,
    SubjectiveReviewResult,
    WeakPointsReport,
)
from backend.agents.exam.prompts import (
    SYSTEM_PROMPT,
    SUBJECTIVE_REVIEW_PROMPT,
    SUBJECTIVE_THINK_PROMPT,
    CODE_REVIEW_PROMPT,
    WEAK_POINTS_ANALYSIS_PROMPT,
)
from backend.core.llm_factory import get_llm, get_structured_llm
from backend.core.logger import get_logger
from backend.dependencies import AsyncSessionLocal

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────
# TODO 工具函数：统一提取 LLM 消息文本内容。
def _get_message_content(msg) -> str:
    """
    统一提取 LLM 消息文本内容。

    不同模型/封装返回的消息对象字段不一致：
        - 部分带 .text 属性（非 callable）
        - 标准 LangChain 消息用 .content（可能是 str 或 list）
    本函数做兼容，保证后续逻辑始终拿到字符串。
    """
    if hasattr(msg, "text") and not callable(getattr(msg, "text", None)):
        return msg.text
    if isinstance(msg.content, str):
        return msg.content
    return str(msg.content)

# TODO 工具函数：中文数字转整数（用于解析「第一题」「第2题」等题号）。
def _chinese_to_int(s: str) -> int:
    """
    中文数字转整数（用于解析「第一题」「第2题」等题号）。

    转换策略：
        1. 先尝试直接 int(s)（纯阿拉伯数字）
        2. 失败则查中文映射表（一~十）
        3. 仍失败则默认返回 1，避免整卷解析中断
    """
    cn_map = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
              "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
    try:
        return int(s)
    except ValueError:
        return cn_map.get(s, 1)

# TODO 同步解析 Word 文件（在线程池中运行，避免阻塞事件循环）。
def _sync_parse_word(word_path: str) -> list:
    """
    同步解析 Word 文件（在线程池中运行，避免阻塞事件循环）。

    核心步骤：
        1. 打开文档 —— Document(word_path)，初始化状态
           （当前题 / 答案行 / 代码块开关与缓冲）
        2. 逐段扫描 —— 对每个段落 strip 后分流：
           - 空行：代码块内保留空行，否则跳过
           - 题目标题：收尾上一题 → 提题号 → 开新题并清空缓冲
           - ``` 围栏：翻转代码块；闭合时写入代码答案并标 is_code
           - 代码块内：原文进 code_buffer（保留缩进）
           - 普通答案：跳过模板提示；处理「答：」或整行写入答案行
        3. 收尾最后一题 —— 循环结束后，若还有未写入的当前题，
           拼答案并加入结果（文档末尾没有「下一题」触发收尾）
        4. 返回 —— list[dict]（题号、标题原文、学员答案；代码题带 is_code）

    期望文档结构（段落级扫描）：
        第X题 / Q.X / 题目X     —— 题目标题行，开启新题
        答：xxx / Answer: xxx   —— 简答/客观题答案
        ``` ... ```              —— 代码块，标记 is_code=True
        作答区 / 请在此处...     —— 模板提示行，跳过

    返回 list[dict]，每个 dict 包含：
        question_no:    题号（int）
        header_text:    原始题目行文本
        student_answer: 学员作答文本（代码题为代码字符串）
        is_code:        True 表示代码题（仅代码题有此字段）
    """
    # ── 步骤1：打开文档，初始化状态机 ──
    doc = Document(word_path)
    parsed_questions = []      # 最终结果：所有题目组成的列表
    current_question = None    # 当前正在解析的题目 dict
    current_answer_lines = []  # 当前题非代码答案行累积
    in_code_block = False      # 是否正处于 ``` 代码块内部
    code_buffer = []           # 当前代码块累积的原始行（保留缩进）

    # ── 步骤2：逐段扫描并分流 ──
    for para in doc.paragraphs:
        para_text = para.text.strip()

        # 空行：代码块内保留（维持代码格式），其他场景忽略
        if not para_text:
            if in_code_block:
                code_buffer.append("")
            continue

        # 判断是否是题目开头行（支持 "第X题" / "Q.X" / "题目X"）
        is_question_header = re.match(
            r"^(第?\s*[一二三四五六七八九十\d]+\s*[题、。.]|Q\.?\s*\d+|题目\s*\d+)",
            para_text,
            re.IGNORECASE,
        )

        if is_question_header:
            # 题目标题：收尾上一题 → 提题号 → 开新题并清空缓冲
            if current_question is not None:
                # 非代码题：把答案行（或未闭合的代码缓冲）拼成 student_answer
                if not current_question.get("is_code"):
                    answer_text = "\n".join(code_buffer) if in_code_block \
                        else "\n".join(current_answer_lines)
                    current_question["student_answer"] = answer_text.strip()
                parsed_questions.append(current_question)

            # 提取题号（优先数字，其次中文数字；都没有则按已解析题数顺延）
            match = re.search(r"[一二三四五六七八九十\d]+", para_text)
            q_no = _chinese_to_int(match.group()) if match else len(parsed_questions) + 1

            # 初始化新题状态机
            current_question = {
                "question_no": q_no,
                "header_text": para_text,
                "student_answer": "",
            }
            current_answer_lines = []
            code_buffer = []
            in_code_block = False

        elif para_text.startswith("```"):
            # ``` 围栏：奇数次进入，偶数次闭合；闭合时写入代码答案并标 is_code
            in_code_block = not in_code_block
            if not in_code_block and current_question:
                current_question["student_answer"] = "\n".join(code_buffer).strip()
                current_question["is_code"] = True

        elif in_code_block:
            # 代码块内部：用 para.text（不 strip）保留原始缩进
            code_buffer.append(para.text)

        elif current_question is not None:
            # 普通答案：跳过模板提示；处理「答：」或整行写入答案行
            skip_prefixes = ["作答区", "请在此处"]
            if any(para_text.startswith(p) for p in skip_prefixes):
                pass
            else:
                # 提取 "答：X" 格式：只取冒号后部分；整行是「答：」则不再把整行加入
                answer_prefixes = ["答：", "答:", "Answer:"]
                extracted = None
                for prefix in answer_prefixes:
                    if para_text.startswith(prefix):
                        rest = para_text[len(prefix):].strip()
                        if rest:
                            extracted = rest
                        break
                if extracted is not None:
                    current_answer_lines.append(extracted)
                elif not any(para_text.startswith(p) for p in answer_prefixes):
                    # 非「答：」前缀的普通段落，整行当作答案内容
                    current_answer_lines.append(para_text)

    # ── 步骤3：收尾最后一题（文档末尾没有「下一题」触发收尾）──
    if current_question is not None:
        if not current_question.get("is_code"):
            answer_text = "\n".join(code_buffer) if in_code_block \
                else "\n".join(current_answer_lines)
            current_question["student_answer"] = answer_text.strip()
        parsed_questions.append(current_question)

    # ── 步骤4：返回解析结果 ──
    return parsed_questions

# TODO节点1:解析学员提交的 Word 试卷文件，提取各题作答内容。
async def parse_word_node(state: ExamState) -> dict:
    """
    【节点1】解析学员提交的 Word 试卷文件，提取各题作答内容。

    核心步骤：
        1. 取路径 —— 从 State 读出 word_file_path
        2. 线程池解析 —— run_in_executor 调用 _sync_parse_word，
           避免同步 I/O 堵事件循环
        3. 写回 State —— 成功则返回 parsed_questions 并打日志
        4. 失败降级 —— 异常时记错误日志，返回空列表，不中断整张图

    输入 State：
        word_file_path —— 本地临时 .docx 路径
    输出 State：
        parsed_questions —— list[dict]，仅含题号与学员答案（尚无 DB 元数据）

    为何用 run_in_executor：
        python-docx 内部有文件 I/O（打开 .docx zip）和 XML 解析（ElementTree），
        两者都是同步阻塞操作，不能直接在 async 函数里调用。
        放入默认线程池后，asyncio 事件循环可继续处理其他协程。

    失败策略：
        文件损坏或格式不符时返回空列表，后续节点仍可从 DB 加载题目，
        student_answer 为空，交给教师人工补批。
    """
    # TODO 1.── 步骤1：取路径 ──
    word_path = state["word_file_path"]

    try:
        # TODO 2.── 步骤2：线程池中执行同步解析 ──
        # todo 2.1  获取当前的事件循环
        loop = asyncio.get_running_loop()
        # todo 2.2 同步函数放线程池里执行
        parsed_questions = await loop.run_in_executor(None, _sync_parse_word, word_path)

        logger.info(
            "parse_word.done",
            file=word_path,
            questions_found=len(parsed_questions),
        )

        # ── 步骤3：写回 State ──
        return {"parsed_questions": parsed_questions}

    except Exception as e:
        # ── 步骤4：失败降级，返回空列表 ──
        logger.error("parse_word.failed", error=str(e), file=word_path)
        return {"parsed_questions": []}

# TODO 节点2：load_questions_meta — 题目元数据加载与合并
async def load_questions_meta_node(state: ExamState) -> dict:
    """
    【节点2】从数据库加载试卷完整题目元数据，与 Word 解析出的学员答案合并。
    核心步骤：
        1. 按 exam_id 从 questions 加载该卷全部题目
        2. 按题目 id 从 scoring_points 加载激活得分点
        3. 在内存中按 question_id 聚合得分点
        4. 以 DB 题目为主、按题号合并 Word 学员答案，缺题则 student_answer 为空串

    输入 State：
        exam_id, parsed_questions（节点1输出）
    输出 State：
        parsed_questions —— 覆盖写入，每题含：
            question_id / question_no / question_type / content /
            student_answer / correct_answer / scoring_points /
            full_score / knowledge_tag

    合并原则：以 DB 题目列表为主键（保证题库题目齐全）；
    Word 中缺题或题号对不上时，student_answer 置为空串。


    """
    exam_id = state["exam_id"]
    parsed = state["parsed_questions"]  # parse_word_node 的输出

    async with AsyncSessionLocal() as session:
        # TODO ── ① 查题目：加载该试卷下全部题目 ──────────────────────
        result = await session.execute(
            text("""
                SELECT id, question_no, question_type, content,
                       correct_answer, score, knowledge_tag
                FROM questions
                WHERE exam_id = :exam_id
                ORDER BY question_no
            """),
            {"exam_id": exam_id},
        )
        questions = result.mappings().all()

        # TODO ── ② 查得分点：仅简答题常用；客观/代码题通常无记录 ──
        question_ids = [str(q["id"]) for q in questions]
        scoring_points_rows = []
        if question_ids:
            # 动态构造 IN 子句参数名，避免 asyncpg 对 ANY(:qids::uuid[]) 类型不兼容
            param_names = [f":qid_{i}" for i in range(len(question_ids))]
            qid_params = {f"qid_{i}": qid for i, qid in enumerate(question_ids)}
            sp_result = await session.execute(
                text(f"""
                    SELECT id, question_id, point_desc, point_score
                    FROM scoring_points
                    WHERE question_id IN ({", ".join(param_names)})
                      AND is_active = TRUE
                    ORDER BY question_id, id
                """),
                qid_params,
            )
            scoring_points_rows = sp_result.mappings().all()

    # TODO ── ③ 聚合得分点：按 question_id 分组（session 外纯内存）──
    sp_by_question: dict[str, list] = {}
    for sp in scoring_points_rows:
        qid = str(sp["question_id"])
        sp_by_question.setdefault(qid, []).append({
            "id": str(sp["id"]),
            "desc": sp["point_desc"],
            "score": sp["point_score"],
        })

    # TODO ── ④ 合并答案：以 DB 题目为主，按题号挂载 Word 学员答案 ──
    parsed_by_no = {p["question_no"]: p for p in parsed}
    merged_questions = []

    for q in questions:
        q_no = q["question_no"]
        merged_questions.append({
            "question_id": str(q["id"]),
            "question_no": q_no,
            "question_type": q["question_type"],
            "content": q["content"],
            # Word 未解析到该题时，答案为空串（后续批改会得 0 分或标记复核）
            "student_answer": parsed_by_no.get(q_no, {}).get("student_answer", ""),
            "correct_answer": q["correct_answer"] or "",
            "scoring_points": sp_by_question.get(str(q["id"]), []),
            "full_score": q["score"],
            "knowledge_tag": q["knowledge_tag"] or "",
        })

    logger.info(
        "load_questions_meta.done",
        exam_id=exam_id,
        total_questions=len(merged_questions),
    )

    return {"parsed_questions": merged_questions}



# TODO 客观题答案标准化
def _normalize_answer(answer: str) -> str:
    """
    标准化客观题答案字符串，消除大小写/空格/标点差异，使多选题选项顺序无关。

    处理步骤：
        1. 统一大写（A/a → A）
        2. 去除空格、中文逗号、英文逗号
           "A, B, C" → "ABC"；"A，B，C" → "ABC"
        3. 字符排序（多选题 "BA" 与 "AB" 视为等价）
           sorted("ABC") → "ABC"
    """
    cleaned = answer.upper().replace(" ", "").replace("，", "").replace(",", "")
    return "".join(sorted(cleaned))



# TODO 第一轨：规则引擎（客观题：单选 / 多选 / 判断）
async def _run_objective_track(questions: list[dict]) -> list[dict]:
    """
    客观题规则批改（零 LLM 调用）。

    虽然声明为 async 且内部无 await，但保持 async 统一接口，
    方便在 asyncio.gather 中与简答轨、代码轨并行。

    核心步骤：
        1. 标准化答案：对学生作答 / 标准答案做 _normalize_answer
           （大小写、空格、标点、多选选项顺序无关）
        2. 全等判分：标准化后相等 → 满分，否则 0 分
        3. 组装结果：写出统一结果 dict（needs_review 恒为 False）
    """
    results = []
    for q in questions:
        # todo ── ① 标准化答案 ──────────────────────────────────────
        student_ans = _normalize_answer(q["student_answer"])
        correct_ans = _normalize_answer(q["correct_answer"])

        # todo ── ② 全等判分：相等满分，否则 0 ──────────────────────
        is_correct = (student_ans == correct_ans)

        # todo ── ③ 组装结果（客观题不需要教师复核）────────────────
        results.append({
            "question_id": q["question_id"],
            "question_no": q["question_no"],
            "question_type": q["question_type"],
            "knowledge_tag": q.get("knowledge_tag", ""),
            "content": q.get("content", ""),
            "student_answer": q["student_answer"],
            "correct_answer": q["correct_answer"],
            "is_correct": is_correct,
            "score": q["full_score"] if is_correct else 0,
            "full_score": q["full_score"],
            "needs_review": False,
            "ai_feedback": "正确" if is_correct else f"正确答案：{q['correct_answer']}",
        })

    return results


# TODO 第二轨：LLM 语义评分（简答题）
async def _review_one_subjective(q: dict) -> dict:
    """
    批改单道简答题（Think → Score）。

    核心步骤：
        1. 准备输入：拼接得分点文本；空作答写成「学员未作答」
        2. Think 推理：自由文本分析题意 / 得分点 / 模糊表述；失败则降级继续
        3. Score 结构化评分：把推理结论拼进 Prompt，经 SubjectiveReviewResult 约束输出
        4. 组装结果：confidence < 0.7 → needs_review=True；附带得分点明细与推理轨迹

    为何分两步：
        TODO 第一步；Think 先「想清楚」再打分，提升得分点覆盖判断稳定性；
        TODO 第二步：Score 用结构化字段，方便下游落库与 HitL 展示。
    """
    # todo ── ① 准备输入 ──────────────────────────────────────────
    scoring_points_text = "\n".join([
        f"  {i + 1}. [{sp['score']}分] {sp['desc']}"
        for i, sp in enumerate(q["scoring_points"])
    ]) or "  （无预设得分点，请综合评分）"
    student_answer_text = q["student_answer"] or "（学员未作答）"

    # todo ── ② Think：自由文本推理分析 ────────────────────────────
    reasoning_trace = ""
    try:
        think_prompt = SUBJECTIVE_THINK_PROMPT.format(
            question_content=q["content"],
            scoring_points=scoring_points_text,
            student_answer=student_answer_text,
        )
        think_llm = get_llm("exam_subjective", temperature=0)
        think_resp = await think_llm.ainvoke([HumanMessage(content=think_prompt)])
        reasoning_trace = _get_message_content(think_resp).strip()
        logger.debug("subjective_think.done", question_no=q.get("question_no"))
    except Exception as e:
        # 推理失败不影响主评分，降级为直接评分（think_context 为空）
        logger.warning("subjective_think.failed", error=str(e))

    # todo ── ③ Score：结构化评分（附带推理结论）──────────────────
    think_context = (
        f"\n\n【批改前分析】\n{reasoning_trace}" if reasoning_trace else ""
    )
    review_prompt = SUBJECTIVE_REVIEW_PROMPT.format(
        question_content=q["content"],
        scoring_points=scoring_points_text,
        full_score=q["full_score"],
        student_answer=student_answer_text,
    ) + think_context

    structured_llm = get_structured_llm("exam_subjective", SubjectiveReviewResult)
    result: SubjectiveReviewResult = await structured_llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=review_prompt),
    ])

    # ── ④ 组装结果（低置信度标记教师复核）──────────────────
    return {
        "question_id": q["question_id"],
        "question_no": q["question_no"],
        "question_type": "short_answer",
        "knowledge_tag": q.get("knowledge_tag", ""),
        "content": q.get("content", ""),
        "student_answer": q["student_answer"],
        "score": result.total_score,
        "full_score": result.full_score,
        "needs_review": result.confidence < 0.7,
        "confidence": result.confidence,
        "ai_feedback": result.overall_comment,
        "point_results": [p.model_dump() for p in result.point_results],
        "reasoning_trace": reasoning_trace,  # 供教师复核时参考
    }

# TODO 简答题批改入口：每 3 题一组并行处理。
async def _run_subjective_track(questions: list[dict]) -> list[dict]:
    """
    简答题批改入口：每 3 题一组并行处理。

    并行策略：
        把 N 道简答题切成 ⌈N/3⌉ 个组；
        组内 asyncio.gather 并行，组间顺序执行。
        目的是避免同时发起几十个 LLM 请求导致 API 限速。

    单题失败降级：
        return_exceptions=True 后，异常题写入 needs_review=True 的占位结果，
        不阻断同组及其他组继续批改。
    """
    if not questions:
        return []

    # todo 第二轨处理逻辑：1）对简答题列表进行分组，2）按照组别，组内进行并行评估
    GROUP_SIZE = 3
    groups = [questions[i:i + GROUP_SIZE] for i in range(0, len(questions), GROUP_SIZE)]

    all_results = []
    for group in groups:
        # 获取每一组的简单题，并行的批改
        group_results = await asyncio.gather(
            *[_review_one_subjective(q) for q in group],
            return_exceptions=True,
        )
        for q, result in zip(group, group_results):
            if isinstance(result, Exception):
                # 单题失败降级：标记 needs_review=True，不阻断整批
                logger.warning(
                    "subjective_track.question_failed",
                    question_id=q["question_id"],
                    error=str(result),
                )
                all_results.append({
                    "question_id": q["question_id"],
                    "question_no": q["question_no"],
                    "question_type": "short_answer",
                    "knowledge_tag": q.get("knowledge_tag", ""),
                    "content": q.get("content", ""),
                    "student_answer": q["student_answer"],
                    "score": 0,
                    "full_score": q["full_score"],
                    "needs_review": True,
                    "confidence": 0.0,
                    "ai_feedback": "AI 评分失败，已标记需教师人工批改",
                    "point_results": [],
                })
            else:
                all_results.append(result)

    return all_results




def _code_fallback_result(q: dict, feedback: str) -> dict:
    """
    代码题批改失败时的降级结果。

    强制 needs_review=True，确保教师一定会看到该题；
    score/confidence 置 0，避免错误高分进入最终发布。
    """
    return {
        "question_id": q["question_id"],
        "question_no": q["question_no"],
        "question_type": "code",
        "knowledge_tag": q.get("knowledge_tag", ""),
        "content": q.get("content", ""),
        "student_answer": q.get("student_answer", ""),
        "score": 0,
        "full_score": q["full_score"],
        "confidence": 0.0,
        "needs_review": True,  # 代码题强制教师复核
        "quality_feedback": [feedback],
        "ai_feedback": feedback,
    }

# TODO 第三轨：LLM 代码质量评估（代码题）
async def _run_code_track(questions: list[dict]) -> list[dict]:
    """
    代码题批改入口：顺序逐题执行（数量通常较少，无需分组并行）。

    核心步骤：
        1. 空列表直接返回
        2. 顺序调用 _review_one_code 批改每题
        3. 单题异常 → _code_fallback_result（0 分 + 强制复核），不影响其余题

    约定：全部结果 needs_review=True（代码题一律进教师复核）。
    """
    # todo ── ① 无代码题则跳过 ────────────────────────────────────
    if not questions:
        return []

    results = []
    for q in questions:
        try:
            # ── ② 单题 LLM 评估 ──────────────────────────────
            results.append(await _review_one_code(q))
        except Exception as e:
            # ── ③ 单题失败降级，继续批改其余题 ──────────────
            logger.warning(
                "code_track.question_failed",
                question_id=q.get("question_id"),
                error=str(e),
            )
            results.append(_code_fallback_result(
                q, "AI 代码评估失败，已强制标记需教师人工批改",
            ))
    return results

# TODO 批改单道代码题：LLM 评估功能正确性 + 代码质量。
async def _review_one_code(q: dict) -> dict:
    """
    批改单道代码题：LLM 评估功能正确性 + 代码质量。

    核心步骤：
        1. 取出学员代码与参考答案（correct_answer）
        2. 调用 _llm_code_review 得到 feedback / score / confidence
        3. 组装结果；needs_review 恒为 True（AI 分数仅作预批改参考）
    """
    # todo ── ① 准备输入 ──────────────────────────────────────────
    # 学生的答案
    student_code = q["student_answer"]
    # 参考答案
    reference_solution = q.get("correct_answer", "") or ""

    #  todo ── ② LLM 综合评估（功能正确性 + 代码质量）──────────────
    feedback, score, confidence = await _llm_code_review(
        question_content=q["content"],
        student_code=student_code,
        full_score=q["full_score"],
        reference_solution=reference_solution,
    )

    # ── ③ 组装结果（一律进教师复核）────────────────────────
    return {
        "question_id": q["question_id"],
        "question_no": q["question_no"],
        "question_type": "code",
        "knowledge_tag": q.get("knowledge_tag", ""),
        "content": q.get("content", ""),
        "student_answer": student_code,
        "score": score,
        "full_score": q["full_score"],
        "confidence": confidence,
        "needs_review": True,
        "quality_feedback": feedback,
        "ai_feedback": "\n".join(feedback),
    }

# TODO 大模型综合评估代码：功能正确性 + 代码质量。
async def _llm_code_review(
    question_content: str,        # 题目内容
    student_code: str,            # 学员代码
    full_score: int,              # 该题满分（评分上限）
    reference_solution: str = "", # 参考实现（默认空串）
) -> tuple[list[str], int, float]:
    """
    大模型综合评估代码：功能正确性 + 代码质量。

    核心步骤：
        1. 拼 Prompt：填入题目 / 参考实现 / 学员代码 / 满分（空值有兜底文案）
        2. 调用 LLM：exam_code 模型生成评估回复
        3. 清洗输出：去掉可能的 ```json 围栏
        4. 解析与封顶：json.loads 取 feedback/score/confidence；
           分数 min(..., full_score)；解析失败则 0 分 + confidence=0

    返回三元组 (feedback, score, confidence)。
    """
    # TODO ── ① 拼 Prompt ─────────────────────────────────────────
    prompt = CODE_REVIEW_PROMPT.format(
        question=question_content,
        reference_solution=reference_solution or "（无参考实现，仅按代码本身评估）",
        code=student_code or "（未提交代码）",
        full_score=full_score,
    )

    # ── ② 调用 LLM ──────────────────────────────────────────
    llm = get_llm("exam_code")
    response = await llm.ainvoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ])

    # ── ③ 清洗输出（去掉代码围栏，方便 json.loads）──────────
    raw = _get_message_content(response).strip().replace("```json", "").replace("```", "").strip()

    # ── ④ 解析 JSON；失败则降级为 0 分（必进复核）──────────
    try:
        data = json.loads(raw)
        feedback = data.get("feedback", [])
        score = min(int(data.get("score", 0)), full_score)  # 封顶到满分
        confidence = float(data.get("confidence", 0))
    except Exception:
        feedback = ["代码评估结果解析失败，请教师人工复核"]
        score = 0
        confidence = 0.0

    return feedback, score, confidence


# TODO 节点3：run_three_tracks — 三轨并行批改
async def run_three_tracks_node(state: ExamState) -> dict:
    """
    【节点3】三轨并行批改入口。

    分轨规则（按 question_type）：
        第一轨 客观题 —— single_choice / multi_choice / judge → 规则引擎
        第二轨 简答题 —— short_answer → Think + 结构化 LLM（每 3 题一组并行）
        第三轨 代码题 —— code → LLM 质量评估（顺序执行）

    asyncio.gather(return_exceptions=True)：
        某一轨抛异常不会中断其他轨，异常作为返回值处理；
        失败的轨结果置为空列表，其余轨正常写入 State。
    """
    questions = state["parsed_questions"]

    # 按题型拆分，交给对应轨道
    # todo 客观题
    objective_qs = [q for q in questions if q["question_type"] in
                    ("single_choice", "multi_choice", "judge")]
    # todo 主观题
    subjective_qs = [q for q in questions if q["question_type"] == "short_answer"]
    # todo 代码题
    code_qs = [q for q in questions if q["question_type"] == "code"]

    logger.info(
        "three_tracks.start",
        objective=len(objective_qs),
        subjective=len(subjective_qs),
        code=len(code_qs),
    )

    # 三轨并行启动，任何一轨失败不影响其他轨
    raw = await asyncio.gather(
        _run_objective_track(objective_qs),
        _run_subjective_track(subjective_qs),
        _run_code_track(code_qs),
        return_exceptions=True,
    )

    # 异常轨降级为空列表，保证后续 aggregate 节点仍可运行
    objective_results = raw[0] if not isinstance(raw[0], Exception) else []
    subjective_results = raw[1] if not isinstance(raw[1], Exception) else []
    code_results = raw[2] if not isinstance(raw[2], Exception) else []

    # 记录失败信息（不影响正常流程）
    for name, exc in zip(["objective", "subjective", "code"], raw):
        if isinstance(exc, Exception):
            logger.error(f"three_tracks.{name}_failed", error=str(exc))

    logger.info(
        "three_tracks.done",
        objective_done=len(objective_results),
        subjective_done=len(subjective_results),
        code_done=len(code_results),
    )

    return {
        "objective_results": objective_results,
        "subjective_results": subjective_results,
        "code_results": code_results,
    }


# TODO 节点4：aggregate_results — 汇总预批改结果
async def aggregate_results_node(state: ExamState) -> dict:
    """
    作用：合并三轨结果，按题号排序，计算总分和需复核题数。

    核心步骤：
        1. 合并三轨：objective + subjective + code
        2. 按题号排序，保证展示顺序与试卷一致
        3. 算汇总指标：总分 / 满分 / 得分率 / 需复核题数
        4. 写出 pre_review_summary（供后续 HitL 展示）

    输出 pre_review_summary：
        total_score / full_score / score_rate /
        needs_review_count / by_question
    """
    # TODO ── ① 合并三轨结果 ──────────────────────────────────────
    all_results = (
        state.get("objective_results", [])
        + state.get("subjective_results", [])
        + state.get("code_results", [])
    )

    # TODO ── ② 按题号排序 ────────────────────────────────────────
    all_results.sort(key=lambda x: x.get("question_no", 0))

    # ── ③ 计算汇总指标 ──────────────────────────────────────
    total_score = sum(r.get("score", 0) for r in all_results)
    full_score = sum(r.get("full_score", 0) for r in all_results)
    score_rate = round(total_score / full_score, 4) if full_score > 0 else 0.0  # 防除零
    needs_review_count = sum(1 for r in all_results if r.get("needs_review", False))

    # ── ④ 写出 pre_review_summary ───────────────────────────
    summary = {
        "total_score": total_score,
        "full_score": full_score,
        "score_rate": score_rate,
        "needs_review_count": needs_review_count,
        "by_question": all_results,
    }

    logger.info(
        "aggregate_results.done",
        total_score=total_score, full_score=full_score,
        score_rate=score_rate, needs_review=needs_review_count,
    )

    return {"pre_review_summary": summary}


# TODO 合并 LLM overall_summary 与规则聚合结果，生成整体评价文案。
def _build_weak_points_summary(weak_points: list[dict], llm_summary: str = "") -> str:
    """
    合并 LLM overall_summary 与规则聚合结果，生成整体评价文案。

    核心步骤：
        1. 空列表兜底：无薄弱点 → 返回通用提示
        2. 取 Top3 标签，拼出 top_tags
        3. 拼整体评价：优先用 LLM summary；
           未覆盖 Top3 则追加「主要薄弱点：xxx」；无 LLM 文案则直接用规则文案
    """
    # ── ① 空列表兜底 ────────────────────────────────────────
    if not weak_points:
        return "已完成薄弱点分析，请查看详情。"

    # ── ② 取 Top3 标签 ──────────────────────────────────────
    top_tags = "、".join(wp.get("tag", "") for wp in weak_points[:3] if wp.get("tag"))

    # ── ③ 拼整体评价（LLM 优先，规则补全）──────────────────
    if llm_summary:
        if top_tags and top_tags not in llm_summary:
            return f"{llm_summary}；主要薄弱点：{top_tags}。"
        return llm_summary
    return f"主要薄弱点集中在：{top_tags}。" if top_tags else "已完成薄弱点分析，请查看详情。"

# TODO 节点5:分析学员知识薄弱点（对齐工作流双路径）。
async def analyze_weak_points_node(state: ExamState) -> dict:
    """
    【节点5】分析学员知识薄弱点（对齐工作流双路径）。

    核心步骤：
        1. 筛失分题（score < full_score）；无失分题则直接返回表扬文案
        2. 拆双路径：有 knowledge_tag → 规则聚合；无标签 → 交 LLM
        3. 路径1（规则）：按标签聚合 wrong_count / question_nos；
           total_count 取整卷该标签题目数
        4. 路径2（LLM）：仅无标签失分题推断知识点；附已有标签提示防重复
        5. 合并排序：规则优先；LLM 补新标签或覆盖 suggestion；按 wrong_count 降序
    """
    all_results = state.get("pre_review_summary", {}).get("by_question", [])

    # todo ── ① 筛失分题 ──────────────────────────────────────────
    wrong_questions = [
        r for r in all_results
        if r.get("score", 0) < r.get("full_score", 1)
    ]

    if not wrong_questions:
        logger.info("analyze_weak_points.no_wrong_questions", submission_id=state["submission_id"])
        return {
            "weak_points": [],
            "weak_points_summary": "本次试卷全部答对，表现优秀！",
        }

    # todo ── ② 拆双路径：有标签 / 无标签 ─────────────────────────
    tagged = [r for r in wrong_questions if r.get("knowledge_tag")]
    untagged = [r for r in wrong_questions if not r.get("knowledge_tag")]

    # ── ③ 路径1：有标签 → 按标签聚合（零 LLM）──────────────
    # total_count 取整卷该标签题目数（不只是失分题），便于算错题占比
    tag_totals: dict[str, int] = {}
    for r in all_results:
        tag = (r.get("knowledge_tag") or "").strip()
        if tag:
            tag_totals[tag] = tag_totals.get(tag, 0) + 1

    tagged_weak: dict[str, dict] = {}
    for r in tagged:
        tag = r["knowledge_tag"]
        if tag not in tagged_weak:
            tagged_weak[tag] = {
                "tag": tag,
                "wrong_count": 0,
                "total_count": tag_totals.get(tag, 0),
                "question_nos": [],
                "suggestion": f"建议重点复习 {tag} 相关知识点。",
            }
        tagged_weak[tag]["wrong_count"] += 1
        tagged_weak[tag]["question_nos"].append(r["question_no"])

    # ── ④ 路径2：无标签 → 仅无标签失分题交 LLM ─────────────
    llm_weak_points: list[dict] = []
    llm_summary = ""

    if untagged:
        wrong_desc = "\n".join([
            f"第{r['question_no']}题（{r['question_type']}，{r['score']}/{r['full_score']}分）："
            f"\n  题目：{r.get('content', r.get('ai_feedback', ''))[:200]}"
            f"\n  AI反馈：{r.get('ai_feedback', '')[:150]}"
            for r in untagged
        ])
        # 把已有标签薄弱点作为提示，避免 LLM 重复推断[第一步，是对有标签的失分题做了薄弱点分析，第二步，相同的标签不用LLM推理（LLM只推理第一次，第二次不推理）]
        tagged_hint = ""
        if tagged_weak:
            tagged_hint = (
                "\n\n【已有标签薄弱点（无需重复推断）】\n"  # 把第一步的薄弱点分析的结果，放到了PROMPT ,进行约束；
                + "、".join(
                    f"{wp['tag']}（错{wp['wrong_count']}题）"
                    for wp in tagged_weak.values()
                )
            )

        prompt = WEAK_POINTS_ANALYSIS_PROMPT.format(
            wrong_questions=wrong_desc + tagged_hint,
        )
        structured_llm = get_structured_llm("exam_subjective", WeakPointsReport)

        try:
            report: WeakPointsReport = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            llm_weak_points = [wp.model_dump() for wp in report.weak_points]
            llm_summary = report.overall_summary
        except Exception as e:
            logger.warning("analyze_weak_points.llm_failed", error=str(e))
            llm_summary = "部分题目缺少知识点标签，薄弱点推断失败，请教师根据错题情况人工判断。"

    # ── ⑤ 合并两路：规则优先，LLM 仅补充；再按错题数降序 ──
    merged_tags = set(tagged_weak.keys()) # set:去重
    final_weak_points: list[dict] = []

    for llm_wp in llm_weak_points:
        tag = (llm_wp.get("tag") or "").strip()
        if not tag:
            continue
        if tag in tagged_weak:
            # 已有标签结果优先；若 LLM 给出更具体的 suggestion 则覆盖默认文案
            suggestion = (llm_wp.get("suggestion") or "").strip()
            if suggestion:
                tagged_weak[tag]["suggestion"] = suggestion
        elif tag not in merged_tags:
            final_weak_points.append(llm_wp)
            merged_tags.add(tag)

    final_weak_points.extend(tagged_weak.values())
    final_weak_points.sort(key=lambda x: x.get("wrong_count", 0), reverse=True)

    summary = _build_weak_points_summary(final_weak_points, llm_summary)

    logger.info(
        "analyze_weak_points.done",
        submission_id=state["submission_id"],
        weak_count=len(final_weak_points),
        tagged_count=len(tagged),
        untagged_count=len(untagged),
        llm_called=bool(untagged),
    )

    return {
        "weak_points": final_weak_points,
        "weak_points_summary": summary,
    }


# TODO 节点6：notify_teacher — 通知教师，更新提交状态
async def notify_teacher_node(state: ExamState) -> dict:
    """
    功能：将提交状态推进到 pending_review，等待教师确认。

    核心步骤：
        1. 开启数据库事务
        2. 更新 exam_submissions.status = 'pending_review'
        3. 记录完成日志
        4. 返回 teacher_notified=True

    实际「通知」可由前端轮询 status / 订阅事件完成；
    本节点只负责状态机推进，不直接发邮件/IM。
    """
    # ── ① 开启事务，更新提交状态 ────────────────────────────
    async with AsyncSessionLocal() as session:
        async with session.begin():
            await session.execute(
                text("""
                    UPDATE exam_submissions
                    SET status = 'pending_review', updated_at = NOW()
                    WHERE id = :submission_id
                """),
                {"submission_id": state["submission_id"]},
            )

    # ── ② 记录日志，返回状态 ────────────────────────────────
    logger.info("notify_teacher.done", submission_id=state["submission_id"])
    return {"teacher_notified": True}



# TODO 节点7：teacher_review — Human-in-the-Loop 暂停点
async def teacher_review_node(state: ExamState) -> dict:
    """
    【节点7】Human-in-the-Loop 核心节点。

    核心步骤：
        1. 从 state 组装 display_data（提交信息、预批改摘要、薄弱点等）
        2. 调用 interrupt(display_data) 暂停图执行，State 写入 checkpointer，数据对外暴露
        3. 等待教师 POST /confirm 传入 Command(resume=decision) 后恢复
        4. 记录恢复日志；decision 非法时兜底为 approve
        5. 返回 teacher_decision 供后续节点使用

    decision 约定结构：
        { "action": "approve"|"modify", "modifications": [...], "teacher_id": "..." }
    """
    # TODO ── ① 组装 display_data ─────────────────────────────────
    display_data = {
        "submission_id": state["submission_id"],
        "student_id": state["student_id"],
        "pre_review_summary": state.get("pre_review_summary", {}),
        "weak_points": state.get("weak_points", []),
        "weak_points_summary": state.get("weak_points_summary", ""),
        "message": "请检查 AI 预批改结果和知识薄弱点分析，确认无误后点击发布。",
    }

    # TODO ── ② interrupt() 暂停图执行，等待教师恢复 ───────────────
    teacher_decision = interrupt(display_data)  # 调用interrupt方法，自动把你传入的数据使用绑定的存储器进行存储

    # ── ③ 记录恢复日志 ──────────────────────────────────────
    logger.info(
        "teacher_review.resumed",
        submission_id=state["submission_id"],
        action=teacher_decision.get("action", "unknown") if isinstance(teacher_decision, dict) else "unknown",
    )

    # ── ④ 兜底校验：resume 载荷异常时默认 approve ─────────────
    if not isinstance(teacher_decision, dict):
        teacher_decision = {
            "action": "approve",
            "modifications": [],
            "teacher_id": "",
        }

    # ── ⑤ 写回 state ────────────────────────────────────────
    return {"teacher_decision": teacher_decision}


# TODO 节点8：apply_teacher_decision — 合并教师修改
async def apply_teacher_decision_node(state: ExamState) -> dict:
    """
    【节点8】将教师决策合并到批改结果中，产出 final_results。

    核心步骤：
        1. 读取 teacher_decision（action、modifications）
        2. deepcopy pre_review_summary.by_question，避免原地修改（便于审计对比）
        3. 默认将 AI 分写入每题的 final_score
        4. action=modify 时按 question_id 覆盖得分/评语，并标记 reviewed_by
        5. 返回 final_results

    action = approve：沿用步骤 3 的 AI 分，不做额外覆盖。
    action = modify：按 modifications 列表精确覆盖：
        [{question_id, new_score?, comment?}, ...]
    """
    # ── ① 读取教师决策 ──────────────────────────────────────
    decision = state.get("teacher_decision") or {}
    action = decision.get("action", "approve")
    modifications = decision.get("modifications", [])

    # ── ② deepcopy 预批改汇总，避免原地修改 ─────────────────
    all_results = copy.deepcopy(
        state.get("pre_review_summary", {}).get("by_question", [])
    )

    # ── ③ 默认：final_score = AI 分 ─────────────────────────
    for r in all_results:
        r["final_score"] = r.get("score", 0)

    # ── ④ action=modify 时按 question_id 精确覆盖 ───────────
    if action == "modify" and modifications:
        id_to_idx = {r["question_id"]: i for i, r in enumerate(all_results)}
        for mod in modifications:
            qid = mod.get("question_id")
            if qid in id_to_idx:
                idx = id_to_idx[qid]
                if "new_score" in mod:
                    all_results[idx]["teacher_score"] = mod["new_score"]
                    all_results[idx]["final_score"] = mod["new_score"]
                if "comment" in mod:
                    all_results[idx]["teacher_comment"] = mod["comment"]
                all_results[idx]["reviewed_by"] = decision.get("teacher_id", "")

    logger.info(
        "apply_teacher_decision.done",
        action=action,
        modifications_count=len(modifications),
    )

    # ── ⑤ 写回 state ────────────────────────────────────────
    return {"final_results": all_results}


# TODO 节点9：publish_results — 发布批改结果
async def publish_results_node(state: ExamState) -> dict:
    """
    【节点9】将最终批改结果写入数据库，发布给学员。

    核心步骤：
        1. 读取 State —— final_results / submission_id / teacher_id / weak_points
        2. 开启事务，逐题写入 exam_reviews（先删后插，幂等）
        3. 更新 exam_submissions —— status='published'，写入薄弱点 JSON
        4. 汇总得分指标，打完成日志
        5. 返回 structured_output 供上游 API / 前端展示

    写入逻辑（同一事务）：
        exam_reviews     —— 先删后插（幂等），每道题一行；
                           ai_raw_result 保存整题原始 dict JSON 便于回溯
        exam_submissions —— status='published'，写入 weak_points JSON
    """
    # ── ① 读取 State ────────────────────────────────────────
    final_results = state.get("final_results", [])
    submission_id = state["submission_id"]
    teacher_id = (state.get("teacher_decision") or {}).get("teacher_id", "") or None
    weak_points = state.get("weak_points", [])

    # ── ② 开启事务，逐题写入 exam_reviews ────────────────────
    async with AsyncSessionLocal() as session:
        async with session.begin():

            for r in final_results:
                # 先删后插：避免重复发布时产生重复记录
                await session.execute(
                    text("""
                        DELETE FROM exam_reviews
                        WHERE submission_id = :submission_id
                          AND question_id   = :question_id
                    """),
                    {"submission_id": submission_id, "question_id": r["question_id"]},
                )
                await session.execute(
                    text("""
                        INSERT INTO exam_reviews (
                            id, submission_id, question_id, question_type,
                            knowledge_tag, student_answer,
                            ai_score, ai_feedback, ai_raw_result,
                            teacher_score, teacher_comment, final_score,
                            needs_review, reviewed_by, reviewed_at
                        ) VALUES (
                            :id, :submission_id, :question_id, :question_type,
                            :knowledge_tag, :student_answer,
                            :ai_score, :ai_feedback, :ai_raw_result,
                            :teacher_score, :teacher_comment, :final_score,
                            :needs_review, :reviewed_by, NOW()
                        )
                    """),
                    {
                        "id": str(uuid.uuid4()),
                        "submission_id": submission_id,
                        "question_id": r["question_id"],
                        "question_type": r["question_type"],
                        "knowledge_tag": r.get("knowledge_tag", ""),
                        "student_answer": r.get("student_answer", ""),
                        "ai_score": r.get("score", 0),
                        "ai_feedback": r.get("ai_feedback", ""),
                        # 整题原始结果序列化，便于事后审计 / 调试
                        "ai_raw_result": json.dumps(r, ensure_ascii=False),
                        "teacher_score": r.get("teacher_score"),
                        "teacher_comment": r.get("teacher_comment"),
                        "final_score": r.get("final_score", r.get("score", 0)),
                        "needs_review": r.get("needs_review", False),
                        "reviewed_by": teacher_id,
                    },
                )

            # ── ③ 更新 exam_submissions 为已发布 ─────────────────
            await session.execute(
                text("""
                    UPDATE exam_submissions
                    SET status               = 'published',
                        published_at         = NOW(),
                        updated_at           = NOW(),
                        weak_points          = :weak_points,
                        weak_points_summary  = :weak_points_summary
                    WHERE id = :submission_id
                """),
                {
                    "submission_id": submission_id,
                    "weak_points": json.dumps(weak_points, ensure_ascii=False),
                    "weak_points_summary": state.get("weak_points_summary", ""),
                },
            )

    # ── ④ 汇总得分指标，打完成日志 ──────────────────────────
    total_final = sum(r.get("final_score", 0) for r in final_results)
    full_score = sum(r.get("full_score", 0) for r in final_results)

    logger.info(
        "publish_results.done",
        submission_id=submission_id,
        final_score=total_final,
        weak_points_count=len(weak_points),
    )

    # ── ⑤ 返回 structured_output ────────────────────────────
    return {
        "published": True,
        "structured_output": {
            "submission_id": submission_id,
            "final_score": total_final,
            "full_score": full_score,
            "score_rate": round(total_final / full_score, 4) if full_score else 0,
            "weak_points": weak_points,
            "weak_points_summary": state.get("weak_points_summary", ""),
            "published": True,
        },
    }
