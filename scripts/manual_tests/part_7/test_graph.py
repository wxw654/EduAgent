# scripts/manual_tests/part_7/test_graph.py
# ─────────────────────────────────────────────────────────────
# 手动测试：模拟面试 Graph 走完一整场（一条案例，真实 LLM + 数据库）
#
# 被测代码：backend/agents/interview/graph.py → build_interview_graph()
#
# 【这一条案例在证明什么】
#   同一 thread_id 连续 ainvoke / astream，从「开始面试」走到「五维报告」。
#   7 个节点全部是生产实现：出题、评估、报告调 LLM；摘要和报告写入 interview_sessions。
#   不 mock 任何业务节点。
#
#   阶段（check_stage_node 固定顺序）：
#     warmup → tech_base → project → closing → finished
#
#   每轮图拓扑（与 graph.py 一致）：
#     START → load_context → check_stage
#                               ├─ finished → generate_report → save_report → save_memory → END
#                               └─ 其他    → evaluate_answer → generate_response → save_memory → END
#
# 【和 API 的对齐方式】
#   1. 先往 interview_sessions 插一条 in_progress（与 POST /sessions 相同）
#   2. 第 1 轮传全量 22 字段 initial_state
#   3. 之后每轮只传 messages + 身份字段，其余靠 MemorySaver 按 thread_id 恢复
#
# 【学员剧本】
#   第 1 轮固定发「[开始面试]」。之后按上一轮结束时的 current_stage 从题库里取下一句。
#   技术题库由首轮 load_context 的 LLM + interview_questions 表生成，题数不固定，
#   因此不写死「第 N 轮必须切到某阶段」，只要求整场最终经过五个阶段并落库。
#   话术避开「结束面试 / 到此为止」等强制结束词，避免跳过中间阶段。
#
# 前置：
#   - .env.local 已配置数据库 与 DEEPSEEK_API_KEY
#   - python scripts/seed_data.py   （至少有 student01，interview_sessions.student_id 有外键）
#
# 运行（项目根目录 EduAgent/）：
#   python scripts/manual_tests/part_7/test_graph.py
#
# 期望：终端按轮打印真实面试官回复，最后
#   === 整场面试工作流: PASS ===
# ─────────────────────────────────────────────────────────────

from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path

# 本文件：EduAgent/scripts/manual_tests/part_7/test_graph.py
# parents[0]=part_7 → [1]=manual_tests → [2]=scripts → [3]=EduAgent
# 必须先把项目根加入 sys.path，后面才能 `from backend...`（脚本不在包内）。
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# Windows 终端默认 GBK，模型回复 / 框线里的中文会触发 UnicodeEncodeError。
# reconfigure 在部分重定向场景不存在，所以先 hasattr 再改。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

# 必须在 import backend.config / dependencies 之前加载，否则 get_settings() 读不到 key。
load_dotenv(ROOT / ".env.local")

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text

from backend.agents.interview.graph import build_interview_graph
from backend.agents.interview.state import InterviewStage
from backend.config import get_settings
from backend.core.logger import configure_logging
from backend.core.memory import build_config, build_thread_id
from backend.dependencies import AsyncSessionLocal

configure_logging()

# 写入 interview_sessions.target_position，也会进 load_context 的出题 Prompt。
POSITION = "AI大模型开发工程师"

# todo单场循环上限，防止图卡在某一阶段死循环（例如题库一直没问完、阶段切不过去）。
# 经验值：TECH_BASE 最多约 12 轮、PROJECT 最多约 14 轮，再加开场和收尾。
# 有真实简历时项目数可能 >2，上限留到 32，避免卡在 project 没走到报告。
MAX_TURNS = 15
# 测试压缩
#MAX_TURNS = 55

# todo两条生产路径的「期望节点序列」。
# 用 graph.astream 吐出的节点名对齐，不 mock 节点、不读内部私有字段。
# PATH_A = 还在面试（check_stage 之后走 evaluate_answer）
# PATH_B = 已结束   （check_stage 之后走 generate_report）
PATH_A = ["load_context", "check_stage", "evaluate_answer", "generate_response", "save_memory"]
PATH_B = ["load_context", "check_stage", "generate_report", "save_report", "save_memory"]

# todo astream 事件里还会混进内部键；只收集这 7 个业务节点，才能和 PATH_A / PATH_B 精确比较。
BUSINESS_NODES = {
    "load_context",
    "check_stage",
    "evaluate_answer",
    "generate_response",
    "generate_report",
    "save_report",
    "save_memory",
}

# 无简历审查记录时，仍把项目塞进 initial_state。
# load_context 没有 resume_review_id 时会保留这份列表，项目阶段才能按真节点深挖。
# 字段名对齐 nodes.py 读 structured_data / resume_projects 的约定。
FALLBACK_PROJECTS = [
    {
        "name": "企业知识库 RAG",
        "role": "后端",
        "tech_stack": ["LangChain", "Milvus"],
        "highlights": ["P95 延迟从 2s 降到 800ms"],
        "description": "企业文档问答，混合检索 + 重排。",
    },
    {
        "name": "LoRA 微调助手",
        "role": "算法",
        "tech_stack": ["PyTorch", "PEFT"],
        "highlights": ["验证集 Rouge-L +4"],
        "description": "7B 底模指令微调，只训低秩旁路。",
    },
]  # 两个项目对应 STAGE_REPLIES[project] 的话术，也对应 check_stage「项目都深挖过」的推进条件。

# 按「上一轮结束时的 current_stage」取下一句学员话。
# 为什么看上一轮阶段：本轮 check_stage 才会推进阶段，学员发言应对的是上一轮面试官刚问的题。
#
# 设计约束：
#   1. 每阶段列表要长过该阶段可能的最大轮数，用尽后 StageScript 会重复最后一句。
#   2. 话术避开「结束面试 / 到此为止」等强制结束词，否则 check_stage 会跳过中间阶段。
#   3. 内容要像合格回答，避免 last_answer_quality=no_answer 导致追问空转。
STAGE_REPLIES: dict[str, list[str]] = {
    # 热身：学员自我介绍。至少 1 轮后 check_stage 才会切到 tech_base。
    InterviewStage.WARMUP.value: [
        "你好，我是李明，Python/PyTorch/LangChain 方向，做过企业知识库 RAG 和 LoRA 微调。",
    ],
    # 技术基础：题库由首轮 LLM 生成，题数不固定，所以准备 12 条不同知识点。
    InterviewStage.TECH_BASE.value: [
        "Transformer 自注意力是 Q 乘 K 转置再除以根号 d_k，softmax 之后乘 V。",
        "RAG 一般是切分、向量化、检索、重排，再把上下文交给 LLM 生成。",
        "LoRA 在注意力投影上加低秩旁路，训练时冻住底模只训 A、B 两个小矩阵。",
        "温度越高采样越随机，越低生成越确定，接近贪心。",
        "Beam search 会保留多个候选前缀，比纯贪心解码更稳，但推理更慢。",
        "评估检索可以用 Recall@K，生成侧再加一版人工满意度抽检。",
        "KV Cache 把已算过的 Key/Value 存下来，解码时不用每步重算前缀。",
        "混合检索通常是稀疏（BM25）加稠密向量，再用 RRF 或重排模型融合。",
        "Cross-Encoder 重排会把 query 和 doc 拼在一起打分，比双塔更准也更贵。",
        "位置编码可以用正弦或 RoPE，RoPE 对长文本外推更友好。",
        "梯度检查点用时间换显存，反向时再重算一遍前向激活。",
        "如果题库还没问完，我补充一下：LayerNorm 一般放在残差分支上做稳定训练。",
    ],
    # 项目深挖：对应 FALLBACK_PROJECTS / 简历里的 RAG 与 LoRA，方便真节点按项目追问。
    InterviewStage.PROJECT.value: [
        "RAG 项目我负责检索链路，上线后 P95 从 2 秒降到 800 毫秒，主要是缓存热 query 和把重排模型量化。",
        "切分按标题层级加 200 token overlap，表格单独抽成 markdown，避免跨块切断。",
        "LoRA 用 7B 底模，rank=16，验证集 Rouge-L 大概提升了 4 个点。",
        "踩过坑是学习率偏大导致遗忘，后来把 lr 降到 1e-4 并加了少量底模数据回放。",
        "两个项目我都更看重量化指标，方便和业务对齐，而不是只讲用了什么框架。",
        "如果还要深挖架构，我会把检索和生成拆成独立服务，方便单独扩容。",
    ],
    # 反问收尾：先问一个业务问题，再明确「没有其它问题」，让 check_stage 走到 finished。
    # 第二句不要写成「结束面试」，否则会走强制结束，可能跳过本阶段最低轮数校验的观感。
    InterviewStage.CLOSING.value: [
        "想请教一下你们线上 RAG 的评测集是怎么建的？",
        "明白了，我没有其它问题了，谢谢面试官。",
    ],
}


# =============================================================================
# 辅助
# =============================================================================


def _section(title: str) -> None:
    """打印案例大标题，方便在长日志里定位本场面试的开始。"""
    print("\n" + "=" * 64)
    print(f"【{title}】")
    print("=" * 64)


def _ok(flag: bool) -> str:
    """布尔断言转终端文案；失败项列表和最终总评共用。"""
    return "PASS" if flag else "FAIL"


def _preview(text: str, limit: int = 80) -> str:
    """单行预览：去掉换行并截断，避免模型长回复把终端刷屏。"""
    text = (text or "").replace("\n", " ")
    return text[:limit] + ("…" if len(text) > limit else "")


def _last_ai_text(messages: list) -> str:
    """
    从终态 messages 里取最后一条面试官回复。

    messages 是整场累加的（MemorySaver 合并 Human/AI），
    从后往前找第一条 AIMessage，才是本轮 generate_response / generate_report 刚产出的话。
    content 正常是 str；个别模型包装成 list 时退化为 str()。
    """
    for msg in reversed(messages or []):
        if isinstance(msg, AIMessage):
            content = msg.content
            return content if isinstance(content, str) else str(content)
    return ""


def _parse_report(raw) -> dict:
    """
    统一 interview_sessions.report 的读法。

    异步驱动 / JSONB 有时已经反序列化成 dict，有时仍是 JSON 字符串；
    空值统一成 {}，后面用 `"overall_score" in db_report` 判断是否真正落库。
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        return json.loads(raw)
    return {}


class StageScript:
    """
    按阶段从 STAGE_REPLIES 顺序取下一句学员话。

    每个阶段有独立游标：切到 project 再切回不会发生（阶段只前进），
    但同一阶段连续多轮时必须按顺序取，避免整场都重复自我介绍。

    用尽则重复该阶段最后一句（比抛异常更稳）：题库偏长时测试仍能继续往前走。
    """

    def __init__(self) -> None:
        # 阶段名 → 下一句下标；只初始化 STAGE_REPLIES 里出现过的阶段。
        self._cursor = {stage: 0 for stage in STAGE_REPLIES}

    def next_message(self, stage: str) -> str:
        """
        取指定阶段的下一句。

        stage 对不上（例如异常值）时退回 tech_base 题库，避免 KeyError 中断整场。
        min(idx, len-1) 保证用尽后钉在最后一句。
        """
        pool = STAGE_REPLIES.get(stage) or STAGE_REPLIES[InterviewStage.TECH_BASE.value]
        idx = self._cursor.get(stage, 0)
        self._cursor[stage] = idx + 1
        return pool[min(idx, len(pool) - 1)]


# =============================================================================
# 前置：学员 / 会话行 / 可选简历
# =============================================================================


async def resolve_student() -> tuple[str, str]:
    """
    解析可写入 interview_sessions 的学员 UUID 与租户。

    student_id 是 users.id 外键。如果随手编一个 UUID，save_memory 做 INSERT/UPSERT
    时会被外键拦住，整场测到一半才爆。必须用 seed 出来的 student01。

    返回：
        (student_id, tenant_id)  tenant_id 来自 settings.default_tenant_id，
        与 seed / API 默认租户一致。
    """
    settings = get_settings()
    tenant_id = settings.default_tenant_id
    async with AsyncSessionLocal() as session:
        uid = (
            await session.execute(
                text("SELECT id::text FROM users WHERE username = 'student01' LIMIT 1")
            )
        ).scalar()
        if not uid:
            raise RuntimeError("users 表缺少 student01，请先运行 python scripts/seed_data.py")
        return str(uid), tenant_id


async def find_resume_review_id(student_id: str) -> str | None:
    """
    有简历审查记录就挂到会话上。

    load_context 看到 resume_review_id 会去读 structured_data 里的项目/技能，
    覆盖 initial_state 里的兜底列表。没有记录则返回 None，走 FALLBACK_PROJECTS。

    表不存在或查询失败时打印原因并返回 None，不中断本脚本
    （本案例的核心是 graph 走通，简历是增强项）。
    """
    try:
        async with AsyncSessionLocal() as session:
            rid = (
                await session.execute(
                    text(
                        "SELECT id::text FROM resume_reviews "
                        "WHERE student_id = :sid "
                        "ORDER BY created_at DESC LIMIT 1"
                    ),
                    {"sid": student_id},
                )
            ).scalar()
            return str(rid) if rid else None
    except Exception as exc:
        print(f"  查询 resume_reviews 跳过: {exc}")
        return None


async def insert_session_row(
    *,
    student_id: str,
    tenant_id: str,
    session_id: str,
    resume_review_id: str | None,
) -> str:
    """
    与 POST /interview/sessions 一样先插一条 in_progress 行。

    为什么必须先插：
        save_report_node 对 interview_sessions 做 UPDATE（按 thread_id），
        没有前置行就更新 0 行，终态断言 db_ok 会失败。
        save_memory 是 UPSERT，但报告路径依赖已有会话行。

    返回：
        thread_id  MemorySaver / 查库共用的会话键，格式见 build_thread_id。
    """
    thread_id = build_thread_id(student_id, session_id)
    async with AsyncSessionLocal() as session:
        await session.execute(
            text("""
                INSERT INTO interview_sessions
                    (id, tenant_id, student_id, session_id, thread_id,
                     target_position, resume_review_id, status)
                VALUES
                    (:id, :tenant_id, :student_id, :session_id, :thread_id,
                     :target_position, :resume_review_id, 'in_progress')
            """),
            {
                "id":               str(uuid.uuid4()),
                "tenant_id":        tenant_id,
                "student_id":       student_id,
                "session_id":       session_id,
                "thread_id":        thread_id,
                "target_position":  POSITION,
                "resume_review_id": resume_review_id,
            },
        )
        await session.commit()
    return thread_id


async def fetch_session_row(thread_id: str) -> dict | None:
    """
    读落库后的会话：status / 分数 / 报告 / 摘要 / 结束时间。

    整场跑完后用来对照 State 里的 report，确认 save_report 真的写进了 DB，
    而不是只停在内存 State。查不到返回 None，断言里按失败处理。
    """
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                text("""
                    SELECT status, overall_score, report, summary, finished_at
                    FROM interview_sessions
                    WHERE thread_id = :tid
                """),
                {"tid": thread_id},
            )
        ).mappings().first()
    return dict(row) if row else None


def make_initial_state(
    *,
    student_id: str,
    tenant_id: str,
    session_id: str,
    resume_review_id: str | None,
) -> dict:
    """
    与 POST /sessions 对齐的全量 InterviewState（约 22 个字段）。

    只在第 1 轮传入。之后 MemorySaver 按 thread_id 恢复，聊天轮只补 messages + 身份字段。

    关键约定：
        messages          固定「[开始面试]」，generate_response 热身节点认这个开场标记。
        total_turn_count  必须是 0，load_context 据此走「首轮初始化」（出题 + 读简历）。
        current_stage     从 warmup 起，后续由 check_stage 推进，测试不要手改。
        resume_projects   深拷贝兜底项目；有 resume_review_id 时会被 load_context 覆盖。
        max_turns         40 大于本脚本 MAX_TURNS=32，避免图自己先因轮数上限强制结束。
    """
    return {
        "messages":            [HumanMessage(content="[开始面试]")],
        "student_id":          student_id,
        "tenant_id":           tenant_id,
        "session_id":          session_id,
        "target_position":     POSITION,
        "resume_review_id":    resume_review_id,
        "resume_projects":     [dict(p) for p in FALLBACK_PROJECTS],
        "resume_skills":       ["Python", "PyTorch", "LangChain"],
        "current_stage":       InterviewStage.WARMUP.value,
        "stage_turn_count":    0,
        "total_turn_count":    0,
        "max_turns":           40,
        "question_bank":       [],
        "current_question":    None,
        "projects_asked":      [],
        "last_answer_quality": "adequate",
        "followup_count":      0,
        "existing_summary":    None,
        "should_summarize":    False,
        "report":              None,
        "fallback_used":       False,
        "structured_output":   None,
    }


async def run_one_turn(graph, payload: dict, config: dict) -> tuple[dict, list[str]]:
    """
    跑一轮生产图，返回（完整 State，本轮节点轨迹）。

    为什么用 astream 而不是 ainvoke：
        ainvoke 只给终态，看不出本轮走了 PATH_A 还是 PATH_B。
        astream 每个节点产出 {节点名: 增量}，过滤 BUSINESS_NODES 就能记下轨迹。
        节点函数仍是 graph.py 注册的原实现，没有替换、没有 mock。

    为什么还要 aget_state：
        astream 事件里是增量，不是合并后的完整 State。
        checkpointer 里的 snapshot.values 才和 API 里 ainvoke 的终态一致。

    参数：
        graph    build_interview_graph() 的编译结果
        payload  第 1 轮=全量 State；之后=messages + 身份三件套
        config   build_config 生成，带 thread_id，MemorySaver 靠它续上轮
    """
    trace: list[str] = []
    async for event in graph.astream(payload, config=config):
        for name in event:
            if name in BUSINESS_NODES:
                trace.append(name)
    snapshot = await graph.aget_state(config)
    return snapshot.values, trace


# =============================================================================
# 唯一案例
# =============================================================================


async def test_full_interview_workflow() -> bool:
    """
    一条案例 = 一场完整模拟面试（真实 LLM + 真实写库）。

    不 mock 任何业务节点。阶段切点随题库长度浮动，因此不写死「第 N 轮必须是某阶段」，
    只断言整场最终经过五个阶段、路径分叉正确、报告落库。

    断言清单：
      1. first_ok        第 1 轮结束后仍停在 warmup（开场不应直接切阶段）
      2. stages_seen_ok  序列里出现过 warmup / tech_base / project / closing / finished
      3. finished_ok     最后记录的阶段是 finished（没有卡在中间）
      4. dialogue_ok     finished 之前每一轮节点轨迹 == PATH_A
      5. report_path_ok  结束那一轮节点轨迹 == PATH_B
      6. report_ok       终态 report.overall_score 是 int，且面试官结束语非空
      7. db_ok           interview_sessions 已 finished，分数和报告已落库
    """
    # ── 前置：没 key 就不要开跑，避免前几轮空转后再在出题节点失败 ──
    settings = get_settings()
    if not (settings.deepseek_api_key or "").strip():
        raise RuntimeError(".env.local 未配置 DEEPSEEK_API_KEY，无法调用真实 LLM")

    # ── 对齐 API：先有学员 + 会话行，再编译图 ──
    student_id, tenant_id = await resolve_student()
    resume_review_id = await find_resume_review_id(student_id)
    session_id = str(uuid.uuid4())
    thread_id = await insert_session_row(
        student_id=student_id,
        tenant_id=tenant_id,
        session_id=session_id,
        resume_review_id=resume_review_id,
    )
    # config 里的 thread_id 必须和上面 INSERT 的一致，否则 checkpointer 与 DB 对不上。
    config = build_config(student_id, session_id)
    graph = build_interview_graph()
    script = StageScript()

    _section("整场面试工作流（真实 LLM + 数据库，1 个案例）")
    print(f"  岗位           : {POSITION}")
    print(f"  student_id     : {student_id}")
    print(f"  session_id     : {session_id}")
    print(f"  thread_id      : {thread_id}")
    print(f"  resume_review  : {resume_review_id or '无（使用 initial_state 里的兜底项目）'}")
    print("  阶段顺序       : warmup → tech_base → project → closing → finished")
    print()

    # 每轮结束后记录：阶段名（看切没切对）+ 节点轨迹（看走了哪条路径）
    actual_stages: list[str] = []
    path_traces: list[list[str]] = []
    result: dict = {}

    # TODO  ── 第 1 轮：全量 State，对应 POST /sessions ──
    # load_context 会打 LLM 出题、读简历；generate_response 出开场白。
    # 本轮不应进入 finished，轨迹应是 PATH_A。
    result, trace = await run_one_turn(
        graph,
        make_initial_state(
            student_id=student_id,
            tenant_id=tenant_id,
            session_id=session_id,
            resume_review_id=resume_review_id,
        ),
        config,
    )
    actual_stages.append(result.get("current_stage"))
    path_traces.append(trace)
    _print_turn(1, "[开始面试]", "系统开场，load_context 会打 LLM 出题 + 读库", result, trace)

    # TODO ── 后续轮：只传增量，对应 POST /sessions/{id}/chat ──
    # 其余字段（题库、阶段、追问次数）全部靠 MemorySaver 按 thread_id 恢复。
    for index in range(2, MAX_TURNS + 1):
        # 上一轮已经 finished：说明报告路径刚跑完，不要再 invoke，否则会再生成一份报告。
        if result.get("current_stage") == InterviewStage.FINISHED.value:
            break

        # 学员回答的是「上一轮面试官刚问的题」，所以按上一轮阶段取剧本。
        prev_stage = result.get("current_stage") or InterviewStage.WARMUP.value
        message = script.next_message(prev_stage)
        payload = {
            "messages":   [HumanMessage(content=message)],
            "student_id": student_id,
            "session_id": session_id,
            "tenant_id":  tenant_id,
        }
        result, trace = await run_one_turn(graph, payload, config)
        actual_stages.append(result.get("current_stage"))
        path_traces.append(trace)
        _print_turn(index, message, f"上一轮阶段={prev_stage}，按该阶段取学员回复", result, trace)

    # TODO ── 收证：内存 State + 数据库行 ──
    db_row = await fetch_session_row(thread_id)
    db_report = _parse_report((db_row or {}).get("report"))
    state_report = result.get("report") or {}
    last_reply = _last_ai_text(result.get("messages") or [])
    bank = result.get("question_bank") or []
    asked = sum(1 for q in bank if q.get("asked"))

    # 1) 首轮必须停在热身。若直接跳到 tech_base，说明 check_stage 把开场当成了已自我介绍。
    first_ok = actual_stages[0] == InterviewStage.WARMUP.value

    # 2) 五个阶段都要在序列里出现过。允许同一阶段连续多轮（题库长），但不允许缺段。
    required = [
        InterviewStage.WARMUP.value,
        InterviewStage.TECH_BASE.value,
        InterviewStage.PROJECT.value,
        InterviewStage.CLOSING.value,
        InterviewStage.FINISHED.value,
    ]
    stages_seen_ok = all(s in actual_stages for s in required)

    # 3) 最后一项必须是 finished；否则 MAX_TURNS 用尽仍卡在中间阶段。
    finished_ok = actual_stages[-1] == InterviewStage.FINISHED.value

    # 4/5) 路径分叉：finished 之前全部 PATH_A；刚切到 finished 的那一轮必须 PATH_B。
    # 若没走到 finished，dialogue_traces 取全部轨迹，dialogue_ok 仍可检查「有没有误走报告」。
    dialogue_traces = path_traces[:-1] if finished_ok else path_traces
    dialogue_ok = all(t == PATH_A for t in dialogue_traces)
    report_path_ok = finished_ok and path_traces[-1] == PATH_B

    # 6) 报告在 State 里成型，且结束语不是空字符串（generate_report 应追加一条 AI 消息）。
    report_ok = (
        isinstance(state_report, dict)
        and isinstance(state_report.get("overall_score"), int)
        and bool(last_reply.strip())
    )

    # 7) save_report 把 status / 分数 / JSON 报告 / finished_at 一并写下。
    db_ok = (
        db_row is not None
        and db_row.get("status") == "finished"
        and db_row.get("finished_at") is not None
        and isinstance(db_row.get("overall_score"), int)
        and "overall_score" in db_report
    )

    ok = (
        first_ok
        and stages_seen_ok
        and finished_ok
        and dialogue_ok
        and report_path_ok
        and report_ok
        and db_ok
    )

    # 汇总：先打观测数据，失败时再拆 7 条断言，避免只看到一个 FAIL 却不知道卡在哪。
    print("-" * 64)
    print(f"  阶段序列       : {actual_stages}")
    print(f"  题库           : {len(bank)} 道，已问 {asked} 道")
    print(f"  终态总轮数     : {result.get('total_turn_count')}")
    print(f"  State 综合分   : {state_report.get('overall_score')}")
    print(f"  DB status      : {(db_row or {}).get('status')}")
    print(f"  DB 综合分      : {(db_row or {}).get('overall_score')}")
    print(f"  DB 已写报告    : {bool(db_report)}")
    print(f"  最后一轮轨迹   : {path_traces[-1] if path_traces else []}")
    print(f"  结果           : {_ok(ok)}")
    if not ok:
        print("  失败项：")
        print(f"    首轮 warmup          : {_ok(first_ok)}")
        print(f"    五阶段都出现         : {_ok(stages_seen_ok)}")
        print(f"    收尾 finished        : {_ok(finished_ok)}")
        print(f"    对话轮 PATH_A        : {_ok(dialogue_ok)}")
        print(f"    结束轮 PATH_B        : {_ok(report_path_ok)}")
        print(f"    State 报告           : {_ok(report_ok)}")
        print(f"    DB 落库              : {_ok(db_ok)}")
    return ok


def _print_turn(index: int, message: str, note: str, result: dict, trace: list[str]) -> None:
    """
    打印单轮 I/O，方便对照真实模型回复和阶段切换。

    字段含义：
        阶段 / 总轮 / 阶段轮  来自 check_stage + evaluate_answer 写回的计数器
        质量                  last_answer_quality，影响下一轮追问还是换题
        轨迹                  本轮 BUSINESS_NODES 顺序，应对齐 PATH_A 或 PATH_B
        当前题                技术题看 content，项目题看 project_name
    """
    stage = result.get("current_stage")
    reply = _last_ai_text(result.get("messages") or [])
    q = result.get("current_question") or {}
    q_preview = q.get("content") or q.get("project_name") or "-"
    print(
        f"  [{index:02d}] 阶段={stage:<10}  "
        f"总轮={result.get('total_turn_count')}  "
        f"阶段轮={result.get('stage_turn_count')}  "
        f"质量={result.get('last_answer_quality')}"
    )
    print(f"       学员   : {_preview(message, 56)}")
    print(f"       说明   : {note}")
    print(f"       轨迹   : {' → '.join(trace)}")
    print(f"       当前题 : {_preview(str(q_preview), 56)}")
    print(f"       面试官 : {_preview(reply, 96)}")
    print()


# =============================================================================
# 入口
# =============================================================================


async def main() -> None:
    """
    脚本入口：跑唯一案例，按结果决定进程退出码。

    两类失败要分开打印：
      - 异常（没 key、没 student01、DB 连不上）：前置或运行异常
      - 返回 False：图跑完了但断言没过（阶段缺失 / 路径不对 / 没落库）
    两种都 SystemExit(1)，方便 CI 或手工脚本判断成败。
    """
    try:
        ok = await test_full_interview_workflow()
    except Exception as exc:
        print()
        print("=" * 64)
        print(f"=== 整场面试工作流: FAIL（前置或运行异常）===")
        print(f"  {exc}")
        print("=" * 64 + "\n")
        raise SystemExit(1) from exc

    print()
    print("=" * 64)
    print(f"=== 整场面试工作流: {_ok(ok)} ===")
    print("=" * 64 + "\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    # 整场是 async（DB + LangGraph astream），必须用 asyncio.run 起事件循环。
    asyncio.run(main())
