# backend/core/memory.py
# =============================================================================
# 多轮对话记忆：Checkpointer 隔离 + thread_id + 滑动窗口 + 摘要压缩
#
# 设计动机：
#   EduAgent 的 QA / Exam / Interview 等 Agent 都依赖 LangGraph 做多轮状态管理。
#   若无统一记忆层，会出现三类问题：
#     1. 不同 Agent 的 State schema 不同，共用一个 MemorySaver 会在 msgpack
#        序列化时字段冲突；
#     2. 上下文无限增长会撑爆 LLM 窗口、抬高成本；
#     3. 纯裁剪会丢掉早期「薄弱点 / 项目背景」等长期有用信息。
#
#   本模块因此提供「短期窗口 + 长期摘要」两层记忆，并统一 thread_id / config：
#
#   ┌──────────────────────────────────────────────────────────────────┐
#   │ 1. Checkpointer 隔离：按 agent_type 各持一个 MemorySaver 单例     │
#   │ 2. thread_id：student_{id}_session_{id}，会话级检查点 key        │
#   │ 3. 滑动窗口：保留最近 N 轮对话，SystemMessage 始终置顶           │
#   │ 4. 摘要压缩：对话达阈值时，用 LLM 增量压缩为学员画像摘要         │
#   └──────────────────────────────────────────────────────────────────┘
#
# 调用关系（典型）：
#   - agents/*/graph.py     → get_memory_saver("qa"|"exam"|"interview")
#   - api/v1/*.py           → build_thread_id / build_config
#   - agents/qa|interview/nodes.py
#         → trim_messages_to_window / should_trigger_summary / compress_to_summary
#
# 演进说明：
#   本地开发用 MemorySaver（进程内，重启丢失）；生产可换成 AsyncPostgresSaver，
#   业务侧仍通过 get_memory_saver / build_config 接入，无需改调用代码。
# =============================================================================

from typing import Optional
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from backend.core.logger import get_logger

logger = get_logger(__name__)

# ── Checkpointer 实例池 ─────────────────────────────────────────────────────
# key = agent_type（如 "qa" / "exam" / "interview"），value = 独立 MemorySaver。
#
# 为何必须按 Agent 隔离：
#   LangGraph 用 msgpack 序列化 State；不同 Agent 的 TypedDict / MessagesState
#   字段集合不同。若共用同一个 MemorySaver，同一进程内后编译的图可能读到
#   另一 Agent 写入的检查点，触发 schema 字段冲突或反序列化失败。
_memory_savers: dict[str, MemorySaver] = {}


def get_memory_saver(agent_type: str = "default") -> MemorySaver:
    """
    获取指定 Agent 类型的 MemorySaver 单例。

    首次调用某 agent_type 时懒创建并缓存；后续同一类型复用同一实例，
    保证同 Agent 内多会话共享同一 checkpointer 后端，仅靠 thread_id 区分。

    本地阶段使用内存存储（进程重启后历史丢失）。
    生产阶段替换为 AsyncPostgresSaver 即可持久化，业务代码无需修改。

    Args:
        agent_type: Agent 标识符，如 "qa" / "exam" / "resume" / "interview"。
                    须与 graph 编译处传入的字符串一致，否则等于另开一套记忆。

    Returns:
        MemorySaver 实例，传给 StateGraph.compile(checkpointer=...)
    """
    if agent_type not in _memory_savers:
        _memory_savers[agent_type] = MemorySaver()
        logger.info("memory.saver_initialized", agent=agent_type)
    return _memory_savers[agent_type]


def build_thread_id(student_id: str, session_id: str) -> str:
    """
    构建 LangGraph Checkpointer 使用的 thread_id。

    thread_id 是检查点的主键：同一 thread_id 连续 ainvoke / astream 会恢复
    上一次的 State；不同 thread_id 互不共享历史。

    格式：student_{student_id}_session_{session_id}
    - 学员维度：便于按用户排查与清理；
    - 会话维度：同一学员多开会话（如多门课、多次面试）互不干扰。

    Exam 场景下 session_id 常取 submission_id，使「一次提交」对应一条检查点链。

    Example:
        build_thread_id("abc123", "xyz789")
        → "student_abc123_session_xyz789"
    """
    return f"student_{student_id}_session_{session_id}"


def build_config(student_id: str, session_id: str) -> dict:
    """
    构建 LangGraph 调用所需的 config 字典。

    LangGraph 约定：检查点相关参数放在 config["configurable"] 下；
    最关键的是 thread_id。本函数封装该样板，避免各 API 手写拼错 key。

    用法：
        config = build_config(student_id, session_id)
        result = await graph.ainvoke(state, config=config)

    Returns:
        {"configurable": {"thread_id": "student_xxx_session_yyy"}}
    """
    return {
        "configurable": {
            "thread_id": build_thread_id(student_id, session_id),
        }
    }


def trim_messages_to_window(
    messages: list[BaseMessage],
    window_size: int = 10,
) -> list[BaseMessage]:
    """
    滑动窗口裁剪：保留最近 window_size 轮对话。

    策略说明：
      - SystemMessage（人设 / 工具说明）始终保留在最前，不计入 window_size；
      - 其余消息视为「对话」，按条数裁剪：1 轮 ≈ 1 Human + 1 AI = 2 条；
      - 只保留对话列表的尾部（最近），丢弃更早的轮次。

    典型用法（见 qa/interview nodes）：
      喂给 LLM 前对 history 做 windowed = trim_messages_to_window(..., 10)，
      控制 prompt 长度；长期信息依赖 summary 字段而非全量历史。

    Args:
        messages:    历史的整消息列表（可含 System / Human / AI 等），不包含最新的HUMANMESSAGE
        window_size: 保留的对话轮数，默认 10 轮 → 最多 20 条非 System 消息

    Returns:
        裁剪后的消息列表：[全部 System...] + [最近的对话...]
        若未超限，原样返回 messages（含顺序）。
    """
    # TODO 1.系统提示与对话分离：系统提示不参与窗口计数，也不被裁掉
    system_messages = [m for m in messages if isinstance(m, SystemMessage)]
    dialogue_messages = [m for m in messages if not isinstance(m, SystemMessage)]
    # TODO 2.获取短期记忆历史【SystemMessage,最近3轮问答对（HumenMessage:AIMessage）】
    # 1 轮对话 ≈ Human + AI 各 1 条；窗口按「轮」配置，实现按「条」截取
    max_dialogue_messages = window_size * 2

    if len(dialogue_messages) <= max_dialogue_messages:
        # 未超出窗口：直接返回原列表，避免无意义的拆分再拼接
        return messages

    # 取对话尾部 = 最近 N 轮；更早的轮次交给摘要机制保留要点
    trimmed = dialogue_messages[-max_dialogue_messages:]

    logger.info(
        "memory.window_trimmed",
        original=len(dialogue_messages),
        kept=len(trimmed),
        window_size=window_size,
    )

    return system_messages + trimmed


def should_trigger_summary(
    messages: list[BaseMessage],
    threshold: int = 10,
) -> bool:
    """
    判断对话条数是否刚好落在「压缩触发点」，决定是否触发摘要压缩。

    触发条件（当前实现）：
      dialogue_count % (threshold * 2) == 0

      其中 dialogue_count 只统计 HumanMessage + AIMessage 条数，
      threshold 表示「轮数」阈值，乘 2 换成「消息条数」。

      例：threshold=10 → 每满 20 条对话消息（约 10 轮）为 True。
      注意：第 0 条时 0 % 20 == 0 也会为 True；调用方通常在图节点里
      结合是否已有新轮次 / 是否已有摘要等业务条件再决定是否真正压缩。

    与 trim_messages_to_window 的分工：
      - trim：控制当次 LLM 输入长度（短期记忆）；
      - summary：把超出窗口的早期信息压缩进学员画像（长期记忆）。

    Args:
        messages:  当前消息列表
        threshold: 触发压缩的轮数阈值，默认 10 轮

    Returns:
        True  → 当前条数落在压缩触发点，建议执行 compress_to_summary
        False → 未到触发点
    """
    # 只计学员与助手的对话消息；SystemMessage 等不参与轮数估算
    dialogue_count = sum(1 for m in messages if isinstance(m, (HumanMessage, AIMessage)))

    # threshold 轮 × 2 条/轮；取模为 0 表示刚好凑满整数倍轮数
    return dialogue_count % (threshold * 2) == 0

# TODO 历史记忆摘要压缩：将历史对话压缩为结构化用户画像摘要。
async def compress_to_summary(
    messages: list[BaseMessage],
    existing_summary: Optional[str] = None,
) -> str:
    """
    作用：将历史对话压缩为结构化学员画像摘要。

    增量压缩：
      传入 existing_summary 时，提示词要求「不要重复已记录内容」，
      只把本次新增对话中的薄弱点 / 项目背景等合并进画像，
      避免摘要随轮次线性膨胀。

    模型选择：
      通过 get_llm("summarize") 取摘要专用 LLM（见 llm_factory），
      与主对话模型解耦，便于单独调温度 / 模型与成本。

    Args:
        messages:         待压缩的历史消息列表（通常已是窗口内或本轮新增）
        existing_summary: 上次的摘要文本；首次压缩传 None

    Returns:
        压缩后的摘要文本（已 strip），供写入 State / DB，供后续轮次注入 prompt
    """
    # 延迟导入：避免模块 import 时强依赖 LLM 工厂（单元测试 / 仅用 checkpointer 场景）
    from langchain_core.messages import HumanMessage as LCHuman
    from backend.core.llm_factory import get_llm

    # 结构化压缩提示：明确「必须保留 / 可选保留 / 可丢弃」，降低摘要噪声
    SUMMARY_PROMPT = """请将以下学员对话压缩为结构化学员画像摘要。

【压缩规则】
必须保留：学员明确不理解的知识点 / 反复出现的薄弱点 / 项目背景新增信息
选择性保留：已掌握知识点（简短标注）/ 学习进度信息
可以丢弃：已在上次摘要记录的内容 / 闲聊 / 已解决且理解的问题

【上一次摘要】
{previous_summary}

【本次新增对话】
{new_conversations}

请直接输出摘要文本，不要加任何前缀。"""

    # 将消息列表展平为「学员：… / AI：…」文本，便于塞进提示词
    # m.text：部分 LangChain 版本提供便捷属性；若不存在或为 callable 则回退 m.content
    conversation_text = "\n".join([
        f"{'学员' if isinstance(m, HumanMessage) else 'AI'}："
        f"{m.text if hasattr(m, 'text') and not callable(m.text) else str(m.content)}"
        for m in messages
        if isinstance(m, (HumanMessage, AIMessage))
    ])

    prompt_text = SUMMARY_PROMPT.format(
        previous_summary=existing_summary or "（无上次摘要）",
        new_conversations=conversation_text,
    )

    llm = get_llm("summarize")
    response = await llm.ainvoke([LCHuman(content=prompt_text)])

    # 部分模型可能返回 list/多模态块，统一转成纯字符串摘要
    summary = (
        response.content if isinstance(response.content, str)
        else str(response.content)
    ).strip()

    logger.info(
        "memory.summary_generated",
        input_messages=len(messages),
        summary_length=len(summary),
    )
    return summary


# ── 本地手动验证入口 ───────────────────────────────────────────────────────
# 直接 python -m backend.core.memory 时可快速验证：
# backend/core/memory.py（末尾追加）

if __name__ == "__main__":
    import asyncio
    import sys
    sys.path.insert(0, str(__file__).split("/backend/")[0])
    from dotenv import load_dotenv
    load_dotenv(".env.local")

    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

    # TODO ── 测试 1：thread_id 格式 ────────────────────────────────────
    tid = build_thread_id("student-uuid-001", "session-uuid-abc")
    cfg = build_config("student-uuid-001", "session-uuid-abc")
    print(f"thread_id : {tid}")
    print(f"config    : {cfg}")
    assert tid == "student_student-uuid-001_session_session-uuid-abc"
    assert cfg["configurable"]["thread_id"] == tid

    # TODO ── 测试 2：滑动窗口裁剪 ─────────────────────────────────────
    messages = [SystemMessage(content="你是教学助手")]
    for i in range(1, 7):   # 模拟 6 轮对话
        messages.append(HumanMessage(content=f"问题{i}"))
        messages.append(AIMessage(content=f"回答{i}"))

    trimmed = trim_messages_to_window(messages, window_size=3)
    dialogue_only = [m for m in trimmed if not isinstance(m, SystemMessage)]

    print(f"\n原始消息数   : {len(messages)}（含1条System + 6轮对话）")
    print(f"裁剪后消息数 : {len(trimmed)}（System始终保留 + 最近3轮）")
    assert len(dialogue_only) == 6                         # 3轮 × 2条
    assert isinstance(trimmed[0], SystemMessage)           # System 在最前
    assert trimmed[1].content == "问题4"                   # 最近3轮从第4轮开始

    # TODO ── 测试 3：摘要压缩触发判断 ─────────────────────────────────
    msgs_9_rounds  = [HumanMessage(content="q")] * 9  + [AIMessage(content="a")] * 9
    msgs_10_rounds = [HumanMessage(content="q")] * 10 + [AIMessage(content="a")] * 10

    print(f"\n9 轮是否触发摘要  : {should_trigger_summary(msgs_9_rounds,  threshold=10)}")
    print(f"10 轮是否触发摘要 : {should_trigger_summary(msgs_10_rounds, threshold=10)}")
    assert not should_trigger_summary(msgs_9_rounds,  threshold=10)
    assert     should_trigger_summary(msgs_10_rounds, threshold=10)

    # TODO ── 测试 4：MemorySaver 隔离 ──────────────────────────────────
    saver_qa      = get_memory_saver("qa")
    saver_exam    = get_memory_saver("exam")
    saver_qa_dup  = get_memory_saver("qa")

    assert saver_qa is not saver_exam       # 不同 Agent 互相独立
    assert saver_qa is saver_qa_dup         # 同一 Agent 返回同一实例（单例）

    print("\n✅ 所有测试通过")

