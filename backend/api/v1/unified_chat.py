# backend/api/v1/unified_chat.py
# =============================================================================
# 统一 AI 助手入口（Unified Chat）
# =============================================================================
# 职责：作为前端「统一对话框」的唯一后端入口，完成：
#   1. 规则前置拦截（问候/感谢/道别/身份/功能询问）→ 零 Token 模板回复
#   2. LLM 意图路由 → 判定应交给哪个 Agent / 是否多 Agent 协同
#   3. 按路由结果分发：
#        - qa          → 流式执行 QA Agent（透传 progress/token/meta）
#        - exam/resume/interview → 推送引导卡片（跳转到对应功能页）
#        - multi_agent → 推送求职全链路 pipeline 计划
#        - clarify     → 推送追问提示
#
# 为什么不在统一入口直接执行 exam/resume/interview？
#   这些 Agent 依赖文件上传、岗位选择等专用 UI，统一对话框无法承接完整交互，
#   因此只做「意图识别 + 引导跳转」，真正执行发生在各自功能页。
#
# SSE 事件类型一览：
#   routing_decision  路由决策结果（agent_type / confidence / reason / execution_mode）
#   progress          QA 流水线进度提示（检索知识库...等）
#   token             文本流（模板回复整段，或 QA Agent 逐字 token）
#   guidance          非 QA 意图的引导消息（含跳转链接）
#   pipeline_plan     多 Agent 协同计划（steps 数组，含各步 label/desc/action_url）
#   meta              QA 回答完毕后的元数据（answer_mode / sources 等）
#   done              流结束信号（前端据此关闭加载态）
#   error             异常（如 QA 图执行失败）
# =============================================================================

import json
import re
from dataclasses import dataclass
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse
from langchain_core.messages import HumanMessage

from backend.core.orchestrator import AgentType, ExecutionMode   # 编排层枚举：Agent 类型 / 执行模式
from backend.core.memory import build_thread_id                  # 按 user_id + session_id 拼检查点 thread_id
from backend.core.llm_factory import get_llm                     # LLM 工厂：按角色名取已配置模型
from backend.dependencies import get_current_user                # JWT/会话认证依赖，注入 current_user
from backend.core.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


# =============================================================================
# 展示与引导配置（前端路由卡片 / 引导跳转用）
# =============================================================================

# AgentType → 中文显示名；routing_decision 事件里的 agent_display 字段用此映射
_AGENT_DISPLAY = {
    AgentType.QA:        "智能问答",
    AgentType.EXAM:      "试卷批改",
    AgentType.RESUME:    "简历审查",
    AgentType.INTERVIEW: "模拟面试",
}

# 非 QA 意图的引导文案与跳转路径。
# exam/resume/interview 需要专门页面（上传文件 / 选岗位），统一入口不直接执行，
# 而是返回 guidance 事件，让前端把用户导到对应功能页。
_GUIDANCE = {
    AgentType.EXAM: {
        "message": "检测到您需要进行试卷批改。请前往「试卷批改」页面上传 Word 格式答卷，AI 将自动完成三轨批改并分析知识薄弱点。",
        "action_label": "前往试卷批改",
        "action_url": "/exam",
    },
    AgentType.RESUME: {
        "message": "检测到您需要进行简历审查。请前往「简历审查」页面上传 PDF 格式简历，AI 将从六个维度进行评分并给出改进建议。",
        "action_label": "前往简历审查",
        "action_url": "/resume",
    },
    AgentType.INTERVIEW: {
        "message": "检测到您需要进行模拟面试。请前往「模拟面试」页面选择目标岗位和技术方向，AI 将进行技术原理与项目深挖双轨考察。",
        "action_label": "前往模拟面试",
        "action_url": "/interview",
    },
}

# QA Agent 各节点 → 进度文案；与 qa.py 节点名保持一致。
# 当 astream_events 收到 on_chain_start 且 node 命中此表时，向前端推 progress。
_PROGRESS_LABELS = {
    "classify_query":        "理解问题中...",
    "load_memory_and_embed": "检索知识库...",
    "retrieve":              "召回相关文档...",
    "rerank":                "精排中...",
    "hyde_generate":         "理解问题中...",
    "multi_query_rewrite":   "改写查询中...",
    "generate_general":      "思考中...",
}

# QA 图里真正产出答案的三个生成节点；只有这些节点的 token 流才推给前端，
# 避免把分类/检索等中间 LLM 调用的输出也当成「答案」展示。
_GENERATE_NODES = {"generate_rag", "generate_direct", "generate_general"}


# =============================================================================
# 规则前置拦截：五类社交 / 元场景（零 Token，不调 LLM）
# =============================================================================
# 设计意图：
#   高频短句（你好、谢谢、再见、你是谁、你能做什么）若每次都走 LLM 路由，
#   既浪费 Token，又可能被误判成 qa/clarify。用规则先挡掉，直接回模板。
#
# 匹配策略：
#   - 问候 / 感谢 / 道别：整句精确匹配（去尾标点 + 小写后与关键词集合比对）
#   - 身份 / 功能询问：正则模糊匹配（允许少量措辞变化）

# 去除末尾空白与常见标点，便于「你好。」「你好！」都能命中「你好」
_STRIP_TAIL_RE = re.compile(r"[\s!！?？。~～,.，。]+$")

# 类别一：问候（你好 / 在吗）—— 精确整句匹配
_HELLO_KEYWORDS = frozenset([
    "你好", "您好", "hi", "hello", "hey", "哈喽", "嗨",
    "在吗", "在不在", "在线吗", "有人吗",
])

# 类别二：感谢 / 肯定反馈（谢谢 / 辛苦了 / 太棒了）—— 精确整句匹配
_THANKS_KEYWORDS = frozenset([
    "谢谢", "感谢", "多谢", "谢了", "非常感谢", "万分感谢",
    "辛苦了", "辛苦", "麻烦了", "不好意思",
    "太棒了", "太好了", "厉害", "厉害了", "牛", "牛啊", "牛逼",
    "好的好的", "明白了", "懂了", "知道了", "收到",
])

# 类别三：道别（再见 / bye）—— 精确整句匹配
_BYE_KEYWORDS = frozenset([
    "再见", "拜拜", "拜", "88", "886", "bye", "goodbye", "byebye",
    "下次见", "下次再聊", "先走了", "先撤了", "溜了", "闪了",
])

# 类别四：身份询问（你是谁 / 介绍你自己）—— 正则；用原文（保留大小写无关，IGNORECASE）
_IDENTITY_RE = re.compile(
    r"(你|您)(是谁|叫什么|的名字|是什么|是.*AI|是.*机器人|是.*助手)"
    r"|介绍.{0,4}(你自己|自己|一下)"
    r"|你是谁"
    r"|你叫(啥|什么名)",
    re.IGNORECASE,
)

# 类别五：功能询问（你能做什么 / 怎么用）—— 正则
_CAPABILITY_RE = re.compile(
    r"(你|您)(能|可以|会).{0,6}(做|帮|干)"
    r"|(你|您).{0,4}(功能|用途|能力|特点)"
    r"|怎么(用|使用)(你|您|这个)?"
    r"|(使用说明|帮助菜单|help|usage)"
    r"|你能帮(我|忙)吗",
    re.IGNORECASE,
)

# HELLO / IDENTITY / CAPABILITY 三类回复共用的「多 Agent 协同」说明尾段，避免文案重复维护
_MULTI_AGENT_TIP = (
    "- **多 Agent 协同**：描述综合需求（如「帮我准备求职」），"
    "AI 将自动串联简历审查 + 模拟面试两个 Agent 协同为您服务\n"
)

# ---------- 五类模板回复 ----------
_REPLY_HELLO = (
    "您好！我是 EduAgent AI 助手。\n\n"
    "我可以帮您：\n"
    "- **技术问答**：直接输入问题，我会从知识库中检索并解答\n"
    "- **试卷批改**：告诉我「我要提交试卷」，AI 完成三轨批改和知识薄弱点分析\n"
    "- **简历审查**：告诉我「帮我看看简历」，AI 给出六维度评分与改进建议\n"
    "- **模拟面试**：告诉我「我要模拟面试」，开启技术双轨考察\n"
    + _MULTI_AGENT_TIP
    + "\n请问有什么可以帮到您？"
)

_REPLY_THANKS = (
    "不客气，很高兴能帮到您！\n\n"
    "如果还有其他问题，随时告诉我，我随时在线。"
)

_REPLY_BYE = (
    "再见！希望今天的学习对您有所帮助，期待下次与您交流。\n\n"
    "祝您学习顺利！"
)

_REPLY_IDENTITY = (
    "我是 **EduAgent AI 助手**，一个面向 IT 教育培训的智能学习辅助系统。\n\n"
    "我由多个专业 Agent 协同构成：\n"
    "- **智能问答 Agent**：基于 RAG 知识库，7x24 即时解答技术问题\n"
    "- **试卷批改 Agent**：AI 三轨并行批改 + 知识薄弱点分析\n"
    "- **简历审查 Agent**：六维度质量评审，提供原文定位的修改建议\n"
    "- **模拟面试 Agent**：技术原理 + 项目深挖双轨考察，生成结构化报告\n"
    + _MULTI_AGENT_TIP
    + "\n有什么可以帮到您吗？"
)

_REPLY_CAPABILITY = (
    "我能为您提供以下功能：\n\n"
    "**单 Agent 直达**\n"
    "- 直接输入技术问题 → 智能问答（RAG 知识库检索）\n"
    "- 「提交试卷批改」 → 上传 Word 答卷，AI 完成批改并分析薄弱点\n"
    "- 「审查我的简历」 → 上传 PDF 简历，六维度评分 + 改进建议\n"
    "- 「开始模拟面试」 → 选择岗位方向，进入双轨面试考察\n\n"
    "**多 Agent 协同**\n"
    + _MULTI_AGENT_TIP
    + "\n直接告诉我您的需求，我会自动路由到最合适的 Agent。"
)


def _pre_filter(text: str) -> str | None:
    """
    规则前置拦截：五类社交 / 元场景命中则返回模板字符串，否则返回 None。

    返回 None 时，调用方继续走 LLM 路由；命中时直接 SSE 推 token + done，
    全程不调用 LLM，零 Token 消耗。

    匹配顺序固定为：问候 → 感谢 → 道别 → 身份 → 功能。
    前三类用规范化后的整句精确匹配；后两类对原文做正则搜索。
    """
    t = text.strip()
    # 转小写并去掉末尾标点，使「你好。」与「你好」等价比对
    t_lower = _STRIP_TAIL_RE.sub("", t.lower())

    # 类别一：问候（精确匹配整句）
    if t_lower in _HELLO_KEYWORDS:
        return _REPLY_HELLO

    # 类别二：感谢（精确匹配整句）
    if t_lower in _THANKS_KEYWORDS:
        return _REPLY_THANKS

    # 类别三：道别（精确匹配整句）
    if t_lower in _BYE_KEYWORDS:
        return _REPLY_BYE

    # 类别四：身份询问（正则；用原文 t，保留完整语义）
    if _IDENTITY_RE.search(t):
        return _REPLY_IDENTITY

    # 类别五：功能询问（正则）
    if _CAPABILITY_RE.search(t):
        return _REPLY_CAPABILITY

    # 五类都未命中 → 交给 LLM 路由
    return None


# =============================================================================
# LLM 路由：把用户输入归到 6 类之一
# =============================================================================
# 替代原 IntentRouter（MiniLM 7 分类 + LLM 兜底）。
# 跨 Agent 路由调用频率低，直接用 LLM 判断即可，无需本地分类模型。

_ROUTE_PROMPT = """判断用户需求应路由到哪个功能。

可选功能：
- qa          : 技术知识问答（用户直接提问，不涉及文件上传）
- exam        : 试卷/作业批改（需上传 Word 答卷，用户提到"批改""作业""提交试卷"等）
- resume      : 简历审查（需上传 PDF 简历，用户提到"简历""帮我看看简历"等）
- interview   : 模拟面试（用户提到"面试""练习面试""模拟面试"等）
- multi_agent : 综合求职准备（用户同时提到简历 + 面试，或"全套""一条龙""求职准备"等）
- clarify     : 意图不明确，无法判断，需要追问

严格按以下 JSON 格式返回，不要有其他内容：
{{"label": "功能名", "reason": "一句话说明判断依据"}}

用户输入：{message}"""

# label → AgentType。multi_agent / clarify 本身不是单一 Agent，用 QA 占位，
# 真正分支靠 label + execution_mode 区分，不依赖 agent_type。
_LABEL_TO_AGENT: dict[str, AgentType] = {
    "qa":          AgentType.QA,
    "exam":        AgentType.EXAM,
    "resume":      AgentType.RESUME,
    "interview":   AgentType.INTERVIEW,
    "multi_agent": AgentType.QA,   # pipeline 入口占位
    "clarify":     AgentType.QA,   # 追问占位
}

# label → ExecutionMode：决定前端展示「单 Agent / 流水线 / 需澄清」
_LABEL_TO_MODE: dict[str, ExecutionMode] = {
    "qa":          ExecutionMode.SINGLE,
    "exam":        ExecutionMode.SINGLE,
    "resume":      ExecutionMode.SINGLE,
    "interview":   ExecutionMode.SINGLE,
    "multi_agent": ExecutionMode.PIPELINE,
    "clarify":     ExecutionMode.CLARIFY,
}

# 合法 label 集合；LLM 若返回未知 label，校验失败后降级为 qa
_VALID_LABELS = frozenset(_LABEL_TO_AGENT.keys())


@dataclass
class _RouteResult:
    """
    LLM 路由结果，字段对齐前端 routing_decision 卡片所需数据。

    Attributes:
        label:          原始分类标签（决定后端分支）
        agent_type:     映射后的 Agent 枚举（引导文案 / 展示名用）
        execution_mode: 执行模式（SINGLE / PIPELINE / CLARIFY）
        confidence:     置信度展示值（LLM 路由无真实置信度，固定 0.85）
        reason:         一句话判断依据，展示在路由卡片上
    """
    label:          str
    agent_type:     AgentType
    execution_mode: ExecutionMode
    confidence:     float
    reason:         str


async def _llm_route(message: str) -> _RouteResult:
    """
    调用 LLM 对用户输入做跨 Agent 路由判断。

    流程：
        1. 取 temperature=0 的 intent 模型，保证分类尽量稳定
        2. 用 _ROUTE_PROMPT 约束只返回 JSON
        3. 解析 label / reason；非法 label 或异常一律降级为 qa
           （降级保证 SSE 流不中断，用户至少能进入问答）

    参数：
        message: 用户原始输入（不做额外清洗，由 Prompt 侧理解）

    返回：
        _RouteResult，供主流程推送 routing_decision 并按 label 分发
    """
    try:
        # intent 角色模型由 llm_factory 按配置注入；temperature=0 降低随机性
        llm = get_llm("intent", temperature=0)
        resp = await llm.ainvoke([
            HumanMessage(content=_ROUTE_PROMPT.format(message=message))
        ])
        raw = resp.text.strip()
        parsed = json.loads(raw)  # 期望形如 {"label": "qa", "reason": "..."}
        label = parsed.get("label", "qa").strip().lower()
        reason = parsed.get("reason", "LLM 路由判断")

        # 模型偶发返回未定义 label → 记日志并降级，避免 KeyError
        if label not in _VALID_LABELS:
            logger.warning("unified_chat.llm_route_unknown_label", label=label, fallback="qa")
            label = "qa"

        logger.info("unified_chat.llm_route_result", label=label, reason=reason)

    except Exception as e:
        # 调用失败 / JSON 解析失败：降级 qa，不抛出让 SSE 中断
        logger.warning("unified_chat.llm_route_failed", error=str(e), fallback="qa")
        label = "qa"
        reason = "路由判断异常，默认转入智能问答"

    return _RouteResult(
        label=label,
        agent_type=_LABEL_TO_AGENT[label],
        execution_mode=_LABEL_TO_MODE[label],
        confidence=0.85,  # 无真实置信度；仅满足前端进度/卡片展示
        reason=reason,
    )


# TODO 请求模型与 SSE 辅助
class UnifiedChatRequest(BaseModel):
    """统一聊天接口请求体。"""
    session_id: str = Field(..., description="会话 ID，与检查点 thread_id 绑定")
    message:    str = Field(..., min_length=1, max_length=2000, description="用户输入，非空且限长")


def _sse(data: dict) -> dict:
    """
    将业务 dict 包装为 sse_starlette 所需事件格式。

    返回 {"data": "<JSON 字符串>"}；ensure_ascii=False 保留中文，
    前端 EventSource 解析 data 字段即可得到 type / content 等业务字段。
    """
    return {"data": json.dumps(data, ensure_ascii=False)}



# TODO 主接口：POST /stream
@router.post("/stream")
async def unified_chat_stream(
    req: UnifiedChatRequest,
    current_user: dict = Depends(get_current_user),
):
    """
    统一 AI 助手流式接口（SSE，text/event-stream）。

    请求：{session_id, message}
    响应：事件序列随路由结果变化，末尾统一推 done。

    主流程：
        Step 0  规则前置拦截 → 命中则 token + done 后 return
        Step 1  LLM 路由 → _RouteResult
        Step 2  推送 routing_decision（前端显示「已转接到 XX」）
        Step 3  按 label 分发：
                3a qa                    → _stream_qa_agent 透传
                3b exam/resume/interview → guidance 引导跳转
                3c multi_agent           → pipeline_plan 求职全链路
                3d clarify（及其他）     → guidance 追问
        Step 4  推送 done
    """

    async def event_generator():
        """异步生成器：按顺序 yield SSE 事件，由 EventSourceResponse 推给客户端。"""

        # ── Step 0：规则前置拦截（零 Token）────────────────────────
        pre_reply = _pre_filter(req.message)
        if pre_reply is not None:
            # 模板整段作为一次 token 事件；前端按普通助手消息渲染
            yield _sse({"type": "token", "content": pre_reply})
            yield _sse({"type": "done"})
            return  # 跳过 LLM 路由与后续分支

        # ── Step 1：LLM 路由判断 ──────────────────────────────────
        decision = await _llm_route(req.message)

        # ── Step 2：推送路由决策卡片 ──────────────────────────────
        yield _sse({
            "type":           "routing_decision",
            "agent_type":     decision.agent_type.value,
            "agent_display":  _AGENT_DISPLAY.get(decision.agent_type, ""),
            "confidence":     round(decision.confidence, 4),
            "reason":         decision.reason,
            "execution_mode": decision.execution_mode.value,
        })

        # ── Step 3：按 label 分发 ──────────────────────────────────
        label = decision.label

        # 3a：技术问答 → 真正跑 QA LangGraph，并透传其流式事件
        if label == "qa":
            async for event in _stream_qa_agent(req, current_user):
                yield event

        # 3b：需专用页面的单 Agent → 只引导，不执行
        elif label in ("exam", "resume", "interview"):
            guidance = _GUIDANCE.get(decision.agent_type, {})
            yield _sse({
                "type":         "guidance",
                "message":      guidance.get("message", "请前往对应功能页面操作"),
                "action_label": guidance.get("action_label", ""),
                "action_url":   guidance.get("action_url", "/dashboard"),
            })

        # 3c：综合求职 → 返回两步 pipeline 计划（简历 → 面试）
        #     统一入口不编排真实子图执行，只把步骤与跳转 URL 交给前端
        elif label == "multi_agent":
            yield _sse({
                "type":     "pipeline_plan",
                "title":    "求职全链路",
                "intro":    "已为您规划「求职全链路」，建议按顺序完成以下两个步骤，"
                            "简历审查结果将作为模拟面试的参考依据。",
                "steps": [
                    {
                        "step":         1,
                        "agent_type":   "resume",
                        "label":        "简历审查",
                        "desc":         "上传 PDF 简历，AI 从六个维度评分并给出带原文定位的改进建议",
                        "action_label": "开始简历审查",
                        "action_url":   "/resume",
                        "tip":          "建议先完成此步骤，审查结果将作为面试的参考依据",
                    },
                    {
                        "step":         2,
                        "agent_type":   "interview",
                        "label":        "模拟面试",
                        "desc":         "基于简历背景，进行技术原理 + 项目深挖双轨考察，生成结构化雷达图报告",
                        "action_label": "开始模拟面试",
                        "action_url":   "/interview",
                        "tip":          "完成简历审查后进行效果更佳",
                    },
                ],
            })

        # 3d：意图不清 → 追问；空 action_* 表示无可跳转按钮
        else:
            yield _sse({
                "type":    "guidance",
                "message": "您的问题我还不太确定应该用哪个功能来帮您，能否描述得更具体一些？"
                           "例如：您是想提问技术知识、提交试卷批改、审查简历，还是进行模拟面试？",
                "action_label": "",
                "action_url":   "",
            })

        # ── Step 4：流结束（qa 分支内部出错提前 return 时不会走到这里，
        #            但正常路径与 3b/3c/3d 都会在此收尾）────────────
        yield _sse({"type": "done"})

    return EventSourceResponse(event_generator())

# TODO QA Agent 流式执行（仅 label == "qa" 时调用）
async def _stream_qa_agent(req: UnifiedChatRequest, current_user: dict):
    """
    在统一入口中流式执行 QA Agent，逻辑对齐 qa.py 的 astream_events 处理。

    读取：
        req.message / req.session_id、current_user["user_id"|"tenant_id"]

    yield 的事件类型：
        progress  节点开始时的阶段提示
        token     生成节点的增量文本
        meta      整段答完后的 answer_mode / sources / confidence
        error     图执行异常时的错误提示（随后 return，由上层再推 done）

    实现要点：
        - 通过 orchestrator 缓存的 QA 图复用，避免每次请求 rebuild
        - thread_id = user_id + session_id，对接 Memory/Checkpoint
        - 只转发 _GENERATE_NODES 的 chat_model_stream，过滤中间推理噪声
    """
    # 懒导入：避免模块加载时强依赖编排器初始化顺序
    from backend.core.orchestrator import get_orchestrator

    orchestrator = get_orchestrator()
    graph = orchestrator._get_agent_graph(AgentType.QA)

    # 检查点 key：同一用户同一 session 可续写对话记忆
    thread_id = build_thread_id(current_user["user_id"], req.session_id)
    initial_state = {
        "messages":   [HumanMessage(content=req.message)],
        "student_id": current_user["user_id"],
        "tenant_id":  current_user["tenant_id"],
        "session_id": req.session_id,
        "course_id":  None,
        "query_type": "PRECISE",  # 默认精确查询；图内 classify_query 可能再改写
    }
    config = {"configurable": {"thread_id": thread_id}}

    # 在生成节点 on_chain_end 时回填，最后统一推 meta
    answer_mode = None
    confidence = 0.0
    sources: list[str] = []

    try:
        # version="v2"：LangGraph 标准事件流（on_chain_start / on_chat_model_stream / on_chain_end）
        async for event in graph.astream_events(initial_state, config=config, version="v2"):
            evt = event["event"]
            # 当前事件所属 LangGraph 节点名；用于过滤进度与 token 来源
            node = event.get("metadata", {}).get("langgraph_node", "")

            # ① 节点开始且有对应文案 → 进度条/状态提示
            if evt == "on_chain_start" and node in _PROGRESS_LABELS:
                yield _sse({"type": "progress", "stage": _PROGRESS_LABELS[node]})

            # ② 答案生成节点的模型流式输出 → 逐字 token
            elif evt == "on_chat_model_stream" and node in _GENERATE_NODES:
                chunk = event["data"].get("chunk")
                if chunk and chunk.content:
                    yield _sse({"type": "token", "content": chunk.content})

            # ③ 生成节点结束 → 捕获元数据（仅非空时更新，防后续空值覆盖）
            elif evt == "on_chain_end" and node in _GENERATE_NODES:
                output = event["data"].get("output", {})
                if output.get("answer_mode"):
                    answer_mode = output["answer_mode"]
                if output.get("sources"):
                    sources = output["sources"]
                confidence = (output.get("structured_output") or {}).get("confidence", confidence)

    except Exception as e:
        logger.error("unified_chat.qa_stream_error", error=str(e), exc_info=True)
        yield _sse({"type": "error", "message": "问答服务异常，请稍后重试"})
        return  # 上层 event_generator 仍会 yield done

    # ④ 有 answer_mode 才推 meta；前端据此展示「引用了 N 篇」等
    if answer_mode:
        yield _sse({
            "type": "meta",
            "answer_mode": answer_mode,
            "confidence": confidence,
            "sources": sources,
        })


if __name__ == "__main__":
    # 本地快速验证前置拦截：期望打印问候模板，而非 None
    print(_pre_filter(text="你好."))
