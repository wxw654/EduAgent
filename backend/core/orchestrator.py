# backend/core/orchestrator.py
# =============================================================================
# Orchestrator：Agent 编排服务（核心调度层）
# =============================================================================
# 在整体架构中的位置：
#   API 层（unified_chat / 各功能页接口）
#       ↓  组装 AgentRequest
#   Orchestrator（本文件）← 统一入口 handle()
#       ↓  按模式分发
#   各 Agent 的 LangGraph 图（qa / exam / resume / interview）
#
# 核心职责：
#   1. 接收 API 层标准化请求（AgentRequest）
#   2. 按执行模式分发：
#        - SINGLE   ：单 Agent 直达（最常见，如纯问答）
#        - PIPELINE ：多 Agent 串联（如求职全链路：简历 → 面试）
#        - CLARIFY  ：澄清对话（本文件预留枚举；实际追问多在 unified_chat 完成）
#   3. 统一出参为 AgentResponse，成功失败都不向上抛未处理异常
#   4. 懒加载各 Agent 图，避免应用启动时一次性 import/compile 全部图
#
# 设计要点：
#   - 单 Agent 与 Pipeline 中的「每一步」都复用 _run_single_agent，避免两套调用逻辑
#   - Pipeline 中前序 Agent 的 structured 会写入 current_context，供后序 Agent 使用
#   - Pipeline 某步失败或门槛不达标时：保留已完成步骤结果，break 终止后续，不丢前序成果
# =============================================================================

from __future__ import annotations

import asyncio
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage

from backend.core.logger import get_logger
from backend.core.retry import with_retry          # 重试降级装饰器（来自 3.5，不在本章重讲）
from backend.core.exceptions import (               # 统一异常体系（来自 3.3，不在本章重讲）
    AgentExecutionError,
    PipelineError,
    IntentRouteError,
)

logger = get_logger(__name__)



# TODO 枚举：执行模式 & Agent 类型
class ExecutionMode(str, Enum):
    """
    执行模式：决定一个请求「怎么跑」。

    继承 str 的好处：可直接与 JSON / SSE 字符串字段互转，无需 .value 再包一层。
    注意：本文件 handle() 目前主要区分 pipeline_mode True/False；
    CLARIFY 更多由上层 unified_chat 的意图路由产出并推送追问事件。
    """
    SINGLE   = "single"     # 单 Agent 直达（最常见）
    PIPELINE = "pipeline"   # 多 Agent 串联（如求职全链路）
    CLARIFY  = "clarify"    # 澄清对话（意图不明，需追问）


class AgentType(str, Enum):
    """
    四个业务 Agent 的类型标识。

    与前端路由、引导卡片、Pipeline 步骤定义保持同一套字符串，
    避免「后端枚举值 ≠ 前端 path / display key」导致分发错误。
    """
    QA        = "qa"         # 智能问答（第 5 章）
    EXAM      = "exam"       # 试卷批改（第 6 章）
    RESUME    = "resume"     # 简历审查（第 4 章）
    INTERVIEW = "interview"  # 模拟面试（第 7 章）


# TODO 统一入参 / 出参 Schema

class AgentRequest(BaseModel):
    """
    所有 Agent 请求的统一入参 Schema。

    无论来自 unified_chat、简历页还是面试页，最终都应收敛成此结构，
    这样 Orchestrator 只需理解一种请求，不必为每个入口写一套参数解析。

    字段说明：
        student_id    学员身份，写入 State，也用于拼 thread_id
        tenant_id     多租户隔离；默认 tenant_default，便于单租户演示
        session_id    会话维度；与 student_id 一起构成 Checkpointer 线程键
        agent_type    目标 Agent；单 Agent 模式直接用它取图
        user_message  用户原始文本；会包成 HumanMessage 放进 messages
        context       附加上下文（文件路径、resume_review_id、pipeline_key 等）
                      会被 **展开进 LangGraph initial_state，键名需与各 Agent State 对齐
        pipeline_mode True 时走 _run_pipeline；False 走 _run_single_agent
    """
    student_id:    str = Field(..., description="发起请求的学员 ID")
    tenant_id:     str = Field(default="tenant_default", description="租户 ID")
    session_id:    str = Field(..., description="会话 ID，用于 thread_id 拼接")
    agent_type:    AgentType = Field(..., description="目标 Agent 类型")
    user_message:  str = Field(..., description="用户输入的原始文本")
    context:       dict[str, Any] = Field(default_factory=dict, description="附加上下文（文件路径/历史数据等）")
    pipeline_mode: bool = Field(default=False, description="是否强制走串联 Pipeline")

    @property
    def thread_id(self) -> str:
        """
        LangGraph Checkpointer（如 MemorySaver）使用的线程 ID。

        格式必须与各 Agent 内部 build_thread_id 约定一致，
        否则同一次对话无法命中历史检查点，记忆会「丢失」。
        """
        return f"student_{self.student_id}_session_{self.session_id}"


class AgentResponse(BaseModel):
    """
    所有 Agent 响应的统一出参 Schema。

    API 层只依赖本结构，不必感知各 Agent State 字段差异：
        success        业务是否成功（Pipeline 场景下「任一步成功」也可为 True）
        agent_type     实际执行的 Agent（便于前端展示来源）
        content        面向用户的主文本（问答回答、报告摘要等）
        structured     结构化结果（评分、薄弱点、步骤明细等），无则为 None
        fallback_used  是否触发了重试链中的降级路径（来自 with_retry / Agent 内部标记）
        error_msg      失败时的内部错误信息（可记日志；展示给用户宜用 content 友好文案）
        metadata       扩展位：耗时、trace_id 等非核心字段可放这里
    """
    success:       bool = Field(..., description="执行是否成功")
    agent_type:    AgentType = Field(..., description="实际执行的 Agent 类型")
    content:       str = Field(default="", description="主要文本响应内容")
    structured:    Optional[dict[str, Any]] = Field(default=None, description="结构化数据（评分/报告等）")
    fallback_used: bool = Field(default=False, description="是否触发了降级处理")
    error_msg:     Optional[str] = Field(default=None, description="失败时的错误信息")
    metadata:      dict[str, Any] = Field(default_factory=dict, description="附加元数据")


class PipelineResult(BaseModel):
    """
    多 Agent 串联 Pipeline 的「聚合前」中间结果。

    steps    ：按执行顺序排列的每步 AgentResponse（含失败步）
    combined ：预留给更复杂聚合逻辑的字典；当前主聚合在 _aggregate_pipeline 内完成
    """
    steps:    list[AgentResponse] = Field(default_factory=list, description="各步骤结果列表")
    combined: dict[str, Any] = Field(default_factory=dict, description="聚合后的最终数据")


# TODO Orchestrator 主体

class Orchestrator:
    """
    Agent 调度服务。

    职责：
        - 单 Agent 模式：直接调用对应 Agent 的 LangGraph 图
        - 串联 Pipeline 模式：按顺序调用多个 Agent，前序输出注入后序输入
        - 澄清对话模式：枚举已预留；追问交互主要由 API 层路由完成

    所有 Agent 图在首次使用时懒加载，避免启动时全量加载占用资源。
    模块级通过 get_orchestrator() 提供单例，供 FastAPI Depends 注入。
    """

    def __init__(self):
        # Agent 图注册表（懒加载缓存）
        # key   = AgentType
        # value = 编译后的 LangGraph（可 ainvoke / astream）
        self._agent_graphs: dict[AgentType, Any] = {}

        # 串联 Pipeline 定义：pipeline_key → Agent 执行顺序
        # 前端或 API 通过 request.context["pipeline_key"] 选择走哪条链路；
        # 未指定时默认 "job_preparation"（求职全链路）。
        self._pipelines: dict[str, list[AgentType]] = {
            "job_preparation": [AgentType.RESUME, AgentType.INTERVIEW],  # 先审简历，再模拟面试
        }

        logger.info("orchestrator.initialized")

    def _get_agent_graph(self, agent_type: AgentType) -> Any:
        """
        懒加载并缓存某个 Agent 的 LangGraph 编译图。

        为什么懒加载？
            - 各 Agent 的 build_*_graph 往往依赖 LLM、向量库、工具注册等，
              启动时全部 build 会拖慢冷启动、放大失败面。
            - 多数请求只打一个 Agent，没必要预热四个图。

        读取/写入：self._agent_graphs
        副作用：首次命中时动态 import 对应章节的 graph 模块并 build。
        异常：未知 AgentType → ValueError（防御性分支，正常 Enum 不会走到）。
        """
        if agent_type not in self._agent_graphs:        # 缓存未命中 → 首次加载
            if agent_type == AgentType.QA:
                from backend.agents.qa.graph import build_qa_graph          # 第 5 章
                self._agent_graphs[agent_type] = build_qa_graph()

            elif agent_type == AgentType.EXAM:
                from backend.agents.exam.graph import build_exam_graph      # 第 6 章
                self._agent_graphs[agent_type] = build_exam_graph()

            elif agent_type == AgentType.RESUME:
                from backend.agents.resume.graph import build_resume_graph  # 第 4 章
                self._agent_graphs[agent_type] = build_resume_graph()

            elif agent_type == AgentType.INTERVIEW:
                from backend.agents.interview.graph import build_interview_graph  # 第 7 章
                self._agent_graphs[agent_type] = build_interview_graph()

            else:
                # 理论上 Enum 已穷尽；保留分支防止未来扩展漏改
                raise ValueError(f"未知 AgentType: {agent_type}")

            logger.info(
                "orchestrator.agent_graph_loaded",
                agent_type=agent_type.value,
            )

        return self._agent_graphs[agent_type]           # 命中缓存或刚写入后返回同一图对象

    async def handle(self, request: AgentRequest) -> AgentResponse:
        """
        统一请求处理入口（对外主 API）。

        读取：
            request.pipeline_mode  — True → Pipeline；False → 单 Agent
            request.agent_type / student_id — 日志与失败回包用
        返回：
            始终返回 AgentResponse；内部异常被吞掉并转成 success=False，
            避免异常穿透到 FastAPI 变成未包装 500（除非上层另有中间件）。

        流程：
            1. 打 handle_start 结构化日志
            2. pipeline_mode？→ _run_pipeline + _aggregate_pipeline
               否则 → _run_single_agent
            3. 任一未捕获异常 → 友好 content + error_msg 失败响应
        """
        logger.info(
            "orchestrator.handle_start",
            agent_type=request.agent_type.value,
            student_id=request.student_id,
            pipeline_mode=request.pipeline_mode,
        )

        try:
            if request.pipeline_mode:                    # 强制串联模式
                # 典型触发：前端「求职全流程辅导」按钮直接打开 pipeline_mode=True
                result = await self._run_pipeline(request)        # 跑多 Agent（8.3）
                return self._aggregate_pipeline(result, request)  # 聚合成统一响应（8.3）
            else:                                        # 默认：单 Agent 直达
                return await self._run_single_agent(request)

        except Exception as e:                           # 兜底：任何异常都转成失败响应，不抛给上层
            logger.error(
                "orchestrator.handle_failed",
                agent_type=request.agent_type.value,
                error=str(e),
                exc_info=True,
            )
            return AgentResponse(
                success=False,
                agent_type=request.agent_type,
                content="系统处理请求时遇到问题，请稍后再试。",  # 给用户的友好兜底文案
                error_msg=str(e),                        # 内部诊断信息；勿直接原样展示给终端用户
            )

    async def _run_single_agent(self, request: AgentRequest) -> AgentResponse:
        """
        单 Agent 直达模式：调用目标 Agent 的 LangGraph 图一次。

        读取 request：
            agent_type / user_message / student_id / tenant_id / session_id / context
        返回：
            AgentResponse —— 从最终 State 抽取：
                content         ← messages[-1] 文本
                structured      ← structured_output（若有）
                fallback_used   ← fallback_used（默认 False）

        可靠性：
            用 with_retry(agent_type=...) 包装 ainvoke，
            自动走「重试 → 降级 → 系统兜底」三层策略（实现见 3.5）。

        State 约定：
            initial_state 必须包含 messages + 身份三件套；
            context 以 **kwargs 方式平铺进 State，因此 context 的 key
            必须与目标 Agent 的 TypedDict / State 字段名一致。
        """
        graph = self._get_agent_graph(request.agent_type)    # 懒加载取出目标 Agent 图

        # 构建 LangGraph 输入 State：统一三件套 + context 展开
        initial_state = {
            "messages": [HumanMessage(content=request.user_message)],  # 本轮用户消息
            "student_id": request.student_id,
            "tenant_id": request.tenant_id,
            "session_id": request.session_id,
            **request.context,                           # 如 file_path、resume_review_id 等
        }

        # LangGraph 运行配置：thread_id 决定 Checkpointer 读写哪条会话记忆
        config = {
            "configurable": {
                "thread_id": request.thread_id,
            }
        }

        @with_retry(agent_type=request.agent_type.value)  # 套上三层兜底（重试→降级→系统兜底）
        async def _invoke():
            return await graph.ainvoke(initial_state, config=config)  # 真正跑 Agent 图

        result_state = await _invoke()                   # 失败时由 with_retry 处理或再抛出
        # print(f'result_state66666 = {result_state}')

        # 从最终 State 提取主文本：取 messages 最后一条
        # 兼容 LC 消息对象的 .text 属性与 .content（可能是 str 或多模态 list）
        last_message = result_state["messages"][-1]
        content = last_message.text if hasattr(last_message, "text") else str(last_message.content)

        return AgentResponse(
            success=True,
            agent_type=request.agent_type,
            content=content,                             # 主文本响应
            structured=result_state.get("structured_output"),   # 报告/评分等结构化字段
            fallback_used=result_state.get("fallback_used", False),  # Agent 内部是否标记降级
        )

    async def _run_pipeline(self, request: AgentRequest) -> PipelineResult:
        """
        多 Agent 串联 Pipeline 模式。

        读取：
            request.context["pipeline_key"]  — 选哪条链路，默认 job_preparation
            以及 student_id / tenant_id / session_id / user_message / context
        返回：
            PipelineResult(steps=[...]) —— 尚未拼成最终面向用户的 AgentResponse

        上下文传递约定：
            每步成功且有 structured 时写入：
                current_context[f"{agent_type.value}_result"] = structured
            简历步额外映射：
                review_id → resume_review_id（Interview Agent 期望的 key）
            简历加权分 < 60：视为门槛未达标，break，不进入面试

        隔离约定：
            每步 session_id = f"{原 session_id}_step{idx}"
            避免多步共用同一个 Checkpointer thread 导致状态串台。

        失败策略：
            某步 success=False → 记录 warning，break；已 append 的前序 steps 保留。
        """
        # 根据 context 中的 pipeline_key 选择对应 Pipeline（默认求职全链路）
        pipeline_key = request.context.get("pipeline_key", "job_preparation")

        if pipeline_key not in self._pipelines:          # 未知 key → 抛 PipelineError（来自 3.3）
            raise PipelineError(f"未知 Pipeline 类型: {pipeline_key}")

        agent_sequence = self._pipelines[pipeline_key]   # 该 Pipeline 的 Agent 执行顺序
        result = PipelineResult()                        # 收集各步 AgentResponse

        # 可变累积上下文：初始拷贝请求 context，逐步注入前序 structured
        current_context = dict(request.context)

        for idx, agent_type in enumerate(agent_sequence):  # 按序执行每个 Agent
            # 为这一步构造独立 AgentRequest：
            #   - session_id 加 _step{idx}，隔离 Checkpointer
            #   - pipeline_mode=False，防止单步内再次进入 Pipeline（递归）
            step_request = AgentRequest(
                student_id=request.student_id,
                tenant_id=request.tenant_id,
                session_id=f"{request.session_id}_step{idx}",
                agent_type=agent_type,
                user_message=request.user_message,
                context=current_context,                 # 带上累积上下文（含前序结果）
                pipeline_mode=False,
            )

            logger.info(
                "orchestrator.pipeline_step_start",
                step=idx + 1,
                total=len(agent_sequence),
                agent_type=agent_type.value,
            )

            step_response = await self._run_single_agent(step_request)  # 复用单 Agent 路径
            print(f'step_response77777={step_response}')
            result.steps.append(step_response)           # 无论成败都先入列，便于前端展示进度

            if not step_response.success:                # 本步失败 → 保留成果，终止后续
                logger.warning(
                    "orchestrator.pipeline_step_failed",
                    step=idx + 1,
                    agent_type=agent_type.value,
                    error=step_response.error_msg,
                )
                break

            # ★ 上下文传递：本步 structured → 累积 context，供下一步读取
            if step_response.structured:
                current_context[f"{agent_type.value}_result"] = step_response.structured
                logger.info(
                    "orchestrator.pipeline_context_passed",
                    from_agent=agent_type.value,
                    keys=list(step_response.structured.keys()),
                )

                # 简历 → 面试 的专用适配：字段名映射 + 分数门槛
                if agent_type == AgentType.RESUME:
                    review_id = step_response.structured.get("review_id")
                    if review_id:
                        # Interview 图通常读 resume_review_id，而不是 resume_result.review_id
                        current_context["resume_review_id"] = review_id
                    score = step_response.structured.get("weighted_score", 0)
                    if score < 60:
                        # 简历不合格：提前结束 Pipeline，避免低质量简历进入面试浪费算力
                        logger.info(
                            "orchestrator.pipeline_threshold_not_met",
                            score=score,
                            threshold=60,
                        )
                        break

        return result                                    # 交由 _aggregate_pipeline 做最终拼装

    def _aggregate_pipeline(
        self,
        pipeline_result: PipelineResult,                # 各步原始结果
        request: AgentRequest,                          # 原始请求（取 agent_type 等）
    ) -> AgentResponse:
        """
        将 Pipeline 各步骤结果聚合成统一 AgentResponse，供 API / 前端消费。

        聚合规则：
            success       —— 任一步 success=True 即为 True（部分成功也算成功）
            content       —— 成功步的 content 用 "\\n\\n---\\n\\n" 拼接
            structured    —— { "step_1": {...}, "step_2": {...} }，含 agent_type/success/structured
            fallback_used —— 任一步 fallback_used=True 即整体 True

        这样前端既可以展示整段摘要，也可以按 step_N 展开每步明细。
        """
        combined = {}                                    # 每步结构化明细
        all_contents = []                                # 成功步文本，待拼接
        any_success = False                              # 部分成功判定标志

        for idx, step in enumerate(pipeline_result.steps):
            step_key = f"step_{idx + 1}"                 # step_1 / step_2 ...
            combined[step_key] = {
                "agent_type": step.agent_type.value,
                "success": step.success,
                "structured": step.structured,
            }
            if step.success:
                any_success = True
                if step.content:
                    all_contents.append(step.content)

        return AgentResponse(
            success=any_success,
            agent_type=request.agent_type,
            content="\n\n---\n\n".join(all_contents),    # 各步文本用分隔线拼成一段
            structured=combined,
            fallback_used=any(s.fallback_used for s in pipeline_result.steps),
        )


# =============================================================================
# 模块级单例（应用生命周期内复用）
# =============================================================================
# FastAPI 依赖注入推荐：Depends(get_orchestrator)
# 保证全进程共享同一份 _agent_graphs 缓存，避免每个请求新建 Orchestrator 导致重复 build 图。

_orchestrator_instance: Optional[Orchestrator] = None    # 全局唯一实例（初始为空）


def get_orchestrator() -> Orchestrator:
    """
    获取 Orchestrator 单例。

    线程/协程说明：
        首次创建非原子；在 CPython + 单 worker 冷启动场景通常可接受。
        若多 worker，每个进程各自一份单例（符合「进程内缓存图」预期）。
    """
    global _orchestrator_instance
    if _orchestrator_instance is None:                   # 第一次调用才创建
        _orchestrator_instance = Orchestrator()
    return _orchestrator_instance                        # 之后都返回同一个实例

