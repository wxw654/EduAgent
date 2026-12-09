# backend/core/retry.py
# =============================================================================
# 三层兜底机制：自动重试 → Agent 级降级 → 系统级兜底
#
# 设计动机：
#   Agent 调用链路依赖 LLM / 向量库等外部服务，网络抖动、超时、短暂不可用很常见。
#   若直接把异常抛给前端，用户体验差，也可能丢失「已提交待批改」等业务状态。
#   因此用装饰器统一包装异步入口，按「能救则救、救不了也要给友好响应」的原则分层处理：
#
#   ┌─────────────────────────────────────────────────────────────┐
#   │ 第一层 自动重试：短暂故障（超时、连接失败等）多试几次         │
#   │ 第二层 Agent 降级：重试仍失败 → 按业务类型返回「降级结果」   │
#   │ 第三层 系统兜底：连降级都失败 → 固定友好文案，保证有响应     │
#   └─────────────────────────────────────────────────────────────┘
#
# 执行流程（简化）::
#
#     wrapper 被调用
#         │
#         ▼
#     ┌─────────────────┐
#     │ 第一层：重试循环 │──成功──▶ 返回 func 原始结果
#     └────────┬────────┘
#              │ 不可重试异常（InvalidInput / Authentication）
#              ├──────────────────▶ 立刻 raise，不降级
#              │ 可重试异常，已达上限
#              ▼
#     ┌─────────────────┐
#     │ 第二层：Agent降级│──成功──▶ 返回 fallback dict（含 fallback_used=True）
#     └────────┬────────┘
#              │ 无策略 / 降级自身异常
#              ▼
#     ┌─────────────────┐
#     │ 第三层：系统兜底 │────────▶ 返回固定文案 dict（含 system_fallback=True）
#     └─────────────────┘
#
# 集成位置：
#   - backend/core/orchestrator.py 的 _run_single_agent() 内，用 @with_retry 包装
#     graph.ainvoke()，agent_type 取自 request.agent_type.value。
#   - 手动测试：scripts/manual_tests/3_5_test_retry.py
#
# agent_type 与降级策略对照（第二层 fallback_map）：
#   ┌──────────────────┬────────────────────────────┐
#   │ agent_type       │ 降级方法                   │
#   ├──────────────────┼────────────────────────────┤
#   │ "qa"             │ _qa_fallback               │
#   │ "exam_code"      │ _exam_code_fallback        │
#   │ "exam_subjective"│ _exam_subjective_fallback  │
#   │ "resume"         │ _resume_fallback           │
#   │ "interview"      │ _interview_fallback        │
#   │ 空串 / 未注册    │ 跳过第二层，直接第三层     │
#   └──────────────────┴────────────────────────────┘
#   注意：orchestrator.AgentType 枚举值为 qa/exam/resume/interview（较粗粒度）；
#   exam 子图内部节点可能传入 exam_code / exam_subjective 等更细类型。
#
# 返回值约定（第二层 vs 第三层）：
#   - 正常成功：返回被装饰函数的原样结果（通常是 LangGraph State dict）。
#   - 第二层降级：dict，必有 fallback_used=True；批改类额外含 needs_teacher_review。
#   - 第三层兜底：dict，必有 fallback_used=True + system_fallback=True + messages=[]。
#
# 不可重试异常（输入非法、认证失败）会在第一层直接抛出，不进入降级逻辑。
# =============================================================================

import asyncio                                   # 异步：超时控制（wait_for）与重试间隔（sleep）
from functools import wraps                      # @wraps：装饰器保留原函数 __name__ / __doc__ 等元信息
from typing import Callable, Any, Optional       # 类型注解：可调用对象 / 任意返回值 / 可选类型

from backend.core.exceptions import (            # 业务异常：与「可重试 / 不可重试」分类对应
    LLMAPIError,                                 # LLM 调用失败 → 通常可重试
    MilvusConnectionError,                       # 向量库连接失败 → 通常可重试
    InvalidInputError,                           # 用户输入非法 → 不可重试
    AuthenticationError,                         # 认证失败 → 不可重试
)
from backend.core.logger import get_logger, configure_logging

logger = get_logger(__name__)                    # 模块级日志器；事件名用点分风格，便于检索


# ── 异常分类 ───────────────────────────────────────────────────────────────
# 装饰器只对「可重试」类错误做 sleep + 再调；「不可重试」类错误立刻 raise。
#
# 设计说明：
#   RETRYABLE_ERRORS 主要用于文档与语义说明，便于新人一眼看出「哪些算可重试」。
#   实际代码采用「先匹配 NON_RETRYABLE，其余 Exception 一律按可重试处理」的宽口径策略：
#     - 优点：未预料的运行时错误（如 OSError）也会重试，提高鲁棒性；
#     - 缺点：某些逻辑 bug 可能被误重试；若需收紧，可改为 except RETRYABLE_ERRORS。

RETRYABLE_ERRORS = (
    LLMAPIError,           # 大模型 API 瞬时错误、限流后的短暂失败等
    MilvusConnectionError, # Milvus 连不上 / 超时
    TimeoutError,          # asyncio.wait_for 超时，或业务主动抛出的超时
    ConnectionError,       # 底层网络连接错误
)

NON_RETRYABLE_ERRORS = (
    InvalidInputError,     # 参数/内容本身不对，重试结果不会变
    AuthenticationError,   # Token/权限问题，重试无意义
)

# ── 重试参数 ───────────────────────────────────────────────────────────────
# 总尝试次数 = 1（首次）+ MAX_RETRIES；本配置下共 3 次。
# 退避策略：固定间隔列表，第 N 次失败后等待 RETRY_DELAYS[N] 秒再试（指数退避的简化版）。
#   attempt=0 失败 → 等 1s → attempt=1
#   attempt=1 失败 → 等 3s → attempt=2
#   attempt=2 仍失败 → 退出循环，进入第二层降级
#
# TIMEOUT_PER_ATTEMPT：单次调用硬超时，防止 graph.ainvoke 卡死占用 worker。
#   超时抛 asyncio.TimeoutError（是 TimeoutError 的子类，会被第二层 except 捕获并重试）。

MAX_RETRIES = 2                  # 最多「额外」重试 2 次
RETRY_DELAYS = [1.0, 3.0]        # attempt=0 失败后等 1s；attempt=1 失败后等 3s
TIMEOUT_PER_ATTEMPT = 120.0      # 单次调用最长等待秒数；超时抛 TimeoutError，计入可重试失败


def with_retry(agent_type: str = ""):
    """三层兜底装饰器工厂。

    返回一个装饰器，专门包装「异步」函数（async def）。
    被装饰函数必须是 coroutine；同步函数无法被 asyncio.wait_for 正确包装。

    Args:
        agent_type: Agent 业务类型标识，用于：
            1) 日志里区分是哪个 Agent 出了问题；
            2) 第二层查表选择对应降级策略（见模块顶部对照表）；
            3) 第三层选择对应的用户友好文案。
            传空串时跳过第二层，直接进入系统兜底。

    Returns:
        装饰器函数 decorator，接收 async func 并返回 wrapper。

    Raises:
        InvalidInputError / AuthenticationError:
            不可重试异常，在第一层立即抛出，不进入降级。
        其余异常:
            重试耗尽且降级也失败后不会抛出，而是返回第三层兜底 dict。

    用法示例::

        @with_retry(agent_type="qa")
        async def _invoke():
            return await graph.ainvoke(state, config=config)

    执行路径概览::

        调用 wrapper
          → for 尝试 1..3：
               成功 → 返回结果
               不可重试异常 → 立刻 raise
               可重试异常 → sleep 后继续；已达上限 → 跳出循环
          → AgentFallbackHandler.handle(...)
               成功 → 返回降级 dict
               失败 → 继续
          → _system_fallback_response(...)  # 保证有返回值
    """

    def decorator(func: Callable) -> Callable:
        """中间层：接收被装饰的 async 函数，返回带兜底逻辑的 wrapper。"""

        @wraps(func)
        async def wrapper(*args, **kwargs) -> Any:
            """真正被调用的异步包装函数；*args / **kwargs 原样转发给原 func。"""

            # ── 第一层：自动重试 ──────────────────────────────────────────
            # last_error：循环结束后若仍失败，把「最后一次异常」传给降级层，便于日志与排查。
            last_error: Optional[Exception] = None

            for attempt in range(MAX_RETRIES + 1):   # attempt = 0, 1, 2（共 3 次）
                try:
                    # wait_for：给单次调用加硬超时，避免卡死占用资源。
                    # 超时会抛 asyncio.TimeoutError（是 TimeoutError 的子类，可重试）。
                    result = await asyncio.wait_for(
                        func(*args, **kwargs),
                        timeout=TIMEOUT_PER_ATTEMPT,
                    )
                    # 首次就成功不刷 info；只有「重试后才成功」才记一条，方便观察抖动恢复。
                    if attempt > 0:
                        logger.info(
                            "retry.succeeded",
                            agent_type=agent_type,
                            attempt=attempt + 1,     # 对人友好的 1-based 次数
                        )
                    return result

                except NON_RETRYABLE_ERRORS as e:
                    # 输入/认证类错误：打 warning 后原样抛出，不进入降级（避免掩盖业务错误）。
                    logger.warning(
                        "retry.non_retryable_error",
                        agent_type=agent_type,
                        error=str(e),
                    )
                    raise

                except Exception as e:
                    # 宽口径：除 NON_RETRYABLE 外的一切异常都视为可重试。
                    # 包含 RETRYABLE_ERRORS 中的类型，也包含未预料的运行时错误。
                    last_error = e
                    if attempt < MAX_RETRIES:
                        delay = RETRY_DELAYS[attempt]  # 与当前 attempt 对齐的等待秒数
                        logger.warning(
                            "retry.attempt_failed",
                            agent_type=agent_type,
                            attempt=attempt + 1,
                            max_retries=MAX_RETRIES,
                            delay=delay,
                            error=str(e),
                        )
                        await asyncio.sleep(delay)     # 退避等待，减轻对下游的冲击
                    else:
                        # 最后一次也失败：记 error，结束 for，进入第二层。
                        logger.error(
                            "retry.all_attempts_failed",
                            agent_type=agent_type,
                            error=str(e),
                        )

            # ── 第二层：Agent 级降级 ──────────────────────────────────────
            # 目标：在「主链路不可用」时仍返回结构化结果（如 needs_teacher_review），
            # 让前端/工作流能继续，而不是整条请求 500。
            # orchestrator 会从 result_state.get("fallback_used") 读取降级标记。
            try:
                fallback_result = await AgentFallbackHandler.handle(
                    agent_type=agent_type,
                    original_error=last_error,
                )
                logger.info("retry.fallback_succeeded", agent_type=agent_type)
                return fallback_result
            except Exception as fallback_error:
                # 两种触发场景：
                #   1) agent_type 未注册 → handle() re-raise original_error；
                #   2) 降级方法自身抛异常（当前实现均为纯 dict 构造，理论上不会）。
                logger.error(
                    "retry.fallback_failed",
                    agent_type=agent_type,
                    error=str(fallback_error),
                )

            # ── 第三层：系统级兜底 ────────────────────────────────────────
            # 保证 wrapper 几乎总有返回值（除不可重试异常外），前端始终能展示一句友好说明。
            logger.error(
                "retry.system_fallback",
                agent_type=agent_type,
                original_error=str(last_error),
            )
            return _system_fallback_response(agent_type)

        return wrapper

    return decorator


class AgentFallbackHandler:
    """第二层：按 Agent 业务类型提供专项降级策略。

    原则：尽量保留「可继续业务」的最小能力，例如：
      - 批改类 → 标记 needs_teacher_review=True，避免学生以为已自动评分；
      - 问答/简历/面试 → 返回明确提示，并设置 fallback_used=True。

    所有降级方法均为 async classmethod，便于将来在降级里再调轻量异步接口
    （当前实现均为同步构造 dict，无额外 I/O）。

    扩展新 Agent 降级：
      1) 新增 @classmethod async def _xxx_fallback(cls) -> dict；
      2) 在 handle() 的 fallback_map 中注册 agent_type → handler；
      3) 如需第三层专属文案，同步更新 _system_fallback_response 的 messages 字典。
    """

    @classmethod
    async def handle(cls, agent_type: str, original_error: Exception) -> Any:
        """根据 agent_type 查表并执行对应降级；无策略则重新抛出 original_error。

        Args:
            agent_type: 业务类型字符串，见模块顶部对照表。
            original_error: 第一层重试耗尽时的最后一次异常，用于日志与 re-raise。

        Returns:
            降级结果 dict，必含 fallback_used=True。

        Raises:
            original_error: agent_type 为空或未在 fallback_map 中注册时抛出，
                由 with_retry 的第二层 except 捕获后进入第三层系统兜底。
        """
        fallback_map = {
            "qa":              cls._qa_fallback,
            "exam_code":       cls._exam_code_fallback,
            "exam_subjective": cls._exam_subjective_fallback,
            "resume":          cls._resume_fallback,
            "interview":       cls._interview_fallback,
        }
        handler = fallback_map.get(agent_type)
        if handler:
            return await handler()
        # agent_type 为空或未注册：无法做业务降级，交给第三层通用文案。
        raise original_error

    @classmethod
    async def _qa_fallback(cls) -> dict:
        """问答降级：知识库/模型不可用时，返回提示语，不假装生成了答案。

        返回字段：
            fallback_used: True，告知 orchestrator 走了降级。
            content: 展示给用户的提示文本。
            structured_output: None，无结构化报告。
        """
        logger.info("fallback.qa_service_unavailable")
        return {
            "fallback_used": True,
            "content": "⚠️ 知识库检索暂时不可用，请稍后重试或直接联系教师提问。",
            "structured_output": None,
        }

    @classmethod
    async def _exam_code_fallback(cls) -> dict:
        """代码题批改降级：评分服务不可用 → 标记需教师人工复核。

        返回字段：
            needs_teacher_review: True，前端/工作流可据此展示「待教师复核」状态。
            fallback_note: 说明降级原因的短文案。
        """
        logger.info("fallback.exam_code_basic")
        return {
            "fallback_used": True,
            "needs_teacher_review": True,
            "fallback_note": "代码评分服务暂时不可用，已标记为需教师人工复核。",
        }

    @classmethod
    async def _exam_subjective_fallback(cls) -> dict:
        """简答题批改降级：AI 评分不可用 → 同样走人工复核标记。

        与 _exam_code_fallback 结构相同，文案针对主观题场景微调。
        """
        logger.info("fallback.exam_subjective_basic")
        return {
            "fallback_used": True,
            "needs_teacher_review": True,
            "fallback_note": "AI 评分服务暂时不可用，已标记为需教师人工批改。",
        }

    @classmethod
    async def _resume_fallback(cls) -> dict:
        """简历审查降级：提示稍后重试，并提醒检查 PDF 是否完整。"""
        logger.info("fallback.resume_service_unavailable")
        return {
            "fallback_used": True,
            "content": "简历审查服务暂时不可用，请稍后重试。如持续失败，请检查上传的 PDF 文件是否完整。",
            "structured_output": None,
        }

    @classmethod
    async def _interview_fallback(cls) -> dict:
        """面试评估降级：跳过深度分析，告知已记录对话、稍后可看报告。"""
        logger.info("fallback.interview_basic_feedback")
        return {
            "fallback_used": True,
            "content": "面试评估服务暂时不可用，已记录本次面试对话，请稍后查看报告。",
            "structured_output": None,
        }


def _system_fallback_response(agent_type: str) -> dict:
    """第三层：系统级兜底响应。

    当重试与 Agent 降级都不可用时调用。特点：
      - 纯本地构造，不再访问外部服务，理论上不会再失败；
      - system_fallback=True，便于前端/监控区分「业务降级」与「最终兜底」；
      - messages=[]，与 LangGraph State 结构对齐，orchestrator 可统一解析。

    Args:
        agent_type: 用于选择 messages 字典中的专属文案；未命中则用通用默认句。

    Returns:
        固定结构的兜底 dict，字段与 LangGraph State 部分兼容（messages / content）。

    注意：
      - messages 键里既有细粒度类型（qa/resume/interview），也有笼统的 "exam"；
      - 若传入 exam_code / exam_subjective，会走下方的通用默认文案（未单独配置）；
        如需专属文案，可在 messages 中补充对应 key。
    """
    messages = {
        "qa":        "非常抱歉，智能问答服务暂时不可用，请稍后再试，或直接联系教师提问。",
        "exam":      "非常抱歉，试卷批改服务暂时不可用，您的提交已保存，待服务恢复后将自动处理。",
        "resume":    "非常抱歉，简历审查服务暂时不可用，请稍后重新上传。",
        "interview": "非常抱歉，模拟面试服务暂时不可用，请稍后重新开始。",
    }
    content = messages.get(agent_type, "服务暂时不可用，请稍后再试。")
    return {
        "messages": [],
        "content": content,
        "fallback_used": True,
        "system_fallback": True,   # 与第二层降级区分：已无更细的业务降级可用
        "structured_output": None,
    }


# =============================================================================
# 本地自检（python -m backend.core.retry）
#
# 说明：
#   - 下面通过改写模块内 RETRY_DELAYS，把测试等待清零，避免真的 sleep 1s/3s；
#   - 按需取消 main() 里各场景的注释，逐条验证五类路径。
#
# 五类验证路径：
#   ① ok()                  → 一次成功，无重试
#   ② fail_twice_then_ok()  → 重试 2 次后第 3 次成功
#   ③ non_retryable()       → InvalidInputError 立即抛出
#   ④ always_fail()         → 空 agent_type，三层全走完后系统兜底
#   ⑤ qa_node_always_fail() → qa 类型，第二层 _qa_fallback
# =============================================================================
if __name__ == "__main__":
    RETRY_DELAYS = [0.0, 0.0]  # 仅影响本进程后续装饰器读到的列表（测试加速）
    configure_logging()
    calls = {"n": 0}           # 可变计数器：演示「失败两次后第三次成功」

    # ① 正常成功：第一次调用即返回，不触发重试/降级
    @with_retry(agent_type="qa")
    async def ok():
        return "success"

    # ② 重试后成功：前两次抛 LLMAPIError，第三次返回 recovered
    @with_retry(agent_type="qa")
    async def fail_twice_then_ok():
        calls["n"] += 1
        if calls["n"] < 3:
            raise LLMAPIError("网络抖动")
        return "recovered"

    # ③ 不可重试：InvalidInputError 应立即抛出，不会进入降级
    @with_retry(agent_type="qa")
    async def non_retryable():
        raise InvalidInputError("输入非法")

    # ④ 三次全败 + 空 agent_type：无降级策略 → 第三层系统兜底
    @with_retry(agent_type="")
    async def always_fail():
        raise LLMAPIError("一直失败")

    # ⑤ 三次全败 + qa：走第二层 _qa_fallback
    @with_retry(agent_type="qa")
    async def qa_node_always_fail():
        raise LLMAPIError("Milvus 连接超时")

    async def main():
        # 按需取消注释以验证不同路径：
        # result = await ok()
        # result = await fail_twice_then_ok()
        # result = await non_retryable()
        # result = await always_fail()
        result = await qa_node_always_fail()
        print(f"result-->{result}")

    asyncio.run(main())
