# =============================================================================
# scripts/manual_tests/3_5_test_retry.py
# 手动验证 backend/core/retry.py 中的「三层兜底」装饰器 @with_retry
#
# 运行方式（项目根目录 EduAgent/）：
#   python -m scripts.manual_tests.3_5_test_retry
#   或：python scripts/manual_tests/3_5_test_retry.py
#
# 测试目标：
#   覆盖 with_retry 的五种典型执行路径，确保重试、降级、兜底逻辑符合预期。
#   对应 retry.py 模块顶部的流程图：第一层重试 → 第二层 Agent 降级 → 第三层系统兜底。
#
# 与生产环境的差异：
#   - 本脚本将 RETRY_DELAYS 覆写为 [0.0, 0.0]，避免测试时真实 sleep 1s/3s。
#   - 生产默认 RETRY_DELAYS = [1.0, 3.0]，MAX_RETRIES = 2（共 3 次尝试）。
#
# 预期输出（5 行 print）：
#   ① 一次成功
#   ② 失败 2 次后第 3 次成功，calls["n"] == 3
#   ③ InvalidInputError 立即抛出，不触发重试
#   ④ 三次全败 + 无 agent_type → 第三层 system_fallback
#   ⑤ 三次全败 + agent_type="qa" → 第二层 _qa_fallback
# =============================================================================

import asyncio

import backend.core.retry as retry
from backend.core.retry import with_retry
from backend.core.exceptions import LLMAPIError, InvalidInputError

# ── 测试环境配置 ─────────────────────────────────────────────────────────────
# 覆写模块级常量，使重试间隔为 0，加快本地手动测试。
# 注意：直接修改模块属性，仅在本脚本 import 之后生效，不影响已运行的其他进程。
retry.RETRY_DELAYS = [0.0, 0.0]

# 全局计数器：用于场景 ②，验证「第几次调用才成功」。
# 使用 dict 而非 int，是为了在嵌套函数中修改时无需 nonlocal 声明。
calls = {"n": 0}


# ── 场景 ①：正常成功 ─────────────────────────────────────────────────────────
# 预期：装饰器透明转发，第一次调用即返回，不进入重试循环的 sleep 分支。
@with_retry(agent_type="qa")
async def ok():
    return "success"


# ── 场景 ②：可重试异常 → 重试后成功 ─────────────────────────────────────────
# 预期：
#   - LLMAPIError 属于可重试异常，前两次失败会 sleep(0) 后再试；
#   - 第 3 次（attempt=2）成功，返回 "recovered"；
#   - calls["n"] 最终为 3，证明 func 被调用了 3 次。
@with_retry(agent_type="qa")
async def fail_twice_then_ok():
    calls["n"] += 1
    if calls["n"] < 3:
        raise LLMAPIError("网络抖动")
    return "recovered"


# ── 场景 ③：不可重试异常 → 立即抛出 ─────────────────────────────────────────
# 预期：
#   - InvalidInputError 在 NON_RETRYABLE_ERRORS 中，第一层 catch 后直接 raise；
#   - 不会 sleep、不会进入第二层降级，main() 里用 try/except 捕获并打印。
@with_retry(agent_type="qa")
async def non_retryable():
    raise InvalidInputError("输入非法")


# ── 场景 ④：三次全败 + 无降级策略 → 第三层系统兜底 ───────────────────────────
# 预期：
#   - agent_type="" 在 fallback_map 中找不到对应 handler，跳过第二层；
#   - 三次 LLMAPIError 耗尽重试后，返回 _system_fallback_response 的 dict；
#   - 返回值含 system_fallback=True，content 为固定友好文案（非 raise）。
@with_retry(agent_type="")  # 空 agent_type → fallback_map 无匹配 → 直接系统兜底
async def always_fail():
    raise LLMAPIError("一直失败")


# ── 场景 ⑤：三次全败 + 有降级策略 → 第二层 Agent 降级 ───────────────────────
# 预期：
#   - agent_type="qa" 触发 AgentFallbackHandler._qa_fallback；
#   - 返回 dict：fallback_used=True，content 为 QA 场景的静态降级提示；
#   - 不含 system_fallback=True（那是第三层专有字段）。
# 说明：resume / interview / exam_code / exam_subjective 的降级结构相同，此处以 qa 为代表。
@with_retry(agent_type="qa")
async def qa_node_always_fail():
    raise LLMAPIError("Milvus 连接超时")


async def main():
    """顺序执行五个场景并打印结果，便于肉眼对照 retry.py 设计文档。"""

    # ① 一次成功：验证装饰器对正常路径无侵入
    print("① 一次成功:", await ok())


    # ② 重试后成功：验证可重试异常 + 退避 + 最终恢复
    print("② 失败2次后第3次成功:", await fail_twice_then_ok(), "| 总调用次数:", calls["n"])

    # ③ 不可重试：验证 NON_RETRYABLE_ERRORS 短路逻辑
    try:
        await non_retryable()
    except InvalidInputError as e:
        print("③ 不可重试异常立即抛出:", e)

    # ④ 系统兜底：空 agent_type，三次失败后仍返回 dict 而非抛异常
    r = await always_fail()
    print(
        "④ 全失败→系统兜底: system_fallback =",
        r.get("system_fallback"),
        "| content =",
        r["content"][:14],
        "...",
    )

    # ⑤ Agent 降级：qa 类型三次失败后走 _qa_fallback
    r2 = await qa_node_always_fail()
    print("\n⑤ 第二层降级（qa）:")
    print("   fallback_used =", r2["fallback_used"])
    print("   content       =", r2["content"])


# 脚本入口：asyncio.run 创建事件循环并执行 main 协程
asyncio.run(main())
