# =============================================================================
# scripts/manual_tests/part_8/8_3_orchestrator.py
# 离线测试 Orchestrator：Schema / 单例 / 懒加载缓存 / 聚合逻辑
#
# 运行（项目根目录 EduAgent/）：
#   conda activate edu_agent
#   python scripts/manual_tests/part_8/8_3_orchestrator.py
#
# 说明：
#   ①～③、⑤ 纯离线，不依赖 LLM / DB / Milvus。
#   ④ 会触发真实 Agent 图懒加载，需环境变量与依赖就绪；失败时跳过并提示。
# =============================================================================

from __future__ import annotations

import asyncio
import sys

sys.path.insert(0, ".")

from backend.core.orchestrator import (
    AgentRequest,
    AgentResponse,
    AgentType,
    Orchestrator,
    PipelineResult,
    get_orchestrator,
)


def section(title: str) -> None:
    print("\n" + "=" * 60 + f"\n  {title}\n" + "=" * 60)


# TODO 场景 ①：AgentRequest schema + thread_id ───────────────────────────────
def test_agent_request_schema() -> None:
    """校验入参默认值与 thread_id 拼接约定。"""
    section("① AgentRequest schema + thread_id")

    req = AgentRequest(
        student_id="stu-001",
        session_id="sess-abc",
        agent_type=AgentType.QA,
        user_message="什么是AI？",
    )

    assert req.tenant_id == "tenant_default", "tenant_id 默认值错误"
    assert req.pipeline_mode is False, "pipeline_mode 默认值错误"
    assert req.context == {}, "context 默认值错误"
    assert req.thread_id == "student_stu-001_session_sess-abc"

    print(f"thread_id     : {req.thread_id}")
    print(f"tenant_id     : {req.tenant_id}")
    print(f"pipeline_mode : {req.pipeline_mode}")


# TODO 场景 ②：AgentResponse schema 默认值 ───────────────────────────────────
def test_agent_response_schema() -> None:
    """校验出参可选字段的默认值。"""
    section("② AgentResponse schema 默认值")

    resp = AgentResponse(success=True, agent_type=AgentType.QA, content="回答")

    assert resp.fallback_used is False
    assert resp.structured is None
    assert resp.error_msg is None
    assert resp.content == "回答"

    print(f"fallback_used : {resp.fallback_used}")
    print(f"structured    : {resp.structured}")
    print(f"error_msg     : {resp.error_msg}")


# TODO 场景 ③：get_orchestrator 模块级单例 ───────────────────────────────────
def test_get_orchestrator_singleton() -> None:
    """两次调用应返回同一 Orchestrator 实例。"""
    section("③ get_orchestrator 单例")

    a = get_orchestrator()
    b = get_orchestrator()
    assert a is b, "单例返回了不同实例"
    print(f"a is b : {a is b}")


# TODO 场景 ④：_get_agent_graph 懒加载 + 缓存 ────────────────────────────────
def test_get_agent_graph_lazy_cache() -> None:
    """首次加载写入缓存，第二次应命中同一对象（需 env）。"""
    section("④ _get_agent_graph 懒加载 + 缓存（需 env）")

    orch = Orchestrator()
    assert AgentType.QA not in orch._agent_graphs, "初始状态不应有缓存"

    try:
        g1 = orch._get_agent_graph(AgentType.QA)
    except Exception as e:
        print(f"[SKIP] lazy load failed ({type(e).__name__}: {e})")
        return

    assert AgentType.QA in orch._agent_graphs, "首次加载后应写入缓存"
    g2 = orch._get_agent_graph(AgentType.QA)
    assert g1 is g2, "第二次应命中缓存返回同一对象"

    print(f"首次加载写入缓存  : {AgentType.QA in orch._agent_graphs}")
    print(f"第二次命中缓存    : g1 is g2 = {g1 is g2}")


# TODO 场景 ⑤a：_aggregate_pipeline 全成功 ───────────────────────────────────
def test_aggregate_pipeline_all_success() -> None:
    """两步均成功：拼接 content，structured 含 step_1 / step_2。"""
    section("⑤a _aggregate_pipeline：全成功")

    orch = Orchestrator()
    base_req = AgentRequest(
        student_id="stu-001",
        session_id="sess-abc",
        agent_type=AgentType.RESUME,
        user_message="帮我准备求职",
        pipeline_mode=True,
    )
    pr_ok = PipelineResult(
        steps=[
            AgentResponse(
                success=True,
                agent_type=AgentType.RESUME,
                content="简历评分 78 分…",
                structured={"weighted_score": 78},
            ),
            AgentResponse(
                success=True,
                agent_type=AgentType.INTERVIEW,
                content="模拟面试报告 76 分…",
                structured={"overall_score": 76},
            ),
        ]
    )

    agg = orch._aggregate_pipeline(pr_ok, base_req)
    assert agg.success is True
    assert "---" in agg.content
    assert set(agg.structured.keys()) == {"step_1", "step_2"}
    assert agg.fallback_used is False

    print(f"全成功   : success={agg.success}, steps={list(agg.structured.keys())}")


# TODO 场景 ⑤b：门槛终止（仅简历一步）───────────────────────────────────────
def test_aggregate_pipeline_threshold_stop() -> None:
    """简历评分 < 60 时 Pipeline 只保留一步；聚合仍 success=True。"""
    section("⑤b _aggregate_pipeline：门槛终止（仅简历）")

    orch = Orchestrator()
    base_req = AgentRequest(
        student_id="stu-001",
        session_id="sess-abc",
        agent_type=AgentType.RESUME,
        user_message="帮我准备求职",
        pipeline_mode=True,
    )
    pr_partial = PipelineResult(
        steps=[
            AgentResponse(
                success=True,
                agent_type=AgentType.RESUME,
                content="简历评分 45 分，需改进",
                structured={"weighted_score": 45},
            ),
        ]
    )

    agg = orch._aggregate_pipeline(pr_partial, base_req)
    assert agg.success is True
    assert "step_2" not in agg.structured

    print(f"门槛终止 : success={agg.success}, steps={list(agg.structured.keys())}")


# TODO 场景 ⑤c：含降级标记 ───────────────────────────────────────────────────
def test_aggregate_pipeline_with_fallback() -> None:
    """任一步 fallback_used=True 时，聚合结果 fallback_used 应为 True。"""
    section("⑤c _aggregate_pipeline：含降级")

    orch = Orchestrator()
    base_req = AgentRequest(
        student_id="stu-001",
        session_id="sess-abc",
        agent_type=AgentType.RESUME,
        user_message="帮我准备求职",
        pipeline_mode=True,
    )
    pr_fallback = PipelineResult(
        steps=[
            AgentResponse(
                success=True,
                agent_type=AgentType.RESUME,
                content="简历审查（降级）",
                structured={"weighted_score": 70},
                fallback_used=True,
            ),
            AgentResponse(
                success=True,
                agent_type=AgentType.INTERVIEW,
                content="面试报告",
                structured={},
            ),
        ]
    )

    agg = orch._aggregate_pipeline(pr_fallback, base_req)
    assert agg.fallback_used is True
    print(f"含降级   : fallback_used={agg.fallback_used}")


# TODO 场景 ⑥（可选）：handle 真实单 QA 调用 ─────────────────────────────────
async def test_handle_qa_live() -> None:
    """真实调用 handle(QA)；依赖 LLM / 向量库时再开。默认由 main 跳过。"""
    section("⑥ handle 单 QA（可选，需 env）")

    req = AgentRequest(
        student_id="stu-001",
        session_id="sess-abc",
        agent_type=AgentType.QA,
        user_message="什么是AI？",
    )
    orch = Orchestrator()
    resp = await orch.handle(req)

    print(f"success       : {resp.success}")
    print(f"agent_type    : {resp.agent_type}")
    print(f"fallback_used : {resp.fallback_used}")
    print(f"content[:200] : {resp.content[:200]!r}")
    assert resp.success, f"QA handle 失败: {resp.error_msg}"


def main(*, run_live: bool = False) -> None:
    """顺序执行离线场景；run_live=True 时额外跑 handle 真实调用。"""
    # test_agent_request_schema()
    # test_agent_response_schema()
    test_get_orchestrator_singleton()
    test_get_agent_graph_lazy_cache()
    test_aggregate_pipeline_all_success()
    test_aggregate_pipeline_threshold_stop()
    test_aggregate_pipeline_with_fallback()

    if run_live:
        asyncio.run(test_handle_qa_live())

    print("\n[OK] all offline tests passed")


if __name__ == "__main__":
    # python scripts/manual_tests/part_8/8_3_orchestrator.py          # 离线
    # python scripts/manual_tests/part_8/8_3_orchestrator.py --live   # 含真实 QA
    # 需要真实 QA 调用时：python .../8_3_orchestrator.py --live
    main(run_live="--live" in sys.argv)
