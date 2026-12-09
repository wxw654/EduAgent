"""QA Agent 完整图手动测试：可视化 + 输入输出案例调用工作流。

被测代码：backend/agents/qa/graph.py → build_qa_graph()

职责覆盖：
  1. 编译生产同款图（10 节点 + 3 条条件边 + MemorySaver）
  2. 图可视化：终端 ASCII 拓扑 / Mermaid 文本 /（可选）PNG
  3. 输入输出案例：ainvoke 跑完整工作流，打印关键终态字段并断言

图拓扑（与 graph.py 注释一致）：

  START
    └─ classify_query
         ├─ GENERAL        ──────────────────────────► generate_general ─► save_memory ─► END
         ├─ GENERAL_WEB    ─► web_search ─► generate_general ───────────► save_memory ─► END
         ├─ PRECISE        ─► retrieve ─┐
         ├─ VAGUE ─► hyde_generate ────┤
         └─ BROAD ─► multi_query_rewrite┘
                        retrieve
                          ├─ high       → generate_rag ─────────────────► save_memory ─► END
                          ├─ low_web    → web_search → generate_direct ─► enqueue_pending → save_memory → END
                          └─ low_direct → generate_direct ──────────────► enqueue_pending → save_memory → END

运行（项目根目录 EduAgent/）：
    python scripts/manual_tests/part_5/5_15_graph.py
    python scripts/manual_tests/part_5/5_15_graph.py --viz-only

前置：
  - .env.local 已配置 LLM / Milvus / DB（跑案例时需要）
  - 建议先跑 scripts/seed_data.py 灌入 student01（save_memory / enqueue 写库）
  - --viz-only 仅编译+画图，不调 LLM / 不连 Milvus
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

# 本文件在 scripts/manual_tests/part_5/，上三级才是项目根 EduAgent/
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# Windows 终端默认 GBK，避免打印 ✅ / ⚠️ / 中文框线时报 UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from langchain_core.messages import HumanMessage
from sqlalchemy import text

from backend.agents.qa.graph import build_qa_graph
from backend.core.logger import configure_logging, get_logger
from backend.core.memory import build_config
from backend.dependencies import AsyncSessionLocal

configure_logging()
logger = get_logger(__name__)

# 可视化产物目录
VIZ_OUT_DIR = ROOT / "scripts" / "tmp" / "qa_graph_out"

# 节点英文名 → 中文说明（ASCII 拓扑旁注；与 graph.py 注册名一致）
NODE_LABELS = {
    "classify_query":      "Query 分类（规则 / MiniLM / RAG 策略）",
    "hyde_generate":       "HyDE 假设文档（VAGUE）",
    "multi_query_rewrite": "Multi-Query 改写（BROAD）",
    "retrieve":            "混合检索 + 精排 + 置信度",
    "generate_rag":        "高置信度 RAG 回答",
    "web_search":          "联网搜索（MCP）",
    "generate_direct":     "低置信度 LLM 兜底",
    "generate_general":    "闲聊 / 通用直答",
    "enqueue_pending":     "低置信度入待审队列",
    "save_memory":         "摘要压缩 + 写 qa_sessions",
}

# 期望节点数（不含 __start__ / __end__）
EXPECTED_NODES = {
    "classify_query",
    "hyde_generate",
    "multi_query_rewrite",
    "retrieve",
    "generate_rag",
    "web_search",
    "generate_direct",
    "generate_general",
    "enqueue_pending",
    "save_memory",
}


# =============================================================================
# 一、工作流可视化
# =============================================================================

def visualize_workflow(graph, out_dir: Path | None = None) -> Path:
    """打印 ASCII 拓扑 / Mermaid，并落盘 .mmd / .png。

    为什么要三种形式：
      ① ASCII —— 终端立刻可读，展示条件分支（非纯线性）
      ② Mermaid 文本 —— 全环境可用，可粘贴到 https://mermaid.live
      ③ PNG —— 依赖 mermaid.ink 网络；失败时不影响后续案例

    参数
    ----
    graph : CompiledStateGraph
        build_qa_graph() 的返回值。
    out_dir : Path | None
        产物目录；默认 VIZ_OUT_DIR。

    返回
    ----
    Path
        实际使用的可视化输出目录。
    """
    out_dir = out_dir or VIZ_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    g = graph.get_graph()
    nodes = [n for n in g.nodes if n not in ("__start__", "__end__")]

    # ① 终端 ASCII：按业务拓扑画条件边（比单纯节点列表更直观）
    print("\n" + "═" * 64)
    print("  QA Agent 工作流可视化（ASCII）")
    print("═" * 64)
    print("""
  [START]
     │
     ▼
  [classify_query]  Query 分类
     │
     ├─ GENERAL ──────────────► [generate_general] ─┐
     ├─ GENERAL_WEB ─► [web_search] ─► [generate_general] ─┤
     ├─ PRECISE ──────────────► [retrieve] ─┐              │
     ├─ VAGUE ─► [hyde_generate] ──────────┤              │
     └─ BROAD ─► [multi_query_rewrite] ────┘              │
                              │                            │
                              ▼                            │
                         [retrieve]                        │
                              │                            │
              ┌───────────────┼───────────────┐            │
              │ high          │ low_web       │ low_direct │
              ▼               ▼               ▼            │
        [generate_rag]  [web_search]   [generate_direct]   │
              │               │               │            │
              │               ▼               │            │
              │        [generate_direct]      │            │
              │               │               │            │
              │               ▼               ▼            │
              │         [enqueue_pending] ◄───┘            │
              │               │                            │
              └───────┬───────┘                            │
                      ▼                                    │
               [save_memory] ◄─────────────────────────────┘
                      │
                      ▼
                   [END]
""")
    print("-" * 64)
    print(f"节点数: {len(nodes)}  （期望 {len(EXPECTED_NODES)}）")
    for name in nodes:
        print(f"  · {name:<22} {NODE_LABELS.get(name, '')}")

    # ② Mermaid（draw_mermaid 不依赖网络）
    mermaid_text = g.draw_mermaid()
    print("\n==== Mermaid 流程图代码 ====")
    print(mermaid_text)
    print("可复制到 https://mermaid.live 在线预览")

    mmd_path = out_dir / "workflow_qa_agent.mmd"
    mmd_path.write_text(mermaid_text, encoding="utf-8")
    print(f"\nMermaid 已写入: {mmd_path}")

    # ③ 尝试导出 PNG（需访问 mermaid.ink）
    png_path = out_dir / "workflow_qa_agent.png"
    try:
        png_bytes = g.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        print(f"PNG 流程图已写入: {png_path}")
    except Exception as err:
        logger.warning("visualize.png_failed", error=str(err))
        print(f"⚠️ PNG 导出失败（可忽略）: {err}")
        print("  请用上面的 Mermaid 文本在 https://mermaid.live 查看")

    print("═" * 64 + "\n")
    return out_dir


def assert_graph_topology(graph) -> None:
    """L1 断言：编译后节点集合与预期一致。"""
    nodes = {n for n in graph.nodes if n not in ("__start__", "__end__")}
    missing = EXPECTED_NODES - nodes
    extra = nodes - EXPECTED_NODES
    assert not missing, f"缺少节点: {missing}"
    assert not extra, f"多余节点: {extra}"
    print(f"✅ 图编译通过，节点 {len(nodes)} 个与预期一致")


# =============================================================================
# 二、辅助：student_id / 初始 State / 结果打印
# =============================================================================

async def resolve_student_id() -> str:
    """解析可写入 qa_sessions / knowledge_pending_queue 的 UUID。

    优先级：student01 → users 任意一条 → 随机 UUID（可能因 FK 写库静默失败）。
    """
    try:
        async with AsyncSessionLocal() as session:
            sid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username='student01' LIMIT 1")
                )
            ).scalar()
            if sid:
                return str(sid)
            sid = (await session.execute(text("SELECT id FROM users LIMIT 1"))).scalar()
            if sid:
                return str(sid)
    except Exception as err:
        logger.warning("resolve_student_id.db_failed", error=str(err))
    return str(uuid.uuid4())


def make_initial_state(
    message: str,
    *,
    student_id: str,
    session_id: str,
    enable_web_search: bool = False,
    course_id: str | None = None,
) -> dict:
    """组装与 API /qa/chat 对齐的初始 State（本轮增量字段）。"""
    return {
        "messages":           [HumanMessage(content=message)],
        "student_id":         student_id,
        "tenant_id":          "tenant_default",
        "session_id":         session_id,
        "course_id":          course_id,
        "query_type":         "PRECISE",  # 占位；classify_query_node 会覆盖
        "enable_web_search":  enable_web_search,
        "web_search_results": [],         # 每轮重置，避免跨轮污染
    }


def _section(title: str) -> None:
    print("\n" + "=" * 60)
    print(f"【{title}】")
    print("=" * 60)


def _print_result(label: str, message: str, result: dict) -> None:
    """摘要打印工作流终态（与 ChatResponse 关键字段对齐）。"""
    answer = result.get("answer") or ""
    preview = answer[:160] + ("..." if len(answer) > 160 else "")
    so = result.get("structured_output") or {}
    print(f"\n  [{label}]")
    print(f"    输入 message     : {message}")
    print(f"    query_type       : {result.get('query_type')}")
    print(f"    answer_mode      : {result.get('answer_mode')}")
    print(f"    confidence       : {result.get('confidence')}")
    print(f"    is_high_confidence: {result.get('is_high_confidence')}")
    print(f"    sources          : {result.get('sources')}")
    print(f"    fallback_used    : {result.get('fallback_used')}")
    print(f"    structured.conf  : {so.get('confidence')}")
    print(f"    answer 预览      : {preview}")


# =============================================================================
# 三、输入输出案例（ainvoke 完整工作流）
# =============================================================================

async def run_case(
    graph,
    *,
    name: str,
    message: str,
    student_id: str,
    session_id: str,
    enable_web_search: bool = False,
    expect_answer_modes: set[str] | None = None,
    expect_query_types: set[str] | None = None,
) -> dict:
    """跑单轮 ainvoke，打印 I/O，并按可选期望做软断言。"""
    state = make_initial_state(
        message,
        student_id=student_id,
        session_id=session_id,
        enable_web_search=enable_web_search,
    )
    config = build_config(student_id, session_id)
    result = await graph.ainvoke(state, config=config)
    _print_result(name, message, result)

    answer = (result.get("answer") or "").strip()
    assert answer, f"{name}: answer 为空"

    if expect_answer_modes is not None:
        mode = result.get("answer_mode")
        assert mode in expect_answer_modes, (
            f"{name}: answer_mode={mode!r} 不在期望 {expect_answer_modes}"
        )
    if expect_query_types is not None:
        qt = (result.get("query_type") or "").upper()
        assert qt in expect_query_types, (
            f"{name}: query_type={qt!r} 不在期望 {expect_query_types}"
        )

    print(f"  ✅ {name} 通过")
    return result


async def test_workflow_cases(graph) -> None:
    """覆盖主要分流路径的输入输出案例。

    各案例使用独立 session_id，避免 MemorySaver / 摘要互相干扰。
    answer_mode 依赖知识库与分类器，RAG 路径允许降级到 llm_direct（仍要求有回答）。
    """
    _section("输入输出案例：ainvoke 完整工作流")
    student_id = await resolve_student_id()
    print(f"  student_id: {student_id}")

    # #TODO  ① GENERAL：打招呼 → generate_general → save_memory
    await run_case(
        graph,
        name="① GENERAL 闲聊",
        message="你好",
        student_id=student_id,
        session_id=f"qa-graph-general-{uuid.uuid4().hex[:8]}",
        enable_web_search=False,
        expect_query_types={"GENERAL"},
        expect_answer_modes={"general"},
    )

    #TODO ② PRECISE / 知识库问题：期望走 retrieve → generate_rag（库不足时可能 llm_direct）
    await run_case(
        graph,
        name="② 知识库问题（期望 RAG）",
        message="商品聚合大模型的双塔召回架构是什么？",
        student_id=student_id,
        session_id=f"qa-graph-rag-{uuid.uuid4().hex[:8]}",
        enable_web_search=False,
        expect_query_types={"PRECISE", "VAGUE", "BROAD"},
        expect_answer_modes={"rag", "llm_direct"},
    )

    # todo ③ 宽泛总结：期望 BROAD → multi_query_rewrite → retrieve → …
    await run_case(
        graph,
        name="③ BROAD 宽泛总结",
        message="全面总结一下课程里大模型微调的所有方法",
        student_id=student_id,
        session_id=f"qa-graph-broad-{uuid.uuid4().hex[:8]}",
        enable_web_search=False,
        expect_query_types={"BROAD", "PRECISE", "VAGUE"},
        expect_answer_modes={"rag", "llm_direct"},
    )

    # todo ④ 知识库无关 + 不联网：低置信度 → generate_direct → enqueue_pending
    await run_case(
        graph,
        name="④ 低置信度直答（不联网）",
        message="量子纠错码表面码的最新实验突破是什么？",
        student_id=student_id,
        session_id=f"qa-graph-direct-{uuid.uuid4().hex[:8]}",
        enable_web_search=False,
        expect_answer_modes={"llm_direct", "rag", "general"},
    )

    # todo ⑤ 多轮记忆：同一 session_id 连问两轮，第二轮应能拿到非空回答
    _section("⑤ 多轮记忆（同一 thread_id）")
    session_id = f"qa-graph-multi-{uuid.uuid4().hex[:8]}"
    config = build_config(student_id, session_id)

    r1 = await graph.ainvoke(
        make_initial_state(
            "你好，我是学员小明",
            student_id=student_id,
            session_id=session_id,
        ),
        config=config,
    )
    _print_result("⑤-1 首轮", "你好，我是学员小明", r1)
    assert (r1.get("answer") or "").strip(), "⑤-1: answer 为空"

    r2 = await graph.ainvoke(
        make_initial_state(
            "还记得我叫什么吗？用一句话回答",
            student_id=student_id,
            session_id=session_id,
        ),
        config=config,
    )
    _print_result("⑤-2 次轮", "还记得我叫什么吗？用一句话回答", r2)
    assert (r2.get("answer") or "").strip(), "⑤-2: answer 为空"
    # messages 经 add_messages + checkpointer 累积；至少应有多轮痕迹
    msg_count = len(r2.get("messages") or [])
    print(f"    终态 messages 条数: {msg_count}")
    assert msg_count >= 2, f"⑤-2: messages 过少 ({msg_count})，记忆可能未生效"
    print("  ✅ ⑤ 多轮记忆通过")

    print("\n✅ 全部输入输出案例通过")


# =============================================================================
# 四、入口
# =============================================================================

async def main(viz_only: bool = False) -> None:
    """编译图 → 可视化 →（可选）跑输入输出案例。"""
    _section("编译 QA 图")
    graph = build_qa_graph()
    assert_graph_topology(graph)
    visualize_workflow(graph)

    if viz_only:
        print("已按 --viz-only 仅输出可视化，跳过工作流案例。")
        return

    await test_workflow_cases(graph)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="测试 build_qa_graph 完整工作流（含可视化与 I/O 案例）",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="仅可视化工作流，不调用 LLM / Milvus / DB",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(viz_only=args.viz_only))
