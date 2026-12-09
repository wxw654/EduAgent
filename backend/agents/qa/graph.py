# backend/agents/qa/graph.py
"""
QA Agent 的 LangGraph 状态图定义与编译入口。

职责：
  - 注册 nodes.py 中的全部节点
  - 用条件边把「分类 → 检索/生成 → 收尾」串成完整 DAG
  - 绑定 MemorySaver（checkpointer），支持按 thread_id 的多轮记忆

图拓扑示意：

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
"""

from langgraph.graph import StateGraph, START, END

from backend.agents.qa.state import QAState
from backend.agents.qa.nodes import (
    classify_query_node,
    hyde_generate_node,
    multi_query_rewrite_node,
    retrieve_node,
    generate_rag_node,
    web_search_node,
    generate_direct_node,
    generate_general_node,
    enqueue_pending_node,
    save_memory_node,
)
from backend.core.memory import get_memory_saver


# ──────────────────────────────────────────────────────────────
# 条件路由函数（供 add_conditional_edges 使用）
# 返回值必须与 path_map 的 key 一致
# ──────────────────────────────────────────────────────────────

def _route_by_query_type(state: QAState) -> str:
    """
    classify_query 之后的路由：根据 query_type 和 enable_web_search 分流。

    GENERAL + enable_web_search=True  → "GENERAL_WEB"：先联网再回答
    GENERAL + enable_web_search=False → "GENERAL"：直接 LLM
    PRECISE / VAGUE / BROAD           → 直接进对应检索分支（字符串原样返回）
    """
    qt = state.get("query_type", "PRECISE").upper()
    # 闲聊也可以联网（例如问天气），单独拆出 GENERAL_WEB，避免与纯 GENERAL 混淆
    if qt == "GENERAL" and state.get("enable_web_search", False):
        return "GENERAL_WEB"
    return qt


def _route_by_confidence(state: QAState) -> str:
    """
    retrieve 之后的路由：根据置信度和联网开关分流。

    is_high_confidence=True              → "high"：RAG 高质量回答
    is_high_confidence=False
      + enable_web_search=True           → "low_web"：先联网补充再直答
      + enable_web_search=False          → "low_direct"：直接 LLM 兜底
    """
    if state.get("is_high_confidence", False):
        return "high"
    if state.get("enable_web_search", False):
        return "low_web"
    return "low_direct"


def _route_after_web_search(state: QAState) -> str:
    """
    web_search 节点被两条路径共用，走完搜索后需要区分去向：

      - 来自 GENERAL_WEB 路径（query_type=GENERAL）→ generate_general
      - 来自低置信度路径（专业问题但知识库不够） → generate_direct

    用 query_type 区分，而不是再设一个专用标志位，减少 State 字段。
    """
    if state.get("query_type", "").upper() == "GENERAL":
        return "generate_general"
    return "generate_direct"


def build_qa_graph():
    """
    构建并编译 QA Agent 的 LangGraph 状态图。

    Returns:
        编译后的 CompiledGraph，供 API 层和 Orchestrator 调用。
        已绑定 checkpointer，调用时需传入 configurable.thread_id。
    """
    builder = StateGraph(QAState)

    # ── 注册节点（名称字符串是边里引用的 id）────────────────────
    builder.add_node("classify_query",       classify_query_node)
    builder.add_node("hyde_generate",        hyde_generate_node)
    builder.add_node("multi_query_rewrite",  multi_query_rewrite_node)
    builder.add_node("retrieve",             retrieve_node)
    builder.add_node("generate_rag",         generate_rag_node)
    builder.add_node("web_search",           web_search_node)
    builder.add_node("generate_direct",      generate_direct_node)
    builder.add_node("generate_general",     generate_general_node)
    builder.add_node("enqueue_pending",      enqueue_pending_node)
    builder.add_node("save_memory",          save_memory_node)

    # ── 入口：所有请求先分类 ──────────────────────────────────
    builder.add_edge(START, "classify_query")

    # ── 条件边①：Query 类型路由 ──────────────────────────────
    # path_map 的 key 对应 _route_by_query_type 的返回值
    builder.add_conditional_edges(
        "classify_query",
        _route_by_query_type,
        {
            "GENERAL":     "generate_general",      # 闲聊直答
            "GENERAL_WEB": "web_search",            # 闲聊 + 先联网
            "PRECISE":     "retrieve",              # 精确检索
            "VAGUE":       "hyde_generate",         # 先 HyDE 再检索
            "BROAD":       "multi_query_rewrite",   # 先改写再检索
        },
    )

    # VAGUE / BROAD 预处理完成后汇入同一 retrieve 节点
    builder.add_edge("hyde_generate",       "retrieve")
    builder.add_edge("multi_query_rewrite", "retrieve")

    # ── 条件边②：置信度路由（仅专业检索路径会走到这里）────────
    builder.add_conditional_edges(
        "retrieve",
        _route_by_confidence,
        {
            "high":       "generate_rag",      # 知识库够用 → RAG
            "low_web":    "web_search",        # 不够用且允许联网
            "low_direct": "generate_direct",   # 不够用且不联网 → LLM 兜底
        },
    )

    # ── 条件边③：web_search 出口路由（GENERAL_WEB vs 低置信度）──
    builder.add_conditional_edges(
        "web_search",
        _route_after_web_search,
        {
            "generate_general": "generate_general",
            "generate_direct":  "generate_direct",
        },
    )

    # ── 固定边：各生成节点 → 收尾节点 ────────────────────────
    # 高置信度 / 闲聊：直接存记忆后结束
    builder.add_edge("generate_rag",     "save_memory")
    builder.add_edge("generate_general", "save_memory")
    # 低置信度：先入待审队列，再存记忆（便于教师补知识）
    builder.add_edge("generate_direct",  "enqueue_pending")
    builder.add_edge("enqueue_pending",  "save_memory")
    builder.add_edge("save_memory",      END)

    # ── 编译：绑定 MemorySaver，按 thread_id 持久化对话状态 ──
    checkpointer = get_memory_saver("qa")
    return builder.compile(checkpointer=checkpointer)


if __name__ == '__main__':
    graph = build_qa_graph()
    print('图编译成功')
    print('节点列表：', list(graph.nodes.keys()))
