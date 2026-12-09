# backend/agents/resume/graph.py
"""
简历审查 Agent 的 LangGraph 状态图组装。

拓扑（无分支、无 interrupt、无 checkpointer —— 一次性任务）：

  START
    → upload_to_minio      # 本地模式空跑
    → download_pdf         # 本地模式空跑
    → extract_text         # PDF → raw_text（线程池）
    → extract_structured   # LLM 结构化抽取
    → run_six_dimensions   # 六维并行评审（性能关键路径）
    → diagnose_issues      # Think + 问题清单
    → generate_summary     # 整体评价
    → save_results         # 写库 + 清临时文件
    → END

对外用法：
  graph = build_resume_graph()
  result = await graph.ainvoke({...ResumeState 初始字段...})
"""

from langgraph.graph import StateGraph, START, END

from backend.agents.resume.state import ResumeState
from backend.agents.resume.nodes import (  # 导入 8 个节点函数
    upload_to_minio_node,
    download_pdf_node,
    extract_text_node,
    extract_structured_node,
    run_six_dimensions_node,
    diagnose_issues_node,
    generate_summary_node,
    save_results_node,
)


def build_resume_graph():
    """构建并编译简历审查 Agent 的状态图。

    设计要点：
      - 状态类型：ResumeState（TypedDict，节点返回 dict 片段合并进 state）
      - 拓扑：严格顺次边，无条件分支 / 人工 interrupt
      - 不传 checkpointer：一次性批处理任务，无需断点恢复
      - 六维度并行发生在 run_six_dimensions_node 内部（asyncio.gather），
        图层面仍是单节点，便于编排与日志追踪

    Returns:
        已 compile 的 LangGraph 可运行图（支持 ainvoke / astream）
    """
    # TODO 1.初始化一张图
    builder = StateGraph(ResumeState)  # 用 ResumeState 作为图的状态类型

    # TODO 2.── ① 注册 8 个节点（节点名 → 节点函数）──
    # 节点名会出现在日志 / 可视化中，与 nodes.py 中的函数一一对应
    builder.add_node("upload_to_minio", upload_to_minio_node)
    builder.add_node("download_pdf", download_pdf_node)
    builder.add_node("extract_text", extract_text_node)
    builder.add_node("extract_structured", extract_structured_node)
    builder.add_node("run_six_dimensions", run_six_dimensions_node)
    builder.add_node("diagnose_issues", diagnose_issues_node)
    builder.add_node("generate_summary", generate_summary_node)
    builder.add_node("save_results", save_results_node)

    #TODO  ── ② 顺次连边：START → … → END（一条直线，无分支）──
    # 上游节点写入的 state 字段，下游节点通过 state[...] 读取
    builder.add_edge(START, "upload_to_minio")
    builder.add_edge("upload_to_minio", "download_pdf")
    builder.add_edge("download_pdf", "extract_text")
    builder.add_edge("extract_text", "extract_structured")
    builder.add_edge("extract_structured", "run_six_dimensions")
    builder.add_edge("run_six_dimensions", "diagnose_issues")
    builder.add_edge("diagnose_issues", "generate_summary")
    builder.add_edge("generate_summary", "save_results")
    builder.add_edge("save_results", END)


    # TODO ── ③ 编译 ──
    # 不传 checkpointer：一次性任务，不需要断点恢复 / 人工确认
    return builder.compile()


# ═══════════════════════════════════════════════════════════════════════════
# 模块自测：编译图并打印节点列表（不真正跑 LLM）
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    g = build_resume_graph()
    # 过滤掉 LangGraph 内部的 __start__ / __end__ 虚拟节点
    nodes = [
        n for n in g.get_graph().nodes if n not in ("__start__", "__end__")
    ]
    print("图编译成功:", g is not None)
    print("节点数:", len(nodes))
    print("节点:", nodes)
