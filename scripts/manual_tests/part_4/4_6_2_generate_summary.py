# scripts/manual_tests/4_6_2_test_generate_summary.py
# 构造迷你工作流：简历解析（文本提取 + 结构化）→ 六维度评审 → 逐条问题诊断 → 整体评价
#
# 依赖：DeepSeek API（.env.local 中 DEEPSEEK_API_KEY）、PyMuPDF
# 运行（项目根目录）：
#   python scripts/manual_tests/4_6_2_test_generate_summary.py
#
# 也可指定 PDF 目录：
#   python scripts/manual_tests/4_6_2_test_generate_summary.py E:\path\to\pdf_dir
#
# 仅可视化工作流（不跑 LLM）：
#   python scripts/manual_tests/4_6_2_test_generate_summary.py --viz-only

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

# 保证从项目根目录可导入 backend
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langgraph.graph import END, START, StateGraph

from backend.agents.resume.nodes import (
    diagnose_issues_node,
    extract_structured_node,
    extract_text_node,
    generate_summary_node,
    run_six_dimensions_node,
)
from backend.agents.resume.state import ResumeState
from backend.core.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)

# 默认扫描目录：scripts/tmp（与 4_6_1 测试一致，可放多份 PDF）
DEFAULT_PDF_DIR = ROOT / "scripts" / "tmp"
# 可视化产物目录
VIZ_OUT_DIR = ROOT / "scripts" / "tmp" / "generate_summary_out"

# 节点中文说明（终端 ASCII 图用）
NODE_LABELS = {
    "extract_text": "PDF 文本提取",
    "extract_structured": "结构化解析",
    "run_six_dimensions": "六维度并行评审",
    "diagnose_issues": "逐条问题诊断",
    "generate_summary": "整体评价",
}

PRIORITY_LABEL = {
    "high": "高",
    "medium": "中",
    "low": "低",
}


def build_parse_six_diagnose_and_summary_graph():
    """简历解析 + 六维评审 + 问题诊断 + 整体评价迷你图（不含入库）。"""
    builder = StateGraph(ResumeState)
    builder.add_node("extract_text", extract_text_node)
    builder.add_node("extract_structured", extract_structured_node)
    builder.add_node("run_six_dimensions", run_six_dimensions_node)
    builder.add_node("diagnose_issues", diagnose_issues_node)
    builder.add_node("generate_summary", generate_summary_node)

    builder.add_edge(START, "extract_text")
    builder.add_edge("extract_text", "extract_structured")
    builder.add_edge("extract_structured", "run_six_dimensions")
    builder.add_edge("run_six_dimensions", "diagnose_issues")
    builder.add_edge("diagnose_issues", "generate_summary")
    builder.add_edge("generate_summary", END)
    return builder.compile()


def visualize_workflow(graph, out_dir: Path | None = None) -> Path:
    """打印 ASCII / Mermaid，并落盘 .mmd / .png。

    返回可视化输出目录。PNG 依赖 mermaid.ink 网络；失败时仍保留 Mermaid 文本。
    """
    out_dir = out_dir or VIZ_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    g = graph.get_graph()
    nodes = [n for n in g.nodes if n not in ("__start__", "__end__")]

    # ① 终端 ASCII 流程图
    print("\n" + "═" * 64)
    print("  工作流可视化（ASCII）")
    print("═" * 64)
    print("  [START]")
    for name in nodes:
        label = NODE_LABELS.get(name, name)
        print(f"     │")
        print(f"     ▼")
        print(f"  [{name}]  {label}")
    print("     │")
    print("     ▼")
    print("  [END]")
    print("-" * 64)
    print(f"节点数: {len(nodes)}  |  边: START → {' → '.join(nodes)} → END")

    # ② Mermaid（全版本可用）
    mermaid_text = g.draw_mermaid()
    print("\n==== Mermaid 流程图代码 ====")
    print(mermaid_text)
    print("可复制到 https://mermaid.live 在线预览")

    mmd_path = out_dir / "workflow_generate_summary.mmd"
    mmd_path.write_text(mermaid_text, encoding="utf-8")
    print(f"\nMermaid 已写入: {mmd_path}")

    # ③ 尝试导出 PNG（需访问 mermaid.ink）
    png_path = out_dir / "workflow_generate_summary.png"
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


def list_pdf_files(pdf_dir: Path) -> list[Path]:
    """列出目录下所有 PDF（不递归）。"""
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF 目录不存在: {pdf_dir}")
    files = sorted(pdf_dir.glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"目录下未找到 PDF: {pdf_dir}")
    return files


def initial_state(pdf_path: Path) -> dict:
    """构造节点所需的最小初始 state。"""
    return {
        "messages": [],
        "student_id": "manual-test",
        "tenant_id": "tenant_default",
        "review_id": str(uuid.uuid4()),
        "pdf_minio_path": "",
        "pdf_local_path": str(pdf_path),
        "raw_text": "",
        "page_count": 0,
        "structured": None,
        "dimension_scores": [],
        "weighted_score": 0.0,
        "issues": [],
        "summary": None,
        "fallback_used": False,
        "structured_output": None,
    }


def print_report(pdf_path: Path, result: dict) -> None:
    """终端打印结构化摘要 + 六维评审 + 逐条问题诊断 + 整体评价。"""
    structured = result.get("structured") or {}
    scores = result.get("dimension_scores") or []
    weighted = result.get("weighted_score", 0)
    issues = result.get("issues") or []
    summary = result.get("summary") or {}

    print("\n" + "═" * 64)
    print(f"  PDF: {pdf_path.name}")
    print("═" * 64)
    print(f"姓名: {structured.get('name', '—')}")
    print(f"求职意向: {structured.get('target_position', '—')}")
    print(f"页数: {result.get('page_count', 0)} | 原文长度: {len(result.get('raw_text') or '')}")
    print(f"技能: {', '.join((structured.get('skills_list') or [])[:10]) or '—'}")
    print(f"项目数: {len(structured.get('projects') or [])}")
    print("-" * 64)
    print(f"加权综合分: {weighted}")
    print("-" * 64)
    for d in scores:
        name = d.get("dimension", d.get("key", "?"))
        score = d.get("score", 0)
        weight = int(float(d.get("weight", 0)) * 100)
        print(f"[{score:>3}] {name}（权重 {weight}%）")
        for issue in (d.get("issues") or [])[:3]:
            print(f"      · 问题: {issue}")
        for tip in (d.get("suggestions") or [])[:2]:
            print(f"      · 建议: {tip}")

    # 节点⑥：逐条问题诊断
    high = sum(1 for i in issues if i.get("priority") == "high")
    medium = sum(1 for i in issues if i.get("priority") == "medium")
    low = sum(1 for i in issues if i.get("priority") == "low")
    print("-" * 64)
    print(f"问题诊断共 {len(issues)} 条（高 {high} / 中 {medium} / 低 {low}）")
    print("-" * 64)
    if not issues:
        print("  （无诊断问题）")
    else:
        for idx, item in enumerate(issues, 1):
            pri = item.get("priority", "low")
            pri_label = PRIORITY_LABEL.get(pri, pri)
            dim = item.get("dimension", "—")
            loc = item.get("location", "—")
            desc = item.get("description", "—")
            tip = item.get("suggestion", "—")
            print(f"  {idx}. [{pri_label}] {dim}")
            print(f"     位置: {loc}")
            print(f"     问题: {desc}")
            print(f"     建议: {tip}")

    # 节点⑦：整体评价
    print("-" * 64)
    print("整体评价（generate_summary）")
    print("-" * 64)
    if not summary:
        print("  （无整体评价）")
    else:
        print(f"综合评语: {summary.get('overall_comment', '—')}")
        print(f"岗位匹配: {summary.get('fit_assessment', '—')}")
        highlights = summary.get("highlights") or []
        print("核心亮点:")
        if not highlights:
            print("  （无）")
        else:
            for h in highlights:
                print(f"  · {h}")
        improvements = summary.get("core_improvements") or []
        print("改进方向:")
        if not improvements:
            print("  （无）")
        else:
            for tip in improvements:
                print(f"  · {tip}")
    print("═" * 64)


async def review_one(graph, pdf_path: Path) -> dict:
    logger.info("workflow.start", pdf=str(pdf_path))
    result = await graph.ainvoke(initial_state(pdf_path))
    print_report(pdf_path, result)

    # 同步落一份 JSON，便于对照调试
    out_dir = ROOT / "scripts" / "tmp" / "generate_summary_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{pdf_path.stem}_generate_summary.json"
    payload = {
        "pdf": str(pdf_path),
        "page_count": result.get("page_count"),
        "structured": result.get("structured"),
        "weighted_score": result.get("weighted_score"),
        "dimension_scores": result.get("dimension_scores"),
        "issues": result.get("issues"),
        "summary": result.get("summary"),
    }
    out_file.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"结果已写入: {out_file}")
    return result


async def main(pdf_dir: Path, viz_only: bool = False) -> None:
    graph = build_parse_six_diagnose_and_summary_graph()
    visualize_workflow(graph)

    if viz_only:
        print("已按 --viz-only 仅输出可视化，跳过 PDF 评审。")
        return

    pdf_files = list_pdf_files(pdf_dir)
    print(f"扫描目录: {pdf_dir}")
    print(f"发现 PDF {len(pdf_files)} 份: {[p.name for p in pdf_files]}")

    for pdf in pdf_files:
        try:
            await review_one(graph, pdf)
        except Exception as e:
            logger.error("workflow.failed", pdf=str(pdf), error=str(e))
            print(f"\n❌ 处理失败: {pdf.name} → {e}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="简历解析 + 六维评审 + 问题诊断 + 整体评价迷你工作流（含可视化）",
    )
    parser.add_argument(
        "pdf_dir",
        nargs="?",
        default=str(DEFAULT_PDF_DIR),
        help=f"PDF 目录（默认: {DEFAULT_PDF_DIR}）",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="仅可视化工作流，不调用 LLM 评审",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(main(Path(args.pdf_dir).resolve(), viz_only=args.viz_only))
