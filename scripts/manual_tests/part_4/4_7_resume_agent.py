# scripts/manual_tests/4_7_test_resume_agent.py
# =============================================================================
# 第 4.7 章手动测试：验证 backend/agents/resume/graph.py 完整 8 节点工作流
# =============================================================================
#
# 与 4_5 / 4_6_x 迷你图的区别：
#   - 本脚本直接调用 build_resume_graph()（生产同款图），不自建 StateGraph
#   - 覆盖全部 8 节点，含 upload/download（本地空跑）与 save_results（写库）
#
# 工作流顺序：
#   START → upload_to_minio → download_pdf → extract_text → extract_structured
#        → run_six_dimensions → diagnose_issues → generate_summary → save_results → END
#
# 依赖：
#   - DeepSeek API（.env.local 中 DEEPSEEK_API_KEY）
#   - PyMuPDF（PDF 文本提取）
#   - PostgreSQL（save_results 更新 resume_reviews）
#
# 运行（项目根目录，建议用 edu_agent 环境）：
#   python scripts/manual_tests/4_7_test_resume_agent.py
#
# 指定 PDF 目录：
#   python scripts/manual_tests/4_7_test_resume_agent.py E:\path\to\pdf_dir
#
# 仅可视化工作流（不跑 LLM / 不写库）：
#   python scripts/manual_tests/4_7_test_resume_agent.py --viz-only
#
# 产物目录：scripts/tmp/resume_agent_out/
#   - workflow_resume_agent.mmd / .png   流程图
#   - <pdf名>_resume_agent.json         每份简历的完整审查结果

from __future__ import annotations  # 允许类型注解里用 Path | None 等（无需 from __future__ 以外的兼容写法）

# ── 标准库 ──
import argparse          # 命令行参数：pdf_dir、--viz-only
import asyncio           # 异步入口：asyncio.run(main(...))
import json              # 将审查结果落盘为 JSON，便于对照调试
import shutil            # copy2：复制 PDF 到临时目录（保护原件）
import sys               # 把项目根加入 sys.path，保证可 import backend
import tempfile          # 系统临时目录：save_results 会删 pdf_local_path
import uuid              # 生成 review_id / 兜底 student_id
from pathlib import Path

# ── 第三方 ──
from sqlalchemy import text  # 原生 SQL：插入/查询 resume_reviews、查找用户

# ── 路径引导：本文件在 scripts/manual_tests/part_4/，parents[3] = 项目根 EduAgent/ ──
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # 插入最前，优先用本地 backend 包

# ── 本项目 ──
from backend.agents.resume.graph import build_resume_graph  # 生产同款编译图
from backend.core.logger import configure_logging, get_logger
from backend.dependencies import AsyncSessionLocal         # 异步 DB Session 工厂

configure_logging()                 # 初始化结构化日志（与 API 进程一致）
logger = get_logger(__name__)       # 本模块 logger，过滤时用脚本路径

# 默认扫描目录：scripts/tmp（可放多份 PDF；与 4_5/4_6 测试一致）
DEFAULT_PDF_DIR = ROOT / "scripts" / "tmp"
# 可视化 + JSON 产物目录（与 PDF 同级的子目录，避免扫到 JSON）
VIZ_OUT_DIR = ROOT / "scripts" / "tmp" / "resume_agent_out"

# 节点英文名 → 中文说明（终端 ASCII 流程图用；顺序与 graph.py 注册顺序一致）
NODE_LABELS = {
    "upload_to_minio": "上传对象存储（本地跳过）",   # 生产可传 MinIO；本地已有文件则空跑
    "download_pdf": "下载 PDF（本地跳过）",         # 生产从对象存储拉到本地；本地已就绪则空跑
    "extract_text": "PDF 文本提取",                 # PyMuPDF，双栏启发式
    "extract_structured": "结构化解析",             # LLM Function Calling → ResumeStructured
    "run_six_dimensions": "六维度并行评审",         # asyncio.gather 并行打分
    "diagnose_issues": "逐条问题诊断",              # 产出按 high→medium→low 排序的 issues
    "generate_summary": "整体评价",                 # highlights / improvements / comment / fit
    "save_results": "结果入库",                     # UPDATE resume_reviews + 删临时 PDF
}

# 诊断优先级英文 → 中文（print_report 展示用）
PRIORITY_LABEL = {
    "high": "高",
    "medium": "中",
    "low": "低",
}


# =============================================================================
# 一、工作流可视化
# =============================================================================

def visualize_workflow(graph, out_dir: Path | None = None) -> Path:
    """打印 ASCII / Mermaid，并落盘 .mmd / .png。

    为什么要三种形式：
      ① ASCII —— 终端立刻可读，适合课堂演示
      ② Mermaid 文本 —— 全环境可用，可粘贴到 https://mermaid.live
      ③ PNG —— 依赖 mermaid.ink 网络；失败时不影响测试继续

    参数
    ----
    graph : CompiledStateGraph
        build_resume_graph() 的返回值。
    out_dir : Path | None
        产物目录；默认 VIZ_OUT_DIR。

    返回
    ----
    Path
        实际使用的可视化输出目录。
    """
    out_dir = out_dir or VIZ_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)  # 目录不存在则创建

    # get_graph() 返回可画图的 Graph 对象（含 nodes / edges）
    g = graph.get_graph()
    # LangGraph 会注入虚拟节点 __start__ / __end__，ASCII 图里单独画，这里过滤掉
    nodes = [n for n in g.nodes if n not in ("__start__", "__end__")]

    # ① 终端 ASCII 流程图（自上而下，与真实边顺序一致）
    print("\n" + "═" * 64)
    print("  简历审查 Agent 工作流可视化（ASCII）")
    print("═" * 64)
    print("  [START]")
    for name in nodes:
        label = NODE_LABELS.get(name, name)  # 未知节点名则原样打印
        print("     │")
        print("     ▼")
        print(f"  [{name}]  {label}")
    print("     │")
    print("     ▼")
    print("  [END]")
    print("-" * 64)
    print(f"节点数: {len(nodes)}  |  边: START → {' → '.join(nodes)} → END")

    # ② Mermaid（draw_mermaid 不依赖网络，始终能拿到文本）
    mermaid_text = g.draw_mermaid()
    print("\n==== Mermaid 流程图代码 ====")
    print(mermaid_text)
    print("可复制到 https://mermaid.live 在线预览")

    mmd_path = out_dir / "workflow_resume_agent.mmd"
    mmd_path.write_text(mermaid_text, encoding="utf-8")  # 显式 utf-8，避免 Windows 默认编码踩坑
    print(f"\nMermaid 已写入: {mmd_path}")

    # ③ 尝试导出 PNG（需访问 mermaid.ink；教室无网时可忽略）
    png_path = out_dir / "workflow_resume_agent.png"
    try:
        png_bytes = g.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
        print(f"PNG 流程图已写入: {png_path}")
    except Exception as err:
        # 不 raise：可视化失败不应阻断后续 PDF 评审
        logger.warning("visualize.png_failed", error=str(err))
        print(f"⚠️ PNG 导出失败（可忽略）: {err}")
        print("  请用上面的 Mermaid 文本在 https://mermaid.live 查看")

    print("═" * 64 + "\n")
    return out_dir


# =============================================================================
# 二、PDF / 数据库辅助
# =============================================================================

def list_pdf_files(pdf_dir: Path) -> list[Path]:
    """列出目录下所有 PDF（不递归）。

    不递归的原因：产物目录 resume_agent_out/ 在 pdf_dir 下时，
    若递归会误扫到无关文件；当前只扫一层 *.pdf。
    """
    if not pdf_dir.is_dir():
        raise FileNotFoundError(f"PDF 目录不存在: {pdf_dir}")
    files = sorted(pdf_dir.glob("*.pdf"))  # sorted：多次运行顺序稳定，便于对比日志
    if not files:
        raise FileNotFoundError(f"目录下未找到 PDF: {pdf_dir}")
    return files


async def resolve_student_id() -> str:
    """解析用于写库的 student_id。

    优先级：
      1. username='student01'（演示账号，与旧 4_7 单测一致）
      2. users 表任意一条（库里没有 student01 时兜底）
      3. 随机 UUID（极端：无用户表数据；外键若存在可能 INSERT 失败）
    """
    async with AsyncSessionLocal() as session:
        # scalar()：取第一行第一列；无结果返回 None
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
    return str(uuid.uuid4())


async def ensure_review_row(review_id: str, student_id: str, pdf_name: str) -> None:
    """插入一条 status=processing 的 resume_reviews 记录。

    为什么必须先 INSERT：
      save_results_node 只做 UPDATE ... WHERE id = :review_id。
      若不存在行，UPDATE 影响 0 行仍可能「成功提交」，但后续 DB 校验查不到数据。
      生产 API（resume.py /upload）也是先插 processing 再 ainvoke 图。
    """
    async with AsyncSessionLocal() as session:
        await session.execute(
            text("""
                INSERT INTO resume_reviews
                    (id, tenant_id, student_id, pdf_minio_path, status)
                VALUES
                    (:id, 'tenant_default', :sid, :path, 'processing')
            """),
            {
                "id": review_id,
                "sid": student_id,
                # 手动测试不真正上传 MinIO，path 仅作占位标识来源
                "path": f"resumes/manual/{pdf_name}",
            },
        )
        await session.commit()  # 显式提交，供后续 UPDATE 能命中该行


async def fetch_review_row(review_id: str) -> dict | None:
    """读回入库结果，做端到端校验。

    使用 JSONB 操作符抽取关键字段：
      scores->>'weighted_score'           加权分（文本）
      structured_data->>'name'            姓名
      jsonb_array_length(issues)          问题条数
      summary->>'overall_comment'         综合评语
    """
    async with AsyncSessionLocal() as session:
        row = (
            await session.execute(
                text("""
                    SELECT status,
                           (scores->>'weighted_score') AS ws,
                           (structured_data->>'name') AS nm,
                           jsonb_array_length(issues) AS cnt,
                           summary->>'overall_comment' AS comment
                    FROM resume_reviews
                    WHERE id = :id
                """),
                {"id": review_id},
            )
        ).mappings().fetchone()  # mappings()：按列名取，比元组下标更可读
    return dict(row) if row else None


def initial_state(pdf_path: Path, review_id: str, student_id: str) -> dict:
    """构造完整 ResumeState 初始值（与 API 层 upload 对齐）。

    字段分组与 state.py 中 ResumeState 一致：
      - 请求上下文：student_id / tenant_id / review_id / pdf_*_path
      - 解析中间结果：raw_text / page_count（后续节点写入）
      - 结构化 / 六维 / 诊断 / 评价：由对应节点填充
      - fallback_used / structured_output：末节点标记与 API 回包

    注意：pdf_local_path 应指向「临时副本」，因为 save_results 会 os.remove 它。
    """
    return {
        "messages": [],
        "student_id": student_id,
        "tenant_id": "tenant_default",
        "review_id": review_id,
        "pdf_minio_path": "",           # 本地模式留空（遗留字段）
        "pdf_local_path": str(pdf_path),  # 真正给 extract_text / save_results 用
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


# =============================================================================
# 三、终端报告
# =============================================================================

def print_report(pdf_path: Path, result: dict, db_row: dict | None) -> None:
    """终端打印完整审查报告（结构化 → 六维 → 诊断 → 评价 → DB 校验）。

    result 来自 graph.ainvoke 的最终合并 State；
    db_row 来自 fetch_review_row，用于确认 save_results 真的写进了库。
    """
    # or {} / or []：节点异常时字段可能为 None，避免 .get 后再下标崩溃
    structured = result.get("structured") or {}
    scores = result.get("dimension_scores") or []
    weighted = result.get("weighted_score", 0)
    issues = result.get("issues") or []
    summary = result.get("summary") or {}

    print("\n" + "═" * 64)
    print(f"  PDF: {pdf_path.name}")
    print("═" * 64)
    # review_id 一般在 structured_output 里；State 本身也可能保留
    print(
        f"review_id: {result.get('review_id') or (result.get('structured_output') or {}).get('review_id')}"
    )
    print(f"姓名: {structured.get('name', '—')}")
    print(f"求职意向: {structured.get('target_position', '—')}")
    print(f"页数: {result.get('page_count', 0)} | 原文长度: {len(result.get('raw_text') or '')}")
    # 技能可能很长，只展示前 10 个标签
    print(f"技能: {', '.join((structured.get('skills_list') or [])[:10]) or '—'}")
    print(f"项目数: {len(structured.get('projects') or [])}")

    # ── 六维度 ──
    print("-" * 64)
    print(f"加权综合分: {weighted}")
    print("-" * 64)
    for d in scores:
        name = d.get("dimension", d.get("key", "?"))
        score = d.get("score", 0)
        # weight 存 0~1 小数，展示为百分比
        weight = int(float(d.get("weight", 0)) * 100)
        print(f"[{score:>3}] {name}（权重 {weight}%）")
        # 每维只摘前几条，避免终端刷屏
        for issue in (d.get("issues") or [])[:3]:
            print(f"      · 问题: {issue}")
        for tip in (d.get("suggestions") or [])[:2]:
            print(f"      · 建议: {tip}")

    # ── 逐条问题诊断（已按优先级排序）──
    high = sum(1 for i in issues if i.get("priority") == "high")
    medium = sum(1 for i in issues if i.get("priority") == "medium")
    low = sum(1 for i in issues if i.get("priority") == "low")
    print("-" * 64)
    print(f"问题诊断共 {len(issues)} 条（高 {high} / 中 {medium} / 低 {low}）")
    if not issues:
        print("  （无诊断问题）")
    else:
        for idx, item in enumerate(issues, 1):
            pri = item.get("priority", "low")
            pri_label = PRIORITY_LABEL.get(pri, pri)
            print(f"  {idx}. [{pri_label}] {item.get('dimension', '—')}")
            print(f"     位置: {item.get('location', '—')}")
            print(f"     问题: {item.get('description', '—')}")
            print(f"     建议: {item.get('suggestion', '—')}")

    # ── 整体评价（generate_summary 四字段）──
    print("-" * 64)
    print("整体评价")
    if not summary:
        print("  （无整体评价）")
    else:
        print(f"综合评语: {summary.get('overall_comment', '—')}")
        print(f"岗位匹配: {summary.get('fit_assessment', '—')}")
        for h in summary.get("highlights") or []:
            print(f"  · 亮点: {h}")
        for tip in summary.get("core_improvements") or []:
            print(f"  · 改进: {tip}")

    # ── DB 校验：确认 status 已变为 done，且关键 JSONB 可读 ──
    print("-" * 64)
    if db_row:
        print(
            f"DB 校验: status={db_row.get('status')} | 加权分={db_row.get('ws')} "
            f"| 姓名={db_row.get('nm')} | 问题数={db_row.get('cnt')}"
        )
        print(f"DB 评语: {db_row.get('comment') or '—'}")
    else:
        print("DB 校验: 未查到记录")
    print("═" * 64)


# =============================================================================
# 四、单份 PDF 端到端评审
# =============================================================================

async def review_one(graph, pdf_path: Path, student_id: str) -> dict:
    """对单份 PDF 跑完整图，并打印报告 + 落盘 JSON。

    关键步骤：先把 PDF 复制到系统临时目录。
      原因：save_results_node 成功后会 os.remove(pdf_local_path)。
      若直接传 scripts/tmp 下的原件路径，原 PDF 会被删掉。
      生产 API 也是写 tempfile 后再 ainvoke，此处对齐该行为。
    """
    review_id = str(uuid.uuid4())  # 与 resume_reviews.id、临时文件名共用
    # 临时文件名带 review_id，避免并发测多份 PDF 时互相覆盖
    tmp_path = Path(tempfile.gettempdir()) / f"{review_id}_{pdf_path.name}"
    shutil.copy2(pdf_path, tmp_path)  # copy2 保留修改时间等元数据
    logger.info(
        "workflow.start",
        pdf=str(pdf_path),
        review_id=review_id,
        tmp=str(tmp_path),
    )

    # ① 先插 processing 行 → ② ainvoke 整图 → ③ 读库校验 → ④ 终端报告
    await ensure_review_row(review_id, student_id, pdf_path.name)
    # TODO 调用工作流
    result = await graph.ainvoke(initial_state(tmp_path, review_id, student_id))
    db_row = await fetch_review_row(review_id)
    print_report(pdf_path, result, db_row)

    # 同步落一份 JSON，便于 diff / 课后对照（ensure_ascii=False 保留中文）
    out_dir = VIZ_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{pdf_path.stem}_resume_agent.json"
    payload = {
        "pdf": str(pdf_path),
        "review_id": review_id,
        "page_count": result.get("page_count"),
        "structured": result.get("structured"),
        "weighted_score": result.get("weighted_score"),
        "dimension_scores": result.get("dimension_scores"),
        "issues": result.get("issues"),
        "summary": result.get("summary"),
        "structured_output": result.get("structured_output"),  # save_results 组装的回包
        "db": db_row,
    }
    out_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"结果已写入: {out_file}")
    return result


# =============================================================================
# 五、入口
# =============================================================================

async def main(pdf_dir: Path, viz_only: bool = False) -> None:
    """编译图 → 可视化 →（可选）扫描目录逐份评审。

    viz_only=True 时只画图，不调 LLM、不写库，适合检查节点/边是否注册正确。
    """
    # TODO 1.获取编译好的工作流
    graph = build_resume_graph()  # 编译一次，多份 PDF 复用同一图实例
    visualize_workflow(graph)

    if viz_only:
        print("已按 --viz-only 仅输出可视化，跳过 PDF 评审。")
        return

    # TODO 2.获取待审查的简历文件列表
    pdf_files = list_pdf_files(pdf_dir)
    student_id = await resolve_student_id()
    print(f"扫描目录: {pdf_dir}")
    print(f"发现 PDF {len(pdf_files)} 份: {[p.name for p in pdf_files]}")
    print(f"student_id: {student_id}")

    # TODO 3.逐份处理：单份失败不阻断后续 PDF（课堂场景常要连跑多份）
    for pdf in pdf_files:
        try:
            await review_one(graph, pdf, student_id)
        except Exception as e:
            logger.error("workflow.failed", pdf=str(pdf), error=str(e))
            print(f"\n❌ 处理失败: {pdf.name} → {e}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    pdf_dir 为可选位置参数（nargs='?'）：不传则用 DEFAULT_PDF_DIR。
    --viz-only 为开关：只可视化，不跑审查。
    """
    parser = argparse.ArgumentParser(
        description="测试 build_resume_graph 完整工作流（含可视化）",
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
        help="仅可视化工作流，不调用 LLM / 不写库",
    )
    return parser.parse_args()


if __name__ == "__main__":
    # resolve()：把相对路径转成绝对路径，日志里路径更清晰
    args = parse_args()
    asyncio.run(main(Path(args.pdf_dir).resolve(), viz_only=args.viz_only))
