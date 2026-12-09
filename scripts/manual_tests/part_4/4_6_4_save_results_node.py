# scripts/manual_tests/4_6_4_test_save_results_node.py
"""
简历审查 Agent —— 4.6.4 节 save_results_node 集成测试（直连数据库，不调用 LLM）。

══════════════════════════════════════════════════════════════════════════════
一、被测节点与数据流
══════════════════════════════════════════════════════════════════════════════

被测代码：backend/agents/resume/nodes.py → save_results_node

  save_results_node（结果落库节点）
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 输入 state：review_id、student_id，以及上游节点产出的评审结果字段      │
  │   ↓                                                                 │
  │ 组装 structured_output（供 API 层直接返回，无需再查库）               │
  │   ↓                                                                 │
  │ UPDATE resume_reviews：                                              │
  │   structured_data / scores / issues / summary → JSONB 列             │
  │   status = 'done'，updated_at = NOW()                                │
  │   ↓                                                                 │
  │ commit 成功；失败则 rollback 并向上抛出                               │
  │   ↓                                                                 │
  │ 删除 pdf_local_path 指向的本地临时 PDF（若存在）                     │
  │   ↓                                                                 │
  │ 输出：{"fallback_used": False, "structured_output": dict}           │
  └─────────────────────────────────────────────────────────────────────┘

本脚本不走完整 LangGraph 工作流，而是：
  1. 手动 INSERT 一条 status='processing' 的 resume_reviews 记录（模拟审查进行中）
  2. 直接调用 save_results_node，传入伪造的评审结果 state
  3. SELECT 回写后的记录，用 JSONB 操作符验证各字段是否正确持久化

══════════════════════════════════════════════════════════════════════════════
二、前置条件
══════════════════════════════════════════════════════════════════════════════

  - PostgreSQL 已启动，且 backend/.env.local 中 DATABASE_URL 可连通
  - 种子数据中存在用户 student01（用于关联 student_id 外键）
  - 从项目根目录运行，确保可 import backend 包

══════════════════════════════════════════════════════════════════════════════
三、运行方式与预期输出
══════════════════════════════════════════════════════════════════════════════

  运行（项目根目录）：
    python scripts/manual_tests/4_6_4_test_save_results_node.py

  预期终端输出（数值与样例 state 一致即通过）：
    status: done | 加权分: 78.5 | 姓名: 张三 | 问题数: 1

  说明：
    - status 应从 processing 变为 done
    - weighted_score 写入 scores JSONB 的 weighted_score 子字段
    - structured_data 中应能取到 name
    - issues 数组长度应为 1
"""

import asyncio
import uuid

from sqlalchemy import text

from backend.dependencies import AsyncSessionLocal
from backend.agents.resume.nodes import save_results_node

# 为本轮测试生成唯一 review_id，避免与已有记录主键冲突
rid = str(uuid.uuid4())


async def main() -> None:
    # ── 阶段 1：准备数据库夹具 ──────────────────────────────────────────────
    # 插入一条「审查进行中」的 resume_reviews 记录，供 save_results_node 后续 UPDATE。
    # pdf_minio_path 仅为占位，本测试不实际上传/下载 PDF。
    async with AsyncSessionLocal() as s:
        # 取种子用户 student01 的主键，作为 resume_reviews.student_id 外键
        sid = (
            await s.execute(text("SELECT id FROM users WHERE username='student01'"))
        ).scalar()

        await s.execute(
            text(
                """
                INSERT INTO resume_reviews (
                    id, tenant_id, student_id, pdf_minio_path, status
                )
                VALUES (
                    :id, 'tenant_default', :sid, 'resumes/x.pdf', 'processing'
                )
                """
            ),
            {"id": rid, "sid": sid},
        )
        await s.commit()

    # ── 阶段 2：调用被测节点 ────────────────────────────────────────────────
    # state 字段与 ResumeState 中上游节点产出保持一致：
    #   structured        — extract_structured_node 的结构化简历
    #   weighted_score    — run_six_dimensions_node 的加权总分
    #   dimension_scores  — 各维度得分明细
    #   issues            — diagnose_issues_node 的问题清单
    #   summary           — generate_summary_node 的整体评价
    # pdf_local_path 指向不存在的文件；节点会尝试清理，不存在则静默跳过
    await save_results_node(
        {
            "review_id": rid,
            "student_id": str(sid),
            "pdf_local_path": "/tmp/none.pdf",
            "structured": {"name": "张三", "skills_list": ["Java"]},
            "weighted_score": 78.5,
            "dimension_scores": [
                {
                    "key": "project_depth",
                    "dimension": "项目深度",
                    "score": 75,
                    "weight": 0.3,
                }
            ],
            "issues": [{"priority": "high", "description": "无量化"}],
            "summary": {
                "highlights": ["有项目"],
                "overall_comment": "中等",
            },
        }
    )

    # ── 阶段 3：查库验证 JSONB 落库结果 ───────────────────────────────────
    # 使用 PostgreSQL JSONB 操作符直接读取嵌套字段，无需在 Python 侧 json.loads：
    #   scores->>'weighted_score'     取加权分（文本）
    #   structured_data->>'name'        取结构化姓名
    #   jsonb_array_length(issues)      统计问题条数
    async with AsyncSessionLocal() as s:
        row = (
            await s.execute(
                text(
                    """
                    SELECT
                        status,
                        (scores->>'weighted_score') AS ws,
                        (structured_data->>'name') AS nm,
                        jsonb_array_length(issues) AS cnt
                    FROM resume_reviews
                    WHERE id = :id
                    """
                ),
                {"id": rid},
            )
        ).mappings().fetchone()

        print(
            "status:", row["status"],
            "| 加权分:", row["ws"],
            "| 姓名:", row["nm"],
            "| 问题数:", row["cnt"],
        )


if __name__ == "__main__":
    asyncio.run(main())
