# scripts/manual_tests/part_6/6_13_agent.py
# ─────────────────────────────────────────────────────────────
# 手动测试：考试批改 Agent 的 HTTP API 端到端（approve 主路径）
#
# 【本脚本在测什么】
#   不直接 import Graph / 节点，而是像真实前端一样发 HTTP 请求，
#   验证 backend/api/v1/exam.py 能否正确驱动 build_exam_graph()：
#
#   学员  POST /exam/submit                    上传 .docx，202 立即返回
#         ↓ 后台异步执行节点 1~6，节点 7 interrupt 暂停
#   学员  GET  /exam/my-submissions/{id}       轮询，直到 pending_review
#   教师  GET  /exam/pending-reviews           待审列表
#         GET  /exam/submissions/{id}/review   AI 预批改详情（读 MemorySaver State）
#         POST /exam/submissions/{id}/confirm  action=approve，恢复节点 8~9 并发布
#   学员  GET  /exam/my-submissions/{id}       拿到 published 完整逐题结果
#
# 【与 6_11_graph.py 的区别】
#   6_11 — 进程内 graph.ainvoke / Command(resume=...)，验节点链本身
#   6_13 — 打已启动的 uvicorn，验鉴权、表单上传、轮询、确认等 API 契约
#
# 【状态流转（与 exam.py 注释一致）】
#   ai_processing → pending_review → published
#   （批改失败会回滚为 submitted，允许学员重提）
#
# 【前置条件】
#   1. 后端已启动：uvicorn backend.main:app --reload  （默认 :8000）
#   2. 已 seed 账号与试卷（本脚本里的 EXAM_ID / 账号需与库中数据一致）
#   3. DOCX_PATH 指向真实存在的学员答卷 .docx
#   4. .env.local 配置 DEEPSEEK_API_KEY（简答/代码轨走 LLM，批改才可能完成）
#
# 【运行】
#   在项目根目录 EduAgent/ 下执行：
#     python scripts/manual_tests/part_6/6_13_agent.py
#
# 【期望】
#   终端分段打印 0~⑧，最后出现「端到端测试全部通过」
#   （步骤 0 会先清掉该学员该卷的 exam_reviews / exam_submissions，避免 409）
# ─────────────────────────────────────────────────────────────

import asyncio  # 清理库表用异步 SQLAlchemy
import sys   # 用于把项目根加入模块搜索路径；超时失败时 sys.exit(1)
import json  # 当前主流程未直接使用；保留以便调试时 pretty-print 响应
import time  # 轮询间隔：time.sleep(5)
import httpx  # 同步 HTTP 客户端；trust_env=False 避免系统代理干扰 localhost
from pathlib import Path
from sqlalchemy import text

# ──────────────────────────────────────────────────────────────
# 路径引导
# ──────────────────────────────────────────────────────────────
# 本文件：.../EduAgent/scripts/manual_tests/part_6/6_13_agent.py
# parents[3] = EduAgent 项目根，保证 import backend / 相对路径稳定
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from backend.dependencies import AsyncSessionLocal


# ──────────────────────────────────────────────────────────────
# 测试常量（按本地 seed / 环境改）
# ──────────────────────────────────────────────────────────────

# API 前缀：与 backend/main.py 挂载的 /api/v1 一致
BASE_URL = "http://localhost:8000/api/v1"

# 试卷主键：须存在于 exams 表，且当前学员租户可见
# 与 scripts/seed_standard_exam.py / 其他 part_6 脚本一致：
EXAM_ID = "e0000001-0000-0000-0000-000000000001"  # Java 基础测试卷（第6章批改标准卷）

# 学员作答 Word：multipart 上传的本地文件路径
DOCX_PATH = ROOT / "backend" / "agents" / "exam" / "student_answer.docx"

# 演示账号：与 scripts/seed_data.py 明文密码约定一致
STUDENT_UN = "student01"
STUDENT_PW = "Student@123456"
TEACHER_UN = "teacher01"
TEACHER_PW = "Teacher@123456"


async def clear_prior_submissions(username: str, exam_id: str) -> int:
    """清理指定学员 + 试卷下的历史提交，避免 POST /exam/submit 撞 409。

    顺序：exam_reviews（FK）→ exam_submissions（UNIQUE(exam_id, student_id)）。
    与 6_11_graph._prepare_submission 的清理段一致，但不插入新行——
    新提交仍由 HTTP /exam/submit 创建。

    返回
    ----
    int
        删除前该学员该卷的 submission 条数（0 表示本来就是干净的）
    """
    async with AsyncSessionLocal() as session:
        async with session.begin():
            student_id = (
                await session.execute(
                    text("SELECT id FROM users WHERE username = :name LIMIT 1"),
                    {"name": username},
                )
            ).scalar()
            if not student_id:
                raise RuntimeError(f"users 表缺少账号 {username}，请先运行 scripts/seed_data.py")

            count = (
                await session.execute(
                    text("""
                        SELECT COUNT(*) FROM exam_submissions
                        WHERE exam_id = :exam_id AND student_id = :student_id
                    """),
                    {"exam_id": exam_id, "student_id": student_id},
                )
            ).scalar()
            deleted = int(count or 0)

            await session.execute(
                text("""
                    DELETE FROM exam_reviews
                    WHERE submission_id IN (
                        SELECT id FROM exam_submissions
                        WHERE exam_id = :exam_id AND student_id = :student_id
                    )
                """),
                {"exam_id": exam_id, "student_id": student_id},
            )
            await session.execute(
                text("""
                    DELETE FROM exam_submissions
                    WHERE exam_id = :exam_id AND student_id = :student_id
                """),
                {"exam_id": exam_id, "student_id": student_id},
            )
            return deleted


def login(username: str, password: str) -> str:
    """调用 POST /auth/login，换取后续接口所需的 JWT access_token。

    对应后端：backend/api/v1/auth.py → login()
      - 请求体：{"username": ..., "password": ...}
        username 字段实际支持「用户名或邮箱」
      - 成功：200 + {"access_token", "token_type", "expires_in", "role", "user_id"}
      - 失败：401 用户名/密码错误；403 账号禁用

    参数
    ----
    username : str
        登录标识（本脚本用 seed 用户名，如 student01 / teacher01）
    password : str
        明文密码（仅本地联调；勿写入生产配置或公开日志全文）

    返回
    ----
    str
        JWT 字符串，后续请求放在 Authorization: Bearer <token>

    异常
    ----
    httpx.HTTPStatusError
        非 2xx 时由 raise_for_status() 抛出
    KeyError
        响应 JSON 缺少 access_token（后端契约异常）
    """
    resp = httpx.post(
        f"{BASE_URL}/auth/login",
        # JSON body：Pydantic LoginRequest 校验 username / password
        json={"username": username, "password": password},
        # trust_env=False：忽略 HTTP_PROXY/HTTPS_PROXY，强制直连本机后端
        trust_env=False,
    )
    # 非 2xx（如 401）直接抛错，避免后面静默拿到空 token
    resp.raise_for_status()
    # TokenResponse.access_token：后续所有业务接口的鉴权凭证
    return resp.json()["access_token"]


def print_section(title: str):
    """在终端打印醒目的分节标题，方便对照 ①~⑧ 步骤阅读输出。

    参数
    ----
    title : str
        分节文案，例如「① 学员登录」
    """
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print("=" * 60)


if __name__ == "__main__":
    # ==================================================================
    # 主流程：一条「学员提交 → AI 批改 → 教师 approve → 学员看分」闭环
    # 任一步 HTTP 失败会 raise；轮询超时则 sys.exit(1)
    # ==================================================================

    # ── 0. 清理历史提交 ───────────────────────────────────────
    # 同卷同学员若已有 pending_review / published，POST /submit 会 409。
    # 联调脚本每次先清 exam_reviews → exam_submissions，保证可重复跑。
    # 标题不用 ⓪：Windows 默认 GBK 控制台无法编码该字符。
    print_section("0. 清理历史提交")
    if not DOCX_PATH.is_file():
        print(f"答卷文件不存在：{DOCX_PATH}")
        sys.exit(1)
    deleted = asyncio.run(clear_prior_submissions(STUDENT_UN, EXAM_ID))
    print(f"已清理 {STUDENT_UN} / {EXAM_ID} 下提交 {deleted} 条")

    # ── ① 学员登录 ────────────────────────────────────────────
    # 目的：拿到 student JWT，供 submit / 轮询 / 查最终结果使用。
    # 角色必须是 student：submit 接口靠 get_current_user 取 user_id 写 exam_submissions。
    print_section("① 学员登录")
    student_token = login(STUDENT_UN, STUDENT_PW)
    # 只打印前 20 字符，避免把完整 JWT 刷满终端 / 日志
    print(f"学员 token 获取成功：{student_token[:20]}...")

    # ── ② 提交试卷 ───────────────────────────────────────────
    # 对应：POST /api/v1/exam/submit（status_code=202）
    # 后端会：
    #   1) 校验 .docx 后缀
    #   2) 把文件落到系统临时目录
    #   3) 校验 exam_id 在当前 tenant 存在
    #   4) 查重：同学员同卷若已有 pending_review/published → 409
    #   5) INSERT exam_submissions，status=ai_processing
    #   6) asyncio.create_task 后台 ainvoke Graph（节点 1~6，7 处 interrupt）
    #   7) 立即返回 202，不等待批改完成（所以前端必须轮询）
    print_section("② 学员提交试卷")
    # 二进制打开答卷；with 结束自动关文件，避免句柄泄漏
    with open(DOCX_PATH, "rb") as f:
        resp = httpx.post(
            f"{BASE_URL}/exam/submit",
            # Bearer 鉴权：dependencies.get_current_user 解析 JWT → user_id / tenant_id
            headers={"Authorization": f"Bearer {student_token}"},
            # Form 字段 exam_id（不是 JSON）：与 UploadFile 一起组成 multipart/form-data
            data={"exam_id": EXAM_ID},
            # files 元组：(上传文件名, 文件对象, Content-Type)
            # 后端主要看 filename 是否以 .docx 结尾；MIME 可宽松
            files={"file": ("test_exam_answer.docx", f, "application/octet-stream")},
            # 上传 + 写库通常很快；30s 足够。真正耗时在后台 Graph，不在本请求里
            timeout=30.0,
            trust_env=False,
        )
    # 期望 202 Accepted；若仍 409，说明清理未生效或别的学员/卷冲突
    if resp.is_error:
        print(f"提交失败 {resp.status_code}: {resp.text}")
    resp.raise_for_status()
    submit_result = resp.json()
    # 后续所有「按提交维度」的接口都以 submission_id 为主键
    submission_id = submit_result["submission_id"]
    print(f"提交成功，submission_id: {submission_id}")
    # 正常应为 ai_processing：表示已入队批改，尚未到教师确认
    print(f"状态: {submit_result['status']}")

    # ── ③ 轮询批改状态 ─────────────────────────────────────
    # 对应：GET /api/v1/exam/my-submissions/{submission_id}
    # 未发布时响应很瘦：只有 submission_id + status（前端据此决定是否继续转圈）
    # 后台跑完节点 1~6 后，notify_teacher 会把 status 改为 pending_review，
    # 同时 Graph 停在 teacher_review 的 interrupt，State 在 MemorySaver 里。
    #
    # 轮询策略：最多 20 次 × 间隔 5 秒 ≈ 100 秒。
    # 含 LLM 的简答/代码轨可能更慢；超时后请看后端日志 / 是否缺 API Key。
    print_section("③ 轮询批改状态（等待 AI 批改完成）")
    for attempt in range(20):
        # 先睡再查：给后台任务一点启动与执行时间，避免空打第一枪
        time.sleep(5)
        resp = httpx.get(
            f"{BASE_URL}/exam/my-submissions/{submission_id}",
            headers={"Authorization": f"Bearer {student_token}"},
            trust_env=False,
        )
        resp.raise_for_status()
        poll = resp.json()
        print(f"  第{attempt + 1}次轮询，状态：{poll['status']}")

        # 主成功态：AI 预批改完成，等待教师 HitL 确认
        if poll["status"] == "pending_review":
            print("  AI 批改完成，等待教师确认")
            break

        # 次成功态：可能被别的测试/人工已经 confirm 发布了
        # 本脚本后续仍会走教师接口；若已 published，confirm 可能失败，需注意环境干净
        if poll["status"] == "published":
            print("  已发布（可能已被其他测试发布）")
            break
    else:
        # for-else：循环未被 break → 20 次后仍是 ai_processing 等中间态
        print("  ⚠️ 超时，请检查后端日志")
        sys.exit(1)

    # ── ④ 教师登录 ────────────────────────────────────────────
    # 目的：拿到 teacher JWT。
    # pending-reviews / review / confirm 都依赖教师身份（user_id 会写入 teacher_decision.teacher_id）
    print_section("④ 教师登录")
    teacher_token = login(TEACHER_UN, TEACHER_PW)
    print(f"教师 token 获取成功：{teacher_token[:20]}...")

    # ── ⑤ 查看待确认列表 ─────────────────────────────────────
    # 对应：GET /api/v1/exam/pending-reviews
    # 后端按当前 tenant + status=pending_review 列提交，
    # 并对每条尝试 aget_state 填 pre_review 分数摘要与薄弱点前 3 条。
    # 本步主要用于「列表页」联调；真正改分/确认看下一步详情接口。
    print_section("⑤ 教师查看待确认列表")
    resp = httpx.get(
        f"{BASE_URL}/exam/pending-reviews",
        headers={"Authorization": f"Bearer {teacher_token}"},
        trust_env=False,
    )
    resp.raise_for_status()
    pending = resp.json()
    # total：当前租户待审条数；联调时至少应包含刚提交的 submission_id
    print(f"待确认数量：{pending['total']}")
    # 只预览前 3 条，避免输出过长；字段来自列表摘要而非完整逐题详情
    for item in pending["items"][:3]:
        print(
            f"  - {item['submission_id'][:8]}... 学员：{item['student_name']} "
            f"AI分：{item['pre_review']['total_score']}/{item['pre_review']['full_score']}"
        )

    # ── ⑥ 查看预批改详情 ─────────────────────────────────────
    # 对应：GET /api/v1/exam/submissions/{submission_id}/review
    # 注意：此时 exam_reviews 往往尚未写入；详情来自 LangGraph MemorySaver 暂停快照：
    #   pre_review_summary / weak_points / weak_points_summary
    # 若批改未到 interrupt 或 thread_id 对不上，会 404。
    print_section("⑥ 教师查看预批改详情")
    resp = httpx.get(
        f"{BASE_URL}/exam/submissions/{submission_id}/review",
        headers={"Authorization": f"Bearer {teacher_token}"},
        trust_env=False,
    )
    resp.raise_for_status()
    review = resp.json()
    # 汇总块：总分、满分、得分率、需复核题数、by_question 等
    summary = review["pre_review_summary"]
    print(
        f"AI 总分：{summary['total_score']}/{summary['full_score']} "
        f"（{summary['score_rate'] * 100:.1f}%）"
    )
    # needs_review_count：节点 4 聚合时标出的「建议人工看一眼」的题量
    print(f"需复核题数：{summary.get('needs_review_count', 0)}")
    # weak_points：节点 5 薄弱点分析；列表项通常含 tag / wrong_count 等
    print(f"薄弱点数量：{len(review['weak_points'])}")
    for wp in review["weak_points"][:3]:
        print(f"  - {wp['tag']}：{wp['wrong_count']} 道错题")

    # ── ⑦ 教师 approve 发布 ──────────────────────────────────
    # 对应：POST /api/v1/exam/submissions/{submission_id}/confirm
    # Body：ConfirmRequest
    #   action = "approve" → 直接采纳 AI 分，modifications 为空列表
    #   action = "modify"  → 按 modifications[{question_id, new_score, comment}] 覆盖
    # 后端构造 teacher_decision 后：
    #   _graph.ainvoke(Command(resume=decision))
    #   → 节点 8 apply_teacher_decision → 节点 9 publish_results
    # 成功后 exam_submissions.status=published，并写入 exam_reviews。
    print_section("⑦ 教师 approve 发布")
    resp = httpx.post(
        f"{BASE_URL}/exam/submissions/{submission_id}/confirm",
        headers={"Authorization": f"Bearer {teacher_token}"},
        json={"action": "approve", "modifications": []},
        # confirm 会同步跑完节点 8~9（含写库），比 submit 更慢，给 30s
        timeout=30.0,
        trust_env=False,
    )
    resp.raise_for_status()
    confirm = resp.json()
    # structured_output 汇总：最终分 / 满分 / 得分率 / 薄弱点文案等
    print(f"发布成功，最终得分：{confirm['final_score']}/{confirm['full_score']}")
    print(f"得分率：{confirm['score_rate'] * 100:.1f}%")
    # 硬断言：契约要求发布后 status 必须是 published
    assert confirm["status"] == "published"
    print("✅ approve 流程通过")

    # ── ⑧ 学员查询最终结果 ──────────────────────────────────
    # 再次 GET my-submissions/{id}：status=published 时响应变「胖」——
    # 会 JOIN exam_reviews + questions，带上逐题 final_score / ai_feedback 等。
    # 这是学员端「查分页」真正消费的数据形状。
    print_section("⑧ 学员查询最终结果")
    resp = httpx.get(
        f"{BASE_URL}/exam/my-submissions/{submission_id}",
        headers={"Authorization": f"Bearer {student_token}"},
        trust_env=False,
    )
    resp.raise_for_status()
    final = resp.json()
    # 与教师 confirm 结果一致：已对学员可见
    assert final["status"] == "published"
    # by_question：按题号排好的逐题结果列表
    by_q = final["pre_review_summary"]["by_question"]
    print(f"题目数量：{len(by_q)}")
    for q in by_q:
        # ai_feedback 可能较长，截断前 40 字便于扫一眼
        print(
            f"  题{q['question_no']} [{q['question_type']}] "
            f"{q['final_score']}/{q['full_score']} - {q['ai_feedback'][:40]}"
        )
    print("✅ 学员查询结果通过")

    # ── 收尾 ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  端到端测试全部通过 ✅")
    print("=" * 60)
