#!/usr/bin/env python3
"""
简历审查 Agent —— 端到端本地验证脚本（免命令行版）

【脚本用途】
    在不依赖 Swagger / Postman / 前端页面的情况下，完整走通「简历审查」业务链路：
        登录鉴权 → 上传 PDF → 轮询后台审查结果 → 终端打印报告

【对应后端模块】
    - 鉴权：backend/api/v1/auth.py          → POST /api/v1/auth/login
    - 简历：backend/api/v1/resume.py        → POST /upload、GET /reviews/{id}
    - Agent：backend/agents/resume/graph.py → LangGraph 8 节点后台流水线

【异步审查模型】
    上传接口返回 HTTP 202（Accepted），表示「请求已受理、正在后台处理」，
    不会阻塞等待 LangGraph 跑完。客户端需通过 review_id 轮询 GET 接口，
    直到 status 变为 done（成功）或 failed（失败）。

【运行前提】
    1. 后端已启动：uvicorn backend.main:app --host 0.0.0.0 --port 8000
    2. PostgreSQL 已就绪，且 seed_data 写入了测试用户（默认 student01）
    3. .env.local 中 DEEPSEEK_API_KEY 可用（否则后台图执行会失败）
    4. 下方 FILE_PATH 指向真实存在的 PDF 简历文件

【运行方式】
    在项目根目录 EduAgent/ 下：
        python backend/api/v1/resume_e2e.py
    或直接运行本文件，无需 argparse 传参。
"""

import os
import sys
import time

import httpx

# ═══════════════════════════════════════════════════════════════════════════════
# 全局配置区：运行前按需修改
# ═══════════════════════════════════════════════════════════════════════════════

# 待审查的 PDF 简历路径（支持绝对路径或相对项目根目录的路径）
# Windows 示例：r"e:\itcast_work\code\EduAgent\samples\resume_sample.pdf"
# macOS  示例："/Users/xxx/samples/resume_sample.pdf"
FILE_PATH = r"E:\itcast\EduAgent\samples\sample1.pdf"

# FastAPI 后端根地址（httpx.Client 的 base_url，后续请求路径均相对此地址）
BASE_URL = "http://localhost:8000"

# 测试账号（需与 scripts/seed_data.py 写入的用户一致）
USERNAME = "student01"
PASSWORD = "Student@123456"

# 轮询间隔（秒）：每次 GET /reviews/{id} 之间的休眠时间，避免频繁打满后端
POLL_INTERVAL = 3.0

# 轮询总超时（秒）：超过此时间仍为 processing 则脚本退出
# 正常审查约 30–60 秒；180 秒留足 LLM 重试与网络波动余量
POLL_TIMEOUT = 180.0


# ═══════════════════════════════════════════════════════════════════════════════
# 步骤 1：登录，获取 JWT access_token
# ═══════════════════════════════════════════════════════════════════════════════

def login(client: httpx.Client, username: str, password: str) -> str:
    """
    调用 POST /api/v1/auth/login，用用户名密码换取 JWT。

    参数:
        client:   已绑定 base_url 的 httpx 客户端（同步版，本脚本不涉及 asyncio）
        username: 学员用户名
        password: 明文密码

    返回:
        access_token 字符串，供后续请求的 Authorization: Bearer <token> 使用

    失败时:
        直接 sys.exit 终止进程（端到端脚本惯例：任一步失败即整体失败）
    """
    # 后端期望 JSON body：{"username": "...", "password": "..."}
    resp = client.post("/api/v1/auth/login", json={"username": username, "password": password})

    if resp.status_code != 200:
        sys.exit(f"❌ 登录失败（{resp.status_code}）：{resp.text}")

    body = resp.json()
    token = body.get("access_token")
    if not token:
        # 200 但无 token：通常是后端响应结构变更，需对照 auth.py 排查
        sys.exit(f"❌ 登录响应里没有 access_token：{resp.text}")

    print(f"✅ 登录成功（用户：{username}）")
    return token


# ═══════════════════════════════════════════════════════════════════════════════
# 步骤 2：上传 PDF，触发后台 LangGraph 审查
# ═══════════════════════════════════════════════════════════════════════════════

def upload(client: httpx.Client, headers: dict, file_path: str) -> str:
    """
    调用 POST /api/v1/resume/upload，multipart 上传 PDF 文件。

    参数:
        client:    httpx 客户端
        headers:   含 Authorization 的请求头
        file_path: 本地 PDF 绝对/相对路径

    返回:
        review_id（UUID 字符串）—— 后续轮询与数据库 resume_reviews.id 对应

    后端行为（resume.py）:
        - 校验 .pdf 后缀、文件非空、大小 ≤ 20MB
        - INSERT resume_reviews，status = 'processing'
        - asyncio.create_task(graph.ainvoke(...)) 后台跑 8 节点图
        - 立即返回 202 + { review_id, status: "processing" }
    """
    try:
        f = open(file_path, "rb")
    except OSError as e:
        sys.exit(f"❌ 打不开文件 {file_path}：{e}")

    # multipart/form-data：字段名必须为 "file"，与 resume.py 的 UploadFile 参数名一致
    # 三元组 (filename, file_obj, content_type) 供 FastAPI 解析
    filename = os.path.basename(file_path)

    with f:
        resp = client.post(
            "/api/v1/resume/upload",
            headers=headers,
            files={"file": (filename, f, "application/pdf")},
        )

    # 202 Accepted：已受理、处理中（不是 200 OK，表示结果尚未就绪）
    if resp.status_code != 202:
        sys.exit(f"❌ 上传失败（{resp.status_code}）：{resp.text}")

    data = resp.json()
    review_id = data["review_id"]
    print(f"✅ 上传成功 → review_id = {review_id}")
    print(f"   状态：{data['status']}（审查在后台进行，开始轮询…）\n")
    return review_id


# ═══════════════════════════════════════════════════════════════════════════════
# 步骤 3：轮询审查状态，直到 done / failed / 超时
# ═══════════════════════════════════════════════════════════════════════════════

def poll(
    client: httpx.Client,
    headers: dict,
    review_id: str,
    interval: float,
    timeout: float,
) -> dict:
    """
    循环调用 GET /api/v1/resume/reviews/{review_id}，直到终态或超时。

    参数:
        review_id: upload 返回的审查 ID
        interval:  两次查询之间的 sleep 秒数
        timeout:   从第一次查询起算的最长等待秒数

    返回:
        终态时的完整 JSON 响应体（dict）：
        - status == "done"   → 含 weighted_score、dimension_scores、issues、summary
        - status == "failed" → 含 error_msg

    状态说明（resume.py get_review）:
        processing → 图仍在跑，继续轮询
        done       → save_results_node 已写库，返回完整报告
        failed     → 后台异常 / 超时兜底 / 任务被取消

    注意:
        后端另有 15 分钟 processing 超时兜底；本脚本 180 秒超时是客户端侧保护。
    """
    deadline = time.time() + timeout
    attempt = 0

    while time.time() < deadline:
        attempt += 1
        resp = client.get(f"/api/v1/resume/reviews/{review_id}", headers=headers)

        if resp.status_code != 200:
            sys.exit(f"❌ 查询失败（{resp.status_code}）：{resp.text}")

        data = resp.json()
        status = data["status"]
        print(f"  第 {attempt} 次轮询 → status: {status}")

        # 终态：成功或失败都不再 sleep
        if status in ("done", "failed"):
            return data

        # 仍在 processing：等待 interval 秒后再次查询
        time.sleep(interval)

    sys.exit(
        "⏰ 超时：仍未完成。请检查后端日志"
        "（搜 resume.background_task_failed / 是否配了可用的 DEEPSEEK_API_KEY）。"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# 步骤 4：格式化打印审查报告（仅终端展示，不写文件）
# ═══════════════════════════════════════════════════════════════════════════════

def print_report(data: dict) -> None:
    """
    将 poll 返回的 JSON 以可读格式输出到 stdout。

    字段来源（status == "done" 时，对应 resume.py 从 resume_reviews 表读出）:
        weighted_score    : 六维度加权总分（0–100）
        dimension_scores  : 列表，每项含 dimension / score / weight / issues / suggestions
        issues            : 结构化问题诊断（priority / description / location / suggestion）
        summary           : 整体评价（highlights / core_improvements / overall_comment / fit_assessment）

    status == "failed" 时仅打印 error_msg。
    """
    if data["status"] == "failed":
        print("\n❌ 审查失败：", data.get("error_msg", "（无错误信息）"))
        return

    print("\n" + "=" * 48)
    print("            简历审查报告")
    print("=" * 48)
    print(f"综合得分：{data.get('weighted_score')} / 100\n")

    # ── 六维度评分明细（run_six_dimensions_node 并行产出）──
    print("【六维度评分】")
    for d in data.get("dimension_scores", []):
        weight = d.get("weight", 0)
        print(f"  · {d.get('dimension')}：{d.get('score')} 分（权重 {int(weight * 100)}%）")
        for issue in d.get("issues", []):
            print(f"      - 问题：{issue}")
        for sug in d.get("suggestions", []):
            print(f"      - 建议：{sug}")

    # ── 汇总问题诊断（diagnose_issues_node 产出，按优先级排序）──
    print("\n【问题诊断】")
    issues = data.get("issues", [])
    if not issues:
        print("  （无）")
    for it in issues:
        loc = it.get("location", "")
        print(
            f"  [{it.get('priority', '').upper()}] {it.get('description', '')}"
            + (f"（{loc}）" if loc else "")
        )
        if it.get("suggestion"):
            print(f"        → {it['suggestion']}")

    # ── 整体评价（generate_summary_node 产出）──
    summary = data.get("summary") or {}
    print("\n【整体评价】")
    print("  亮点：", "；".join(summary.get("highlights", [])) or "（无）")
    print("  核心改进：", "；".join(summary.get("core_improvements", [])) or "（无）")
    print("  综合评语：", summary.get("overall_comment", "（无）"))
    print("  岗位匹配：", summary.get("fit_assessment", "（无）"))
    print("=" * 48)


# ═══════════════════════════════════════════════════════════════════════════════
# 主流程：串联四步，使用上下文管理器确保 httpx 连接正确关闭
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """
    端到端主入口，顺序执行：
        login → upload → poll → print_report

    httpx.Client(base_url=BASE_URL):
        - 所有相对路径请求自动拼接到 BASE_URL
        - timeout=30.0：单次 HTTP 请求最长等待 30 秒（与轮询总超时 POLL_TIMEOUT 独立）
    """
    with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
        # ① 鉴权：拿到 JWT
        token = login(client, USERNAME, PASSWORD)
        headers = {"Authorization": f"Bearer {token}"}

        # ② 上传 PDF，拿到 review_id（后台已启动 LangGraph）
        review_id = upload(client, headers, FILE_PATH)

        # ③ 轮询直到 done / failed
        data = poll(client, headers, review_id, POLL_INTERVAL, POLL_TIMEOUT)

        # ④ 终端打印报告
        print_report(data)

if __name__ == "__main__":
    main()
