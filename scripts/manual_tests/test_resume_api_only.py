# scripts/manual_tests/test_resume_api_only.py
# =============================================================================
# 仅评测 backend/api/v1/resume.py 的 HTTP 契约（不跑 LangGraph / 不调 LLM）
# =============================================================================
#
# 做法：
#   - 挂载 auth + resume 两个路由（不启 main.py，避免预热本地模型）
#   - mock graph.ainvoke 为空协程，上传后记录保持 processing
#   - 用真实 PostgreSQL 验证 INSERT / SELECT / DELETE
#
# 依赖：PostgreSQL 已启动 + 已 seed student01
#
# 运行（项目根目录）：
#   python scripts/manual_tests/test_resume_api_only.py

from __future__ import annotations

import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.v1 import auth, resume
from backend.core.logger import configure_logging

configure_logging()

USERNAME = "student01"
PASSWORD = "Student@123456"


def _tiny_pdf_bytes() -> bytes:
    """最小合法 PDF 字节（可被后缀/大小校验通过；不真正解析）。"""
    return b"""%PDF-1.1
1 0 obj<<>>endobj
trailer<<>>
%%EOF
"""


def build_app() -> FastAPI:
    app = FastAPI(title="Resume API Only")
    app.include_router(auth.router, prefix="/api/v1/auth", tags=["认证"])
    app.include_router(resume.router, prefix="/api/v1/resume", tags=["简历审查"])
    return app


def mock_graph(monkey_ainvoke: AsyncMock | None = None) -> None:
    """让 upload 后台任务立刻成功结束，不跑 8 节点图。

    注意：不能写 threading.local —— TestClient 可能在别的线程取图，
    必须直接替换模块级 `_get_graph`。
    """
    fake_graph = MagicMock()
    fake_graph.ainvoke = monkey_ainvoke or AsyncMock(return_value={})
    resume._get_graph = lambda: fake_graph  # type: ignore[assignment]


def login(client: TestClient) -> str:
    resp = client.post(
        "/api/v1/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
    )
    assert resp.status_code == 200, f"登录失败: {resp.status_code} {resp.text}"
    token = resp.json().get("access_token")
    assert token, f"无 access_token: {resp.text}"
    return token


def run_case(name: str, fn) -> tuple[str, bool, str]:
    try:
        fn()
        print(f"  [PASS] {name}")
        return name, True, ""
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return name, False, str(e)


def main() -> int:
    print("═" * 60)
    print("  单独评测：backend/api/v1/resume.py（API 契约，mock 图）")
    print("═" * 60)

    app = build_app()
    mock_graph()
    results: list[tuple[str, bool, str]] = []

    with TestClient(app) as client:
        token = login(client)
        auth_h = {"Authorization": f"Bearer {token}"}
        review_id_holder: dict[str, str] = {}

        def case_no_auth():
            r = client.post(
                "/api/v1/resume/upload",
                files={"file": ("a.pdf", io.BytesIO(_tiny_pdf_bytes()), "application/pdf")},
            )
            assert r.status_code in (401, 403), f"期望未鉴权失败，实际 {r.status_code}"

        def case_reject_docx():
            r = client.post(
                "/api/v1/resume/upload",
                headers=auth_h,
                files={"file": ("a.docx", io.BytesIO(b"xxx"), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            )
            assert r.status_code == 400
            assert "PDF" in r.json()["detail"]

        def case_reject_empty():
            r = client.post(
                "/api/v1/resume/upload",
                headers=auth_h,
                files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
            )
            assert r.status_code == 400
            assert "空" in r.json()["detail"]

        def case_reject_too_large():
            # 构造 >20MB 的假 PDF（仅测大小门禁，不真传大文件到磁盘以外）
            big = b"%PDF-1.1\n" + (b"0" * (20 * 1024 * 1024 + 1))
            r = client.post(
                "/api/v1/resume/upload",
                headers=auth_h,
                files={"file": ("big.pdf", io.BytesIO(big), "application/pdf")},
            )
            assert r.status_code == 413
            assert "过大" in r.json()["detail"]

        def case_upload_202():
            r = client.post(
                "/api/v1/resume/upload",
                headers=auth_h,
                files={"file": ("resume.pdf", io.BytesIO(_tiny_pdf_bytes()), "application/pdf")},
            )
            assert r.status_code == 202, r.text
            body = r.json()
            assert body["status"] == "processing"
            assert body.get("review_id")
            review_id_holder["id"] = body["review_id"]

        def case_get_processing():
            rid = review_id_holder["id"]
            # 等后台 mock 任务结束回调跑完前也可能是 processing；契约允许 processing/failed/done
            r = client.get(f"/api/v1/resume/reviews/{rid}", headers=auth_h)
            assert r.status_code == 200, r.text
            assert r.json()["status"] in ("processing", "failed", "done")
            assert r.json()["review_id"] == rid

        def case_get_404():
            r = client.get(
                "/api/v1/resume/reviews/00000000-0000-0000-0000-000000000099",
                headers=auth_h,
            )
            assert r.status_code == 404

        def case_list():
            r = client.get("/api/v1/resume/reviews", headers=auth_h)
            assert r.status_code == 200, r.text
            body = r.json()
            assert "items" in body and "total" in body
            assert isinstance(body["items"], list)
            # 刚上传的应出现在列表中
            ids = {it["review_id"] for it in body["items"]}
            assert review_id_holder["id"] in ids

        def case_delete():
            rid = review_id_holder["id"]
            r = client.delete(f"/api/v1/resume/reviews/{rid}", headers=auth_h)
            assert r.status_code == 204, r.text
            r2 = client.get(f"/api/v1/resume/reviews/{rid}", headers=auth_h)
            assert r2.status_code == 404

        def case_delete_404():
            r = client.delete(
                "/api/v1/resume/reviews/00000000-0000-0000-0000-000000000099",
                headers=auth_h,
            )
            assert r.status_code == 404

        cases = [
            ("未鉴权上传 → 401/403", case_no_auth),
            ("非 PDF → 400", case_reject_docx),
            ("空文件 → 400", case_reject_empty),
            ("超大文件 → 413", case_reject_too_large),
            ("合法 PDF 上传 → 202 + review_id", case_upload_202),
            ("查询本人记录 → 200", case_get_processing),
            ("查询不存在 → 404", case_get_404),
            ("历史列表 → 200 + items", case_list),
            ("删除本人记录 → 204", case_delete),
            ("删除不存在 → 404", case_delete_404),
        ]

        print("\n[用例]")
        for name, fn in cases:
            results.append(run_case(name, fn))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "─" * 60)
    print(f"结果：{passed}/{total} 通过")
    print("─" * 60)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
