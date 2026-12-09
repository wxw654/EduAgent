# scripts/manual_tests/3_6_test_login.py
# =============================================================================
# 评测 backend/api/v1/auth.py 的登录与鉴权契约
# =============================================================================
#
# 本脚本为「手动集成测试」，不依赖 pytest，可直接 `python` 运行。
# 每个用例封装为独立的 run_* 方法，自带 TestClient 生命周期，可单独调试。
#
# 覆盖场景：
#   1. 用户名 / 邮箱两种登录方式
#   2. 登录成功后 TokenResponse 字段完整性
#   3. 携带有效 JWT 访问 GET /me 获取当前用户信息
#   4. 错误密码、不存在用户等异常登录
#   5. 未带 token / 无效 token 访问 /me 的鉴权拒绝
#
# 依赖：PostgreSQL 已启动 + 已 seed 测试账号（python scripts/seed_data.py）
#
# 运行（项目根目录）：
#   python scripts/manual_tests/3_6_test_login.py
#
# 调试单个用例：在 main() 中注释掉不需要的行，只保留目标 run_* 调用。
#
# 退出码：全部通过返回 0，任一失败返回 1（便于 CI / 脚本链式调用）

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

# ── 将项目根目录加入 sys.path，以便从 scripts/ 子目录直接运行本脚本 ──
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api.v1 import auth
from backend.config import get_settings
from backend.core.logger import configure_logging

configure_logging()

# ── 测试数据：须与 scripts/seed_data.py 中写入的账号一致 ──
USERNAME = "student01"
EMAIL = "student01@eduagent.local"
PASSWORD = "Student@123456"
AUTH_PREFIX = "/api/v1/auth"


def build_app() -> FastAPI:
    """构建仅包含 auth 路由的精简 FastAPI 应用。"""
    app = FastAPI(title="Auth API Test")
    app.include_router(auth.router, prefix=AUTH_PREFIX, tags=["认证"])
    return app


def post_login(client: TestClient, username: str, password: str) -> dict:
    """
    封装 POST /login 请求，统一返回结构便于断言。

    Returns:
        {"status_code": int, "body": dict, "raw": Response}
    """
    resp = client.post(
        f"{AUTH_PREFIX}/login",
        json={"username": username, "password": password},
    )
    return {"status_code": resp.status_code, "body": resp.json(), "raw": resp}


def login_and_get_token(client: TestClient, username: str = USERNAME) -> tuple[str, str]:
    """
    登录并返回 (access_token, user_id)。

    供需要鉴权的用例在内部自行调用，避免跨用例共享状态。
    """
    result = post_login(client, username, PASSWORD)
    assert result["status_code"] == 200, f"登录失败: {result['raw'].text}"
    body = result["body"]
    assert body["access_token"] and body["user_id"]
    return body["access_token"], body["user_id"]


# ── 断言层：接收已有 client，只负责校验逻辑 ────────────────────────────────


def assert_login_by_username(client: TestClient) -> None:
    """用户名登录成功，TokenResponse 字段完整。"""
    settings = get_settings()
    result = post_login(client, USERNAME, PASSWORD)

    assert result["status_code"] == 200, f"登录失败: {result['raw'].text}"
    body = result["body"]
    assert body["token_type"] == "bearer"
    assert body["role"] == "student"
    assert body["user_id"]
    assert body["access_token"]
    assert body["expires_in"] == settings.jwt_access_token_expire_minutes * 60


def assert_login_by_email(client: TestClient) -> None:
    """邮箱登录成功（username 字段填邮箱）。"""
    result = post_login(client, EMAIL, PASSWORD)

    assert result["status_code"] == 200, f"邮箱登录失败: {result['raw'].text}"
    body = result["body"]
    assert body["token_type"] == "bearer"
    assert body["role"] == "student"
    assert body["access_token"]


def assert_me_with_token(client: TestClient) -> None:
    """携带有效 JWT 访问 GET /me，返回当前用户信息。"""
    access_token, user_id = login_and_get_token(client)
    settings = get_settings()

    resp = client.get(
        f"{AUTH_PREFIX}/me",
        headers={"Authorization": f"Bearer {access_token}"},
    )
    assert resp.status_code == 200, resp.text

    me = resp.json()
    assert me["user_id"] == user_id
    assert me["role"] == "student"
    assert me["tenant_id"] == settings.default_tenant_id


def assert_wrong_password(client: TestClient) -> None:
    """密码错误 → 401 + 统一 detail。"""
    result = post_login(client, USERNAME, "wrong")

    assert result["status_code"] == 401
    assert result["body"]["detail"] == "用户名或密码错误"


def assert_user_not_found(client: TestClient) -> None:
    """用户不存在 → 401 + 统一 detail。"""
    result = post_login(client, "nobody@eduagent.local", PASSWORD)

    assert result["status_code"] == 401
    assert result["body"]["detail"] == "用户名或密码错误"


def assert_me_without_token(client: TestClient) -> None:
    """未携带 Authorization 头 → 403。"""
    resp = client.get(f"{AUTH_PREFIX}/me")
    assert resp.status_code == 403


def assert_me_invalid_token(client: TestClient) -> None:
    """无效 JWT → 401 + 「无效的认证凭证」。"""
    resp = client.get(
        f"{AUTH_PREFIX}/me",
        headers={"Authorization": "Bearer invalid.token.here"},
    )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "无效的认证凭证"


# ── 运行层：每个 run_* 独立创建 TestClient，可单独调用 ─────────────────────


def _run_case(name: str, assert_fn: Callable[[TestClient], None]) -> tuple[str, bool, str]:
    """创建独立 TestClient，执行单个断言函数并返回结果。"""
    try:
        with TestClient(build_app()) as client:
            assert_fn(client)
        print(f"  [PASS] {name}")
        return name, True, ""
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return name, False, str(e)


def run_login_by_username() -> tuple[str, bool, str]:
    return _run_case("用户名登录 → 200 + TokenResponse", assert_login_by_username)


def run_login_by_email() -> tuple[str, bool, str]:
    return _run_case("邮箱登录 → 200 + access_token", assert_login_by_email)


def run_me_with_token() -> tuple[str, bool, str]:
    return _run_case("带 token 访问 /me → 200 + 用户信息", assert_me_with_token)


def run_wrong_password() -> tuple[str, bool, str]:
    return _run_case("错误密码 → 401", assert_wrong_password)


def run_user_not_found() -> tuple[str, bool, str]:
    return _run_case("用户不存在 → 401", assert_user_not_found)


def run_me_without_token() -> tuple[str, bool, str]:
    return _run_case("不带 token 访问 /me → 403", assert_me_without_token)


def run_me_invalid_token() -> tuple[str, bool, str]:
    return _run_case("无效 token 访问 /me → 401", assert_me_invalid_token)


def main() -> int:
    print("═" * 60)
    print("  评测：backend/api/v1/auth.py（登录 + /me 鉴权）")
    print("═" * 60)

    results: list[tuple[str, bool, str]] = []
    print("\n[用例]")

    # 每个 run_* 独立创建 TestClient，互不干扰；调试时可注释掉不需要的行
    results.append(run_login_by_username())   # ① 用户名登录
    results.append(run_login_by_email())     # ② 邮箱登录
    results.append(run_me_with_token())      # ③ 带 token 访问 /me
    results.append(run_wrong_password())     # ④ 错误密码
    results.append(run_user_not_found())     # ⑤ 用户不存在
    results.append(run_me_without_token())   # ⑥ 不带 token 访问 /me
    results.append(run_me_invalid_token())   # ⑦ 无效 token 访问 /me

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "─" * 60)
    print(f"结果：{passed}/{total} 通过")
    print("─" * 60)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
