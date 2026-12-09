"""QA HTTP 接口手动测试：登录 + 非流式 / 流式问答 + 会话历史。

被测代码：backend/api/v1/qa.py
  - POST /api/v1/auth/login              → 获取 JWT
  - POST /api/v1/qa/chat                 → 非流式问答（完整 JSON）
  - POST /api/v1/qa/chat/stream          → SSE 流式问答
  - GET  /api/v1/qa/sessions/{id}/history → 会话历史 + 摘要

本脚本特点：
  - 基于原先 curl 四步流程，封装为可独立运行的测试方法
  - 每个 test_* 方法自包含：准备请求 → 发请求 → 打印结果 → 断言关键字段
  - 真实打已启动的后端（不 mock 图 / LLM），覆盖 L3 API 层
  - 每次运行使用独立 session_id，避免失败请求污染历史断言

运行（项目根目录，后端需已启动）：
    python scripts/manual_tests/5_16_test_api_qa.py

前置：
  - uvicorn 已启动（默认 http://localhost:8000）
  - 已 seed student01（python scripts/seed_data.py）
  - .env.local 已配置 LLM / Milvus / DB（问答路径需要）
  - 若出现 meta tensor 报错：重启后端，确认 ACCELERATE_USE_META_DEVICE=0
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import httpx

# 脚本在 scripts/manual_tests/part_5/ 下，上三级才是项目根
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

# ── 测试常量 ───────────────────────────────────────────────────
# 与 seed_data / 其它 manual_tests 保持一致的演示账号
BASE_URL = "http://localhost:8000/api/v1"
USERNAME = "student01"
PASSWORD = "Student@123456"

# 默认会话前缀；main() 每次运行会追加短 uuid，避免失败请求污染旧 checkpoint
SESSION_ID = "test-001"

# 与原先 curl 示例一致的知识库相关问题（期望走 RAG / 至少能返回答案）
RAG_QUESTION = "商品聚合大模型的双塔召回架构是什么？"

# 非流式 / 流式可能较慢（分类 + 检索 + LLM），给足超时
CHAT_TIMEOUT = 90.0
STREAM_TIMEOUT = 90.0
HISTORY_TIMEOUT = 15.0

# 本地模型 meta tensor 报错时的排查提示（与 backend/main.py 中的环境变量对应）
_META_TENSOR_HINT = (
    "若 detail 含 'Cannot copy out of meta tensor'："
    "请重启后端（需加载 ACCELERATE_USE_META_DEVICE=0），"
    "确认 backend/main.py 在预热模型前已设置该环境变量。"
)


# ── 通用工具 ───────────────────────────────────────────────────

def _auth_headers(token: str) -> dict[str, str]:
    """构造 Bearer 鉴权头（所有 QA 接口均依赖 get_current_user）。"""
    return {"Authorization": f"Bearer {token}"}


def _section(title: str) -> None:
    """打印分节标题，方便在终端里区分各独立测试。"""
    print("\n" + "=" * 60)
    print(f"【{title}】")
    print("=" * 60)


def _print_chat_result(label: str, body: dict) -> None:
    """摘要打印非流式 /chat 响应（ChatResponse 字段）。"""
    answer = body.get("answer") or ""
    preview = answer[:120] + ("..." if len(answer) > 120 else "")
    print(f"  [{label}]")
    print(f"    session_id   : {body.get('session_id')}")
    print(f"    answer_mode  : {body.get('answer_mode')}")
    print(f"    confidence   : {body.get('confidence')}")
    print(f"    sources      : {body.get('sources')}")
    print(f"    fallback_used: {body.get('fallback_used')}")
    print(f"    answer 预览  : {preview}")


def run_case(name: str, fn) -> tuple[str, bool, str]:
    """执行单个用例并收集 PASS/FAIL，互不影响后续用例。"""
    try:
        fn()
        print(f"  [PASS] {name}")
        return name, True, ""
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        return name, False, str(e)


# ── ① 登录 ─────────────────────────────────────────────────────

def test_login() -> str:
    """① 登录获取 access_token。

    对应原 curl：
      POST /api/v1/auth/login
      body: {"username":"student01","password":"Student@123456"}

    断言：
      - HTTP 200
      - 响应含非空 access_token（后续接口 Authorization: Bearer <token>）
    """
    _section("① 登录获取 token")

    resp = httpx.post(
        f"{BASE_URL}/auth/login",
        json={"username": USERNAME, "password": PASSWORD},
        trust_env=False,  # 避免系统代理干扰本机 localhost
        timeout=10.0,
    )
    print(f"  HTTP {resp.status_code}")
    assert resp.status_code == 200, f"登录失败: {resp.status_code} {resp.text}"

    body = resp.json()
    token = body.get("access_token")
    assert token, f"响应无 access_token: {body}"

    print(f"  token 前缀: {token[:24]}...")
    print("  ✅ 登录成功")
    return token


# ── ② 非流式问答 ───────────────────────────────────────────────

def test_chat(token: str, session_id: str = SESSION_ID) -> dict:
    """② 非流式问答 POST /qa/chat。

    对应原 curl：
      POST /api/v1/qa/chat
      Header: Authorization: Bearer $TOKEN
      body: { session_id, message }

    流程（服务端）：
      build_qa_graph → ainvoke 跑完整图 → 返回 ChatResponse JSON

    断言：
      - HTTP 200
      - 含 answer / answer_mode / confidence / sources / session_id
      - answer 非空（具体 answer_mode 依赖知识库与分类器，此处不强绑 rag）
    """
    _section("② 非流式问答 /qa/chat")

    payload = {
        "session_id": session_id,
        "message": RAG_QUESTION,
        "enable_web_search": False,
    }
    print(f"  请求: {payload}")

    resp = httpx.post(
        f"{BASE_URL}/qa/chat",
        headers={**_auth_headers(token), "Content-Type": "application/json"},
        json=payload,
        trust_env=False,
        timeout=CHAT_TIMEOUT,
    )
    print(f"  HTTP {resp.status_code}")
    if resp.status_code != 200:
        # 500 AGENT_ERROR 常见于本地模型加载异常，附带排查提示
        raise AssertionError(
            f"chat 失败: {resp.status_code} {resp.text}\n  {_META_TENSOR_HINT}"
        )

    body = resp.json()
    _print_chat_result("chat", body)

    # 契约字段：与 ChatResponse 模型对齐
    assert body.get("session_id") == session_id
    assert isinstance(body.get("answer"), str) and body["answer"].strip(), "answer 为空"
    assert body.get("answer_mode") in {
        "rag",
        "web_augmented",
        "llm_direct",
        "general",
    }, f"未知 answer_mode: {body.get('answer_mode')}"
    assert isinstance(body.get("confidence"), (int, float))
    assert isinstance(body.get("sources"), list)

    print("  ✅ 非流式问答通过")
    return body


# ── ③ 流式问答 ─────────────────────────────────────────────────

def test_chat_stream(token: str, session_id: str = SESSION_ID) -> list[dict]:
    """③ SSE 流式问答 POST /qa/chat/stream。

    对应原 curl：
      POST /api/v1/qa/chat/stream
      Header: Authorization + Accept: text/event-stream
      body: { session_id, message }

    期望事件序列（正常路径）：
      progress* → token* → meta → done
      （异常时可能出现 error，随后结束，不再发 meta/done）

    断言：
      - HTTP 200
      - 至少收到 1 条 token（有正文输出）
      - 收到 meta（含 answer_mode）与 done
    """
    _section("③ 流式问答 /qa/chat/stream")

    payload = {
        "session_id": session_id,
        "message": RAG_QUESTION,
        "enable_web_search": False,
    }
    print(f"  请求: {payload}")
    print("  接收 SSE：")

    events: list[dict] = []
    token_parts: list[str] = []

    with httpx.stream(
        "POST",
        f"{BASE_URL}/qa/chat/stream",
        headers={
            **_auth_headers(token),
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        json=payload,
        trust_env=False,
        timeout=STREAM_TIMEOUT,
    ) as resp:
        print(f"  HTTP {resp.status_code}")
        assert resp.status_code == 200, f"stream 失败: {resp.status_code}"

        # SSE 行格式：data: {json}\n\n；httpx.iter_lines 已按行切开
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            data_str = line[len("data:"):].strip()
            if not data_str:
                continue
            try:
                event = json.loads(data_str)
            except json.JSONDecodeError:
                print(f"\n  [原始] {data_str}")
                continue

            events.append(event)
            etype = event.get("type")

            if etype == "progress":
                # 节点开始提示，如「理解问题中...」「召回相关文档...」
                print(f"\n  [progress] {event.get('stage')}")
            elif etype == "token":
                # 生成节点增量文本，终端打字机效果
                content = event.get("content") or ""
                token_parts.append(content)
                print(content, end="", flush=True)
            elif etype == "meta":
                print(
                    f"\n  [meta] mode={event.get('answer_mode')} "
                    f"conf={event.get('confidence')} "
                    f"sources={event.get('sources')}"
                )
            elif etype == "done":
                print("\n  [done]")
            elif etype == "error":
                print(f"\n  [error] {event.get('message')}")
            else:
                print(f"\n  [other] {event}")

    types = [e.get("type") for e in events]
    print(f"\n  事件类型序列: {types}")

    if "error" in types:
        raise AssertionError(
            f"流式返回了 error 事件\n  {_META_TENSOR_HINT}"
        )
    assert any(t == "token" for t in types), "未收到 token 事件"
    assert "".join(token_parts).strip(), "token 拼接后正文为空"
    assert any(t == "meta" for t in types), "未收到 meta 事件"
    assert any(t == "done" for t in types), "未收到 done 事件"

    meta = next(e for e in events if e.get("type") == "meta")
    assert meta.get("session_id") == session_id
    assert meta.get("answer_mode") in {
        "rag",
        "web_augmented",
        "llm_direct",
        "general",
    }

    print("  ✅ 流式问答通过")
    return events


# ── ④ 会话历史 ─────────────────────────────────────────────────

def test_session_history(
    token: str,
    session_id: str = SESSION_ID,
    *,
    require_assistant: bool = True,
) -> dict:
    """④ 会话历史 GET /qa/sessions/{session_id}/history。

    对应原 curl：
      GET /api/v1/qa/sessions/test-001/history
      Header: Authorization: Bearer $TOKEN

    数据来源（服务端）：
      ① DB qa_sessions.summary —— 轮次过多时 save_memory 写入的滚动摘要
      ② MemorySaver checkpoint —— 图状态中的 messages

    断言（需先成功跑过 chat 或 stream，同一 session_id）：
      - HTTP 200
      - messages 非空，total_turns >= 1
      - 含 user 消息
      - require_assistant=True 时还需含 assistant（生成成功才会写入 AIMessage）
    """
    _section("④ 会话历史 /qa/sessions/{id}/history")

    resp = httpx.get(
        f"{BASE_URL}/qa/sessions/{session_id}/history",
        headers=_auth_headers(token),
        trust_env=False,
        timeout=HISTORY_TIMEOUT,
    )
    print(f"  HTTP {resp.status_code}")
    assert resp.status_code == 200, f"history 失败: {resp.status_code} {resp.text}"

    body = resp.json()
    messages = body.get("messages") or []
    total_turns = body.get("total_turns", 0)
    summary = body.get("summary")

    print(f"  session_id : {body.get('session_id')}")
    print(f"  total_turns: {total_turns}")
    print(f"  summary    : {(summary[:80] + '...') if summary else '无（未触发压缩或尚无记录）'}")
    print(f"  messages   : {len(messages)} 条")
    for i, m in enumerate(messages[-4:], start=max(0, len(messages) - 4)):
        # 只打印末尾几条，避免刷屏
        content = (m.get("content") or "")[:80]
        print(f"    [{i}] {m.get('role')}: {content}")

    assert body.get("session_id") == session_id
    assert isinstance(messages, list) and len(messages) > 0, "历史消息为空，请先跑 chat/stream"
    assert total_turns >= 1, f"total_turns 应为用户提问次数，实际={total_turns}"
    roles = {m.get("role") for m in messages}
    assert "user" in roles, "历史中应有 user 消息"

    if require_assistant:
        assert "assistant" in roles, (
            "历史中应有 assistant 消息（上游 chat/stream 若 500/error，"
            "checkpoint 往往只有 user，无 AI 回复）"
        )
    elif "assistant" not in roles:
        print("  ⚠️ 无 assistant：上游问答未成功写入，本用例仅校验接口可读")

    print("  ✅ 会话历史通过")
    return body


# ── 补充：鉴权 / 参数校验（不依赖 LLM，可快速冒烟）──────────────

def test_chat_unauthorized() -> None:
    """补充：未带 Token 访问 /qa/chat → 401 或 403。

    FastAPI HTTPBearer 在缺 Authorization 时常见返回 403（NotAuthenticated），
    部分配置下为 401；两者均表示鉴权拦截生效。不消耗 LLM / Milvus。
    """
    _section("补充 未鉴权 → 401/403")

    resp = httpx.post(
        f"{BASE_URL}/qa/chat",
        json={"session_id": SESSION_ID, "message": "ping"},
        trust_env=False,
        timeout=10.0,
    )
    print(f"  HTTP {resp.status_code}")
    assert resp.status_code in (401, 403), (
        f"期望 401 或 403，实际 {resp.status_code}"
    )
    print("  ✅ 未鉴权拦截正常")


def test_chat_empty_message(token: str) -> None:
    """补充：message 为空串 → 422（Pydantic min_length=1）。

    验证请求体校验在进入 Agent 之前失败。
    """
    _section("补充 空消息 → 422")

    resp = httpx.post(
        f"{BASE_URL}/qa/chat",
        headers={**_auth_headers(token), "Content-Type": "application/json"},
        json={"session_id": SESSION_ID, "message": ""},
        trust_env=False,
        timeout=10.0,
    )
    print(f"  HTTP {resp.status_code}")
    assert resp.status_code == 422, f"期望 422，实际 {resp.status_code} {resp.text}"
    print("  ✅ 空消息校验正常")


# ── 入口 ───────────────────────────────────────────────────────

def main() -> int:
    """按「登录 → 非流式 → 流式 → 历史」顺序跑完整链路，并附带轻量契约用例。

    各 test_* 也可单独调用，例如只测历史：
        token = test_login()
        test_session_history(token)
    """
    print("═" * 60)
    print("  QA API 手动测试（backend/api/v1/qa.py）")
    print(f"  BASE_URL={BASE_URL}")
    print("═" * 60)

    results: list[tuple[str, bool, str]] = []

    # 登录失败则后续用例无意义，直接退出
    try:
        token = test_login()
        results.append(("① 登录", True, ""))
    except Exception as e:
        print(f"\n❌ 登录失败，请确认后端已启动且已 seed student01: {e}")
        return 1

    # 每次运行使用独立 session，避免上次失败只写入 user 消息污染本轮历史断言
    session_id = f"{SESSION_ID}-{uuid.uuid4().hex[:8]}"
    print(f"\n  本轮 SESSION_ID={session_id}")

    # 记录 chat/stream 是否成功，决定历史是否强制要求 assistant
    qa_ok = {"chat": False, "stream": False}

    def case_chat():
        test_chat(token, session_id)
        qa_ok["chat"] = True

    def case_stream():
        test_chat_stream(token, session_id)
        qa_ok["stream"] = True

    def case_history():
        # 仅当至少一次问答成功时才要求 assistant；否则只校验接口可读
        require_assistant = qa_ok["chat"] or qa_ok["stream"]
        test_session_history(
            token, session_id, require_assistant=require_assistant
        )

    cases = [
        ("补充 未鉴权 → 401/403", lambda: test_chat_unauthorized()),
        ("补充 空消息 → 422", lambda: test_chat_empty_message(token)),
        ("② 非流式 /qa/chat", case_chat),
        ("③ 流式 /qa/chat/stream", case_stream),
        ("④ 会话历史", case_history),
    ]

    print("\n[用例执行]")
    for name, fn in cases:
        results.append(run_case(name, fn))

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print("\n" + "─" * 60)
    print(f"结果：{passed}/{total} 通过")
    if not (qa_ok["chat"] or qa_ok["stream"]):
        print(f"提示：问答用例未通过。{_META_TENSOR_HINT}")
    print("─" * 60)
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
