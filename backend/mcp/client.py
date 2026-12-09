"""
MCP 客户端：通过 JSON-RPC over HTTP 调用 stateless MCP Server 上的工具。

职责概览
--------
1. `call_mcp_tool`：按工具名 + 参数发起 `tools/call`，解析并返回结构化结果
2. `list_mcp_tools`：发起 `tools/list`，用于调试 / 验证 Server 已注册工具
3. `__main__`：分阶段本地联调（独立 KB / 独立 Search / 经 FastAPI 挂载的集成路径）

协议约定
--------
- 目标 Server 为 FastMCP + `stateless_http=True`：每次 POST 自包含，无需 initialize 握手
- `json_response=True` 时必须带 `Accept: application/json`，否则 Server 返回 -32600
- 端点固定为 `{server_url}/mcp`（独立进程或经 FastAPI 挂载后的前缀均可）

设计要点
--------
- `trust_env=False`：禁止 httpx 走系统 / 环境代理，避免 localhost 被代理成 502
- FastMCP 对 list[dict] 的序列化可能拆成多条 TextContent，或整表塞进一条；
  解析时必须遍历全部 content，不能只取 content[0]
"""

import json
from typing import Any

import httpx

from backend.core.logger import get_logger

logger = get_logger(__name__)


async def call_mcp_tool(
    server_url: str,
    tool_name: str,
    arguments: dict[str, Any],
    timeout: float = 30.0,
) -> Any:
    """
    调用 stateless MCP Server 的单个工具。

    stateless_http=True 的 Server 每次 POST 完全自包含，无需先发 initialize 握手。

    Args:
        server_url: MCP Server 基础 URL，例如 "http://localhost:8000/mcp/kb"
        tool_name:  工具名称，与 @mcp.tool() 注册名一致
        arguments:  工具参数字典
        timeout:    请求超时（秒）

    Returns:
        工具返回值（JSON 反序列化后的 Python 对象）

    Raises:
        httpx.HTTPStatusError:  Server 返回 4xx/5xx
        ValueError:             JSON-RPC 错误（工具内部异常）
        httpx.TimeoutException: 请求超时
    """
    # JSON-RPC 2.0 信封：method=tools/call，params 携带工具名与入参
    payload = {
        "jsonrpc": "2.0",
        "id":      1,
        "method":  "tools/call",
        "params": {
            "name":      tool_name,
            "arguments": arguments,
        },
    }

    # json_response=True 的 Server 要求客户端声明 Accept: application/json，
    # 否则 Server 返回 -32600 "Not Acceptable" 错误
    headers = {
        "Content-Type": "application/json",
        "Accept":        "application/json",
    }

    # trust_env=False：禁止 httpx 读取 HTTP_PROXY / ALL_PROXY 等环境变量和系统代理。
    # macOS 系统代理或 PyCharm/Charles 等工具设置的代理不会排除 localhost，
    # 导致本地 MCP 调用被路由到代理后返回 502。对 localhost 的内部调用永远不需要代理。
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        # FastMCP Streamable HTTP 约定路径：{base}/mcp
        resp = await client.post(f"{server_url}/mcp", json=payload, headers=headers)

        if resp.status_code >= 400:
            try:
                detail = resp.text[:200]
            except Exception:
                detail = "<无法读取响应体>"
            raise httpx.HTTPStatusError(
                f"MCP HTTP {resp.status_code} {resp.reason_phrase} for url '{resp.url}': {detail}",
                request=resp.request,
                response=resp,
            )

        data = resp.json()

    # JSON-RPC 错误信封：工具内部异常等会落在顶层 "error"，而非 HTTP 4xx
    if "error" in data:
        raise ValueError(
            f"MCP tool '{tool_name}' error: {data['error'].get('message', str(data['error']))}"
        )

    # FastMCP 对 list[dict] 的序列化行为：
    #   - 每个 dict 单独放进一个 TextContent 条目（最常见）
    #   - 或整个列表序列化成一个 TextContent 条目（部分版本）
    # 必须遍历所有 content 条目，不能只取 content[0]，否则多条结果只返回第一条。
    content = data.get("result", {}).get("content", [])
    if not content:
        return []

    items = []
    for item in content:
        # 非 dict / 无 text 的条目跳过（兼容未来可能出现的非 TextContent 类型）
        if not isinstance(item, dict):
            continue
        text = item.get("text", "")
        if not text:
            continue
        try:
            # TextContent.text 一般为 JSON 字符串；解析失败则当纯文本保留
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            parsed = text
        if isinstance(parsed, list):
            # 整个列表在一个 TextContent 里，直接返回（无需再拼其它条目）
            return parsed
        items.append(parsed)

    # 有解析结果则返回聚合列表；否则退回原始 content（便于排查非 JSON 响应）
    return items if items else content


async def list_mcp_tools(server_url: str, timeout: float = 10.0) -> list[dict]:
    """
    列出 MCP Server 提供的所有工具（调试 / 验证用）。

    Args:
        server_url: MCP Server 基础 URL（不含末尾 /mcp）
        timeout:    请求超时（秒）

    Returns:
        工具列表，每项含 name / description / inputSchema
    """
    # tools/list：无业务参数，params 传空对象即可
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"Content-Type": "application/json", "Accept": "application/json"}

    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        resp = await client.post(f"{server_url}/mcp", json=payload, headers=headers)

        if resp.status_code >= 400:
            try:
                detail = resp.text[:200]
            except Exception:
                detail = "<无法读取响应体>"
            raise httpx.HTTPStatusError(
                f"MCP list_tools HTTP {resp.status_code} {resp.reason_phrase} for url '{resp.url}': {detail}",
                request=resp.request,
                response=resp,
            )

        data = resp.json()

    print(f"resp.json()-->{data}")
    return data.get("result", {}).get("tools", [])


# ---------------------------------------------------------------------------
# 本地联调入口（python -m backend.mcp.client）
# 按阶段取消下方 asyncio.run(...) 注释；各阶段依赖的服务需先启动
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import asyncio, sys

    # 保证从任意 cwd 运行时都能 import backend.*
    sys.path.insert(0, str(__file__).split("/backend/")[0])
    from dotenv import load_dotenv
    load_dotenv(".env.local")

    # ── 阶段一：单独测试知识库 MCP（需先在终端 1 启动 knowledge_base_server.py）──
    async def test_kb():
        base  = "http://localhost:8001"
        tools = await list_mcp_tools(base)
        print(f"[KB] 已注册工具：{[t['name'] for t in tools]}\n")
        results = await call_mcp_tool(
            server_url=base,
            tool_name="search_knowledge_base",
            arguments={"query": "商品聚合大模型的双塔召回怎么实现", "tenant_id": "tenant_default"},
        )
        print(f"[KB] 命中 {len(results)} 条")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] score={r['score']:.4f}  confidence={r['confidence']:.4f}")
            print(f"       来源：{r['source_name']}")
            print(f"       {r['content'][:80]}...\n")

    # ── 阶段二：单独测试 Web 搜索 MCP（需先在终端 1 启动 web_search_server.py）──
    async def test_search():
        base  = "http://localhost:8002"
        tools = await list_mcp_tools(base)
        print(f"\n[Search] 已注册工具：{[t['name'] for t in tools]}\n")
        results = await call_mcp_tool(
            server_url=base,
            tool_name="web_search",
            arguments={"query": "BGE-M3 向量模型", "max_results": 3},
        )
        print(f"[Search] 搜索结果 {len(results)} 条")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {r['title']}")
            print(f"       {r['url']}")
            print(f"       {r['snippet'][:80]}...\n")

    # ── 阶段三：集成测试（需先启动 FastAPI：uvicorn backend.main:app --port 8000）──
    # 经主应用挂载后的路径前缀：/mcp/kb、/mcp/search
    async def test_integrated():
        kb_results = await call_mcp_tool(
            server_url="http://localhost:8000/mcp/kb",
            tool_name="search_knowledge_base",
            arguments={"query": "Qwen VL微调的基本步骤是什么", "tenant_id": "tenant_default"},
        )
        print(f"\n[集成-KB] 命中 {len(kb_results)} 条")
        for i, r in enumerate(kb_results, 1):
            print(f"  [{i}] score={r['score']:.4f}  {r['source_name']}")

        search_results = await call_mcp_tool(
            server_url="http://localhost:8000/mcp/search",
            tool_name="web_search",
            arguments={"query": "BGE-M3 向量模型", "max_results": 3},
        )
        print(f"\n[集成-Search] 搜索结果 {len(search_results)} 条")
        for i, r in enumerate(search_results, 1):
            print(f"  [{i}] {r['title']}")

    # 按需取消注释对应阶段（同一时间建议只跑一个）
    asyncio.run(test_kb())             # 阶段一（需先启动 knowledge_base_server.py）
    # asyncio.run(test_search())       # 阶段二（需先启动 web_search_server.py）
    # asyncio.run(test_integrated())   # 阶段三（需先启动 FastAPI）
