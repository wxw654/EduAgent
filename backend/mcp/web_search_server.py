"""
联网搜索 MCP Server：将 Web 搜索能力以 MCP Tool 形式对外暴露。

职责概览
--------
1. 通过 FastMCP 注册 `web_search` 工具
2. 接收 Agent / 客户端传入的 query（及可选 max_results）
3. 按可用性自动选择搜索后端：
   - 优先 Tavily（结构化结果，需 TAVILY_API_KEY）
   - 失败或无 key 时降级 DuckDuckGo（免费、无需 API key）
4. 将结果统一整形为 title / url / snippet / content 的 dict 列表

运行方式
--------
- 独立进程（本文件 __main__）：Streamable HTTP，默认端口 8002，路径 /mcp
- 也可由上层 MCP 宿主挂载同一 FastMCP 实例

设计要点
--------
- Tavily 为异步 HTTP，直接 await 即可，不阻塞事件循环
- DuckDuckGo 客户端（duckduckgo-search 6.x+）为同步 API，
  必须用 asyncio.to_thread 丢到线程池，避免卡住 asyncio 事件循环
- 降级策略保证「有 key 用 Tavily、无 key / 失败用 DDGS」，调用方无需关心后端
- json_response=True 时客户端必须带 Accept: application/json，否则会 -32600

"""

import asyncio
import os
import sys

import httpx
from mcp.server.fastmcp import FastMCP

# ---------------------------------------------------------------------------
# FastMCP 实例
# ---------------------------------------------------------------------------
# name:            MCP 服务标识，客户端连接时可见
# stateless_http:  无状态 HTTP 会话，适合短请求 / 负载均衡多实例
# json_response:   工具返回值以 JSON 序列化，便于 Agent 解析结构化字段
mcp = FastMCP(
    name="EduAgent-WebSearch",
    stateless_http=True,
    json_response=True,
)


# ── 搜索后端实现 ──────────────────────────────────────────────────

async def _search_tavily(query: str, max_results: int, api_key: str) -> list[dict]:
    """Tavily 搜索（结构化结果，需 API key，https://tavily.com）

    调用官方 /search 接口，返回的每条结果字段名与 DDGS 侧统一：
    title / url / snippet / content，方便上层工具无感切换后端。

    参数:
        query:       搜索关键词
        max_results: 最多返回条数（传给 Tavily 的 max_results）
        api_key:     Tavily API 密钥（来自 settings.tavily_api_key）

    返回:
        统一结构的结果列表；无命中时为空列表
    """
    # timeout=15s：联网搜索偶发较慢，过短易误报超时，过长拖累 MCP 工具整体时延
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={
                "api_key":             api_key,
                "query":               query,
                "max_results":         max_results,
                # include_answer：关闭 Tavily 自带摘要回答，只取原始检索条目
                "include_answer":      False,
                # include_raw_content：关闭整页原文，减小响应体积与序列化开销
                "include_raw_content": False,
            },
        )
        # 非 2xx（如 key 无效、配额耗尽）抛出，由上层捕获后降级 DDGS
        resp.raise_for_status()

    # 字段映射：Tavily 用 content，统一输出里 snippet 取前 500 字作预览，
    # content 保留全文供 Agent 引用；缺字段时用空串兜底，避免 KeyError
    return [
        {
            "title":   r.get("title", ""),
            "url":     r.get("url", ""),
            "snippet": r.get("content", "")[:500],
            "content": r.get("content", ""),
        }
        for r in resp.json().get("results", [])
    ]


async def _search_duckduckgo(query: str, max_results: int) -> list[dict]:
    """DuckDuckGo 搜索（免费，无需 API key）

    duckduckgo-search 6.x+ 移除了 AsyncDDGS，统一使用同步 DDGS。
    用 asyncio.to_thread 包装避免阻塞事件循环（与 run_in_executor 效果相同，写法更简洁）。

    参数:
        query:       搜索关键词
        max_results: 最多返回条数（传给 ddgs.text 的 max_results）

    返回:
        与 Tavily 侧同结构的结果列表；无命中时为空列表
    """
    # 延迟导入：未走到降级路径时不必加载 duckduckgo_search
    from duckduckgo_search import DDGS

    def _sync_search() -> list[dict]:
        """在工作线程内执行的同步搜索；勿在此函数内做 await。"""
        results = []
        with DDGS() as ddgs:
            # ddgs.text 返回迭代器；字段名与 Tavily 不同：href→url，body→content
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title":   r.get("title", ""),
                    "url":     r.get("href", ""),
                    "snippet": r.get("body", "")[:500],
                    "content": r.get("body", ""),
                })
        return results

    # to_thread：把阻塞的同步搜索丢到默认线程池，保持 MCP HTTP 事件循环可响应
    return await asyncio.to_thread(_sync_search)


# ── MCP 工具 ──────────────────────────────────────────────────────

@mcp.tool()
async def web_search(
    query: str,
    max_results: int = 5,
) -> list[dict]:
    """
    联网搜索：获取知识库中没有的最新信息。

    自动选择可用的搜索后端：
    - Tavily（优先）：结构化结果；需在 .env.local 中配置 TAVILY_API_KEY
    - DuckDuckGo（降级）：免费，无需 API 密钥

    参数:
        query:       搜索关键词
        max_results: 最多返回条数（默认 5）

    返回:
        搜索结果列表，每条包含 title / url / snippet / content
    """
    # 延迟导入：避免模块加载阶段就拉起配置 / 日志等依赖链
    from backend.config import get_settings
    from backend.core.logger import get_logger

    logger = get_logger(__name__)
    settings = get_settings()

    # 优先 Tavily：有 key 才尝试；异常（网络 / 鉴权 / 配额）只打 warning，再降级 DDGS
    if settings.tavily_api_key:
        try:
            results = await _search_tavily(query, max_results, settings.tavily_api_key)
            logger.info("web_search_mcp.tavily_done", hits=len(results))
            return results
        except Exception as e:
            logger.warning("web_search_mcp.tavily_failed", error=str(e))

    # 无 key，或 Tavily 失败：统一走 DuckDuckGo；再失败则返回空列表，由 Agent 自行兜底话术
    try:
        results = await _search_duckduckgo(query, max_results)
        logger.info("web_search_mcp.ddgs_done", hits=len(results))
        return results
    except Exception as e:
        logger.error("web_search_mcp.ddgs_failed", error=str(e))
        return []

# ── 独立运行入口 ──────────────────────────────────────────────────
# 用法：python -m backend.mcp.web_search_server
# 暴露 Streamable HTTP 端点：http://<host>:8002/mcp

if __name__ == "__main__":
    import uvicorn

    port = 8000
    print(f"联网搜索 MCP 服务 → http://localhost:{port}/mcp")
    # streamable_http_app()：FastMCP 提供的 ASGI 应用，供 uvicorn 托管
    uvicorn.run(mcp.streamable_http_app(), host="0.0.0.0", port=port)
