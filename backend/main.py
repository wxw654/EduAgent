# backend/main.py
"""
EduAgent 后端入口：创建 FastAPI 应用、挂载业务路由与 MCP 子应用。
本文件不写具体业务，只负责把应用组装起来并管好启动/关闭。

组装顺序（本文件主线）：
  1. 定义 lifespan 启动钩子
  2. 创建 FastAPI 应用
  3. 配 CORS
  4. 挂路由和 MCP

1. 定义 lifespan 启动钩子
   yield 之前 = 启动（阻塞到就绪才接请求）；yield 之后 = 关闭（SIGTERM / Ctrl+C）。
   启动顺序：初始化结构化日志 → 幂等 DB Schema 迁移 → 串行预热本地模型
   （意图分类器 → 精排 BGE Reranker → 嵌入 BGE-M3）→ 手动进入 MCP 子应用 lifespan
   （app.mount 不会自动传播子应用 lifespan，必须用 lifespan_context 嵌套进入）。
   关闭时清空 LLMFactory 缓存，避免连接泄漏。
   降级：迁移 / 模型预热 / MCP 加载失败只告警，不拦启动；云端 LLM 接口仍可用。

2. 创建 FastAPI 应用
   创建 EduAgent API，挂上 /docs、/redoc，并把 lifespan 绑到应用实例。
   前置兜底：Windows + conda 补 DLL 搜索路径；加载本地 HF 模型前引入 torch_compat。

3. 配 CORS
   放行本地常见前端端口（3000 / 5173 / 8080 / 5500 / 8765），
   以及 file:// 打开页面时的 Origin "null"，方便开发调试。

4. 挂路由和 MCP
   - REST：/api/v1（认证、问答、考试、面试等，由 api_router 聚合）
   - MCP：/mcp/kb（知识库）、/mcp/web-search（联网搜索），与 REST 路径分离
   - GET /health：探活，不依赖数据库或模型

对应教材：配置/日志（第 3 章）、本地模型（第 5 章）、路由聚合（8.6.1）、MCP（5.11）。
"""

import os
import sys

# ---------------------------------------------------------------------------
# Windows + conda 环境补丁
# ---------------------------------------------------------------------------
# conda 的 _lzma.pyd 依赖 base 环境 Library/bin 下的 liblzma.dll。
# 若当前解释器是 env 里的 python，默认搜不到该 DLL，import 阶段会报错。
# 把 base/Library/bin 加入 DLL 搜索路径即可；非 Windows 直接跳过。
if sys.platform == "win32":
    _conda_base_lib_bin = os.path.normpath(
        os.path.join(os.path.dirname(sys.executable), "..", "..", "Library", "bin")
    )
    if os.path.isdir(_conda_base_lib_bin):
        os.add_dll_directory(_conda_base_lib_bin)

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings                          # 配置（第 3 章）：环境变量 / .env
from backend.core.logger import configure_logging, get_logger    # 结构化日志（3.3）
# 必须在任何本地 HF 模型加载前 import：修补 torch/transformers 的 meta 张量与 dtype 兼容问题。
# 若 transformers 安装损坏，torch_compat 会自行降级，不阻断面试等只走云端 LLM 的接口。
import backend.core.torch_compat  # noqa: F401
from backend.api.router import api_router                        # 8.6.1 聚合的总路由

settings = get_settings()

# ---------------------------------------------------------------------------
# MCP 子应用：必须在 lifespan 定义前创建，保证 lifespan 与 mount 共用同一实例
# ---------------------------------------------------------------------------
# Streamable HTTP 的 session manager 绑在具体 app 对象上。
# 若这里 new 一份、mount 时再 new 一份，lifespan 里启动的 session 对挂载路径无效。
# 依赖损坏时允许跳过：面试/考试等接口不依赖 MCP，不应被知识库服务拖垮整站。
try:
    from backend.mcp.knowledge_base_server import mcp as kb_mcp      # 知识库 MCP（5.11）
    from backend.mcp.web_search_server import mcp as ws_mcp          # 联网搜索 MCP（5.11）
    _kb_app = kb_mcp.streamable_http_app()
    _ws_app = ws_mcp.streamable_http_app()
except Exception as _mcp_exc:  # noqa: BLE001
    print(f"[main] MCP 子应用未加载: {_mcp_exc}", file=sys.stderr)
    _kb_app = None
    _ws_app = None


# TODO 1.定义 lifespan 启动钩子
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期钩子：启动时初始化资源，关闭时释放缓存。

    yield 之前 = 启动阶段（阻塞直到就绪，之后才开始接请求）；
    yield 之后 = 关闭阶段（uvicorn 收到 SIGTERM / Ctrl+C 时执行）。
    """
    configure_logging()                                  # 初始化结构化日志（3.3），此后才能用 get_logger
    logger = get_logger(__name__)
    logger.info("app.starting | env=%s port=%s", settings.app_env, settings.app_port)

    #TODO ① DB Schema 自动迁移（幂等，每次启动执行）—— 第 3 章的建表/迁移
    # 失败只告警不抛出：开发机没起数据库时，仍希望 /docs、健康检查能打开。
    try:
        from backend.db.migrations import run_migrations
        await run_migrations()
    except Exception as e:
        logger.warning("app.migrations_failed | error=%s", e)

    #TODO ② 串行预热三个本地模型
    # 并行加载会同时抢 CPU/内存，Windows 上还偶发 meta 张量竞态。
    # 顺序：分类器（小）→ 精排 → 嵌入（大），把峰值压到可接受范围。
    # run_in_executor：模型加载是同步阻塞调用，丢到线程池以免卡住事件循环。
    # 预热失败同样不拦启动：云端 LLM 接口仍可用，只是 RAG 相关能力降级。
    import asyncio
    try:
        from backend.core.reranker import BGEReranker            # 重排序模型（5.8）
        from backend.core.query_classifier import QueryClassifier # 意图分类器（5.9）
        from backend.core.knowledge_base import BGEMEmbedder      # BGE-M3 嵌入（5.4）

        loop = asyncio.get_running_loop()
        for name, factory in (
            ("QueryClassifier", QueryClassifier.get_instance),
            ("BGEReranker", BGEReranker.get_instance),
            ("BGEMEmbedder", BGEMEmbedder.get_instance),
        ):
            await loop.run_in_executor(None, factory)
            logger.info("app.local_model_ready | name=%s", name)
        logger.info("app.local_models_warmed_up")
    except Exception as e:
        logger.warning("app.local_models_warmup_failed | error=%s", e)

    # TODO ③ 驱动 MCP Server 的 lifespan
    # FastAPI 的 app.mount() 只转发 HTTP，不会自动进入子应用的 lifespan。
    # 必须在这里用 lifespan_context 嵌套进入，否则 MCP 的 session manager 未启动，
    # 客户端连 /mcp/kb、/mcp/web-search 会失败。
    async def _shutdown() -> None:
        """关闭阶段：清 LLM 客户端缓存，避免进程退出时连接泄漏。"""
        logger.info("app.shutting_down")
        from backend.core.llm_factory import LLMFactory
        LLMFactory.clear_cache()
        logger.info("app.shutdown_complete")

    if _kb_app is not None and _ws_app is not None:
        async with _kb_app.router.lifespan_context(_kb_app):
            async with _ws_app.router.lifespan_context(_ws_app):
                logger.info("app.started")
                yield
                await _shutdown()
    else:
        # MCP 未加载时走这条分支，保证普通 HTTP 接口仍能启动
        logger.info("app.started")
        yield
        await _shutdown()


# TODO 2.创建 FastAPI 应用
app = FastAPI(
    title="EduAgent API",
    description="AI 助教智能体系统 API",
    version="1.0.0",
    docs_url="/docs",                                    # Swagger UI：交互式调试
    redoc_url="/redoc",                                  # ReDoc：只读文档
    lifespan=lifespan,                                   # 绑定上面的启动/关闭钩子
)

# TODO 3.配 CORS
# 浏览器从其他源访问本 API 时，必须显式放行 Origin。
# 开发阶段覆盖常见前端端口；allow_origin_regex 兜底任意 localhost 端口。
# "null"：直接双击打开 file:// HTML 时，浏览器 Origin 为字符串 "null"。
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000", "http://localhost:5173", "http://localhost:8080",
        "http://127.0.0.1:3000", "http://127.0.0.1:5173", "http://127.0.0.1:8080",
        "http://localhost:5500", "http://127.0.0.1:5500",   # VS Code / Cursor Live Server
        "http://localhost:8765", "http://127.0.0.1:8765",   # part_7 静态测试页
        "null",                                             # 直接双击打开 file:// 的 HTML
    ],
    allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,                              # 允许携带 Cookie / Authorization
    allow_methods=["*"],                                 # 开发期不限制方法
    allow_headers=["*"],                                 # 开发期不限制自定义头
)

# TODO 4.挂路由和 MCP
# 业务接口统一挂在 /api/v1 下（认证、问答、考试、面试等，见 api_router）
app.include_router(api_router, prefix="/api/v1")

# MCP 走独立路径，与 REST 分离；仅当子应用创建成功时才 mount
if _kb_app is not None and _ws_app is not None:
    app.mount("/mcp/kb",         _kb_app)                # 知识库检索工具
    app.mount("/mcp/web-search", _ws_app)                # 联网搜索工具


@app.get("/health", tags=["系统"])
async def health_check():
    """
    健康检查：运维探活、负载均衡探活使用。
    不依赖数据库或模型，只要进程活着就返回 ok。
    """
    return {"status": "ok", "env": settings.app_env}
