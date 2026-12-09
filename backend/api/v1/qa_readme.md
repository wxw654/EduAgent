# 智能问答模块（QA）功能梳理与代码逻辑说明

> 文档位置：`backend/api/v1/qa_readme.md`  
> 核心入口：`backend/api/v1/qa.py`  
> Agent 实现：`backend/agents/qa/`

---

## 一、目录结构速查

```
backend/
├── api/
│   ├── router.py                 # 路由聚合
│   └── v1/
│       ├── qa.py                 # ← 本文档对应的核心 API 文件
│       ├── qa_readme.md          # ← 本文档
│       └── verify_qa_e2e.py      # 端到端验证（非流式 + SSE + 历史）
├── agents/
│   └── qa/
│       ├── graph.py              # LangGraph 图定义（含 3 条条件边）
│       ├── nodes.py              # 10 个节点实现
│       ├── state.py              # QAState 状态定义
│       └── prompts.py            # Prompt 模板
├── core/
│   ├── llm_factory.py            # 大模型工厂（qa → deepseek-chat）
│   ├── memory.py                 # MemorySaver + thread_id + 摘要压缩
│   ├── reranker.py               # retrieve() 混合召回 + BGE-Reranker 精排
│   ├── query_classifier.py       # MiniLM 二分类（general / specialized）
│   ├── knowledge_base.py         # BGE-M3 嵌入 + Milvus 检索
│   ├── retry.py                  # 降级策略
│   └── mcp/
│       └── client.py             # Web Search MCP 调用
├── dependencies.py               # JWT + DB Session
├── config.py                     # 配置中心
└── main.py                       # FastAPI 应用入口
```

---

## 二、模块总览

智能问答是 EduAgent 四大 Agent 之一，基于 **RAG 混合检索** 为学员提供课程答疑，支持多轮对话、流式输出、联网搜索补充。

整体采用 **「同步/流式调用 + LangGraph 条件路由 + MemorySaver 多轮记忆」** 架构：

```
客户端发送 message
    │
    ▼
qa.py（FastAPI 路由）
    │  /chat        → 同步等待，返回完整 JSON
    │  /chat/stream → SSE 流式推送 token + 元数据
    ▼
build_qa_graph()（LangGraph 10 节点，3 条条件边）
    │
    ├─ GENERAL      → generate_general（跳过 RAG）
    ├─ PRECISE/VAGUE/BROAD → retrieve → 置信度路由
    │       ├─ 高置信度 → generate_rag
    │       └─ 低置信度 → generate_direct / web_search → generate_direct
    ▼
save_memory（摘要压缩 + qa_sessions 写库）
    │
    ▼
返回 answer / SSE 事件流
```

**四种回答模式（`answer_mode`）**：

| 模式 | 触发条件 | 说明 |
|------|---------|------|
| `rag` | 检索置信度 ≥ 0.75 | 严格基于知识库，附 📚 参考来源 |
| `llm_direct` | 低置信度 + 无联网 | LLM 通用知识兜底，附 ⚠️ 提示 |
| `web_augmented` | 联网搜索有结果 | 注入 Web 搜索结果后生成 |
| `general` | query_type=GENERAL | 闲聊/时间/打招呼，跳过 RAG |

---

## 三、相关文件与职责

| 文件路径 | 职责 |
|---------|------|
| `backend/api/v1/qa.py` | HTTP 接口层：非流式问答、SSE 流式、会话历史 |
| `backend/api/router.py` | 将 qa 路由挂载到 `/api/v1/qa` |
| `backend/agents/qa/graph.py` | 构建 LangGraph 状态图（3 条条件边 + checkpointer） |
| `backend/agents/qa/nodes.py` | 10 个节点函数的具体实现 |
| `backend/agents/qa/state.py` | `QAState` 状态定义 |
| `backend/agents/qa/prompts.py` | 7 组 Prompt 模板 |
| `backend/core/memory.py` | MemorySaver 单例、thread_id、摘要压缩 |
| `backend/core/reranker.py` | `retrieve()` 混合召回 + 精排 Pipeline |
| `backend/core/query_classifier.py` | MiniLM 意图二分类 |
| `backend/core/knowledge_base.py` | BGE-M3 嵌入 + Milvus 向量检索 |
| `backend/core/llm_factory.py` | 统一获取 DeepSeek 模型 |
| `backend/core/retry.py` | 全局降级策略 |
| `backend/mcp/web_search_server.py` | Web 搜索 MCP Server |
| `scripts/init_db.sql` | `qa_sessions` / `knowledge_pending_queue` 表 DDL |
| `scripts/build_knowledge_base.py` | 知识库构建（Milvus 入库） |
| `backend/api/v1/verify_qa_e2e.py` | 端到端验证脚本 |

---

## 四、`qa.py` 功能模块拆解

### 4.1 请求 / 响应模型

#### `ChatRequest`

| 字段 | 类型 | 说明 |
|------|------|------|
| `session_id` | str | 会话 ID（与 student_id 组合成 thread_id） |
| `course_id` | str \| None | 可选，限定 Milvus 检索范围 |
| `message` | str | 用户消息（1–2000 字符） |
| `enable_web_search` | bool | 低置信度/GENERAL 时是否启用联网搜索 |

#### `ChatResponse`

| 字段 | 说明 |
|------|------|
| `answer` | 完整回答文本 |
| `answer_mode` | `rag` / `llm_direct` / `web_augmented` / `general` |
| `confidence` | 检索置信度 [0, 1] |
| `sources` | 来源列表（RAG 为文档名，联网为 URL） |
| `fallback_used` | 是否触发降级 |

---

### 4.2 三个 HTTP 接口

#### 接口 1：`POST /api/v1/qa/chat`

**功能**：非流式智能问答，同步等待图执行完毕，返回完整 JSON。

**鉴权**：`Depends(get_current_user)` → Bearer JWT

**处理流程**：

```
1. build_qa_graph() 编译图（含 MemorySaver）
2. build_thread_id(user_id, session_id) 构造多轮记忆 key
3. 组装 initial_state（HumanMessage + 上下文 + enable_web_search）
4. graph.ainvoke(initial_state, config={thread_id})
5. 从 result 提取 answer / answer_mode / confidence / sources
6. 异常 → HTTP 500 { code: "AGENT_ERROR" }
```

**initial_state 关键字段**：

| 字段 | 来源 | 说明 |
|------|------|------|
| `messages` | `[HumanMessage(content=req.message)]` | 追加到历史（add_messages reducer） |
| `student_id` / `tenant_id` | JWT | 多租户隔离 |
| `session_id` | 请求体 | 会话标识 |
| `course_id` | 请求体（可选） | 限定检索课程 |
| `query_type` | `"PRECISE"` 占位 | classify_query_node 会覆盖 |
| `enable_web_search` | 请求体 | 联网开关 |
| `web_search_results` | `[]` | 每轮重置，防污染 |

---

#### 接口 2：`POST /api/v1/qa/chat/stream`

**功能**：SSE 流式问答，与 `/chat` 入参相同，响应改为 Server-Sent Events 推送。

**SSE 事件类型**：

| type | 触发时机 | 内容 |
|------|---------|------|
| `progress` | 节点开始 | `{ stage: "召回相关文档..." }` |
| `token` | LLM 流式输出 | `{ content: "单字/词" }` |
| `meta` | 流结束 | `{ answer_mode, confidence, sources }` |
| `done` | 全部完成 | `{}` |
| `error` | 异常 | `{ message: "..." }` |

**流式监听节点**：

- 进度推送：`classify_query` / `hyde_generate` / `multi_query_rewrite` / `retrieve` / `web_search` / `generate_general`
- Token 推送：`generate_rag` / `generate_direct` / `generate_general`

**实现要点**：使用 `graph.astream_events(..., version="v2")` 监听 LangGraph 事件流。

---

#### 接口 3：`GET /api/v1/qa/sessions/{session_id}/history`

**功能**：获取会话历史消息与摘要。

**数据来源（双轨）**：

| 数据 | 来源 | 说明 |
|------|------|------|
| `summary` | PostgreSQL `qa_sessions` 表 | 长对话压缩后的学习摘要 |
| `messages` | MemorySaver checkpoint | 完整多轮 Human/AI 消息 |
| `total_turns` | 统计 messages 中 user 条数 | 对话轮数 |

**权限**：SQL 带 `student_id` 条件，只能查自己的会话。

---

## 五、LangGraph Agent 流水线

### 5.1 状态图结构（`graph.py`）

```
START
  → classify_query
      ├─ GENERAL      → generate_general ──→ save_memory → END
      ├─ GENERAL_WEB  → web_search ──→ generate_general ──→ save_memory → END
      ├─ PRECISE      → retrieve ──┐
      ├─ VAGUE        → hyde_generate → retrieve ──┤
      └─ BROAD        → multi_query_rewrite → retrieve ──┘
                              │
                    ┌─────────┴──────────┐
                    │  置信度条件路由      │
                    ├─ high       → generate_rag ──→ save_memory → END
                    ├─ low_web    → web_search ──→ generate_direct ──→ enqueue_pending → save_memory → END
                    └─ low_direct → generate_direct ──→ enqueue_pending → save_memory → END
```

**三条条件边**：

| 路由函数 | 触发节点 | 分支 |
|---------|---------|------|
| `_route_by_query_type` | classify_query | GENERAL / GENERAL_WEB / PRECISE / VAGUE / BROAD |
| `_route_by_confidence` | retrieve | high(≥0.75) / low_web / low_direct |
| `_route_after_web_search` | web_search | generate_general / generate_direct |

**设计特点**：

- 绑定 `MemorySaver` checkpointer，支持多轮对话记忆
- 条件路由，不同 Query 类型走不同检索策略
- 低置信度问题自动入队 `knowledge_pending_queue` 供教师补充

---

### 5.2 十个节点详解（`nodes.py`）

#### 节点 ① `classify_query_node`

**Query 分类四层策略**：

```
Layer 0a：规则 → GENERAL（你好/谢谢/今天几号…）
Layer 0b：课程关键词 → 专业（跳过 MiniLM，直接判 RAG 策略）
Layer 1 ：MiniLM 二分类 → general / specialized
Layer 2 ：LLM 精判 RAG 策略 → PRECISE / VAGUE / BROAD
```

**附加职责**：

- 联网指令识别（"可以联网搜索" → 自动 `enable_web_search=True`）
- 从 DB 加载 `qa_sessions.summary` 作为历史摘要

**返回 `query_type`**：`GENERAL` / `PRECISE` / `VAGUE` / `BROAD`

---

#### 节点 ② `hyde_generate_node`（VAGUE 分支）

- 针对模糊 Query，LLM 生成 150–300 字假设文档
- 用假设文档向量代替原始 Query 检索（HyDE 技术）
- `temperature=0.3`

---

#### 节点 ③ `multi_query_rewrite_node`（BROAD 分支）

- 将宽泛/极短 Query 改写为 3–5 个子 Query
- 参考上一轮 AI 回答推断"没懂"的上下文
- 下一节点并行检索后合并去重

---

#### 节点 ④ `retrieve_node`

**三条检索路径**：

| query_type | 检索文本 | recall_top_k |
|-----------|---------|-------------|
| PRECISE | original_query | 8 |
| VAGUE | hyde_document | 10 |
| BROAD | rewritten_queries（并行） | 每路 4 |

**Pipeline**：BGE-M3 混合召回 → BGE-Reranker 精排 → Top-3

**置信度判定**：`confidence = ranked_chunks[0].score`，`is_high_confidence = confidence >= 0.75`

**实现**：同步 `retrieve()` 通过 `run_in_executor` 放入线程池。

---

#### 节点 ⑤ `generate_rag_node`（高置信度）

- 将 Top-3 chunk 拼成 context，LLM 严格基于知识库回答
- 注入 SystemMessage（含当前时间 + 历史摘要）
- 滑动窗口保留最近 10 轮对话
- 回答末尾附加 📚 参考来源
- `answer_mode = "rag"`

---

#### 节点 ⑥ `web_search_node`

- 调用 Web Search MCP Server（DuckDuckGo / Tavily）
- MCP 不可用时静默降级，返回空列表
- 被 GENERAL_WEB 和低置信度两条路径共用

---

#### 节点 ⑦ `generate_direct_node`（低置信度兜底）

- 知识库命中率不足时，LLM 通用知识回答
- 有 Web 结果 → `web_augmented`；无 → `llm_direct` + ⚠️ 提示
- 下游经过 `enqueue_pending_node` 写入待补充队列

---

#### 节点 ⑧ `generate_general_node`（GENERAL 直答）

- 跳过 RAG，直接 LLM 回答闲聊/时间/打招呼
- 联网模式下注入 Web 搜索结果提供时效信息
- `answer_mode = "general"` 或 `"web_augmented"`

---

#### 节点 ⑨ `enqueue_pending_node`（副作用）

- 低置信度问题写入 `knowledge_pending_queue`
- `ON CONFLICT DO NOTHING` 幂等
- 失败静默，不影响已生成的回答

---

#### 节点 ⑩ `save_memory_node`（副作用）

- 对话超过 10 轮时触发摘要压缩（`compress_to_summary`）
- UPSERT 到 `qa_sessions` 表（summary + summary_version）
- MemorySaver checkpoint 自动保存 messages 历史

---

## 六、数据模型

### 6.1 数据库表

#### `qa_sessions`（会话摘要）

```sql
CREATE TABLE qa_sessions (
    id              UUID PRIMARY KEY,
    tenant_id       VARCHAR(64) NOT NULL,
    student_id      UUID REFERENCES users(id),
    thread_id       VARCHAR(128) NOT NULL UNIQUE,  -- student_{uid}_session_{sid}
    summary         TEXT,                           -- 压缩后的学习摘要
    summary_version INT NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ
);
```

#### `knowledge_pending_queue`（低置信度待补充）

```sql
CREATE TABLE knowledge_pending_queue (
    id          UUID PRIMARY KEY,
    tenant_id   VARCHAR(64) NOT NULL,
    question    TEXT NOT NULL,
    student_id  UUID REFERENCES users(id),
    confidence  FLOAT NOT NULL,
    status      VARCHAR(16)  -- pending | resolved | dismissed
);
```

### 6.2 LangGraph 状态 `QAState`（`state.py`）

| 阶段 | 字段 |
|------|------|
| 消息历史 | `messages`（Annotated + add_messages） |
| 请求上下文 | `student_id`, `tenant_id`, `session_id`, `course_id` |
| Query 处理 | `original_query`, `query_type`, `rewritten_queries`, `hyde_document` |
| 检索结果 | `ranked_chunks`, `confidence`, `is_high_confidence`, `web_search_results` |
| 生成结果 | `answer`, `sources`, `answer_mode`, `existing_summary`, `should_summarize` |
| 控制标记 | `enable_web_search`, `fallback_used`, `structured_output` |

### 6.3 多轮记忆机制

```
thread_id = "student_{user_id}_session_{session_id}"
    │
    ├─ MemorySaver（进程内）  → messages 完整历史（graph.aget_state 读取）
    └─ qa_sessions（PostgreSQL）→ summary 压缩摘要（长对话 >10 轮触发）
```

---

## 七、服务启动流程

`qa.py` 本身**不能独立运行**，需通过后端主进程启动。

### 7.1 前置依赖

#### （1）环境

```bash
conda activate edu_agent    # Python 3.11
```

#### （2）环境变量（`.env.local`）

```ini
DB_USER=...
DB_PASSWORD=...
DEEPSEEK_API_KEY=sk-...
JWT_SECRET_KEY=...
MILVUS_HOST=localhost
MILVUS_PORT=19531
# TAVILY_API_KEY=...          # 可选，留空则用 DuckDuckGo
```

#### （3）基础设施（Docker）

```bash
docker-compose --env-file .env.local up -d postgres redis minio etcd milvus
```

| 服务 | 宿主机端口 | QA 用途 |
|------|-----------|---------|
| PostgreSQL | 5433 | qa_sessions / knowledge_pending_queue |
| Milvus | 19531 | 向量检索 |
| Redis | 6380 | 共享基础设施 |

#### （4）知识库初始化（QA 必须）

```bash
python scripts/build_knowledge_base.py   # 文档切片 → BGE-M3 嵌入 → Milvus 入库
python scripts/seed_data.py              # 测试用户 student01
```

> 无知识库数据时，所有问题都会走低置信度 `llm_direct` 兜底路径。

---

### 7.2 启动后端服务

```powershell
cd e:\itcast_work\code\EduAgent
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

### 7.3 启动链路（`backend/main.py`）

```
uvicorn 加载 backend.main:app
    │
    ▼
lifespan 启动钩子
    ├─ configure_logging()
    ├─ run_migrations()
    ├─ 并行预热本地模型
    │     ├─ BGE-Reranker（精排，retrieve 依赖）
    │     ├─ BGE-M3（嵌入，retrieve 依赖）
    │     └─ MiniLM（Query 分类，classify_query 依赖）
    └─ MCP Server lifespan（Web Search）
    │
    ▼
FastAPI 挂载路由
    app.include_router(api_router, prefix="/api/v1")
        └─ api_router.include_router(qa.router, prefix="/qa")
            → 最终路径：/api/v1/qa/*
    │
    ▼
Uvicorn 监听 0.0.0.0:8000
```

---

### 7.4 验证服务

| 检查项 | 地址 / 命令 |
|--------|------------|
| 健康检查 | `GET http://127.0.0.1:8000/health` |
| Swagger 文档 | `http://127.0.0.1:8000/docs` → 标签「智能问答」 |
| Agent 冒烟 | `python scripts/manual_tests/test_all_agents_health.py` |
| 端到端测试 | `python backend/api/v1/verify_qa_e2e.py` |

> 完整的功能点测试说明见 **第十节**。

---

### 7.5 典型调用流程

```
1. POST /api/v1/auth/login
   → 获取 access_token

2. POST /api/v1/qa/chat
   Header: Authorization: Bearer <token>
   Body: { "session_id": "sess-001", "message": "什么是多态？", "enable_web_search": false }
   → { answer, answer_mode, confidence, sources }

3. POST /api/v1/qa/chat/stream   （流式，同样入参）
   → SSE: progress → token×N → meta → done

4. GET /api/v1/qa/sessions/sess-001/history
   → { messages, summary, total_turns }
```

---

## 八、与其他模块的联动

| 模块 | 联动方式 |
|------|---------|
| **Orchestrator** | 意图识别为 `qa` 时直接调用 `build_qa_graph()`；统一聊天入口 `/chat` 也可路由到此 Agent |
| **unified_chat** | 默认 Agent，大部分学习问题走 QA 路径 |
| **Web Search MCP** | `web_search_node` 通过 MCP Client 调用 `/mcp/web-search` |
| **Knowledge Base MCP** | 知识库检索走进程内 `retrieve()`，MCP 为独立扩展入口 |
| **retry.py** | Orchestrator 调用失败时走 QA 降级文案 |
| **Frontend** | `QAChatView.vue` + `frontend/src/api/qa.ts` |

---

## 九、容错与工程细节

### 9.1 异步设计

- MiniLM 分类 / BGE-M3 推理 / Milvus IO：`run_in_executor` 线程池
- BROAD 多 Query 检索：`asyncio.gather` 并行
- 流式输出：`astream_events` 事件驱动，不阻塞其他请求

### 9.2 置信度阈值

```python
is_high_confidence = confidence >= 0.75
```

- ≥ 0.75 → RAG 高质量回答
- < 0.75 → LLM 直答 / 联网补充 + 问题入队

### 9.3 LLM 调用规范

- 所有模型通过 `LLMFactory` 获取
- `qa` 业务路由到 `deepseek-chat`
- 生成节点使用 `streaming=True`（支持 SSE token 推送）
- 分类/策略判定使用 `temperature=0`

### 9.4 常见问题排查

| 现象 | 排查方向 |
|------|---------|
| 始终 `llm_direct` | 知识库无数据或未 build；Milvus 未启动 |
| `confidence` 始终 0 | Milvus Collection 为空或 tenant_id 不匹配 |
| 流式无 token | 检查是否走了非 generate 节点（如纯 GENERAL 也可能有 token） |
| 多轮记忆丢失 | 进程重启后 MemorySaver 清空（本地阶段预期行为） |
| 联网搜索无效 | 检查 MCP Server 是否挂载；`enable_web_search` 是否为 true |
| MiniLM 预热失败 | 检查 `models/classifier/finetune` 路径；不影响规则层分类 |
| 500 AGENT_ERROR | 查日志 `chat.invoke_error` / `chat_stream.error` |

---

## 十、功能点测试

> **运行前提**：除「离线测试」外，其余测试均需后端已启动，且 Milvus 中有知识库数据。  
> 涉及 LLM 的测试还需有效的 `DEEPSEEK_API_KEY`。

### 10.0 测试环境准备清单

```powershell
conda activate edu_agent
cd e:\itcast_work\code\EduAgent

# ① PostgreSQL
docker-compose --env-file .env.local up -d postgres

# ② Milvus + 知识库向量（若未初始化）
docker-compose --env-file .env.local up -d milvus etcd minio
python scripts/build_knowledge_base.py   # 首次需导入课程知识

# ③ 测试用户
python scripts/seed_data.py

# ④ 启动后端
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# ⑤ 健康检查
curl http://127.0.0.1:8000/health
python scripts/manual_tests/test_all_agents_health.py   # QA Agent 应 ✅
```

| 检查项 | 通过标准 |
|--------|---------|
| Milvus 连通 | `retrieve.done` 日志有 confidence > 0 |
| 知识库有数据 | 问「商品聚合项目」能返回 `answer_mode=rag` |
| BGE-M3 模型 | 首次检索可能较慢，需等待模型加载 |
| API Key | 非流式 `/chat` 能在 60s 内返回 |

固定测试会话 ID 建议：`qa-test-20260819`（便于查历史）。

---

### 10.1 测试分层概览

```
┌─────────────────────────────────────────────────────────┐
│  L4 端到端 E2E     verify_qa_e2e.py / orch_08_handle_qa │  登录→问答→流式→历史
├─────────────────────────────────────────────────────────┤
│  L3 API 接口测试    Swagger / curl / httpx / 健康冒烟    │  三个 HTTP 接口
├─────────────────────────────────────────────────────────┤
│  L2 节点级测试      nodes.py 自测块                      │  单节点 + DB 写入
├─────────────────────────────────────────────────────────┤
│  L1 离线单元测试    graph / state / prompts / 规则分类   │  不启服务、不调 LLM
└─────────────────────────────────────────────────────────┘
```

| 层级 | 脚本 / 方式 | 依赖 | 耗时 |
|------|------------|------|------|
| L1 离线 | `graph.py` / `prompts.py` / nodes 规则函数 | 无 | 秒级 |
| L2 节点 | `nodes.py` 底部自测 | DB（save_memory / enqueue） | 秒级 |
| L3 API | Swagger / curl / test_all_agents_health | 后端 + JWT | 秒级 |
| L4 E2E | `verify_qa_e2e.py` / `orch_08_handle_qa.py` | 后端 + Milvus + LLM | 10–60s |

---

### 10.2 L1 离线单元测试

#### （1）LangGraph 图编译 — `graph.py`

```bash
python -m backend.agents.qa.graph
```

**预期输出**：

```
图编译成功
节点列表： ['classify_query', 'hyde_generate', 'multi_query_rewrite', ...]
```

#### （2）规则分类函数 — `nodes.py`

在 Python 交互环境中快速验证（无需启动服务）：

```python
from backend.agents.qa.nodes import (
    _rule_classify_general,
    _rule_classify_specialized,
    _fast_rag_strategy,
    _extract_query_and_web_flag,
)

assert _rule_classify_general("你好") == True
assert _rule_classify_specialized("课程项目怎么样") == True
assert _fast_rag_strategy("全面的帮我概括下") == "BROAD"
assert _extract_query_and_web_flag("AI是什么，可以联网搜索")[1] == True
print("规则分类测试通过")
```

#### （3）Prompt 完整性 — `prompts.py`

确认 7 组 Prompt 常量均已定义：`SYSTEM_PROMPT`、`RAG_STRATEGY_PROMPT`、`HYDE_PROMPT`、`MULTI_QUERY_REWRITE_PROMPT`、`RAG_ANSWER_PROMPT`、`DIRECT_ANSWER_PROMPT`、`GENERAL_ANSWER_PROMPT`。

---

### 10.3 L2 节点级测试

`nodes.py` 底部 `if __name__ == '__main__'` 块提供了各节点的独立测试入口（取消注释对应代码即可）：

| 测试目标 | 取消注释行 | 依赖 |
|---------|-----------|------|
| `classify_query_node` | classify 相关 | DB（读 summary） |
| `hyde_generate_node` | hyde 相关 | LLM |
| `multi_query_rewrite_node` | rewrite 相关 | LLM |
| `retrieve_node` | retrieve 相关 | Milvus + BGE-M3 |
| `generate_rag_node` | rag 相关 | LLM + retrieve 结果 |
| `web_search_node` | web_search 相关 | MCP Server |
| `generate_direct_node` | direct 相关 | LLM |
| `generate_general_node` | general 相关 | LLM |
| `enqueue_pending_node` | enqueue 相关 | DB + 有效 student_id |
| `save_memory_node` | save_memory 相关 | DB |

```bash
python -m backend.agents.qa.nodes
```

---

### 10.4 L3 API 接口测试

#### 10.4.1 健康冒烟

```bash
python scripts/manual_tests/test_all_agents_health.py
```

**预期**：`QA Agent: ✅`（测试 `GET /qa/stream` 的 SSE 流是否正常结束）

#### 10.4.2 功能点测试矩阵

| 功能点 | 方法 | 路径 | 测试输入 | 预期结果 |
|--------|------|------|---------|---------|
| 非流式问答 | POST | `/api/v1/qa/chat` | `{ session_id, message }` + Token | `200`，含 `answer` / `answer_mode` |
| GENERAL 路径 | POST | `/api/v1/qa/chat` | `"你好"` | `answer_mode=general` |
| RAG 路径 | POST | `/api/v1/qa/chat` | 知识库相关问题 | `answer_mode=rag`，`sources` 非空 |
| 低置信度 | POST | `/api/v1/qa/chat` | 知识库无关问题 | `answer_mode=llm_direct`，含 ⚠️ |
| 联网搜索 | POST | `/api/v1/qa/chat` | `enable_web_search=true` | 可能 `web_augmented` |
| 自动联网识别 | POST | `/api/v1/qa/chat` | `"AI是什么，可以联网搜索"` | 自动启用联网 |
| 流式问答 | POST | `/api/v1/qa/chat/stream` | 同上 | SSE：`progress` → `token` → `meta` → `done` |
| 空消息 | POST | `/api/v1/qa/chat` | `message=""` | `422` 校验失败 |
| 未鉴权 | POST | `/api/v1/qa/chat` | 不带 Token | `401` |
| 会话历史 | GET | `/api/v1/qa/sessions/{id}/history` | 有效 session_id | `200`，`messages` + `total_turns` |
| 多轮记忆 | POST ×2 | `/api/v1/qa/chat` | 同一 session_id 连续提问 | 第二次回答能引用上下文 |

#### 10.4.3 curl 示例

**非流式问答**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/qa/chat \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"test-001\",\"message\":\"什么是多态？\"}"
```

**流式问答**：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/qa/chat/stream \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d "{\"session_id\":\"test-001\",\"message\":\"介绍一下Spring Boot\"}"
```

**会话历史**：

```bash
curl http://127.0.0.1:8000/api/v1/qa/sessions/test-001/history \
  -H "Authorization: Bearer <token>"
```

#### 10.4.4 Swagger 手动测试

1. 打开 `http://127.0.0.1:8000/docs`
2. **认证 → POST /api/v1/auth/login** 获取 Token
3. **Authorize** 填入 Bearer Token
4. 在 **智能问答** 标签下测试 `/chat`、`/chat/stream`、`/history`

---

### 10.5 L4 端到端测试

#### 脚本 A：`backend/api/v1/verify_qa_e2e.py`（推荐）

内置 5 组测试场景（取消注释即可启用）：

| 场景 | 测试 message | 预期 answer_mode |
|------|-------------|-----------------|
| GENERAL | `"你好，介绍一下你自己"` | `general` |
| PRECISE RAG | `"介绍下商品聚合的项目？"` | `rag` + sources 非空 |
| 低置信度 | `"如何制作披萨？"` | `llm_direct` + ⚠️ |
| 流式接口 | 任意技术问题 | SSE 完整事件流 |
| 历史记录 | 同上 session_id | `total_turns > 0` |

```bash
python backend/api/v1/verify_qa_e2e.py
```

#### 脚本 B：`scripts/manual_tests/orch_08_handle_qa.py`

通过 Orchestrator 层调用 QA Agent（绕过 API 层）：

```bash
python scripts/manual_tests/orch_08_handle_qa.py
```

**预期**：

```
success       : True
agent_type    : qa
content       : （HashMap 与 Hashtable 区别的回答…）
✅ handle 单 Agent + 异常兜底测试全部通过
```

---

### 10.6 Agent 流水线各节点测试对照

| 节点 | 测试方式 | 是否需 LLM | 是否需 Milvus | 验证要点 |
|------|---------|-----------|--------------|---------|
| `classify_query` | L1 规则 / L2 单测 / E2E | 部分 | 否 | query_type 正确 |
| `hyde_generate` | L2 / E2E(VAGUE) | **是** | 否 | hyde_document 非空 |
| `multi_query_rewrite` | L2 / E2E(BROAD) | **是** | 否 | rewritten_queries ≥ 1 |
| `retrieve` | L2 / E2E | 否 | **是** | ranked_chunks + confidence |
| `generate_rag` | E2E | **是** | 是 | answer_mode=rag |
| `web_search` | L2 / E2E | 否 | 否 | web_search_results 列表 |
| `generate_direct` | E2E | **是** | 否 | llm_direct / web_augmented |
| `generate_general` | E2E | **是** | 否 | answer_mode=general |
| `enqueue_pending` | L2 / E2E(低置信) | 否 | 否 | DB 有新 pending 记录 |
| `save_memory` | L2 / E2E(>10轮) | 部分 | 否 | qa_sessions 有 summary |

---

### 10.7 后端日志关键字（测试失败时排查）

| 日志关键字 | 含义 |
|-----------|------|
| `classify_query.general_by_rule` | 规则层判定为 GENERAL |
| `classify_query.specialized_by_minilm` | MiniLM 判定为专业问题 |
| `classify_query.rag_strategy` | RAG 策略：PRECISE/VAGUE/BROAD |
| `hyde_generate.done` | HyDE 假设文档生成完成 |
| `multi_query_rewrite.done` | Multi-Query 改写完成 |
| `retrieve.done` | 检索精排完成（看 confidence） |
| `generate_rag.done` | RAG 回答生成完成 |
| `generate_direct.done` | LLM 直答完成 |
| `generate_general.done` | GENERAL 回答完成 |
| `web_search.done` / `web_search.failed` | 联网搜索成功/失败 |
| `enqueue_pending.done` | 低置信问题已入队 |
| `save_memory.summary_compressed` | 摘要压缩触发 |
| `chat.invoke_error` | 非流式调用异常 |
| `chat_stream.error` | 流式调用异常 |

---

### 10.8 前端联调测试（可选）

```bash
cd frontend && npm run dev    # http://localhost:3000
```

| 页面 | 路径 | 测试操作 |
|------|------|---------|
| 智能问答 | `/qa` | 登录 → 输入问题 → 观察流式打字机效果 |
| 多轮对话 | 同页 | 连续提问，验证上下文连贯 |
| 来源展示 | 同页 | RAG 模式下查看 📚 参考来源 |

前端 API 封装见 `frontend/src/api/qa.ts`，对应 `/chat` 和 `/sessions/{id}/history` 两个接口（流式需前端自行对接 SSE）。

---

### 10.9 完整测试实操手册（手把手）

#### 场景 A：四条路径 Swagger 逐步手测

| 步骤 | 操作 | 预期 |
|------|------|------|
| 1 | `POST /auth/login`（student01） | 200，获取 token |
| 2 | Authorize → Bearer token | 锁图标变绿 |
| 3 | `POST /qa/chat`，message=`"你好"` | `answer_mode=general` |
| 4 | 同 session_id，message=`"介绍下商品聚合的项目？"` | `answer_mode=rag`，sources 非空 |
| 5 | message=`"如何制作披萨？"` | `answer_mode=llm_direct`，answer 含 ⚠️ |
| 6 | `POST /qa/chat/stream`，任意技术问题 | SSE：progress → token → meta → done |
| 7 | `GET /qa/sessions/{session_id}/history` | total_turns ≥ 3 |

**非流式请求样例**：

```json
POST /api/v1/qa/chat
Authorization: Bearer <token>
Content-Type: application/json

{
  "session_id": "qa-test-20260819",
  "message": "介绍下商品聚合的项目？",
  "enable_web_search": false
}
```

**RAG 成功响应样例（200，节选）**：

```json
{
  "answer": "商品聚合项目是一个基于微服务架构的电商中台系统……",
  "answer_mode": "rag",
  "confidence": 0.8234,
  "sources": [
    {"title": "商品聚合-项目介绍", "chunk_id": "kb-001", "score": 0.91}
  ],
  "session_id": "qa-test-20260819"
}
```

**GENERAL 路径响应样例**：

```json
{
  "answer": "你好！我是 EduAgent 智能学习助手……",
  "answer_mode": "general",
  "confidence": 1.0,
  "sources": [],
  "session_id": "qa-test-20260819"
}
```

**低置信度直答响应样例**（answer 正文开头含警告）：

```json
{
  "answer": "⚠️ 以下回答基于通用知识，未在课程资料中找到可靠依据……",
  "answer_mode": "llm_direct",
  "confidence": 0.12,
  "sources": [],
  "session_id": "qa-test-20260819"
}
```

**SSE 流式事件样例**（按顺序出现）：

```
data: {"type":"progress","stage":"classify_query"}
data: {"type":"progress","stage":"retrieve"}
data: {"type":"token","content":"商品"}
data: {"type":"token","content":"聚合"}
data: {"type":"meta","answer_mode":"rag","confidence":0.82,"sources":[...]}
data: {"type":"done"}
```

**会话历史响应样例**：

```json
{
  "session_id": "qa-test-20260819",
  "total_turns": 3,
  "messages": [
    {"role": "user", "content": "你好", "created_at": "2026-08-19T12:00:00"},
    {"role": "assistant", "content": "你好！我是……", "answer_mode": "general", "created_at": "..."}
  ]
}
```

---

#### 场景 B：Python httpx 可复制脚本

保存为 `tmp_test_qa.py`，在项目根目录执行：

```python
"""QA Agent 四路径快速测试 — python tmp_test_qa.py"""
import json
import httpx

BASE = "http://127.0.0.1:8000/api/v1"
SID  = "qa-test-20260819"

CASES = [
    ("GENERAL",    "你好，介绍一下你自己",           "general"),
    ("RAG",        "介绍下商品聚合的项目？",         "rag"),
    ("LLM_DIRECT", "如何制作披萨？",                 "llm_direct"),
]

def main():
    with httpx.Client(trust_env=False, timeout=90.0) as c:
        r = c.post(f"{BASE}/auth/login",
                   json={"username": "student01", "password": "Student@123456"})
        token = r.json()["access_token"]
        h = {"Authorization": f"Bearer {token}"}
        print("[OK] 登录成功\n")

        for label, msg, expect_mode in CASES:
            r = c.post(f"{BASE}/qa/chat", headers=h,
                       json={"session_id": SID, "message": msg})
            r.raise_for_status()
            data = r.json()
            mode = data["answer_mode"]
            ok = "✅" if mode == expect_mode else "⚠️"
            print(f"{ok} [{label}] mode={mode} conf={data['confidence']:.3f} "
                  f"sources={len(data.get('sources', []))}")
            print(f"    回答前80字: {data['answer'][:80]}...\n")

        # 流式测试
        print("[流式] 开始接收 SSE …")
        with c.stream("POST", f"{BASE}/qa/chat/stream", headers={**h, "Accept": "text/event-stream"},
                      json={"session_id": SID, "message": "Spring Boot 自动配置原理？"}) as resp:
            tokens = []
            for line in resp.iter_lines():
                if line.startswith("data:"):
                    ev = json.loads(line[5:])
                    if ev.get("type") == "token":
                        tokens.append(ev["content"])
                    elif ev.get("type") == "done":
                        break
            print(f"[OK] 流式收到 {len(tokens)} 个 token\n")

        r = c.get(f"{BASE}/qa/sessions/{SID}/history", headers=h)
        print(f"[OK] 历史 total_turns={r.json()['total_turns']}")

if __name__ == "__main__":
    main()
```

---

#### 场景 C：异常用例测试样例

| 用例 | 请求 | 预期 |
|------|------|------|
| 空消息 | `{"session_id":"x","message":""}` | 422 Validation Error |
| 未鉴权 | 不带 Authorization | 401 |
| 超长消息 | message > 2000 字符 | 422 或截断（视校验规则） |
| Milvus 不可用 | 正常 RAG 问题 | 可能降级 llm_direct，查 retrieve 日志 |

**空消息 curl**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/qa/chat \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d "{\"session_id\":\"test\",\"message\":\"\"}"
# 预期 422
```

---

#### 场景 D：验收 Checklist

```
□ L1  graph.py 编译 10 节点通过
□ L1  规则分类 assert 全部通过
□ L3  GENERAL 路径 answer_mode=general
□ L3  RAG 路径 sources 非空
□ L3  低置信度路径含 ⚠️ 前缀
□ L3  SSE 流式完整收到 done 事件
□ L3  历史接口 total_turns 与对话轮数一致
□ L4  verify_qa_e2e.py 五场景全部通过
□ 日志 无 chat.invoke_error / chat_stream.error
```

---

*文档生成时间：2026-08-19*
