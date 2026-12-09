# 简历审查模块（Resume）功能梳理与代码逻辑说明

> 文档位置：`backend/api/v1/resume_readme.md`  
> 核心入口：`backend/api/v1/resume.py`  
> Agent 实现：`backend/agents/resume/`

---

## 一、目录结构速查

```
backend/
├── api/
│   ├── router.py                 # 路由聚合
│   └── v1/
│       ├── resume.py             # ← 本文档对应的核心 API 文件
│       ├── resume_readme.md      # ← 本文档
│       └── resume_e2e.py         # resume API 端到端验证
├── agents/
│   └── resume/
│       ├── graph.py              # LangGraph 图定义
│       ├── nodes.py              # 8 个节点实现
│       ├── state.py              # State + Pydantic Schema
│       └── prompts.py            # Prompt 模板
├── core/
│   ├── llm_factory.py            # 大模型工厂
│   └── retry.py                  # 降级策略
├── dependencies.py               # JWT + DB Session
├── config.py                     # 配置中心
└── main.py                       # FastAPI 应用入口
```

---

## 二、模块总览

简历审查是 EduAgent 四大 Agent 之一，负责对学员上传的 **PDF 简历** 进行自动化评审：提取结构化信息 → 六维度打分 → 问题诊断 → 整体评价 → 结果持久化。

整体采用 **「API 层异步受理 + LangGraph 后台执行」** 架构：

```
客户端上传 PDF
    │
    ▼
resume.py（FastAPI 路由）
    │  立即返回 202 + review_id
    │  后台 asyncio.create_task 启动图
    ▼
build_resume_graph()（LangGraph 8 节点流水线）
    │
    ▼
PostgreSQL resume_reviews 表（status: processing → done / failed）
    │
    ▼
客户端轮询 GET /reviews/{review_id} 获取结果
```

---

## 三、相关文件与职责

| 文件路径 | 职责 |
|---------|------|
| `backend/api/v1/resume.py` | HTTP 接口层：上传、查询、列表、删除 |
| `backend/api/router.py` | 将 resume 路由挂载到 `/api/v1/resume` |
| `backend/agents/resume/graph.py` | 构建 LangGraph 状态图（8 节点线性流水线） |
| `backend/agents/resume/nodes.py` | 8 个节点函数的具体实现 |
| `backend/agents/resume/state.py` | Pydantic Schema + `ResumeState` 状态定义 |
| `backend/agents/resume/prompts.py` | 各 LLM 节点的 Prompt 模板 |
| `backend/core/llm_factory.py` | 统一获取 DeepSeek 模型（`resume` → `deepseek-chat`） |
| `backend/core/retry.py` | 全局降级策略（resume 服务不可用时的兜底文案） |
| `backend/dependencies.py` | JWT 鉴权 + 异步数据库会话 |
| `backend/config.py` | 从 `.env.local` 读取 DB / API Key 等配置 |
| `scripts/init_db.sql` | `resume_reviews` 表 DDL |
| `backend/api/v1/resume_e2e.py` | resume API 端到端脚本（登录 → 上传 → 轮询） |
| `scripts/manual_tests/test_resume_api_only.py` | 仅测 resume.py HTTP 契约（mock 图，不调 LLM） |

---

## 四、`resume.py` 功能模块拆解

### 4.1 模块级基础设施

#### （1）线程本地图实例 `_get_graph()`

```python
_graph_local = threading.local()

def _get_graph():
    if not hasattr(_graph_local, "graph"):
        _graph_local.graph = build_resume_graph()
    return _graph_local.graph
```

- **目的**：每个线程持有独立的 LangGraph 编译实例，避免多线程/多 worker 并发竞争。
- **触发时机**：`upload_resume` 收到文件后，在创建后台任务前调用。

#### （2）后台任务 GC 保护

```python
_background_tasks: set[asyncio.Task] = set()
```

- `asyncio.create_task(...)` 创建的 Task 若无强引用，可能被 GC 提前回收。
- 任务启动时 `add` 进集合，完成回调 `_on_task_done` 中 `discard` 移除。

#### （3）超时阈值

```python
RESUME_REVIEW_TIMEOUT_SECONDS = 15 * 60  # 15 分钟
```

- 用于 `get_review` 查询时的 **processing 超时兜底**，防止后台任务异常中断后记录永久卡在 `processing`。

#### （4）失败标记辅助函数 `_mark_review_failed()`

- 幂等更新：仅当 `status = 'processing'` 时才改为 `failed`。
- 写入 `error_msg`（截断至 1000 字符）。
- 调用场景：后台任务异常/取消、查询超时兜底。

---

### 4.2 四个 HTTP 接口

#### 接口 1：`POST /api/v1/resume/upload`（202 Accepted）

**功能**：上传 PDF，触发异步审查，立即返回 `review_id`。

**鉴权**：`Depends(get_current_user)` → 需要 `Authorization: Bearer <JWT>`

**处理流程**：

```
1. 校验文件格式（仅 .pdf）
2. 读取文件字节（await file.read()，不阻塞事件循环）
3. 校验大小（≤ 20MB）和非空
4. 写入系统临时目录：{review_id}_upload.pdf
5. INSERT resume_reviews（status = 'processing'）
6. 组装 initial_state（LangGraph 初始状态）
7. asyncio.create_task(graph.ainvoke(initial_state))  ← 后台执行
8. 注册 done_callback（清理临时文件 + 失败标记）
9. 立即返回 { review_id, status: "processing", message }
```

**initial_state 关键字段**：

| 字段 | 来源 | 说明 |
|------|------|------|
| `student_id` | JWT `user_id` | 学员 UUID |
| `tenant_id` | JWT `tenant_id` | 租户 ID |
| `review_id` | 新生成 UUID | 审查记录主键 |
| `pdf_local_path` | 临时文件路径 | 图节点直接读取 |
| `pdf_minio_path` | 预留字段 | 当前本地模式为空 |

**后台任务回调 `_on_task_done`**：

| 情况 | 行为 |
|------|------|
| 任务正常完成 | 移除 GC 引用；删除临时 PDF |
| 任务被取消（服务重启） | 标记 `failed`，提示重新上传 |
| 任务抛异常 | 记录 error 日志；标记 `failed` |

---

#### 接口 2：`GET /api/v1/resume/reviews/{review_id}`

**功能**：查询单条审查的状态与结果。

**权限**：SQL 带 `student_id` 条件，只能查自己的记录。

**状态分支**：

| status | 返回内容 |
|--------|---------|
| `processing` | 若超过 15 分钟 → 自动标记 failed 并返回错误；否则返回 `{ status: "processing" }` |
| `failed` | 返回 `{ status, error_msg }` |
| `done` | 返回完整报告：`weighted_score`、`dimension_scores`、`issues`、`summary` |
| 不存在 | HTTP 404 |

**JSONB 反序列化**：asyncpg 已将 JSONB 列自动转为 Python dict/list，`_to_dict()` 仅做兼容兜底。

---

#### 接口 3：`GET /api/v1/resume/reviews`

**功能**：列出当前用户最近 50 条审查记录（摘要）。

**返回字段**：`review_id`、`status`、`created_at`、`weighted_score`（从 `scores` JSONB 提取）

**排序**：`created_at DESC`

---

#### 接口 4：`DELETE /api/v1/resume/reviews/{review_id}`（204）

**功能**：删除自己的审查记录。

**逻辑**：`DELETE ... WHERE id = :review_id AND student_id = :student_id`  
- `rowcount == 0` → HTTP 404

---

## 五、LangGraph Agent 流水线

### 5.1 状态图结构（`graph.py`）

```
START
  → upload_to_minio
  → download_pdf
  → extract_text
  → extract_structured
  → run_six_dimensions      ← 六维度并行（性能关键路径）
  → diagnose_issues
  → generate_summary
  → save_results
  → END
```

**设计特点**：

- 无分支、无 interrupt、无 checkpointer（一次性任务，不需要断点恢复）
- 线性 DAG，便于理解和调试

### 5.2 八个节点详解（`nodes.py`）

#### 节点 ① `upload_to_minio_node`

- **当前行为**：空跑跳过（本地模式，文件已在 `pdf_local_path`）
- **预留扩展**：未来可对接 MinIO 对象存储上传

#### 节点 ② `download_pdf_node`

- **当前行为**：空跑跳过（文件已在本地上传阶段写入临时目录）
- **预留扩展**：未来可从 MinIO 下载到本地再解析

#### 节点 ③ `extract_text_node`

- **技术**：PyMuPDF（`fitz`）同步解析，通过 `run_in_executor` 放入线程池，避免阻塞 asyncio 事件循环
- **双栏检测**：按页面宽度中点分左右栏，分别按 y 坐标排序后拼接
- **输出**：`raw_text`（页间以 `---PAGE BREAK---` 分隔）、`page_count`
- **告警**：文本 < 200 字符时 warning（疑似扫描件/图片 PDF）

#### 节点 ④ `extract_structured_node`

- **模型**：`get_llm("resume", temperature=0)` + JSON mode
- **输入截断**：原文超 4000 字符时截断
- **解析流程**：
  1. LLM 返回 JSON 字符串
  2. 清理 markdown 代码块（` ```json ... ``` `）
  3. `json.loads` → `ResumeStructured(**raw_dict).model_dump()` 校验
- **重试**：最多 2 次，间隔 1 秒
- **降级**：失败时返回 `{ name: "未能提取" }` 空结构

#### 节点 ⑤ `run_six_dimensions_node`（核心）

**六维度定义**（权重之和 = 1.0）：

| key | 维度 | 权重 | 评分侧重 |
|-----|------|------|---------|
| `project_depth` | 项目深度 | 0.30 | 量化数据、技术选型、个人贡献、难点 |
| `tech_match` | 技术匹配度 | 0.25 | 技术栈与岗位匹配、技能层次 |
| `expression` | 表达规范性 | 0.15 | 动词开头、STAR 结构、无错别字 |
| `structure` | 简历结构 | 0.15 | 模块完整、排版逻辑、信息密度 |
| `quantification` | 量化程度 | 0.10 | 性能指标、用户量、优化幅度 |
| `authenticity` | 真实可信度 | 0.05 | 表述夸大、深度与年限匹配 |

- **并行**：`asyncio.gather(*tasks)` 同时评审 6 个维度
- **模型**：`get_structured_llm("resume", DimensionScore)` 结构化输出
- **加权分**：`Σ(score × weight)`
- **降级**：单维度失败 → 默认 50 分 + "建议人工复核"

#### 节点 ⑥ `diagnose_issues_node`

- **Step 1**：汇总六维度 `issues` 为原始问题列表
- **Step 2**：Think 前置推理（`DIAGNOSE_THINK_PROMPT`，可失败跳过）
- **Step 3**：`get_structured_llm("resume", IssueList)` 生成结构化问题清单
- **排序**：按 `high → medium → low` 优先级
- **降级**：LLM 失败时，用维度 issues 构造 medium 级别问题

#### 节点 ⑦ `generate_summary_node`

- **输入**：结构化摘要 + 六维度分数 + 高优先级问题 + 加权分
- **模型**：`get_structured_llm("resume", ResumeSummary)`
- **输出**：`highlights`、`core_improvements`、`overall_comment`、`fit_assessment`
- **重试**：最多 2 次
- **降级**：返回基于分数的默认评价

#### 节点 ⑧ `save_results_node`

- **UPDATE** `resume_reviews`：
  - `structured_data` ← 结构化简历
  - `scores` ← `{ dimension_scores, weighted_score }`
  - `issues` ← 问题列表
  - `summary` ← 整体评价
  - `status` ← `'done'`
- **清理**：删除本地临时 PDF
- **返回**：`structured_output` 完整结果字典

---

## 六、数据模型

### 6.1 数据库表 `resume_reviews`

```sql
CREATE TABLE resume_reviews (
    id              UUID PRIMARY KEY,
    tenant_id       VARCHAR(64) NOT NULL,
    student_id      UUID REFERENCES users(id),
    pdf_minio_path  VARCHAR(512) NOT NULL,
    structured_data JSONB,          -- 结构化简历
    scores          JSONB,          -- { dimension_scores, weighted_score }
    issues          JSONB,          -- 问题诊断列表
    summary         JSONB,          -- 整体评价
    status          VARCHAR(16),    -- pending | processing | done | failed
    error_msg       TEXT,
    created_at      TIMESTAMPTZ,
    updated_at      TIMESTAMPTZ
);
```

**状态流转**：

```
upload 接口 INSERT → processing
    ├─ 图执行成功 → save_results UPDATE → done
    ├─ 图执行异常 → _mark_review_failed → failed
    └─ 查询超时兜底 → _mark_review_failed → failed
```

### 6.2 LangGraph 状态 `ResumeState`（`state.py`）

按数据流阶段分组：

| 阶段 | 字段 |
|------|------|
| 请求上下文 | `student_id`, `tenant_id`, `review_id`, `pdf_local_path` |
| 解析结果 | `raw_text`, `page_count` |
| 结构化 | `structured` |
| 评分 | `dimension_scores`, `weighted_score` |
| 诊断 | `issues` |
| 评价 | `summary` |
| 降级 | `fallback_used`, `structured_output` |

### 6.3 Pydantic Schema

| Schema | 用途 |
|--------|------|
| `ResumeStructured` | 结构化提取目标（姓名、教育、项目、技能等） |
| `DimensionScore` | 单维度评分结果 |
| `IssueItem` / `IssueList` | 问题诊断（List 需包装为对象供 structured output 使用） |
| `ResumeSummary` | 整体评价 |

---

## 七、服务启动流程

`resume.py` 本身**不能独立运行**，它是 FastAPI 路由模块，需通过后端主进程启动。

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
```

#### （3）基础设施（Docker）

```bash
docker-compose --env-file .env.local up -d postgres redis minio etcd milvus
```

当前项目 PostgreSQL 宿主机端口：**5433**

#### （4）首次初始化（可选）

```bash
python scripts/init_minio.py
python scripts/init_milvus.py
python scripts/seed_data.py      # 写入测试用户 student01
```

---

### 7.2 启动后端服务

在项目根目录 `EduAgent/` 下执行：

```powershell
# Windows（使用 conda 环境 Python）
cd e:\itcast\EduAgent
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

或通用命令：

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

### 7.3 启动链路（`backend/main.py`）

```
uvicorn 加载 backend.main:app
    │
    ▼
lifespan 启动钩子
    ├─ configure_logging()           初始化结构化日志
    ├─ run_migrations()              幂等 DB 迁移（含 resume_reviews 索引）
    ├─ 并行预热本地模型               BGE-Reranker / BGE-M3 / MiniLM（resume 不依赖，但共享进程）
    └─ MCP Server lifespan 启动
    │
    ▼
FastAPI 挂载路由
    app.include_router(api_router, prefix="/api/v1")
        └─ api_router.include_router(resume.router, prefix="/resume")
            → 最终路径：/api/v1/resume/*
    │
    ▼
Uvicorn 监听 0.0.0.0:8000
    "Application startup complete."
```

---

### 7.4 验证服务

| 检查项 | 地址 / 命令 |
|--------|------------|
| 健康检查 | `GET http://127.0.0.1:8000/health` |
| Swagger 文档 | `http://127.0.0.1:8000/docs` → 标签「简历审查」 |
| API 契约测试 | `python scripts/manual_tests/test_resume_api_only.py`（无需启后端） |
| 端到端测试 | `python backend/api/v1/resume_e2e.py`（需启后端 + 修改 PDF 路径） |

> 完整的功能点测试说明见 **第十节**。

---

### 7.5 典型调用流程

```
1. POST /api/v1/auth/login
   Body: { "username": "student01", "password": "Student@123456" }
   → 获取 access_token

2. POST /api/v1/resume/upload
   Header: Authorization: Bearer <token>
   Body: multipart/form-data, file=<resume.pdf>
   → 202 { review_id, status: "processing" }

3. GET /api/v1/resume/reviews/{review_id}  （轮询，间隔 3s，预计 30-60s）
   → status: "done" 时返回完整报告

4. GET /api/v1/resume/reviews
   → 历史记录列表
```

---

## 八、与其他模块的联动

| 模块 | 联动方式 |
|------|---------|
| **Orchestrator** | 意图识别为 `resume` 时，引导用户跳转 `/resume` 页面上传（不直接在聊天中执行） |
| **Interview Agent** | 创建面试时可传 `resume_review_id`，从 `resume_reviews.structured_data` 读取 `projects` / `skills_list` 做项目深挖 |
| **retry.py** | Orchestrator 调用 resume 图失败时，走 `_resume_fallback()` 返回友好提示 |

---

## 九、容错与工程细节

### 9.1 异步设计

- 文件读取：`await file.read()`（非阻塞）
- PDF 解析：`run_in_executor` 线程池
- 六维度评审：`asyncio.gather` 并行 LLM 调用
- 审查任务：`asyncio.create_task` 后台执行，HTTP 立即返回 202

### 9.2 临时文件生命周期

```
upload 写入 tempfile → 图节点读取 → save_results 或 task done_callback 删除
```

若任务在 `save_results` 前失败，`_on_task_done` 也会尝试删除临时文件。

### 9.3 LLM 调用规范

- 所有模型通过 `LLMFactory` 获取，禁止直接实例化
- `resume` 业务路由到 `deepseek-chat`（DeepSeek-V3）
- 结构化输出：`get_structured_llm("resume", Schema)`
- 自由文本 + JSON 解析：`get_llm("resume", temperature=0)`

### 9.4 常见问题排查

| 现象 | 排查方向 |
|------|---------|
| 长期 `processing` | 查日志 `resume.background_task_failed`；确认 `DEEPSEEK_API_KEY` |
| 上传 401 | JWT 过期或未携带 Bearer Token |
| 上传 413 | PDF 超过 20MB |
| 启动报 `No module named 'mcp'` | 安装 `pip install mcp==1.29.0` |
| 结构化提取 name 为「未能提取」 | PDF 为扫描件或文本过短，检查 `extract_text.text_too_short` 日志 |

---

## 十、功能点测试（仅 `resume.py` API 层）

> **测试范围**：本节只验证 `backend/api/v1/resume.py` 暴露的四个 HTTP 接口，不涉及 Agent 节点、LangGraph 图、前端页面等其它模块的单独测试。  
> **运行前提**：除「API 契约自动化测试」外，手动 / E2E 测试需后端已启动且 PostgreSQL 可用；完整链路 E2E 还需 `.env.local` 中配置有效的 `DEEPSEEK_API_KEY`。

### 10.0 测试环境准备清单

按顺序执行，全部通过后再进入接口测试：

```powershell
# ① 激活环境 & 进入项目根目录
conda activate edu_agent
cd e:\itcast\EduAgent

# ② 启动 PostgreSQL（若未运行）
docker-compose --env-file .env.local up -d postgres

# ③ 初始化测试用户（首次）
python scripts/seed_data.py

# ④ 启动后端（新终端窗口，手动 / E2E 测试需要）
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# ⑤ 健康检查
curl http://127.0.0.1:8000/health
# 预期：{"status":"ok","env":"local"}

# ⑥ 准备测试 PDF（完整链路 E2E 需要；契约测试可跳过）
```

| 检查项 | 命令 / 方式 | 通过标准 |
|--------|------------|---------|
| 后端存活 | `GET /health` | status=ok |
| 数据库 | seed_data 无报错 | student01 可登录 |
| 测试账号 | student01 / Student@123456 | login 返回 access_token |
| API Key | `.env.local` 含 DEEPSEEK_API_KEY | 仅完整 E2E 需要 |

---

### 10.1 测试对象：`resume.py` 四个接口

| 接口 | 方法 | 路径 | 说明 |
|------|------|------|------|
| 上传简历 | POST | `/api/v1/resume/upload` | 202 Accepted，返回 `review_id` |
| 查询结果 | GET | `/api/v1/resume/reviews/{review_id}` | processing / done / failed |
| 历史列表 | GET | `/api/v1/resume/reviews` | `{ items, total }` |
| 删除记录 | DELETE | `/api/v1/resume/reviews/{review_id}` | 204 No Content |

鉴权：以上接口均需 `Authorization: Bearer <JWT>`（通过 `POST /api/v1/auth/login` 获取）。

---

### 10.2 自动化 API 契约测试（推荐首选）

脚本：`scripts/manual_tests/test_resume_api_only.py`

**特点**：
- 只测 `resume.py` 的 HTTP 契约（状态码、响应字段、鉴权、校验逻辑）
- mock `graph.ainvoke`，不跑 LangGraph、不调 LLM
- 不启动 `main.py`，秒级完成
- 使用真实 PostgreSQL 验证 INSERT / SELECT / DELETE

```bash
# 前提：PostgreSQL 已启动 + 已 seed student01
python scripts/manual_tests/test_resume_api_only.py
```

**覆盖用例（10 项）**：

| 用例 | 预期 |
|------|------|
| 未鉴权上传 | 401 / 403 |
| 上传 `.docx` | 400，detail 含「PDF」 |
| 上传空 PDF | 400，detail 含「空」 |
| 上传 > 20MB | 413，detail 含「过大」 |
| 合法 PDF 上传 | 202，`review_id` + `status=processing` |
| 查询本人记录 | 200，`review_id` 匹配 |
| 查询不存在 UUID | 404 |
| 历史列表 | 200，含 `items` / `total`，含刚上传记录 |
| 删除本人记录 | 204，再查返回 404 |
| 删除不存在 UUID | 404 |

**预期输出**：

```
结果：10/10 通过
```

---

### 10.3 功能点测试矩阵（Swagger / curl）

#### 10.3.1 获取 Token

```bash
curl -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d "{\"username\":\"student01\",\"password\":\"Student@123456\"}"
```

记录返回的 `access_token`，后续请求携带：

```
Authorization: Bearer <access_token>
```

#### 10.3.2 接口矩阵

| 功能点 | 方法 | 路径 | 测试输入 | 预期结果 |
|--------|------|------|---------|---------|
| 上传简历 | POST | `/api/v1/resume/upload` | 合法 PDF + Bearer Token | `202`，返回 `review_id`，`status=processing` |
| 格式校验 | POST | `/api/v1/resume/upload` | 上传 `.docx` | `400`，`仅支持 PDF 格式` |
| 空文件校验 | POST | `/api/v1/resume/upload` | 0 字节 PDF | `400`，`上传文件为空` |
| 大小校验 | POST | `/api/v1/resume/upload` | > 20MB PDF | `413`，`文件过大` |
| 未鉴权 | POST | `/api/v1/resume/upload` | 不带 Token | `401` |
| 查询结果 | GET | `/api/v1/resume/reviews/{id}` | 有效 review_id | `processing` / `done` / `failed` |
| 越权查询 | GET | `/api/v1/resume/reviews/{id}` | 他人 review_id | `404` |
| 历史列表 | GET | `/api/v1/resume/reviews` | Bearer Token | `200`，`{ items, total }` |
| 删除记录 | DELETE | `/api/v1/resume/reviews/{id}` | 自己的 review_id | `204` |
| 删除不存在 | DELETE | `/api/v1/resume/reviews/{id}` | 随机 UUID | `404` |

#### 10.3.3 curl 示例

**上传 PDF**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/resume/upload \
  -H "Authorization: Bearer <token>" \
  -F "file=@/path/to/resume.pdf"
```

**轮询查询**：

```bash
curl http://127.0.0.1:8000/api/v1/resume/reviews/<review_id> \
  -H "Authorization: Bearer <token>"
```

**历史列表**：

```bash
curl http://127.0.0.1:8000/api/v1/resume/reviews \
  -H "Authorization: Bearer <token>"
```

**删除记录**：

```bash
curl -X DELETE http://127.0.0.1:8000/api/v1/resume/reviews/<review_id> \
  -H "Authorization: Bearer <token>"
```

#### 10.3.4 Swagger 手动测试

1. 打开 `http://127.0.0.1:8000/docs`
2. 先调用 **认证 → POST /api/v1/auth/login** 获取 Token
3. 点击右上角 **Authorize**，填入 `Bearer <token>`
4. 在 **简历审查** 标签下逐条测试四个接口

---

### 10.4 完整链路 E2E（可选，验证 upload → 轮询 → done）

脚本：`backend/api/v1/resume_e2e.py`

通过 HTTP 调用 `resume.py` 四个接口，走通上传 → 轮询 → 打印报告；后台会真实跑 LangGraph（需 LLM）。

修改文件顶部配置后运行：

```python
FILE_PATH = "e:/path/to/your/resume.pdf"   # ← 改为本地 PDF 路径
BASE_URL  = "http://localhost:8000"
USERNAME  = "student01"
PASSWORD  = "Student@123456"
POLL_INTERVAL = 3.0
POLL_TIMEOUT  = 180.0
```

```bash
python backend/api/v1/resume_e2e.py
```

**预期流程**：

```
✅ 登录成功（用户：student01）
✅ 上传成功 → review_id = xxxxx
  第 1 次轮询 → status: processing
  ...
  第 N 次轮询 → status: done

================================================
            简历审查报告
================================================
综合得分：XX / 100
...
```

---

### 10.5 完整测试实操手册（手把手）

#### 场景 A：Swagger 逐步手测（约 3~5 分钟 + 等待 AI 30~60s）

| 步骤 | 操作 | 预期 |
|------|------|------|
| 1 | 打开 `http://127.0.0.1:8000/docs` | 看到「简历审查」标签 |
| 2 | `POST /api/v1/auth/login`，Body 见下方样例 | 200，复制 `access_token` |
| 3 | 右上角 **Authorize** → 填 `Bearer <token>` | 锁图标变绿 |
| 4 | `POST /api/v1/resume/upload`，选 PDF 文件 | **202**，记下 `review_id` |
| 5 | 每 3 秒调用 `GET /api/v1/resume/reviews/{review_id}` | 先 `processing`，后 `done` |
| 6 | `done` 后检查响应字段 | 有 weighted_score、dimension_scores、issues、summary |
| 7 | `GET /api/v1/resume/reviews` | items 含刚上传记录 |
| 8 | `DELETE /api/v1/resume/reviews/{review_id}` | **204** |

**登录请求样例**：

```json
POST /api/v1/auth/login
Content-Type: application/json

{
  "username": "student01",
  "password": "Student@123456"
}
```

**登录成功响应样例**：

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIs...",
  "token_type": "bearer"
}
```

**上传成功响应样例（202）**：

```json
{
  "review_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "processing",
  "message": "简历已上传，正在审查中，预计 30-60 秒完成。"
}
```

**审查完成响应样例（200，节选）**：

```json
{
  "review_id": "a1b2c3d4-...",
  "status": "done",
  "weighted_score": 76.5,
  "dimension_scores": [
    {"key": "project_depth", "dimension": "项目深度", "score": 72, "weight": 0.3, "issues": ["..."], "suggestions": ["..."]}
  ],
  "issues": [
    {"priority": "high", "dimension": "量化程度", "description": "项目缺少量化数据", "location": "项目经历-电商系统", "suggestion": "补充 QPS、用户数等指标"}
  ],
  "summary": {
    "highlights": ["有完整项目经历"],
    "core_improvements": ["补充量化指标"],
    "overall_comment": "整体中等，项目描述需加强数据支撑。",
    "fit_assessment": "与后端开发岗位基本匹配"
  }
}
```

---

#### 场景 B：Python httpx 可复制脚本

在项目根目录保存为 `tmp_test_resume.py` 并运行：

```python
"""resume.py API 快速测试 — 在项目根目录执行：python tmp_test_resume.py"""
import time
import httpx

BASE = "http://127.0.0.1:8000/api/v1"
PDF  = r"e:\path\to\your\resume.pdf"   # ← 改成你的 PDF 路径

def main():
    with httpx.Client(trust_env=False, timeout=60.0) as c:
        # 1. 登录
        r = c.post(f"{BASE}/auth/login",
                   json={"username": "student01", "password": "Student@123456"})
        r.raise_for_status()
        token = r.json()["access_token"]
        h = {"Authorization": f"Bearer {token}"}
        print("[OK] 登录成功")

        # 2. 上传
        with open(PDF, "rb") as f:
            r = c.post(f"{BASE}/resume/upload", headers=h,
                       files={"file": ("resume.pdf", f, "application/pdf")})
        assert r.status_code == 202, r.text
        review_id = r.json()["review_id"]
        print(f"[OK] 上传成功 review_id={review_id}")

        # 3. 轮询（最多 3 分钟）
        for i in range(60):
            r = c.get(f"{BASE}/resume/reviews/{review_id}", headers=h)
            r.raise_for_status()
            st = r.json()["status"]
            print(f"  轮询 #{i+1}: {st}")
            if st == "done":
                data = r.json()
                print(f"[OK] 综合分={data['weighted_score']} 问题数={len(data.get('issues', []))}")
                break
            if st == "failed":
                print(f"[FAIL] {r.json().get('error_msg')}")
                return
            time.sleep(3)
        else:
            print("[FAIL] 超时，查日志 resume.background_task_failed")
            return

        # 4. 列表 & 删除
        r = c.get(f"{BASE}/resume/reviews", headers=h)
        print(f"[OK] 历史记录 {r.json()['total']} 条")
        r = c.delete(f"{BASE}/resume/reviews/{review_id}", headers=h)
        assert r.status_code == 204
        print("[OK] 删除成功")

if __name__ == "__main__":
    main()
```

---

#### 场景 C：异常用例测试样例

| 用例 | 操作 | 预期 HTTP | 预期 detail |
|------|------|-----------|-------------|
| 错误格式 | 上传 `.docx` | 400 | 仅支持 PDF 格式 |
| 空文件 | 上传 0 字节 pdf | 400 | 上传文件为空 |
| 未登录 | 不带 Authorization | 401 | 无效的认证凭证 |
| 越权查询 | 用他人 review_id | 404 | 审查记录不存在 |

**错误格式上传 curl**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/resume/upload \
  -H "Authorization: Bearer <token>" \
  -F "file=@test.docx"
# 预期 400: {"detail":"仅支持 PDF 格式"}
```

---

#### 场景 D：验收 Checklist

```
□ test_resume_api_only.py  10/10 通过（API 契约，无需启后端）
□ 登录 + POST /upload 返回 202
□ GET /reviews/{id} 轮询 status 从 processing → done（≤ 180s，可选）
□ done 响应含 weighted_score / dimension_scores / issues / summary（可选）
□ GET /reviews 列表能查到记录
□ DELETE /reviews/{id} 返回 204
```

---

*文档更新时间：2026-08-27*
