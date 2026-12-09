# 模拟面试模块（Interview）功能梳理与代码逻辑说明

> 文档位置：`backend/api/v1/interview_readme.md`  
> 核心入口：`backend/api/v1/interview.py`  
> Agent 实现：`backend/agents/interview/`

---

## 一、目录结构速查

```
backend/
├── api/
│   ├── router.py                 # 路由聚合
│   └── v1/
│       ├── interview.py          # ← 本文档对应的核心 API 文件
│       ├── interview_readme.md   # ← 本文档
│       └── verify_interview_e2e.py  # 端到端验证
├── agents/
│   └── interview/
│       ├── graph.py              # LangGraph 图定义（含条件分支）
│       ├── nodes.py              # 7 个节点 + 阶段子函数
│       ├── state.py              # InterviewState + 五阶段枚举
│       ├── prompts.py            # 各阶段 Prompt + 报告 Prompt
│       └── manual_tests/         # 章节化测试脚本（07-02 ~ 07-13）
│           ├── itv_fixtures.py   # 共享 fixture + seed_resume
│           ├── itv_07_12_http.py # HTTP 接口连通测试
│           └── itv_07_13_e2e.py  # 完整多轮 E2E
├── core/
│   ├── llm_factory.py            # interview / qa 模型路由
│   ├── memory.py                 # MemorySaver + 摘要压缩
│   └── retry.py                  # 降级策略
├── dependencies.py               # JWT + DB Session
├── config.py                     # 配置中心
└── main.py                       # FastAPI 应用入口
```

---

## 二、模块总览

模拟面试是 EduAgent 四大 Agent 之一，为学员提供 **五阶段全程技术面试陪练**：热身 → 技术基础 → 项目深挖 → 反问收尾 → 五维度评估报告。

整体采用 **「同步多轮对话 + LangGraph 状态机 + MemorySaver 跨请求记忆 + SSE 流式」** 架构：

```
学员创建会话（POST /sessions）
    │
    ▼
首轮 graph.ainvoke（同步等待开场白）
    │
    ▼
多轮对话（POST /chat 或 /chat/stream）
    │  MemorySaver 按 thread_id 恢复 State
    │  每轮：load_context → check_stage → evaluate_answer → generate_response → save_memory
    ▼
阶段推进：WARMUP → TECH_BASE → PROJECT → CLOSING → FINISHED
    │
    ▼
FINISHED 分支：generate_report → save_report → save_memory
    │
    ▼
GET /report 获取五维度完整报告
```

**五阶段状态机（`InterviewStage`）**：

| 阶段 | 值 | 行为 |
|------|-----|------|
| 热身 | `warmup` | 欢迎 + 邀请自我介绍 |
| 技术基础 | `tech_base` | 题库出题 / 追问（EXCELLENT 才追问） |
| 项目深挖 | `project` | 基于简历项目追问（可联动 resume_review_id） |
| 反问收尾 | `closing` | 学员向面试官提问 |
| 终态 | `finished` | 生成五维度报告并入库 |

**回答质量标签（`AnswerQuality`）**：`excellent` / `adequate` / `weak` / `no_answer` — 驱动追问 vs 换题决策。

---

## 三、相关文件与职责

| 文件路径 | 职责 |
|---------|------|
| `backend/api/v1/interview.py` | HTTP 接口：建会话、对话、流式、报告、历史列表 |
| `backend/api/router.py` | 将 interview 路由挂载到 `/api/v1/interview` |
| `backend/agents/interview/graph.py` | 构建 LangGraph 状态图（1 条条件边 + checkpointer） |
| `backend/agents/interview/nodes.py` | 7 节点 + 四阶段响应子函数 |
| `backend/agents/interview/state.py` | `InterviewState`（22 字段）+ 报告 Schema |
| `backend/agents/interview/prompts.py` | 各阶段 Prompt + 五维度报告 Prompt |
| `backend/core/memory.py` | MemorySaver、thread_id、摘要压缩 |
| `backend/core/llm_factory.py` | `interview` → deepseek-chat |
| `scripts/init_db.sql` | `interview_sessions` / `interview_questions` DDL |
| `backend/agents/interview/manual_tests/seed_interview_questions.py` | 写入岗位题库 |
| `backend/agents/interview/manual_tests/itv_fixtures.py` | 共享测试数据 + `seed_resume()` |
| `backend/api/v1/verify_interview_e2e.py` | 端到端多轮面试脚本 |

---

## 四、`interview.py` 功能模块拆解

### 4.1 模块级基础设施

#### （1）模块级编译图

```python
_graph = build_interview_graph()   # import 时编译，所有请求共用
```

绑定 `MemorySaver("interview")`，多轮对话 State 跨 HTTP 请求持久化。

#### （2）thread_id 与增量 State

```python
thread_id = build_thread_id(student_id, session_id)
# → "student_{user_id}_session_{session_id}"
```

- **首轮**（`POST /sessions`）：传完整 22 字段 `initial_state`
- **后续轮**（`POST /chat`）：只传增量 `{ messages, student_id, session_id, tenant_id }`，MemorySaver 自动合并历史

#### （3）辅助函数 `_get_last_ai_message()`

从 messages 列表提取最后一条 `AIMessage` 文本，兼容 str / list（多模态）content。

---

### 4.2 五个 HTTP 接口

#### 接口 1：`POST /api/v1/interview/sessions`（201 Created）

**功能**：创建新面试会话，同步执行首轮图，返回面试官开场白。

**请求体**：

| 字段 | 类型 | 说明 |
|------|------|------|
| `target_position` | str | 目标岗位（必填） |
| `resume_review_id` | str \| null | 简历审查 ID（可选，项目深挖联动） |

**处理流程**：

```
1. 生成 session_id + thread_id
2. INSERT interview_sessions（status=in_progress）
3. initial_state：messages=[HumanMessage("[开始面试]")]，current_stage=warmup
4. graph.ainvoke(initial_state, config)  ← 同步等待
5. 提取最后一条 AIMessage 作为开场白
6. 返回 { session_id, target_position, status, message }
```

---

#### 接口 2：`POST /api/v1/interview/sessions/{session_id}/chat`

**功能**：学员发送消息，面试官生成回应（非流式）。

**请求体**：`{ "message": "..." }`

**响应**：

| 字段 | 说明 |
|------|------|
| `reply` | 面试官本轮回复 |
| `current_stage` | 当前阶段 |
| `total_turns` | 总轮数 |
| `is_finished` | 是否已结束 |
| `report_summary` | 结束时附带（overall_score / strengths / improvements） |

**权限**：验证 session 归属（student_id + tenant_id）。

---

#### 接口 3：`POST /api/v1/interview/sessions/{session_id}/chat/stream`

**功能**：SSE 流式对话，适配语音/打字机交互。

**SSE 事件**：

| type | 说明 |
|------|------|
| `token` | `generate_response` 节点的 LLM token 片段 |
| `done` | 流结束 + 最终状态（reply / stage / report_summary） |
| `error` | 异常信息 |

**实现要点**：仅转发 `generate_response` 节点的 `on_chat_model_stream`；流结束后 `aget_state` 读最终 State。

---

#### 接口 4：`GET /api/v1/interview/sessions/{session_id}/report`

**功能**：获取完整五维度评估报告。

**前置条件**：`interview_sessions.status = 'finished'`

**返回**：overall_score、dimensions、strengths、improvements、recommended_topics、next_step_advice

**未结束**：HTTP 400「面试尚未结束，报告生成中」

---

#### 接口 5：`GET /api/v1/interview/sessions`

**功能**：列出当前用户最近 50 条面试记录（摘要）。

**返回**：session_id、target_position、overall_score、status、finished_at、created_at

---

## 五、LangGraph Agent 流水线

### 5.1 状态图结构（`graph.py`）

```
START
  → load_context
  → check_stage
      ├─ (current_stage == finished) → generate_report → save_report → save_memory → END
      └─ (else)                      → evaluate_answer → generate_response → save_memory → END
```

**条件边**：`_route_after_check_stage` — FINISHED 时走报告路径，否则走正常对话路径。

**设计特点**：

- 每轮 HTTP 请求完整跑一遍图（非长连接常驻）
- MemorySaver 保存跨轮 State（messages / stage / question_bank 等 22 字段）
- 报告生成只在 `check_stage` 判定 FINISHED 后的下一轮触发

---

### 5.2 七个节点详解（`nodes.py`）

#### 节点 ① `load_context_node`

**每轮首个执行**：

| 轮次 | 行为 |
|------|------|
| 首轮 | 初始化 stage/计数；并行加载：简历联动 / DB 题库 / LLM 动态出题 / 历史摘要 |
| 非首轮 | 仅刷新 `existing_summary` |

**题库策略**：LLM 生成题优先（岗位精准），DB `interview_questions` 兜底补充。

**简历联动**：有 `resume_review_id` 时从 `resume_reviews.structured_data` 读取 `projects` + `skills_list`。

---

#### 节点 ② `check_stage_node`（纯逻辑，不调 LLM）

**阶段推进条件**：

| 转换 | 条件 |
|------|------|
| WARMUP → TECH_BASE | stage_turns ≥ 1 |
| TECH_BASE → PROJECT | 已问 ≥8 题或 stage 达上限 |
| PROJECT → CLOSING | 所有简历项目已深挖或无项目 |
| CLOSING → FINISHED | stage_turns ≥ 2 |
| 任意 → FINISHED（强制） | total_turns ≥ max-2 或学员说「结束面试」 |

**阶段轮数上下限**：

| 阶段 | min | max |
|------|-----|-----|
| warmup | 1 | 4 |
| tech_base | 6 | 12 |
| project | 2 | 14 |
| closing | 2 | 4 |

---

#### 节点 ③ `evaluate_answer_node`

**Think Tool 双轨评估**：

1. `EVALUATE_THINK_PROMPT` — 推理分析（可失败跳过）
2. `EVALUATE_ANSWER_PROMPT` — 打质量标签

**跳过评估**：首轮 / WARMUP 阶段 → 直接 `ADEQUATE`

**规则快判**：空回答 /「不知道」→ `NO_ANSWER`

**副作用**：`total_turn_count` +1，`stage_turn_count` +1

---

#### 节点 ④ `generate_response_node`

按 `current_stage` 分派：

| 阶段 | 子函数 | 核心逻辑 |
|------|--------|---------|
| WARMUP | `_respond_warmup` | 生成欢迎开场白 |
| TECH_BASE | `_respond_tech_base` | 评价介绍+第一题 / 追问(EXCELLENT) / 下一题+反馈 |
| PROJECT | `_respond_project` | 简历项目深挖 / 无简历时基于自述 |
| CLOSING | `_respond_closing` | 邀请提问 / 回应学员问题 |
| FINISHED | 兜底文案 | 「正在生成评估报告...」 |

**追问规则**：

- TECH_BASE：仅 `EXCELLENT` 且 followup < 2
- PROJECT：`EXCELLENT` 或 `ADEQUATE` 且 followup < 2

---

#### 节点 ⑤ `generate_report_node`（FINISHED 分支）

- 输入：最近 40 条对话 + 历史摘要 + 岗位
- 模型：`get_structured_llm("interview", InterviewReport)`
- 五维度加权：技术深度 35% + 项目经验 25% + 表达逻辑 20% + 抗压反应 10% + 整体印象 10%
- 降级：两次失败 → 硬编码保守报告（60 分）
- 输出：`report` dict + 结束通知 AIMessage

---

#### 节点 ⑥ `save_report_node`

- UPDATE `interview_sessions`：`report` JSONB、`overall_score`、`status=finished`、`finished_at`

---

#### 节点 ⑦ `save_memory_node`

- 条件触发摘要压缩（`should_summarize`）
- UPSERT `interview_sessions.summary`（ON CONFLICT thread_id）

---

## 六、数据模型

### 6.1 数据库表

#### `interview_sessions`

```sql
CREATE TABLE interview_sessions (
    id               UUID PRIMARY KEY,
    tenant_id        VARCHAR(64) NOT NULL,
    student_id       UUID REFERENCES users(id),
    session_id       VARCHAR(128) NOT NULL,
    thread_id        VARCHAR(128) NOT NULL UNIQUE,
    target_position  VARCHAR(128) NOT NULL,
    resume_review_id UUID REFERENCES resume_reviews(id),  -- 简历联动
    summary          TEXT,                                 -- 对话摘要
    report           JSONB,                                -- 五维度报告
    overall_score    INT,
    status           VARCHAR(16),  -- in_progress | finished
    finished_at      TIMESTAMPTZ,
    created_at       TIMESTAMPTZ,
    updated_at       TIMESTAMPTZ
);
```

#### `interview_questions`（岗位题库）

```sql
CREATE TABLE interview_questions (
    id              UUID PRIMARY KEY,
    content         TEXT NOT NULL,
    difficulty      VARCHAR(8),   -- easy | medium | hard
    tags            JSONB,
    target_position VARCHAR(128), -- 岗位或 general
    is_active       BOOLEAN DEFAULT TRUE
);
```

### 6.2 LangGraph 状态 `InterviewState`（22 字段）

| 分组 | 字段 |
|------|------|
| 上下文 | messages, student_id, tenant_id, session_id, target_position |
| 简历联动 | resume_review_id, resume_projects, resume_skills |
| 阶段控制 | current_stage, stage_turn_count, total_turn_count, max_turns |
| 题目管理 | question_bank, current_question, projects_asked |
| 质量追踪 | last_answer_quality, followup_count |
| 记忆 | existing_summary, should_summarize |
| 结果 | report, fallback_used, structured_output |

### 6.3 报告 Schema `InterviewReport`

| 字段 | 说明 |
|------|------|
| `dimensions` | 五维度逐维评分 + 评语 |
| `overall_score` | 加权综合分 0–100 |
| `strengths` / `improvements` | 优势与改进方向 |
| `recommended_topics` | 建议复习知识点 |
| `next_step_advice` | 下一步备考建议 |

---

## 七、服务启动流程

`interview.py` 本身**不能独立运行**，需通过后端主进程启动。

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

#### （3）基础设施

```bash
docker-compose --env-file .env.local up -d postgres
```

#### （4）数据初始化

```bash
python scripts/seed_data.py                                              # student01 / teacher01
python backend/agents/interview/manual_tests/seed_interview_questions.py # 岗位题库（可选）
```

> 无题库时，首轮 `load_context` 会尝试 LLM 动态生成题目；两者均失败则 TECH_BASE 环节无题可问。

---

### 7.2 启动后端服务

```powershell
cd e:\itcast_work\code\EduAgent
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

---

### 7.3 启动链路

```
uvicorn 加载 backend.main:app
    │
    ▼
import backend.api.v1.interview
    └─ _graph = build_interview_graph()  ← 图在此编译
    │
    ▼
FastAPI 挂载路由
    └─ api_router.include_router(interview.router, prefix="/interview")
        → /api/v1/interview/*
```

---

### 7.4 验证服务

| 检查项 | 地址 / 命令 |
|--------|------------|
| 健康检查 | `GET http://127.0.0.1:8000/health` |
| Swagger | `http://127.0.0.1:8000/docs` →「模拟面试」 |
| Agent 冒烟 | `python scripts/manual_tests/test_all_agents_health.py` |
| HTTP 连通 | `python backend/agents/interview/manual_tests/itv_07_12_http.py` |
| 完整 E2E | `python backend/api/v1/verify_interview_e2e.py` |

> 完整的功能点测试说明见 **第十节**。

---

### 7.5 典型调用流程

```
1. POST /api/v1/auth/login  (student01)
2. POST /api/v1/interview/sessions
   Body: { "target_position": "AI大模型开发工程师", "resume_review_id": "..." }
   → 201 { session_id, message: "开场白..." }

3. POST /api/v1/interview/sessions/{id}/chat  （多轮）
   Body: { "message": "学员回答..." }
   → { reply, current_stage, total_turns, is_finished }

4. 当 is_finished=true 时：
   GET /api/v1/interview/sessions/{id}/report
   → 五维度完整报告

5. GET /api/v1/interview/sessions
   → 历史面试列表
```

---

## 八、与其他模块的联动

| 模块 | 联动方式 |
|------|---------|
| **Resume Agent** | `resume_review_id` → 读 `resume_reviews.structured_data` 的 projects/skills，驱动 PROJECT 阶段 |
| **Orchestrator** | 意图识别为 `interview` 时引导跳转 `/interview` 页面 |
| **unified_chat** | 聊天入口识别 interview 意图，不直接在聊天中执行 |
| **QA Agent** | `evaluate_answer_node` 复用 `get_llm("qa")` 做回答质量评估 |
| **memory.py** | 独立的 `MemorySaver("interview")`，与 qa/exam 隔离 |
| **Frontend** | `InterviewSetupView` / `InterviewChatView` + `interview.ts` |

---

## 九、容错与工程细节

### 9.1 多轮记忆机制

```
首轮 POST /sessions  → 完整 initial_state 写入 MemorySaver
后续 POST /chat      → 增量 messages 追加（add_messages reducer）
进程重启             → MemorySaver 清空（本地阶段预期行为）
长对话               → save_memory 触发摘要压缩 → DB summary 列
```

### 9.2 轮数保护

```python
DEFAULT_MAX_TURNS = 40
force_end: total_turns >= max_turns - 2 或关键词「结束面试」
```

### 9.3 LLM 温度策略

| 场景 | temperature |
|------|------------|
| 开场白 WARMUP | 0.7 |
| 技术出题 TECH_BASE | 0.4–0.5 |
| 项目深挖 PROJECT | 0.5 |
| 反问 CLOSING | 0.6 |
| 动态出题 | 0.3 |
| 回答评估 | 0（qa 模型） |

### 9.4 常见问题排查

| 现象 | 排查方向 |
|------|---------|
| 开场白为空 | 查 LLM 调用日志；DEEPSEEK_API_KEY |
| 技术环节无题 | 运行 seed_interview_questions；或检查 LLM 出题 JSON 解析 |
| 项目环节不深挖 | 未传 resume_review_id 或 structured_data 无 projects |
| 多轮记忆丢失 | 进程重启后 MemorySaver 清空；需新开会话 |
| report 404/400 | 面试未结束；需继续对话直到 is_finished |
| 流式无 token | 检查是否走了 FINISHED 分支（generate_report 不流式） |
| stage 不推进 | 查 check_stage 日志；可能轮数未达 min 或内容条件未满足 |

---

## 十、功能点测试

> **运行前提**：后端已启动，PostgreSQL 可用，已 seed 用户。  
> 完整 E2E 需有效 `DEEPSEEK_API_KEY`，完整跑完约 10–20 分钟（多轮 LLM）。

### 10.0 测试环境准备清单

```powershell
conda activate edu_agent
cd e:\itcast_work\code\EduAgent

docker-compose --env-file .env.local up -d postgres
python scripts/seed_data.py

& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

curl http://127.0.0.1:8000/health
python scripts/manual_tests/test_all_agents_health.py   # Interview Agent 应 ✅
```

| 检查项 | 说明 |
|--------|------|
| 端口 | E2E 脚本默认 `8006`，本地请改为 `8000` |
| 耗时 | 完整多轮对话约 10–20 分钟 |
| 简历联动 | 可选，需先 seed 简历或跑 verify 脚本内置 seed_resume |

**快速冒烟**（约 2 分钟，不跑完全程）：

```bash
python backend/agents/interview/manual_tests/itv_07_12_http.py
```

---

### 10.1 测试分层概览

```
┌─────────────────────────────────────────────────────────────┐
│  L4 端到端 E2E     verify_interview_e2e / itv_07_13_e2e     │  多轮对话→报告
├─────────────────────────────────────────────────────────────┤
│  L3 API 接口测试   itv_07_12_http / Swagger / 健康冒烟       │  5 个 HTTP 接口
├─────────────────────────────────────────────────────────────┤
│  L2 节点级测试     itv_07_04~11 章节脚本                     │  单节点隔离测试
├─────────────────────────────────────────────────────────────┤
│  L1 离线单元测试   graph.py / check_stage 逻辑 / fixtures    │  不调 LLM
└─────────────────────────────────────────────────────────────┘
```

| 层级 | 脚本 | 依赖 | 耗时 |
|------|------|------|------|
| L1 离线 | `graph.py` / `itv_07_02_state.py` / `itv_07_05_check_stage.py` | 无 | 秒级 |
| L2 节点 | `itv_07_04` ~ `itv_07_11` | DB + 部分需 LLM | 分钟级 |
| L3 API | `itv_07_12_http.py` / 健康冒烟 | 后端 + JWT | 分钟级 |
| L4 E2E | `verify_interview_e2e.py` / `itv_07_13_e2e.py` | 全链路 + 多轮 LLM | 10–20 分钟 |

---

### 10.2 L1 离线单元测试

#### （1）LangGraph 图编译

```bash
python -m backend.agents.interview.graph
```

**预期**：`图编译成功` + 7 个节点名列表

#### （2）State 字段完整性 — `itv_07_02_state.py`

```bash
python backend/agents/interview/manual_tests/itv_07_02_state.py
```

验证 `InterviewState` 22 字段快照构造正确。

#### （3）阶段推进逻辑 — `itv_07_05_check_stage.py`

```bash
python backend/agents/interview/manual_tests/itv_07_05_check_stage.py
```

纯逻辑测试 WARMUP→TECH_BASE、强制结束关键词等，不调 LLM。

#### （4）Prompt 占位符 — `itv_07_03_prompts.py`

验证各阶段 Prompt 的 format 不报错。

---

### 10.3 L2 节点级测试（manual_tests 章节脚本）

| 脚本 | 测试节点 | 说明 |
|------|---------|------|
| `itv_07_04_load_context.py` | load_context | 简历联动 + 题库加载 |
| `itv_07_05_check_stage.py` | check_stage | 阶段推进规则 |
| `itv_07_06_evaluate.py` | evaluate_answer | 回答质量评估 |
| `itv_07_07_resp_warmup_tech.py` | generate_response | WARMUP / TECH_BASE 响应 |
| `itv_07_08_resp_project_closing.py` | generate_response | PROJECT / CLOSING 响应 |
| `itv_07_09_report.py` | generate_report | 五维度报告生成 |
| `itv_07_10_save.py` | save_report / save_memory | DB 写入 |
| `itv_07_11_graph.py` | 完整图单轮 | 图编译 + 单轮 invoke |

共享 fixture：`from itv_fixtures import base_state, ANSWER_SCRIPT, TARGET_POSITION, seed_resume`

---

### 10.4 L3 API 接口测试

#### 10.4.1 健康冒烟

```bash
python scripts/manual_tests/test_all_agents_health.py
```

**预期**：`Interview Agent: ✅`

#### 10.4.2 HTTP 连通 — `itv_07_12_http.py`

```bash
python backend/agents/interview/manual_tests/itv_07_12_http.py
```

验证：建会话 → 发 1 条消息 → 历史列表 → 未结束 report 返回 400

#### 10.4.3 功能点测试矩阵

| 功能点 | 方法 | 路径 | 测试输入 | 预期结果 |
|--------|------|------|---------|---------|
| 创建会话 | POST | `/interview/sessions` | `{ target_position }` + Token | `201`，含开场白 message |
| 简历联动 | POST | `/interview/sessions` | 带 resume_review_id | PROJECT 阶段有项目可挖 |
| 非流式对话 | POST | `/interview/sessions/{id}/chat` | `{ message }` | reply + current_stage |
| 流式对话 | POST | `/interview/sessions/{id}/chat/stream` | `{ message }` | SSE token + done |
| 会话不存在 | POST | `/chat` | 随机 session_id | `404` |
| 未结束查报告 | GET | `/sessions/{id}/report` | in_progress 会话 | `400` |
| 已结束查报告 | GET | `/sessions/{id}/report` | finished 会话 | 五维度报告 JSON |
| 历史列表 | GET | `/interview/sessions` | Bearer Token | items 列表 |
| 面试结束 | POST ×N | `/chat` | ANSWER_SCRIPT 序列 | is_finished=true + report_summary |
| 未鉴权 | POST | `/sessions` | 无 Token | `401` |

#### 10.4.4 curl 示例

**创建会话**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/interview/sessions \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d "{\"target_position\":\"AI大模型开发工程师\"}"
```

**发送消息**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/interview/sessions/<session_id>/chat \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"我叫李明，有3年Python开发经验...\"}"
```

**流式对话**：

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/interview/sessions/<session_id>/chat/stream \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d "{\"message\":\"Transformer的自注意力机制是...\"}"
```

**获取报告**：

```bash
curl http://127.0.0.1:8000/api/v1/interview/sessions/<session_id>/report \
  -H "Authorization: Bearer <token>"
```

---

### 10.5 L4 端到端测试

#### 脚本 A：`backend/api/v1/verify_interview_e2e.py`（推荐）

完整流程：登录 → seed 简历 → 建会话（带 resume_review_id）→ 多轮 ANSWER_SCRIPT → 查报告 → 历史列表

```bash
python backend/api/v1/verify_interview_e2e.py
```

> 注意：脚本内 `BASE_URL` 默认为 `8006`，本地开发请改为 `8000`。

#### 脚本 B：`itv_07_13_e2e.py`

与 verify_interview_e2e 逻辑相同，位于 manual_tests 目录，复用 `itv_fixtures.ANSWER_SCRIPT`（覆盖 WARMUP → 4 道技术题 → 2 轮项目 → 反问 → 结束）。

#### 脚本 C：`test_interview_stream.py`

专门测试 SSE 流式接口的 token 推送。

---

### 10.6 Agent 流水线各节点测试对照

| 节点 | 测试脚本 | 需 LLM | 需 DB | 验证要点 |
|------|---------|--------|-------|---------|
| `load_context` | itv_07_04 | 部分 | **是** | question_bank 非空；resume 联动 |
| `check_stage` | itv_07_05 | 否 | 否 | 阶段正确推进 |
| `evaluate_answer` | itv_07_06 | **是** | 否 | quality 标签合理 |
| `generate_response` | itv_07_07/08 | **是** | 否 | 分阶段回复内容 |
| `generate_report` | itv_07_09 | **是** | 否 | 五维度 + overall_score |
| `save_report` | itv_07_10 | 否 | **是** | status=finished |
| `save_memory` | itv_07_10 | 部分 | **是** | summary UPSERT |

---

### 10.7 后端日志关键字

| 日志关键字 | 含义 |
|-----------|------|
| `interview.session_started` | 会话创建成功 |
| `load_context.question_bank_loaded` | 题库加载完成 |
| `load_context.resume_loaded` | 简历联动成功 |
| `check_stage.advance` | 阶段推进 |
| `check_stage.forced_to_finished` | 强制结束 |
| `evaluate_answer.done` | 回答质量评估完成 |
| `generate_response.done` | 面试官回复生成 |
| `generate_report.done` | 五维度报告生成 |
| `save_report.done` | 报告入库 |
| `interview.chat_stream_error` | 流式接口异常 |

---

### 10.8 前端联调测试（可选）

```bash
cd frontend && npm run dev
```

| 页面 | 路径 | 测试操作 |
|------|------|---------|
| 面试设置 | `/interview` | 填写岗位 → 可选关联简历 → 开始面试 |
| 面试对话 | `/interview/chat/:id` | 多轮对话；观察阶段标签变化 |
| 流式模式 | 同页 | 打字机效果（chatStream SSE） |
| 面试报告 | 结束后跳转 | 五维度雷达/列表展示 |

前端 API 见 `frontend/src/api/interview.ts`（含 `chatStream` fetch + ReadableStream 实现）。

---

### 10.9 简历联动测试（可选增强）

```python
# 写入测试简历（itv_fixtures.seed_resume）
import asyncio
from backend.agents.interview.manual_tests.itv_fixtures import seed_resume

result = asyncio.run(seed_resume())
# → { "student_id": "...", "resume_review_id": "..." }
# 创建会话时传入 resume_review_id
```

PROJECT 阶段将基于 `structured_data.projects` 逐个项目深挖。

---

### 10.10 完整测试实操手册（手把手）

#### 场景 A：Swagger 逐步手测（单轮冒烟，约 3 分钟）

| 步骤 | 操作 | 预期 |
|------|------|------|
| 1 | login student01 | 200 |
| 2 | `POST /interview/sessions` | **201**，含开场白 message |
| 3 | `POST /sessions/{id}/chat` 发送自我介绍 | reply + current_stage=WARMUP |
| 4 | 再发 1~2 条技术回答 | current_stage 可能变为 TECH_BASE |
| 5 | 未结束时 `GET /sessions/{id}/report` | **400** 面试尚未结束 |
| 6 | `GET /interview/sessions` | items 含当前会话 |

**创建会话请求样例**：

```json
POST /api/v1/interview/sessions
Authorization: Bearer <token>
Content-Type: application/json

{
  "target_position": "AI大模型开发工程师",
  "resume_review_id": null
}
```

**创建成功响应样例（201）**：

```json
{
  "session_id": "iv-a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "target_position": "AI大模型开发工程师",
  "current_stage": "WARMUP",
  "message": "你好，欢迎参加 AI大模型开发工程师 岗位的模拟面试。请先做一个简单的自我介绍。",
  "total_turns": 0
}
```

**单轮对话响应样例**：

```json
{
  "reply": "感谢介绍。你提到有 Python 经验，请问你在项目中主要用过哪些框架？",
  "current_stage": "WARMUP",
  "total_turns": 1,
  "is_finished": false,
  "report_summary": null
}
```

**面试结束时的对话响应样例**：

```json
{
  "reply": "感谢参加本次模拟面试，祝你求职顺利！",
  "current_stage": "FINISHED",
  "total_turns": 12,
  "is_finished": true,
  "report_summary": {
    "overall_score": 78,
    "strengths": ["基础扎实", "项目经验丰富"],
    "improvements": ["需加强分布式系统设计"]
  }
}
```

**完整报告响应样例（GET /report，面试结束后）**：

```json
{
  "session_id": "iv-a1b2c3d4-...",
  "target_position": "AI大模型开发工程师",
  "overall_score": 78,
  "dimensions": [
    {"dimension": "基础知识", "score": 80, "comment": "Java/ Python 基础较好"},
    {"dimension": "项目经验", "score": 75, "comment": "有完整项目但量化不足"},
    {"dimension": "问题解决", "score": 72, "comment": "思路清晰，边界考虑可加强"},
    {"dimension": "沟通表达", "score": 82, "comment": "表达流畅有条理"},
    {"dimension": "学习潜力", "score": 80, "comment": "对新技术有主动学习意愿"}
  ],
  "recommended_topics": ["Transformer 原理", "RAG 架构设计"],
  "next_step_advice": "建议补充 1~2 个大模型相关实战项目"
}
```

---

#### 场景 B：完整 E2E 多轮脚本（10~20 分钟）

修改 `verify_interview_e2e.py` 或 `itv_07_13_e2e.py` 顶部：

```python
BASE_URL = "http://127.0.0.1:8000/api/v1"   # ← 本地改为 8000
```

```bash
python backend/api/v1/verify_interview_e2e.py
# 或
python backend/agents/interview/manual_tests/itv_07_13_e2e.py
```

脚本自动执行：登录 → seed 简历 → 建会话（带 resume_review_id）→ 按 `ANSWER_SCRIPT` 多轮对话 → 查报告 → 历史列表。

**ANSWER_SCRIPT 覆盖阶段**（来自 itv_fixtures）：

| 轮次 | 内容概要 | 期望阶段变化 |
|------|---------|-------------|
| 1 | 自我介绍（李明，3年 Python） | WARMUP |
| 2~5 | 4 道技术题（含一题「不知道」） | TECH_BASE |
| 6~7 | 2 轮项目深挖 | PROJECT |
| 8 | 反问环节 | CLOSING |
| 9 | 「我没有其他问题了，结束吧」 | FINISHED |

---

#### 场景 C：Python httpx 可复制脚本（精简版）

保存为 `tmp_test_interview.py`：

```python
"""Interview Agent 冒烟 + 可选完整流程 — python tmp_test_interview.py"""
import time
import httpx

BASE     = "http://127.0.0.1:8000/api/v1"
POSITION = "AI大模型开发工程师"
# 完整跑完设为 True（约 15 分钟）；False 仅测 2 轮
FULL_E2E = False

ANSWERS = [
    "我叫李明，有3年Python开发经验，熟悉FastAPI和LangChain。",
    "Transformer的自注意力机制通过Query/Key/Value计算权重……",
    "不太了解这个问题，能否给点提示？",
    "我做过一个RAG问答系统，用Milvus做向量检索……",
    "我没有其他问题了，结束面试吧。",
]

def main():
    with httpx.Client(trust_env=False, timeout=120.0) as c:
        r = c.post(f"{BASE}/auth/login",
                   json={"username": "student01", "password": "Student@123456"})
        h = {"Authorization": f"Bearer {r.json()['access_token']}"}

        r = c.post(f"{BASE}/interview/sessions", headers=h,
                   json={"target_position": POSITION})
        assert r.status_code == 201
        sid = r.json()["session_id"]
        print(f"[OK] session_id={sid}")
        print(f"开场白: {r.json()['message'][:60]}...\n")

        answers = ANSWERS if FULL_E2E else ANSWERS[:2]
        for i, ans in enumerate(answers):
            r = c.post(f"{BASE}/interview/sessions/{sid}/chat", headers=h,
                       json={"message": ans})
            r.raise_for_status()
            d = r.json()
            print(f"轮次{i+1} stage={d['current_stage']} finished={d['is_finished']}")
            print(f"  面试官: {d['reply'][:70]}...\n")
            if d["is_finished"]:
                print(f"[OK] 综合分={d.get('report_summary', {}).get('overall_score')}")
                break
            time.sleep(1)

        if not FULL_E2E:
            r = c.get(f"{BASE}/interview/sessions/{sid}/report", headers=h)
            print(f"[预期] 未结束查报告 → HTTP {r.status_code}")  # 应 400

        r = c.get(f"{BASE}/interview/sessions", headers=h)
        print(f"[OK] 历史会话 {r.json()['total']} 条")

if __name__ == "__main__":
    main()
```

---

#### 场景 D：SSE 流式测试

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/interview/sessions/<session_id>/chat/stream \
  -H "Authorization: Bearer <token>" \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d "{\"message\":\"请解释一下RAG的工作原理\"}"
```

预期事件：`token`（逐字）→ `done`（含 current_stage）。  
注意：`FINISHED` 阶段走 generate_report，可能无 token 流。

---

#### 场景 E：异常用例 & 验收 Checklist

| 用例 | 预期 |
|------|------|
| 随机 session_id 发 chat | 404 |
| 未结束查 report | 400 |
| 无 Token 建会话 | 401 |

```
□ L1  graph.py 7 节点编译通过
□ L3  itv_07_12_http 建会话+1轮通过
□ L3  未结束 report 返回 400
□ L4  verify_interview_e2e 全链路通过（改 BASE_URL=8000）
□ 阶段  WARMUP → TECH_BASE → PROJECT → CLOSING → FINISHED
□ 报告  五维度 + overall_score 非空
□ 日志  无 interview.chat_stream_error
```

---

*文档生成时间：2026-08-19*
