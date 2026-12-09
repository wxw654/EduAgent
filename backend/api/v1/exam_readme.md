# 试卷批改模块（Exam）功能梳理与代码逻辑说明

> 文档位置：`backend/api/v1/exam_readme.md`  
> 核心入口：`backend/api/v1/exam.py`  
> Agent 实现：`backend/agents/exam/`

---

## 一、目录结构速查

```
backend/
├── api/
│   ├── router.py                 # 路由聚合
│   └── v1/
│       ├── exam.py               # ← 本文档对应的核心 API 文件
│       ├── exam_readme.md        # ← 本文档
│       └── veriry_exam_e2e.py    # 端到端验证（学员提交→教师确认→发布）
├── agents/
│   └── exam/
│       ├── graph.py              # LangGraph 图定义（含 interrupt HitL）
│       ├── nodes.py              # 9 个节点实现（三轨批改 + 教师确认）
│       ├── state.py              # ExamState + Pydantic Schema
│       ├── prompts.py            # Prompt 模板
│       └── review_hitl.py        # teacher_review interrupt 独立测试
├── core/
│   ├── llm_factory.py            # 大模型工厂（exam_subjective / exam_code）
│   ├── memory.py                 # MemorySaver + thread_id
│   └── retry.py                  # 降级策略
├── dependencies.py               # JWT + DB Session
├── config.py                     # 配置中心
└── main.py                       # FastAPI 应用入口

scripts/
├── seed_data.py                  # 基础用户 + 测试数据
├── seed_standard_exam.py         # 标准测试卷（exam_id 固定）
└── init_db.sql                   # exams / questions / exam_submissions 等 DDL
```

---

## 二、模块总览

试卷批改是 EduAgent 四大 Agent 之一，负责对学员上传的 **Word 作答文件（.docx）** 进行 AI 三轨批改，并通过 **Human-in-the-Loop（HitL）** 由教师确认后发布结果。

整体采用 **「API 异步受理 + LangGraph 线性流水线 + interrupt 暂停 + Command 恢复」** 架构：

```
学员上传 .docx
    │
    ▼
exam.py（FastAPI 路由）
    │  立即返回 202 + submission_id
    │  后台 asyncio.create_task 启动图
    ▼
build_exam_graph()（LangGraph 9 节点）
    │
    ├─ parse_word → load_questions_meta
    ├─ run_three_tracks（客观题规则 + 简答 LLM + 代码 LLM 并行）
    ├─ aggregate_results → analyze_weak_points
    ├─ notify_teacher（status → pending_review）
    ├─ teacher_review [interrupt 暂停，等待教师]
    │       ▲
    │       │ POST /confirm + Command(resume=decision)
    ├─ apply_teacher_decision → publish_results
    ▼
exam_reviews + exam_submissions（status → published）
    │
    ▼
学员 GET /my-submissions/{id} 查看最终结果
```

**三轨批改**：

| 轨道 | 题型 | 方式 | 模型 |
|------|------|------|------|
| 第一轨 | 单选 / 多选 / 判断 | 规则引擎（答案标准化比对） | 无 |
| 第二轨 | 简答题 | Think + 结构化得分点评分 | `exam_subjective` |
| 第三轨 | 代码题 | LLM 综合评估功能 + 质量 | `exam_code` |

**提交状态流转**：

```
submit → ai_processing → pending_review → [教师 confirm] → published
                              ↑
                    图在 teacher_review interrupt 处暂停
失败回滚：ai_processing → submitted（允许重新提交）
```

---

## 三、相关文件与职责

| 文件路径 | 职责 |
|---------|------|
| `backend/api/v1/exam.py` | HTTP 接口：提交、查询、教师待办、确认发布 |
| `backend/api/router.py` | 将 exam 路由挂载到 `/api/v1/exam` |
| `backend/agents/exam/graph.py` | 构建 LangGraph 状态图（线性链 + checkpointer） |
| `backend/agents/exam/nodes.py` | 9 个节点 + 三轨批改核心逻辑 |
| `backend/agents/exam/state.py` | `ExamState` + 批改结果 Schema |
| `backend/agents/exam/prompts.py` | 简答/代码/薄弱点 Prompt |
| `backend/agents/exam/review_hitl.py` | `teacher_review_node` interrupt 单元测试 |
| `backend/core/memory.py` | MemorySaver（保存 interrupt 暂停时的 State） |
| `backend/core/llm_factory.py` | 统一获取 DeepSeek 模型 |
| `scripts/init_db.sql` | 5 张 exam 相关表 DDL |
| `scripts/seed_standard_exam.py` | 写入标准 5 题测试卷 |
| `backend/api/v1/veriry_exam_e2e.py` | 完整 HitL 端到端测试 |

---

## 四、`exam.py` 功能模块拆解

### 4.1 模块级基础设施

#### （1）模块级编译图

```python
_graph = build_exam_graph()   # 进程启动时编译一次，所有请求复用
```

与 resume 的线程本地图不同，exam 图在模块 import 时即编译，因为图实例无状态、且需配合 MemorySaver 的 checkpointer。

#### （2）后台任务 GC 保护

```python
_background_tasks: set[asyncio.Task] = set()
```

- 主任务：`graph.ainvoke` 在 `teacher_review` interrupt 处返回后，done callback 清理临时文件
- 嵌套 cleanup task：失败时将 status 回滚为 `submitted`

#### （3）thread_id 构造

```python
config = build_config(user_id, submission_id)
# → thread_id = "student_{user_id}_session_{submission_id}"
```

submission_id 同时作为 LangGraph session_id，MemorySaver 按 thread_id 保存 interrupt 状态。

---

### 4.2 六个 HTTP 接口

#### 接口 1：`POST /api/v1/exam/submit`（202 Accepted）

**功能**：学员上传 Word 作答，触发 AI 三轨批改。

**请求格式**：`multipart/form-data`

| 字段 | 类型 | 说明 |
|------|------|------|
| `exam_id` | Form | 试卷 UUID |
| `file` | File | `.docx` 作答文件 |

**处理流程**：

```
1. 校验 .docx 格式
2. 保存临时文件 {submission_id}.docx
3. 验证 exam_id 存在于 exams 表
4. 检查重复提交（UNIQUE exam_id + student_id）
   ├─ pending_review / reviewed / published → 409 拒绝
   └─ ai_processing / submitted → 删旧记录，允许重提
5. INSERT exam_submissions（status = ai_processing）
6. asyncio.create_task(_graph.ainvoke(initial_state, config))
7. 立即返回 { submission_id, status: "ai_processing" }
```

**图执行特点**：`ainvoke` 会在 `teacher_review_node` 的 `interrupt()` 处自动返回，此时：
- DB status 已被 `notify_teacher_node` 更新为 `pending_review`
- 完整 State 保存在 MemorySaver 中
- 后台 task 完成，触发 `_on_task_done` 清理临时 docx

---

#### 接口 2：`GET /api/v1/exam/my-submissions`

**功能**：学员查询自己的提交记录列表（最近 20 条）。

**返回**：`submission_id`、`exam_title`、`status`、`submitted_at`

---

#### 接口 3：`GET /api/v1/exam/my-submissions/{submission_id}`

**功能**：学员查询单条提交的状态或最终结果。

**状态分支**：

| status | 返回内容 |
|--------|---------|
| `ai_processing` | 仅 `{ submission_id, status }`，继续轮询 |
| `pending_review` | 仅 `{ submission_id, status }`，等待教师发布 |
| `published` | 完整结果：逐题得分 + 薄弱点分析 |

**已发布时数据来源**：`exam_reviews` JOIN `questions`，含 `point_results`、`quality_feedback` 等。

---

#### 接口 4：`GET /api/v1/exam/submissions/{submission_id}/review`

**功能**：教师获取 AI 预批改详情（从 MemorySaver 读取 interrupt 暂停时的 State）。

**返回**：`pre_review_summary`（含逐题 AI 分）、`weak_points`、`weak_points_summary`

---

#### 接口 5：`GET /api/v1/exam/pending-reviews`

**功能**：教师获取所有 `status=pending_review` 的提交列表。

**数据组合**：DB 查基础信息 + MemorySaver 读 AI 预批改摘要。

---

#### 接口 6：`POST /api/v1/exam/submissions/{submission_id}/confirm`

**功能**：教师确认批改，恢复 interrupt，触发发布。

**请求体**：

```json
{
  "action": "approve" | "modify",
  "modifications": [
    { "question_id": "...", "new_score": 8, "comment": "..." }
  ]
}
```

**恢复机制**：

```python
await _graph.ainvoke(Command(resume=decision), config=config)
```

图从 `teacher_review_node` 的 interrupt 处继续 → `apply_teacher_decision` → `publish_results` → END

---

## 五、LangGraph Agent 流水线

### 5.1 状态图结构（`graph.py`）

```
START
  → parse_word
  → load_questions_meta
  → run_three_tracks
  → aggregate_results
  → analyze_weak_points
  → notify_teacher
  → teacher_review          ← interrupt() 暂停
  → apply_teacher_decision
  → publish_results
  → END
```

**设计特点**：

- 线性 DAG，无条件分支
- 绑定 `MemorySaver("exam")` checkpointer，支持 interrupt 断点恢复
- HitL 核心：`interrupt(display_data)` 冻结图，State 持久化到 MemorySaver

---

### 5.2 九个节点详解（`nodes.py`）

#### 节点 ① `parse_word_node`

- **技术**：python-docx 同步解析，通过 `run_in_executor` 放线程池
- **识别规则**：题头匹配 `第X题` / `Q.X` / `题目X`；代码块用 ` ``` ` 包裹
- **输出**：`parsed_questions`（题号 + 学员答案 + 是否代码题）
- **降级**：解析失败返回空列表，后续从 DB 补全题目，答案为空

#### 节点 ② `load_questions_meta_node`

- 从 `questions` + `scoring_points` 表加载标准答案、得分点、知识点标签
- 以 DB 题目为主，与 Word 解析结果按 `question_no` 合并
- 输出完整 `parsed_questions`（含 `scoring_points`、`knowledge_tag`）

#### 节点 ③ `run_three_tracks_node`（核心）

**三轨并行**（`asyncio.gather`，单轨失败不影响其他轨）：

| 轨道 | 函数 | 并行策略 |
|------|------|---------|
| 客观题 | `_run_objective_track` | 逐题规则比对 |
| 简答题 | `_run_subjective_track` | 每 3 题一组 `gather` |
| 代码题 | `_run_code_track` | 顺序逐题 |

**客观题规则**：`_normalize_answer` 标准化（大写 + 去空格 + 排序，多选顺序无关）

**简答题流程**：Think 推理 → `SubjectiveReviewResult` 结构化评分；`confidence < 0.7` → `needs_review=True`

**代码题流程**：`CODE_REVIEW_PROMPT` → JSON 解析得分 + 质量评语；`confidence < 0.7` → 需复核

#### 节点 ④ `aggregate_results_node`

- 合并三轨结果，按题号排序
- 计算 `total_score`、`full_score`、`score_rate`、`needs_review_count`
- 输出 `pre_review_summary`（教师 HitL 展示的核心数据）

#### 节点 ⑤ `analyze_weak_points_node`

- **路径 1**：有 `knowledge_tag` 的失分题 → 按标签聚合
- **路径 2**：全量失分题 → LLM 推断知识点 + 生成 `suggestion`
- 合并去重，按 `wrong_count` 降序

#### 节点 ⑥ `notify_teacher_node`

- UPDATE `exam_submissions.status = 'pending_review'`
- 标记 `teacher_notified = True`

#### 节点 ⑦ `teacher_review_node`（HitL 暂停点）

```python
teacher_decision = interrupt(display_data)
```

- 图在此冻结，State 自动保存到 MemorySaver
- 教师通过 GET `/review` 读取 `display_data`
- 教师通过 POST `/confirm` 传入 `Command(resume=decision)` 恢复

#### 节点 ⑧ `apply_teacher_decision_node`

| action | 行为 |
|--------|------|
| `approve` | AI 分数直接作为 `final_score` |
| `modify` | 按 `modifications` 覆盖指定题目的分数和评语 |

#### 节点 ⑨ `publish_results_node`

- 逐题 DELETE + INSERT `exam_reviews`（幂等）
- UPDATE `exam_submissions`：`status=published` + weak_points JSONB
- 返回 `structured_output` 供 confirm 接口直接响应

---

## 六、数据模型

### 6.1 数据库表

#### 核心表关系

```
exams（试卷）
  └── questions（题目 + 标准答案 + knowledge_tag）
        └── scoring_points（简答题得分点）
exam_submissions（学员提交，UNIQUE exam_id + student_id）
  └── exam_reviews（逐题批改结果，发布后写入）
```

#### `exam_submissions.status`

| 状态 | 含义 |
|------|------|
| `submitted` | 已提交，批改失败回滚到此状态 |
| `ai_processing` | AI 批改进行中 |
| `pending_review` | AI 批改完成，等待教师确认 |
| `reviewed` | 预留状态 |
| `published` | 教师已发布，学员可查看 |

#### `questions.question_type`

`single_choice` / `multi_choice` / `judge` / `short_answer` / `code`

### 6.2 LangGraph 状态 `ExamState`（`state.py`）

| 阶段 | 字段 |
|------|------|
| 请求上下文 | `student_id`, `tenant_id`, `exam_id`, `submission_id`, `word_file_path` |
| 解析结果 | `parsed_questions` |
| 三轨结果 | `objective_results`, `subjective_results`, `code_results` |
| 汇总 | `pre_review_summary` |
| 薄弱点 | `weak_points`, `weak_points_summary` |
| HitL | `teacher_notified`, `teacher_decision` |
| 最终 | `final_results`, `published` |

### 6.3 Pydantic Schema

| Schema | 用途 |
|--------|------|
| `ScoringPointResult` | 简答题单个得分点结果 |
| `SubjectiveReviewResult` | 简答题 LLM 结构化输出 |
| `WeakPoint` / `WeakPointsReport` | 知识薄弱点分析 |
| `TeacherDecision` | interrupt 恢复时传入的决策 |

### 6.4 标准测试卷

```bash
python scripts/seed_standard_exam.py
```

| 字段 | 值 |
|------|-----|
| exam_id | `e0000001-0000-0000-0000-000000000001` |
| 题目数 | 5 题（客观 + 简答 + 代码） |
| 总分 | 100 分 |

---

## 七、服务启动流程

`exam.py` 本身**不能独立运行**，需通过后端主进程启动。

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
docker-compose --env-file .env.local up -d postgres
```

PostgreSQL 宿主机端口：**5433**

#### （4）数据初始化（必须）

```bash
python scripts/seed_data.py              # 用户：student01 / teacher01
python scripts/seed_standard_exam.py     # 标准测试卷 + 题目 + 得分点
```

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
lifespan 启动钩子（日志 / 迁移 / 模型预热 / MCP）
    │
    ▼
import backend.api.v1.exam
    └─ 模块级 _graph = build_exam_graph()  ← 图在此编译
    │
    ▼
FastAPI 挂载路由
    app.include_router(api_router, prefix="/api/v1")
        └─ api_router.include_router(exam.router, prefix="/exam")
            → 最终路径：/api/v1/exam/*
```

---

### 7.4 验证服务

| 检查项 | 地址 / 命令 |
|--------|------------|
| 健康检查 | `GET http://127.0.0.1:8000/health` |
| Swagger 文档 | `http://127.0.0.1:8000/docs` → 标签「试卷批改」 |
| Agent 冒烟 | `python scripts/manual_tests/test_all_agents_health.py` |
| 端到端 HitL | `python backend/api/v1/veriry_exam_e2e.py` |

> 完整的功能点测试说明见 **第十节**。

---

### 7.5 典型调用流程（学员 + 教师）

```
【学员】
1. POST /api/v1/auth/login  (student01)
2. POST /api/v1/exam/submit  (exam_id + .docx)
   → 202 { submission_id, status: "ai_processing" }
3. GET /api/v1/exam/my-submissions/{id}  （轮询至 pending_review）

【教师】
4. POST /api/v1/auth/login  (teacher01)
5. GET /api/v1/exam/pending-reviews
6. GET /api/v1/exam/submissions/{id}/review
7. POST /api/v1/exam/submissions/{id}/confirm
   Body: { "action": "approve", "modifications": [] }

【学员】
8. GET /api/v1/exam/my-submissions/{id}
   → status: "published"，含逐题得分 + 薄弱点
```

---

## 八、与其他模块的联动

| 模块 | 联动方式 |
|------|---------|
| **Orchestrator** | 意图识别为 `exam` 时引导跳转 `/exam` 页面上传 |
| **unified_chat** | 聊天入口识别 exam 意图，不直接执行批改 |
| **retry.py** | `exam_subjective` / `exam_code` 失败时标记 `needs_teacher_review` |
| **memory.py** | MemorySaver 保存 interrupt 状态，供教师 review / confirm 读取 |
| **Frontend** | `ExamSubmitView` / `ExamReviewView` / `ExamResultView` |

---

## 九、容错与工程细节

### 9.1 异步设计

- Word 解析：`run_in_executor` 线程池
- 三轨批改：`asyncio.gather(return_exceptions=True)`，单轨失败不阻断
- 简答题：3 题一组并行，避免 API 限速
- 提交批改：`asyncio.create_task` 后台执行

### 9.2 置信度与复核

```python
needs_review = confidence < 0.7   # 简答题 + 代码题
```

`pre_review_summary.needs_review_count` 汇总需教师重点关注的题目数。

### 9.3 HitL 机制

```
graph.ainvoke(initial_state)  →  在 interrupt 处返回（task 完成）
graph.aget_state(config)      →  教师读取暂停时的 State
graph.ainvoke(Command(resume=decision))  →  从 interrupt 继续到 END
```

### 9.4 重复提交策略

| 已有 status | 行为 |
|------------|------|
| `pending_review` / `reviewed` / `published` | 409 拒绝 |
| `ai_processing` / `submitted` | 删旧记录，允许重提 |

### 9.5 LLM 调用规范

| 业务键 | 用途 |
|--------|------|
| `exam_subjective` | 简答题 Think + 结构化评分 + 薄弱点分析 |
| `exam_code` | 代码题综合评估 |

### 9.6 常见问题排查

| 现象 | 排查方向 |
|------|---------|
| 400 试卷 ID 不存在 | 运行 `seed_standard_exam.py` |
| 409 无法重新提交 | 已有 published 记录，需换 exam 或删 DB 记录 |
| 长期 ai_processing | 查日志 `exam.background_task_failed`；确认 DEEPSEEK_API_KEY |
| pending_review 但 review 404 | MemorySaver 进程重启后丢失（本地阶段预期） |
| Word 解析为空 | 题头格式不符；检查 `parse_word.failed` 日志 |
| 客观题全错 | 答案格式与标准答案不匹配；检查 `_normalize_answer` |

---

## 十、功能点测试

> **运行前提**：后端已启动，PostgreSQL 可用，已 seed 用户和标准卷。  
> 涉及 LLM 的测试需有效 `DEEPSEEK_API_KEY`。  
> 需准备一份 `.docx` 作答文件（参考 `backend/agents/exam/` 下示例格式）。

### 10.0 测试环境准备清单

```powershell
conda activate edu_agent
cd e:\itcast_work\code\EduAgent

# ① 数据库 + 标准卷
docker-compose --env-file .env.local up -d postgres
python scripts/seed_data.py
python scripts/seed_standard_exam.py    # 写入 exam_id=e0000001-...

# ② 准备作答 docx（可复制示例）
# backend/agents/exam/student_answer.docx

# ③ 启动后端
& "C:\Users\Administrator\miniconda3\envs\edu_agent\python.exe" -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

# ④ 验证标准卷存在
curl http://127.0.0.1:8000/health
```

| 账号 | 用户名 | 密码 | 用途 |
|------|--------|------|------|
| 学员 | student01 | Student@123456 | 提交试卷 |
| 教师 | teacher01 | Teacher@123456 | 审核发布 |

| 固定 ID | 值 |
|---------|-----|
| 标准卷 exam_id | `e0000001-0000-0000-0000-000000000001` |

**docx 格式速查**（否则 parse_word 解析为空）：

```
第1题
答：A

第2题
答：面向对象具有封装、继承、多态三大特性……

第3题
```java
public class Solution { ... }
```
```

---

### 10.1 测试分层概览

```
┌─────────────────────────────────────────────────────────────┐
│  L4 端到端 HitL   veriry_exam_e2e.py（学员→教师→发布）       │
├─────────────────────────────────────────────────────────────┤
│  L3 API 接口测试   Swagger / curl / 健康冒烟                 │
├─────────────────────────────────────────────────────────────┤
│  L2 节点级测试     nodes.py 自测 / review_hitl.py            │
├─────────────────────────────────────────────────────────────┤
│  L1 离线单元测试   graph.py / 规则引擎 / Word 解析           │
└─────────────────────────────────────────────────────────────┘
```

| 层级 | 脚本 / 方式 | 依赖 | 耗时 |
|------|------------|------|------|
| L1 离线 | `graph.py` / `_normalize_answer` / `parse_word` | 无 / docx 文件 | 秒级 |
| L2 节点 | `review_hitl.py` / `nodes.py` 自测 | DB + LLM | 秒–分钟 |
| L3 API | Swagger / curl / 健康冒烟 | 后端 + JWT | 秒级 |
| L4 E2E | `veriry_exam_e2e.py` | 后端 + DB + LLM + docx | 1–3 分钟 |

---

### 10.2 L1 离线单元测试

#### （1）LangGraph 图编译 — `graph.py`

```bash
python -m backend.agents.exam.graph
```

**预期输出**：

```
图编译成功
节点列表： ['parse_word', 'load_questions_meta', 'run_three_tracks', ...]
```

#### （2）客观题答案标准化

```python
from backend.agents.exam.nodes import _normalize_answer

assert _normalize_answer("A, B, C") == "ABC"
assert _normalize_answer("bca") == "ABC"      # 多选顺序无关
assert _normalize_answer(" a ") == "A"
print("规则引擎测试通过")
```

#### （3）Word 解析 — `parse_word_node`

需准备符合题头格式的 `.docx`：

```python
import asyncio
from backend.agents.exam.nodes import parse_word_node

async def test():
    result = await parse_word_node({"word_file_path": "path/to/answer.docx"})
    for q in result["parsed_questions"]:
        print(f"题{q['question_no']}: {q['student_answer'][:50]}...")

asyncio.run(test())
```

**Word 格式要求**：

- 题头：`第1题` / `Q.1` / `题目1`
- 答案：`答：XXX` 或直接文本
- 代码题：用 ` ``` ` 代码块包裹

---

### 10.3 L2 节点级测试

#### （1）HitL interrupt — `review_hitl.py`

独立测试 `teacher_review_node` 的 approve / modify 流程：

```bash
python -m backend.agents.exam.review_hitl
```

**预期**：图在 interrupt 暂停 → `Command(resume=decision)` 恢复 → `teacher_decision` 写入 State

#### （2）完整节点链 — `nodes.py` 自测

`nodes.py` 底部 `if __name__ == '__main__'` 提供了逐节点测试入口（取消注释对应块）：

| 测试目标 | 依赖 |
|---------|------|
| `parse_word_node` | `.docx` 文件 |
| `load_questions_meta_node` | DB + exam_id |
| `_run_objective_track` | 合并后的 parsed_questions |
| `_review_one_subjective` | LLM |
| `_run_code_track` | LLM |
| `run_three_tracks_node` | DB + docx + LLM |
| `apply_teacher_decision_node` | 模拟 pre_review_summary |
| `publish_results_node` | DB + submission_id |

---

### 10.4 L3 API 接口测试

#### 10.4.1 健康冒烟

```bash
python scripts/manual_tests/test_all_agents_health.py
```

**预期**：`Exam Agent: ✅`（测试 `GET /exam/submissions`）

#### 10.4.2 功能点测试矩阵

| 功能点 | 方法 | 路径 | 角色 | 测试输入 | 预期结果 |
|--------|------|------|------|---------|---------|
| 提交试卷 | POST | `/exam/submit` | 学员 | exam_id + .docx | `202`，`status=ai_processing` |
| 格式校验 | POST | `/exam/submit` | 学员 | `.pdf` 文件 | `400`，仅支持 docx |
| 试卷不存在 | POST | `/exam/submit` | 学员 | 无效 exam_id | `400` |
| 重复提交 | POST | `/exam/submit` | 学员 | 已 published 的卷 | `409` |
| 我的提交列表 | GET | `/exam/my-submissions` | 学员 | Bearer Token | `200`，items 列表 |
| 查询状态 | GET | `/exam/my-submissions/{id}` | 学员 | submission_id | processing / pending / published |
| 待确认列表 | GET | `/exam/pending-reviews` | 教师 | Bearer Token | pending 条目 |
| 预批改详情 | GET | `/exam/submissions/{id}/review` | 教师 | submission_id | pre_review_summary |
| 批准发布 | POST | `/exam/submissions/{id}/confirm` | 教师 | `action=approve` | `status=published` |
| 修改发布 | POST | `/exam/submissions/{id}/confirm` | 教师 | `action=modify` + modifications | 分数被覆盖 |
| 非法 action | POST | `/confirm` | 教师 | `action=reject` | `400` |
| 未鉴权 | POST | `/exam/submit` | - | 无 Token | `401` |

#### 10.4.3 curl 示例

**学员提交**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/exam/submit \
  -H "Authorization: Bearer <student_token>" \
  -F "exam_id=e0000001-0000-0000-0000-000000000001" \
  -F "file=@/path/to/answer.docx"
```

**教师批准**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/exam/submissions/<submission_id>/confirm \
  -H "Authorization: Bearer <teacher_token>" \
  -H "Content-Type: application/json" \
  -d "{\"action\":\"approve\",\"modifications\":[]}"
```

**教师修改某题分数**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/exam/submissions/<submission_id>/confirm \
  -H "Authorization: Bearer <teacher_token>" \
  -H "Content-Type: application/json" \
  -d "{\"action\":\"modify\",\"modifications\":[{\"question_id\":\"<qid>\",\"new_score\":8,\"comment\":\"调高分数\"}]}"
```

#### 10.4.4 Swagger 手动测试

1. 打开 `http://127.0.0.1:8000/docs` → 标签「试卷批改」
2. 分别用 student01 / teacher01 登录获取 Token
3. 按 7.5 节流程逐步测试六个接口

---

### 10.5 L4 端到端测试（完整 HitL 链路）

#### 脚本：`backend/api/v1/veriry_exam_e2e.py`

修改文件顶部配置：

```python
EXAM_ID   = "e0000001-0000-0000-0000-000000000001"
DOCX_PATH = "e:/path/to/student_answer.docx"   # ← 改为本地 docx 路径
STUDENT_UN = "student01"
TEACHER_UN = "teacher01"
```

```bash
python backend/api/v1/veriry_exam_e2e.py
```

**预期流程（8 步）**：

```
① 学员登录
② 提交试卷 → submission_id
③ 轮询至 pending_review（AI 批改完成）
④ 教师登录
⑤ 查看待确认列表
⑥ 查看预批改详情（总分 + 薄弱点）
⑦ 教师 modify/approve 发布
⑧ 学员查询 published 最终结果
  端到端测试全部通过 ✅
```

---

### 10.6 Agent 流水线各节点测试对照

| 节点 | 测试方式 | 需 LLM | 需 DB | 验证要点 |
|------|---------|--------|-------|---------|
| `parse_word` | L1 docx 测试 | 否 | 否 | 题号 + 答案非空 |
| `load_questions_meta` | L2 / E2E | 否 | **是** | parsed_questions 与 DB 对齐 |
| `run_three_tracks` | L2 / E2E | **是** | 是 | 三轨均有结果 |
| `aggregate_results` | E2E | 否 | 否 | total_score / needs_review_count |
| `analyze_weak_points` | E2E | **是** | 否 | weak_points 非空（有失分时） |
| `notify_teacher` | E2E | 否 | **是** | status → pending_review |
| `teacher_review` | review_hitl / E2E | 否 | 否 | interrupt 暂停可恢复 |
| `apply_teacher_decision` | L2 / E2E | 否 | 否 | modify 覆盖 final_score |
| `publish_results` | E2E | 否 | **是** | exam_reviews 有记录 + published |

---

### 10.7 后端日志关键字（测试失败时排查）

| 日志关键字 | 含义 |
|-----------|------|
| `exam.submitted` | 提交已受理，后台任务启动 |
| `parse_word.done` | Word 解析成功 |
| `parse_word.failed` | Word 解析失败（降级空列表） |
| `load_questions_meta.done` | 题目元数据加载完成 |
| `three_tracks.start` / `.done` | 三轨批改开始/完成 |
| `three_tracks.*_failed` | 某一轨异常 |
| `aggregate_results.done` | 汇总完成 |
| `analyze_weak_points.done` | 薄弱点分析完成 |
| `notify_teacher.done` | 状态 → pending_review |
| `teacher_review.resumed` | 教师 confirm 后图恢复 |
| `apply_teacher_decision.done` | 教师决策已合并 |
| `publish_results.done` | 结果已发布 |
| `exam.background_task_failed` | 后台批改异常 |
| `exam.confirm_failed` | 教师 confirm 失败 |

---

### 10.8 前端联调测试（可选）

```bash
cd frontend && npm run dev
```

| 页面 | 路径 | 角色 | 测试操作 |
|------|------|------|---------|
| 试卷提交 | `/exam` | 学员 | 选择试卷 → 上传 docx → 等待批改 |
| 批改结果 | `/exam/result/:id` | 学员 | 查看 published 后的逐题得分 |
| 教师审核 | `/teacher/exam-review` | 教师 | 待确认列表 → 查看 AI 预批 → approve/modify |

前端 API 封装见 `frontend/src/api/exam.ts`。

---

### 10.9 完整测试实操手册（手把手 · HitL 全链路）

#### 场景 A：Swagger 八步手测（学员 + 教师，约 2~5 分钟）

| 步骤 | 角色 | 操作 | 预期 |
|------|------|------|------|
| 1 | 学员 | login student01 | 200 |
| 2 | 学员 | `POST /exam/submit` 上传 docx | **202**，status=ai_processing |
| 3 | 学员 | 每 5s 轮询 `GET /my-submissions/{id}` | → pending_review |
| 4 | 教师 | login teacher01 | 200 |
| 5 | 教师 | `GET /pending-reviews` | items 含刚提交记录 |
| 6 | 教师 | `GET /submissions/{id}/review` | pre_review_summary 有总分 |
| 7 | 教师 | `POST /submissions/{id}/confirm` action=approve | status=published |
| 8 | 学员 | 再次查询 submission | 可见 final_score、逐题得分 |

**学员提交请求样例**：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/exam/submit \
  -H "Authorization: Bearer <student_token>" \
  -F "exam_id=e0000001-0000-0000-0000-000000000001" \
  -F "file=@backend/agents/exam/student_answer.docx"
```

**提交成功响应样例（202）**：

```json
{
  "submission_id": "s1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "exam_id": "e0000001-0000-0000-0000-000000000001",
  "status": "ai_processing",
  "message": "试卷已提交，AI 正在批改中……"
}
```

**AI 批改完成响应样例（学员轮询，status=pending_review）**：

```json
{
  "submission_id": "s1b2c3d4-...",
  "status": "pending_review",
  "exam_title": "Java 基础测试卷",
  "pre_review": {
    "total_score": 72,
    "full_score": 100,
    "score_rate": 0.72,
    "needs_review_count": 2
  }
}
```

**教师预批改详情样例（节选）**：

```json
{
  "submission_id": "s1b2c3d4-...",
  "student_name": "张三",
  "pre_review_summary": {
    "total_score": 72,
    "full_score": 100,
    "score_rate": 0.72,
    "needs_review_count": 2,
    "objective_score": 30,
    "subjective_score": 28,
    "code_score": 14
  },
  "question_results": [
    {
      "question_no": 1,
      "question_type": "single_choice",
      "student_answer": "A",
      "correct_answer": "A",
      "score": 5,
      "full_score": 5,
      "is_correct": true,
      "ai_comment": null
    },
    {
      "question_no": 5,
      "question_type": "subjective",
      "student_answer": "面向对象……",
      "score": 6,
      "full_score": 10,
      "needs_review": true,
      "ai_comment": "要点覆盖不全，缺少多态举例"
    }
  ],
  "weak_points": [
    {"tag": "面向对象", "wrong_count": 1, "suggestion": "复习封装/继承/多态"}
  ]
}
```

**教师批准发布请求**：

```json
POST /api/v1/exam/submissions/{submission_id}/confirm
Authorization: Bearer <teacher_token>
Content-Type: application/json

{
  "action": "approve",
  "modifications": []
}
```

**教师修改分数请求**：

```json
{
  "action": "modify",
  "modifications": [
    {
      "question_id": "q0000005-0000-0000-0000-000000000005",
      "new_score": 8,
      "comment": "补充了多态示例，酌情加分"
    }
  ]
}
```

**发布后学员查询样例**：

```json
{
  "submission_id": "s1b2c3d4-...",
  "status": "published",
  "final_score": 74,
  "full_score": 100,
  "published_at": "2026-08-19T14:30:00"
}
```

---

#### 场景 B：Python httpx 可复制脚本（完整 HitL）

保存为 `tmp_test_exam.py`：

```python
"""Exam Agent HitL 全链路 — python tmp_test_exam.py"""
import time
import httpx

BASE    = "http://127.0.0.1:8000/api/v1"
EXAM_ID = "e0000001-0000-0000-0000-000000000001"
DOCX    = r"backend\agents\exam\student_answer.docx"

def login(c, user, pwd):
    r = c.post(f"{BASE}/auth/login", json={"username": user, "password": pwd})
    return r.json()["access_token"]

def main():
    with httpx.Client(trust_env=False, timeout=60.0) as c:
        st = login(c, "student01", "Student@123456")
        sh = {"Authorization": f"Bearer {st}"}

        with open(DOCX, "rb") as f:
            r = c.post(f"{BASE}/exam/submit", headers=sh,
                       data={"exam_id": EXAM_ID},
                       files={"file": ("answer.docx", f, "application/octet-stream")})
        assert r.status_code == 202, r.text
        sid = r.json()["submission_id"]
        print(f"[OK] 提交 submission_id={sid}")

        for i in range(24):
            time.sleep(5)
            r = c.get(f"{BASE}/exam/my-submissions/{sid}", headers=sh)
            status = r.json()["status"]
            print(f"  轮询 #{i+1}: {status}")
            if status in ("pending_review", "published"):
                break
        else:
            print("[FAIL] AI 批改超时"); return

        tt = login(c, "teacher01", "Teacher@123456")
        th = {"Authorization": f"Bearer {tt}"}

        r = c.get(f"{BASE}/exam/pending-reviews", headers=th)
        print(f"[OK] 待确认 {r.json()['total']} 条")

        r = c.get(f"{BASE}/exam/submissions/{sid}/review", headers=th)
        summary = r.json()["pre_review_summary"]
        print(f"[OK] AI 总分 {summary['total_score']}/{summary['full_score']}")

        r = c.post(f"{BASE}/exam/submissions/{sid}/confirm", headers=th,
                   json={"action": "approve", "modifications": []})
        r.raise_for_status()
        print(f"[OK] 发布 status={r.json()['status']}")

        r = c.get(f"{BASE}/exam/my-submissions/{sid}", headers=sh)
        print(f"[OK] 学员最终分={r.json().get('final_score')}")

if __name__ == "__main__":
    main()
```

---

#### 场景 C：异常用例测试样例

| 用例 | 操作 | 预期 |
|------|------|------|
| 错误格式 | 上传 `.pdf` | 400 仅支持 docx |
| 无效 exam_id | 随机 UUID | 400 试卷不存在 |
| 重复提交 | 对已 published 再提交 | 409 |
| 非法 action | confirm 传 reject | 400 |
| 学员越权 | 学员调 pending-reviews | 403 |

---

#### 场景 D：验收 Checklist

```
□ seed_standard_exam 成功，exam_id 可查
□ 学员 submit 返回 202
□ 轮询至 pending_review（≤ 120s）
□ 教师 pending-reviews 可见记录
□ confirm approve 后 status=published
□ 学员可见 final_score
□ L4 veriry_exam_e2e.py 八步全部通过
□ 日志 有 publish_results.done，无 background_task_failed
```

---

*文档生成时间：2026-08-19*
