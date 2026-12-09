# backend/agents/resume/nodes.py
"""
简历审查 LangGraph 流水线 —— 节点实现。

每个节点是一个 async 函数：
  - 入参：ResumeState（整条流水线共享的 TypedDict 状态）
  - 返回：dict 片段，由 LangGraph 合并（reduce）进 state

节点执行顺序（与图定义一致）：
  ① upload_to_minio     → 本地模式空跑（生产可接对象存储上传）
  ② download_pdf        → 本地模式空跑（生产可从对象存储下载）
  ③ extract_text        → PDF 文本提取（双栏启发式 + 线程池）
  ④ extract_structured  → LLM 结构化抽取（JSON mode + Pydantic 校验）
  ⑤ run_six_dimensions  → 六维度并行评审 + 加权综合分
  ⑥ diagnose_issues     → Think 前置推理 + 问题清单（按优先级排序）
  ⑦ generate_summary    → 面向学员的整体评价
  ⑧ save_results        → 写库（JSONB）+ 清理临时 PDF
"""

# ── 标准库 ──
import asyncio  # 事件循环：线程池执行、gather 并行、sleep 重试
import json     # JSON 序列化/反序列化（LLM 返回解析、入库 JSONB）
import os       # 路径判断、删除临时 PDF

# ── 第三方库 ──
from langchain_core.messages import HumanMessage, SystemMessage  # 系统人设 + 用户提示
from sqlalchemy import text                                      # 原生 SQL（UPDATE resume_reviews）

# ── 本项目：状态与结构化输出 Schema ──
from backend.agents.resume.state import (
    ResumeState,       # TypedDict：流水线共享状态
    ResumeStructured,  # Pydantic：简历结构化字段
    DimensionScore,    # Pydantic：单维度评分
    IssueList,         # Pydantic：问题诊断清单
    ResumeSummary,     # Pydantic：整体评价
)
# ── 本项目：各节点 Prompt 模板 ──
from backend.agents.resume.prompts import (
    SYSTEM_PROMPT,              # 系统人设（职业顾问）
    EXTRACT_STRUCTURED_PROMPT,  # 结构化提取
    DIMENSION_REVIEW_PROMPTS,   # 六维度评审（按 key 取模板）
    DIAGNOSE_ISSUES_PROMPT,     # 问题诊断
    GENERATE_SUMMARY_PROMPT,    # 整体评价
    DIAGNOSE_THINK_PROMPT,      # 诊断前「先想后答」
)
# ── 本项目：基础设施 ──
from backend.core.llm_factory import get_structured_llm, get_llm  # 普通 LLM / 带 Schema 的结构化 LLM
from backend.core.logger import get_logger                       # 结构化日志
from backend.dependencies import AsyncSessionLocal               # SQLAlchemy 异步 Session 工厂

logger = get_logger(__name__)  # 模块级 logger；__name__ 即包路径，便于按模块过滤


# ═══════════════════════════════════════════════════════════════════════════
# 六维度定义（名称 / 权重 / 评分侧重）
# 权重之和必须 = 1.0；run_six_dimensions_node 按 weight 计算加权综合分
# ═══════════════════════════════════════════════════════════════════════════
SIX_DIMENSIONS = [
    {
        "key": "project_depth",
        "name": "项目深度",
        "weight": 0.30,  # 权重最高：项目是否写得深
        "focus": "项目描述是否有量化数据、技术选型理由、个人贡献、难点解决",
    },
    {
        "key": "tech_match",
        "name": "技术匹配度",
        "weight": 0.25,  # 技术栈是否对上目标岗
        "focus": "技术栈是否与目标岗位匹配，技能描述是否有层次（熟练/了解/掌握）",
    },
    {
        "key": "expression",
        "name": "表达规范性",
        "weight": 0.15,  # 写法是否规范、好读
        "focus": "动词开头、STAR 结构、无错别字、无主语省略歧义",
    },
    {
        "key": "structure",
        "name": "简历结构",
        "weight": 0.15,  # 模块顺序与信息密度
        "focus": "模块完整性、排版逻辑、信息密度、重要内容是否放前面",
    },
    {
        "key": "quantification",
        "name": "量化程度",
        "weight": 0.10,  # 有没有数字指标
        "focus": "性能指标、用户量、优化幅度等量化数据的使用情况",
    },
    {
        "key": "authenticity",
        "name": "真实可信度",
        "weight": 0.05,  # 描述与年限是否匹配
        "focus": "表述是否夸大、技术深度描述是否与经验年限匹配、时间线是否合理",
    },
]


# ═══════════════════════════════════════════════════════════════════════════
# 节点①：upload_to_minio —— 本地模式空跑
# 生产若接 MinIO/OSS，可在此上传 PDF；当前文件已在本地，直接跳过以对齐图结构
# ═══════════════════════════════════════════════════════════════════════════
async def upload_to_minio_node(state: ResumeState) -> dict:
    """文件已在本地，无需上传对象存储，直接跳过。

    Args:
        state: 流水线状态（至少含 review_id）

    Returns:
        空 dict：不修改 state 任何字段
    """
    logger.info(
        "upload_to_minio.skip",
        review_id=state["review_id"],  # 关联本次审查任务 ID
        reason="local_mode",           # 跳过原因：本地模式
    )
    return {}


# ═══════════════════════════════════════════════════════════════════════════
# 节点②：download_pdf —— 本地模式空跑
# 生产可从对象存储下载到本地临时路径；当前 pdf_local_path 已就绪，直接跳过
# ═══════════════════════════════════════════════════════════════════════════
async def download_pdf_node(state: ResumeState) -> dict:
    """文件已在 pdf_local_path，无需下载，直接跳过。

    Args:
        state: 流水线状态（至少含 review_id）

    Returns:
        空 dict：不修改 state 任何字段
    """
    logger.info(
        "download_pdf.skip",
        review_id=state["review_id"],
        reason="local_file_exists",
    )
    return {}


# ═══════════════════════════════════════════════════════════════════════════
# 节点③辅助：同步 PDF 文本提取（供线程池调用）
#
# 为何单独抽同步函数：
#   PyMuPDF(fitz) 的 open / get_text 是 CPU+I/O 阻塞调用，不能直接在 async
#   协程里跑，否则会卡住整个事件循环。extract_text_node 通过
#   loop.run_in_executor 把本函数丢进线程池执行。
#
# 双栏处理动机：
#   很多简历是左右双栏排版。若按「从上到下、从左到右」默认阅读顺序，
#   会把左栏第1行和右栏第1行交错拼在一起，语义乱序。本函数用几何中线
#   把块分成左/右栏，先读完左栏再读右栏，各自按 y 坐标从上到下排序。
# ═══════════════════════════════════════════════════════════════════════════
def _sync_extract_text(pdf_path: str) -> dict:
    """同步 PDF 文本提取（线程池中运行），处理双栏布局。

    流程：
      1. 用 PyMuPDF(fitz) 打开 PDF
      2. 逐页取文字块（blocks），过滤非文字类型
      3. 按页面中线判断是否双栏；双栏则左栏再右栏、各自按 y 排序
      4. 用 ---PAGE BREAK--- 拼接各页，保留页界信息给下游 LLM

    Args:
        pdf_path: 本地 PDF 绝对/相对路径

    Returns:
        {"raw_text": str, "page_count": int}
        - raw_text: 全文，页与页之间用 ---PAGE BREAK--- 分隔
        - page_count: 文档总页数
    """
    # 延迟导入：只有真正执行 PDF 解析时才依赖 PyMuPDF，
    # 避免 import nodes 或跑无关单测时因未安装 fitz 而直接失败
    import fitz

    # 打开本地 PDF；路径无效或文件损坏时会抛异常，由外层 async 节点捕获
    doc = fitz.open(pdf_path)
    page_count = len(doc)  # 总页数，写回 state 供 API / 前端展示
    all_text_parts = []    # 逐页文本；循环结束后用分页标记 join

    for page in doc:
        # ── 步骤 A：块级提取 ──
        # get_text("blocks") 返回列表，每项元组结构为：
        #   (x0, y0, x1, y1, text, block_no, type)
        #   - x0,y0 / x1,y1：块的左上角 / 右下角坐标（PDF 点）
        #   - text：块内文字
        #   - block_no：块序号
        #   - type：0=文字，1=图片；其余类型忽略
        blocks = page.get_text("blocks")
        text_blocks = [b for b in blocks if b[6] == 0]  # 只保留文字块
        if not text_blocks:
            # 本页无文字：常见于纯图页、扫描件、空白页 → 跳过，不往 all_text_parts 塞空串
            continue

        # ── 步骤 B：几何中线，用于左右栏划分 ──
        page_width = page.rect.width   # 页面宽度（点）
        midpoint = page_width / 2      # 几何中线：默认左右各半

        # b[0] 是块左上角 x。减 20 点容差，避免贴中线的块因浮点/排版抖动
        # 在 left/right 之间来回跳，导致同一栏内容被拆散
        left_blocks = [b for b in text_blocks if b[0] < midpoint - 20]
        right_blocks = [b for b in text_blocks if b[0] >= midpoint - 20]

        # ── 步骤 C：启发式判定是否双栏 ──
        # 条件同时满足才当双栏，否则按单栏处理，降低误判：
        #   1) 左栏至少 2 块（排除偶然落在左侧的页眉等）
        #   2) 右栏至少 2 块
        #   3) 右栏块数占全文块数 > 30%（排除「几乎全在左、右边只有装饰」的单栏）
        # max(..., 1) 防止 text_blocks 为空时除零（理论上前面已 continue，此处防御）
        is_two_column = (
            len(left_blocks) >= 2
            and len(right_blocks) >= 2
            and len(right_blocks) / max(len(text_blocks), 1) > 0.3
        )

        if is_two_column:
            # ── 步骤 D1：双栏阅读顺序 = 左栏整列 → 右栏整列 ──
            # 各自按 y0（b[1]）升序 = 从上到下；不要按「同行左右交错」拼
            left_sorted = sorted(left_blocks, key=lambda b: b[1])
            right_sorted = sorted(right_blocks, key=lambda b: b[1])
            # b[4] 是文本；strip 后丢弃纯空白块，块与块之间用换行连接
            page_text = (
                "\n".join(b[4].strip() for b in left_sorted if b[4].strip())
                + "\n"
                + "\n".join(b[4].strip() for b in right_sorted if b[4].strip())
            )
        else:
            # ── 步骤 D2：单栏 = 整页所有文字块按 y 从上到下 ──
            sorted_blocks = sorted(text_blocks, key=lambda b: b[1])
            page_text = "\n".join(
                b[4].strip() for b in sorted_blocks if b[4].strip()
            )

        all_text_parts.append(page_text)  # 收集本页最终文本

    # 显式关闭：释放文件句柄与底层 C 资源（不要只依赖 GC）
    doc.close()

    # ── 步骤 E：跨页拼接 ──
    # 用显式标记分隔，下游 LLM / 调试日志仍能感知「这里换页了」，
    # 比直接 "\n\n".join 更不容易把跨页内容误当成同一段
    raw_text = "\n\n---PAGE BREAK---\n\n".join(all_text_parts)
    return {"raw_text": raw_text, "page_count": page_count}


# ═══════════════════════════════════════════════════════════════════════════
# 节点③：extract_text —— PDF 文本提取（双栏处理 + 线程池）
#
# 在图中的位置：download_pdf → 【本节点】 → extract_structured
# 职责：把 pdf_local_path 转成 raw_text + page_count，供后续 LLM 节点消费。
# 本节点不做 LLM 调用；真正的解析逻辑在 _sync_extract_text。
# ═══════════════════════════════════════════════════════════════════════════
async def extract_text_node(state: ResumeState) -> dict:
    """异步节点：把阻塞的 fitz 解析丢进线程池，避免卡住事件循环。

    为何不用直接 await 同步解析：
      fitz 无原生 async API。若在协程里同步调用 _sync_extract_text，
      解析大 PDF 时会阻塞事件循环，拖慢同进程其他请求。
      run_in_executor 把 CPU/磁盘密集工作放到线程池，主循环可继续调度。

    Args:
        state: 需含 pdf_local_path（上游 download / 调用方已写入）

    Returns:
        {"raw_text": str, "page_count": int}，由 LangGraph 合并进 state
        - raw_text：下游 extract_structured / 六维评审 / 诊断都会读
        - page_count：写库或前端展示用

    Raises:
        Exception: 文件不存在、PDF 损坏、fitz 异常等；
                   本节点记录 error 日志后原样向上抛，
                   由 LangGraph / API 层决定是否中断整条流水线。
    """
    # TODO 1.从共享状态取本地 PDF 路径；本地模式下一般由 API 上传后写入
    pdf_path = state["pdf_local_path"]

    try:
        # TODO 2.异步实现简历的抽取（输入：文件路径；输出：非结构化文本）
        # todo 2.1 获取当前正在运行的事件循环（必须在 async 函数内调用）
        loop = asyncio.get_running_loop()

        # todo 2.2 把同步函数丢进默认 ThreadPoolExecutor：
        #   第 1 参 None → 使用 loop 默认线程池（不必自建 executor）
        #   第 2 参 _sync_extract_text → 要在线程里跑的可调用对象
        #   第 3 参 pdf_path → 传给该函数的唯一位置参数
        # await 会挂起本协程直到线程池任务完成，但不阻塞事件循环里的其他协程
        result = await loop.run_in_executor(None, _sync_extract_text, pdf_path)

        # 解包线程池返回的 dict（结构见 _sync_extract_text 的 Returns）
        raw_text, page_count = result["raw_text"], result["page_count"]

        # 质量预警：文本过短通常意味着扫描件/图片型 PDF（无文字层），
        # 后续 LLM 几乎抽不到有效信息。此处只打 warning，不 raise，
        # 让流水线继续跑完，由下游降级或人工复核处理
        if len(raw_text.strip()) < 200:
            logger.warning(
                "extract_text.text_too_short",
                text_length=len(raw_text.strip()),
            )

        # 成功打点：页数 + 全文长度，便于排查「解析成功但内容偏少」等问题
        logger.info(
            "extract_text.done",
            page_count=page_count,
            text_length=len(raw_text),
        )
        # TODO 3.更新状态
        # 返回片段 dict：LangGraph 会 merge 进 ResumeState
        # （等价于 state["raw_text"]=...; state["page_count"]=...）
        return {"raw_text": raw_text, "page_count": page_count}

    except Exception as e:
        # 统一记录失败原因（路径错误、加密 PDF、文件损坏等），再向上抛
        # 不在本节点吞掉异常，避免后续节点带着空 raw_text「静默跑坏」
        logger.error("extract_text.failed", error=str(e))
        raise


# ═══════════════════════════════════════════════════════════════════════════
# 节点④：extract_structured —— LLM 结构化提取（JSON mode + Pydantic）
# 比 Function Calling 更稳定；失败最多重试 2 次，仍失败则降级为空壳结构
# ═══════════════════════════════════════════════════════════════════════════
async def extract_structured_node(state: ResumeState) -> dict:
    """用 JSON mode 把简历全文提取成结构化字段。

    流程：
      1. 原文截断到 4000 字（控 token / 上下文窗口）
      2. 填入 EXTRACT_STRUCTURED_PROMPT，temperature=0 保证抽取稳定
      3. 解析返回：剥 markdown 代码围栏 → json.loads → ResumeStructured 校验
      4. 最多 2 次尝试；全失败则 name="未能提取"，保证下游不崩

    Args:
        state: 需含 raw_text

    Returns:
        {"structured": dict}，写入 state["structured"]
    """
    # TODO 1.从状态里取数据
    raw_text = state["raw_text"]
    # 超长截断：控制 token 成本与模型上下文窗口
    text_for_llm = raw_text[:4000] if len(raw_text) > 4000 else raw_text

    # TODO 2.实现节点的核心逻辑
    # todo 2.1 封装提示词
    prompt = EXTRACT_STRUCTURED_PROMPT.format(resume_text=text_for_llm)
    # todo 2.2 实例化LLM
    llm = get_llm("resume", temperature=0)  # temperature=0：抽取要稳定、少发挥

    structured_dict = None  # 成功解析后的字典；失败保持 None 走降级
    last_error = None       # 记录最后一次错误，便于 fallback 日志
    # todo 2.3 重试机制
    for attempt in range(2):  # 最多尝试 2 次（首次失败 sleep 后重试）
        try:
            # todo 2.4 调用LLM
            response = await llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])

            # 兼容不同返回类型：优先取 .content，否则转成字符串
            content = (
                response.content if hasattr(response, "content") else str(response)
            ).strip()

            # 只预览前 200 字，避免日志过大
            logger.debug(
                "extract_structured.raw_response",
                attempt=attempt,
                content_preview=content[:200],
            )

            # 若模型包了 markdown 代码块（```json ... ```），剥掉围栏只留 JSON 本体
            if "```" in content:
                blocks = content.split("```")
                # 奇数下标块是代码内容：blocks[1], blocks[3], ...
                for block in blocks[1::2]:
                    block = block.strip()
                    if block.startswith("json"):
                        block = block[4:].strip()  # 去掉语言标记 "json"
                    content = block  # 用第一个代码块作为待解析内容
                    break

            raw_dict = json.loads(content)  # 字符串 → Python dict
            # Pydantic 校验字段类型/缺省，再 model_dump 成普通 dict 写入 state
            structured_dict = ResumeStructured(**raw_dict).model_dump()
            break  # 成功则跳出重试循环

        except json.JSONDecodeError as e:
            # 返回不是合法 JSON
            last_error = f"JSON parse failed: {e} | raw={content[:300]}"
            logger.warning(
                "extract_structured.json_error",
                attempt=attempt,
                error=last_error,
            )
            if attempt == 0:
                await asyncio.sleep(1)

        except Exception as e:
            # 其他异常（网络、校验等）
            last_error = f"{type(e).__name__}: {e}"
            logger.warning(
                "extract_structured.error",
                attempt=attempt,
                error=last_error,
            )
            if attempt == 0:
                await asyncio.sleep(1)

    if structured_dict is None:
        # 两次都失败：降级为空壳结构，保证下游节点仍可运行
        logger.warning("extract_structured.fallback", last_error=last_error)
        structured_dict = ResumeStructured(name="未能提取").model_dump()

    logger.info(
        "extract_structured.done",
        name=structured_dict.get("name", ""),
        projects_count=len(structured_dict.get("projects", [])),
    )
    # TODO 3.更新状态
    return {"structured": structured_dict}


# ═══════════════════════════════════════════════════════════════════════════
# 节点⑤：run_six_dimensions —— 六维度并行评审
# asyncio.gather 同时评六个维度；加权综合分 = Σ(分数 × 权重)
# ═══════════════════════════════════════════════════════════════════════════
async def run_six_dimensions_node(state: ResumeState) -> dict:
    """六维度并行评审，并计算加权综合分。

    流程：
      1. 用结构化结果生成浓缩摘要（省 token）
      2. 为每个维度建协程：填 Prompt → 结构化 LLM(DimensionScore) → 补齐元数据
      3. gather 并行等待；单维失败最多重试 1 次，仍失败则降级为默认分 50
      4. 按 weight 加权求和，四舍五入到 2 位小数

    Args:
        state: 需含 raw_text；structured 可选

    Returns:
        {"dimension_scores": list[dict], "weighted_score": float}
    """
    raw_text = state["raw_text"]
    structured = state.get("structured") or {}
    # TODO 功能点1：浓缩摘要
    structured_summary = _build_structured_summary(structured)  # 浓缩摘要，省 token
    # TODO 功能点2：单个维度评分异步函数的实现
    async def review_one_dimension(dim: dict) -> dict:
        """内部协程：评审单个维度；失败则返回降级分。

        Args:
            dim: SIX_DIMENSIONS 中的一项（含 key/name/weight/focus）

        Returns:
            含 score/issues/suggestions 及维度元数据的 dict
        """
        # todo 1.根据维度名，从提示词映射字典，取出对应的prompt
        prompt_template = DIMENSION_REVIEW_PROMPTS.get(dim["key"], "")
        if not prompt_template:
            # 找不到模板：直接降级，避免空提示调用 LLM
            return _empty_dimension_score(dim)
        # todo 2.封装prompt
        # 填充占位符：原文截断 3000、摘要、本维度 focus
        prompt = prompt_template.format(
            resume_text=raw_text[:3000],
            structured_summary=structured_summary,
            focus=dim["focus"],
        )
        # todo 3.调用LLM
        # todo 3.1 调用之前，设置重试机制（最多重试3次）
        for attempt in range(2):  # 单维度最多 2 次尝试
            try:
                # todo 3.2 绑定 DimensionScore Schema，让 LLM 输出可校验的结构化对象
                structured_llm = get_structured_llm("resume", DimensionScore)
                # todo 3.3 使用绑定数据模型的LLM，调用prompt
                result: DimensionScore = await structured_llm.ainvoke([
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=prompt),
                ])
                # todo 3.4 把LLM结构化的输出（Pydantic数据模型） 转成字典
                d = result.model_dump()  # Pydantic → dict
                # 补齐维度元数据：中文名、权重、英文 key（Schema 里可能没有）
                d["dimension"], d["weight"], d["key"] = (
                    dim["name"],
                    dim["weight"],
                    dim["key"],
                )
                return d
            except Exception as e:
                if attempt == 0:
                    logger.warning(
                        "six_dimensions.dimension_retry",
                        dimension=dim["name"],
                        error=str(e),
                    )
                    await asyncio.sleep(1)
                else:
                    # 第二次仍失败：该维度降级为默认分
                    logger.warning(
                        "six_dimensions.dimension_failed",
                        dimension=dim["name"],
                        error=str(e),
                    )
                    return _empty_dimension_score(dim)

    # TODO 功能点3：为六个维度各建一个协程任务，并行执行
    tasks = [review_one_dimension(dim) for dim in SIX_DIMENSIONS]
    dimension_scores = await asyncio.gather(*tasks)

    # TODO 功能点4；加权综合分 = Σ(分数 × 权重)
    weighted_score = sum(d["score"] * d["weight"] for d in dimension_scores)

    logger.info(
        "six_dimensions.done",
        weighted_score=round(weighted_score, 2),
        scores={d["key"]: d["score"] for d in dimension_scores},  # 各维度原始分一览
    )
    return {
        "dimension_scores": list(dimension_scores),  # list() 确保可序列化的普通列表
        "weighted_score": round(weighted_score, 2),
    }


def _build_structured_summary(structured: dict) -> str:
    """把结构化数据浓缩成几行摘要，供评审/诊断 Prompt 使用（省 token）。

    只取关键字段：姓名、求职意向、第一条学历、前 10 技能、前 3 项目名、工作经历段数。
    若结构化全空：返回提示语，引导评审方改看原文。

    Args:
        structured: state["structured"]，可能为空 dict

    Returns:
        多行摘要字符串
    """
    lines = []
    if structured.get("name"):
        lines.append(f"姓名：{structured['name']}")
    if structured.get("target_position"):
        lines.append(f"求职意向：{structured['target_position']}")
    if structured.get("education"):
        edu = structured["education"][0]  # 只取第一条学历作「最高学历」示意
        lines.append(
            f"最高学历：{edu.get('school', '')} {edu.get('major', '')} {edu.get('degree', '')}"
        )
    if structured.get("skills_list"):
        # 技能最多列 10 个，避免摘要过长
        lines.append(f"技术栈：{', '.join(structured['skills_list'][:10])}")
    if structured.get("projects"):
        proj_names = [p.get("name", "") for p in structured["projects"]]
        lines.append(
            f"项目数量：{len(structured['projects'])} 个（{', '.join(proj_names[:3])}）"
        )
    if structured.get("work_experience"):
        lines.append(f"工作经历：{len(structured['work_experience'])} 段")
    return "\n".join(lines) if lines else "（结构化提取失败，请基于原文评审）"


def _empty_dimension_score(dim: dict) -> dict:
    """维度评审失败时的降级结果。

    score=50 为中性分，避免拖垮或虚高综合分；issues 明确告知下游这是失败降级。

    Args:
        dim: SIX_DIMENSIONS 中的一项

    Returns:
        与正常维度评分同结构的 dict
    """
    return {
        "key": dim["key"],
        "dimension": dim["name"],
        "score": 50,
        "weight": dim["weight"],  # 保留原权重，加权公式仍可用
        "issues": ["该维度评审失败，建议人工复核"],
        "suggestions": [],
    }


# ═══════════════════════════════════════════════════════════════════════════
# 节点⑥：diagnose_issues —— 逐条问题诊断
# 汇总维度问题 → Think 前置推理 → 结构化生成问题清单 → 按优先级排序
# ═══════════════════════════════════════════════════════════════════════════
async def diagnose_issues_node(state: ResumeState) -> dict:
    """汇总六维问题，经 Think 宏观分析后生成结构化问题清单。

    流程：
      1. 展平各维度 issues 为「[维度名] 问题」列表
      2. Think 阶段：普通 LLM 产出宏观分析（失败不阻断主流程）
      3. 正式诊断：结构化 LLM(IssueList)；失败则降级展平维度 issues
      4. 按 priority（high → medium → low）排序后写回 state

    Args:
        state: 需含 raw_text；dimension_scores / structured 可选

    Returns:
        {"issues": list[dict]}
    """
    # TODO 1.从状态里取数据
    dimension_scores = state.get("dimension_scores", [])
    raw_text = state["raw_text"]
    structured = state.get("structured") or {}
    # TODO 2处理问题诊断节点业务逻辑
    # todo 2.1把各维度 issues 展平成「[维度名] 问题描述」列表，供诊断参考
    all_raw_issues = []
    for dim in dimension_scores:
        for issue_text in dim.get("issues", []):
            all_raw_issues.append(f"[{dim['dimension']}] {issue_text}")
    # 拼成带 `- ` 的多行文本；若为空则给占位，避免 Prompt 空段
    raw_issues_text = "\n".join(f"- {i}" for i in all_raw_issues) or "（暂无）"

    #TODO 2.Think 阶段：先宏观推理，再正式诊断（失败仅打日志，不阻断）──
    reasoning_trace = ""
    try:
        # todo 1.数据预处理
        # 每维一行：维度名、分数、前 2 条问题（控制 Think Prompt 长度）
        dimension_scores_summary = "\n".join(
            f"- {d['dimension']}：{d['score']}分 — 问题：{', '.join(d.get('issues', [])[:2])}"
            for d in dimension_scores
        )
        # todo 2.封装prompt
        think_prompt = DIAGNOSE_THINK_PROMPT.format(
            dimension_scores_summary=dimension_scores_summary,
            raw_issues=raw_issues_text,
        )
        # todo 3.模型实例化
        think_llm = get_llm("resume", temperature=0)  # 普通 LLM，不强制 Schema
        # 输出：
        # todo 4.模型调用prompt,进行前置推理
        think_resp = await think_llm.ainvoke([HumanMessage(content=think_prompt)])
        # 输出：
        # 兼容不同响应属性：优先非 callable 的 .text，否则用 .content
        reasoning_trace = (
            think_resp.text
            if hasattr(think_resp, "text") and not callable(think_resp.text)
            else str(think_resp.content)
        ).strip()
    except Exception as e:
        logger.warning("diagnose_think.failed", error=str(e))

    # 若有宏观分析，追加到正式诊断 Prompt 末尾作为上下文
    think_context = (
        f"\n\n【诊断前宏观分析】\n{reasoning_trace}" if reasoning_trace else ""
    )
    # todo 5.封装问题诊断的prompt
    prompt = DIAGNOSE_ISSUES_PROMPT.format(
        resume_text=raw_text[:3000],
        structured_summary=_build_structured_summary(structured),
        raw_issues=raw_issues_text,
    ) + think_context

    # todo 6.正式诊断：结构化输出 IssueList ──
    try:
        # todo 6.1 实例化结构化LLM
        structured_llm = get_structured_llm("resume", IssueList)
        # todo 6.2 直接调LLM
        result: IssueList = await structured_llm.ainvoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])
        # todo 6.3 将数据结构模型转换普通的dict
        issues = [item.model_dump() for item in result.items]
    except Exception as e:
        logger.warning("diagnose_issues.failed", error=str(e))
        # 降级：把各维度原始 issues 展平，统一标为 medium
        issues = [
            {
                "priority": "medium",
                "dimension": dim["dimension"],
                "description": issue,
                "location": "简历全文",
                "suggestion": "请参考评审建议修改",
            }
            for dim in dimension_scores
            for issue in dim.get("issues", [])
        ]

    # todo 7.排序键：high=0, medium=1, low=2，数字越小越靠前
    priority_order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda x: priority_order.get(x.get("priority", "low"), 2))

    logger.info(
        "diagnose_issues.done",
        total=len(issues),
        high=sum(1 for i in issues if i.get("priority") == "high"),
    )
    return {"issues": issues}


# ═══════════════════════════════════════════════════════════════════════════
# 节点⑦：generate_summary —— 整体评价
# 综合结构化信息、评分、问题，生成面向学员的 ResumeSummary
# ═══════════════════════════════════════════════════════════════════════════
async def generate_summary_node(state: ResumeState) -> dict:
    """综合上文结果，生成面向学员的整体评价。

    流程：
      1. 汇集 structured / dimension_scores / weighted_score / issues
      2. 压缩进 Prompt：最多 5 条高优问题、各维分数与权重、综合分、目标岗位
      3. 结构化 LLM(ResumeSummary)；最多重试 2 次
      4. 仍失败则用综合分 + 高优问题拼默认评价，保证流程不中断

    Args:
        state: 上游节点已写入的评分与问题等字段

    Returns:
        {"summary": dict}
    """
    # TODO 1. 汇集 structured / dimension_scores / weighted_score / issues
    structured = state.get("structured") or {}
    dimension_scores = state.get("dimension_scores", [])
    issues = state.get("issues", [])
    weighted_score = state.get("weighted_score", 0.0)

    # TODO 2. 压缩进 Prompt：最多 5 条高优问题、各维分数与权重、综合分、目标岗位
    # 只取最多 5 条高优问题描述，写入 Prompt，避免过长
    high_issues = [i["description"] for i in issues if i.get("priority") == "high"][:5]
    high_issues_text = "\n".join(f"- {i}" for i in high_issues) or "（无高优先级问题）"

    # 各维度「名称：分数（权重百分比）」多行文本
    scores_text = "\n".join(
        f"- {d['dimension']}：{d['score']}分（权重{int(d['weight'] * 100)}%）"
        for d in dimension_scores
    )
    # TODO  3. 结构化 LLM(ResumeSummary)；最多重试 2 次
    # todo 3.1 封装提示词
    prompt = GENERATE_SUMMARY_PROMPT.format(
        structured_summary=_build_structured_summary(structured),
        scores_summary=scores_text,
        weighted_score=round(weighted_score, 1),
        high_issues=high_issues_text,
        # 无求职意向时默认「后端开发」，保证匹配度评语有目标
        target_position=structured.get("target_position", "后端开发"),
    )
    # todo 3.2 结构化LLM
    structured_llm = get_structured_llm("resume", ResumeSummary)
    summary_dict = None

    for attempt in range(2):  # 结构化输出偶发 None → 判空 + 重试
        try:
            # todo 3.2  模型的调用prompt,返回pydantic数据结构模型的回复
            result = await structured_llm.ainvoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            if result is None:
                raise ValueError("structured output returned None")
            # todo 3.3 把数据结构模型转换成普通字典
            summary_dict = result.model_dump()
            break
        except Exception as e:
            if attempt == 0:
                logger.warning("generate_summary.retry", error=str(e))
                await asyncio.sleep(1)
            else:
                logger.warning("generate_summary.failed", error=str(e))

    if summary_dict is None:
        # 两次失败：拼一份可用的默认评价，保证流程不中断
        summary_dict = {
            "highlights": ["简历内容已完整提交"],
            "core_improvements": (
                high_issues[:2] if high_issues else ["请参考各维度建议修改"]
            ),
            "overall_comment": (
                f"综合评分 {round(weighted_score, 1)} 分，请参考各维度详细反馈。"
            ),
            "fit_assessment": "与目标岗位匹配度评估暂不可用",
        }

    logger.info(
        "generate_summary.done",
        highlights_count=len(summary_dict.get("highlights", [])),
    )
    return {"summary": summary_dict}


# ═══════════════════════════════════════════════════════════════════════════
# 节点⑧：save_results —— 持久化结果
# 把完整结果写入 resume_reviews（JSONB 字段），并清理临时 PDF
# ═══════════════════════════════════════════════════════════════════════════
async def save_results_node(state: ResumeState) -> dict:
    """把审查结果写入数据库，并清理本地临时 PDF。

    流程：
      1. 取 review_id 作为主键
      2. 组装 structured_output，方便 API 层直接从 state 取，不必再查库
      3. UPDATE resume_reviews：structured_data / scores / issues / summary → JSONB，
         status='done'，updated_at=NOW()
      4. 成功 commit；失败 rollback 后抛出
      5. 删除 pdf_local_path 临时文件，避免磁盘堆积

    Args:
        state: 需含 review_id、student_id；其余评审字段可选

    Returns:
        {"fallback_used": False, "structured_output": dict}

    Raises:
        Exception: 写库失败时回滚并向上抛出
    """
    review_id = state["review_id"]

    # TODO 1.组装完整结果包，供 API / 上层直接返回
    structured_output = {
        "review_id": review_id,
        "student_id": state["student_id"],
        "structured": state.get("structured"),
        "weighted_score": state.get("weighted_score", 0),
        "dimension_scores": state.get("dimension_scores", []),
        "issues": state.get("issues", []),
        "summary": state.get("summary"),
    }

    # TODO 2.使用SQLAlchemy库，异步操作POSTGRESQL
    async with AsyncSessionLocal() as session:  # 退出时自动关闭会话
        try:
            await session.execute(
                text("""
                    UPDATE resume_reviews
                    SET structured_data = :structured_data,
                        scores          = :scores,
                        issues          = :issues,
                        summary         = :summary,
                        status          = 'done',
                        updated_at      = NOW()
                    WHERE id = :review_id
                """),
                {
                    # JSONB 列：先 dumps 成 JSON 字符串；ensure_ascii=False 保留中文
                    "structured_data": json.dumps(
                        state.get("structured"), ensure_ascii=False
                    ),
                    "scores": json.dumps(
                        {
                            "dimension_scores": state.get("dimension_scores", []),
                            "weighted_score": state.get("weighted_score", 0),
                        },
                        ensure_ascii=False,
                    ),
                    "issues": json.dumps(state.get("issues", []), ensure_ascii=False),
                    "summary": json.dumps(state.get("summary"), ensure_ascii=False),
                    "review_id": review_id,
                },
            )
            await session.commit()
            logger.info("save_results.db_written", review_id=review_id)
        except Exception as e:
            await session.rollback()  # 失败回滚，避免半写入
            logger.error("save_results.db_failed", error=str(e))
            raise

    # 清理本地临时 PDF，避免磁盘堆积
    local_path = state.get("pdf_local_path", "")
    if local_path and os.path.exists(local_path):
        os.remove(local_path)
        logger.info("save_results.tmp_cleaned", path=local_path)

    return {
        "fallback_used": False,                  # 本节点未走兜底路径
        "structured_output": structured_output,  # 供 API / 上层直接返回
    }
