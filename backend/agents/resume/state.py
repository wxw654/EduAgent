# backend/agents/resume/state.py
"""
简历审查 Agent 的状态与结构化 Schema 定义。

本模块两类内容：
  1. Pydantic BaseModel —— 约束 LLM 结构化输出（extract / 六维 / 诊断 / 总结）
  2. ResumeState TypedDict —— LangGraph 整条流水线共享状态

数据流与节点对应关系：
  extract_text        → raw_text, page_count
  extract_structured  → structured          (ResumeStructured.model_dump())
  run_six_dimensions  → dimension_scores, weighted_score  (DimensionScore)
  diagnose_issues     → issues              (IssueItem 列表)
  generate_summary    → summary             (ResumeSummary.model_dump())
  save_results        → structured_output, fallback_used
"""

from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages  # 消息列表的「追加」合并器
from langchain_core.messages import BaseMessage
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# 一、结构化提取结果（extract_structured 节点的输出目标）
# Field(description=...) 会随 Schema 发给 LLM，指导它如何抽取各字段
# ═══════════════════════════════════════════════════════════════════════════

class EducationItem(BaseModel):
    """单条教育经历。"""

    school: str = Field(description="学校名称")
    major: str = Field(description="专业名称")
    degree: str = Field(description="学历：本科/专科/硕士等")
    duration: str = Field(description="在校时间，如 2020.09 - 2024.06")
    gpa: str = Field(default="", description="GPA 或成绩（可选）")  # 提取不到给空串


class ProjectItem(BaseModel):
    """单条项目经历。"""

    name: str = Field(description="项目名称")
    role: str = Field(description="担任角色，如：后端开发/全栈/负责人")
    duration: str = Field(description="项目时间，如 2023.06 - 2023.12")
    tech_stack: list[str] = Field(
        description="使用的技术栈列表，如 [Spring Boot, MySQL, Redis]"
    )
    description: str = Field(description="项目描述原文（保留原始表述）")
    # default_factory=list：列表默认值必须用工厂函数，不能写 default=[]（会被所有实例共享）
    highlights: list[str] = Field(
        default_factory=list,
        description="量化亮点句子列表（含数字的句子）",
    )


class WorkItem(BaseModel):
    """单条工作/实习经历。"""

    company: str = Field(description="公司名称")
    position: str = Field(description="职位名称")
    duration: str = Field(description="工作时间")
    tech_stack: list[str] = Field(
        default_factory=list, description="涉及技术栈"
    )
    description: str = Field(description="工作内容原文")


class ResumeStructured(BaseModel):
    """简历结构化提取结果（完整 Schema）—— extract_structured 节点的输出目标。

    基本信息 + 教育 + 技能 + 项目 + 工作经历 + 证书/自评。
    可选字段一律 default="" 或 default_factory=list，保证部分缺失时仍能校验通过。
    """

    # ── 基本信息 ──
    name: str = Field(description="姓名")
    phone: str = Field(default="", description="手机号")
    email: str = Field(default="", description="邮箱")
    target_position: str = Field(default="", description="求职意向岗位")

    # ── 教育经历（按时间倒序）──
    education: list[EducationItem] = Field(default_factory=list)

    # ── 技能 ──
    skills_raw: str = Field(default="", description="技能栏原始文本")
    skills_list: list[str] = Field(
        default_factory=list, description="解析后的技术标签列表"
    )

    # ── 项目经历 ──
    projects: list[ProjectItem] = Field(default_factory=list)

    # ── 工作/实习经历 ──
    work_experience: list[WorkItem] = Field(default_factory=list)

    # ── 其他 ──
    certificates: list[str] = Field(
        default_factory=list, description="证书列表"
    )
    self_intro: str = Field(
        default="", description="个人简介/自我评价原文"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 二、六维度评审结果（run_six_dimensions 节点）
# dimension / weight 由代码层从 SIX_DIMENSIONS 覆盖，LLM 只需填 score/issues/suggestions
# ═══════════════════════════════════════════════════════════════════════════

class DimensionScore(BaseModel):
    """单个评审维度结果。

    LLM 真正要给的字段：score、issues、suggestions。
    dimension / weight 由 nodes.py 在拿到结果后补齐。
    """

    dimension: str = Field(
        default="", description="维度名称（代码层覆盖，LLM 可留空）"
    )
    score: int = Field(description="得分 0-100")  # LLM 真正要给的
    weight: float = Field(
        default=0.0, description="权重（代码层覆盖，LLM 可填 0）"
    )
    issues: list[str] = Field(
        default_factory=list, description="该维度问题列表"
    )
    suggestions: list[str] = Field(
        default_factory=list, description="改进建议列表"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 三、问题诊断（diagnose_issues 节点）
# IssueList 必须包一层：with_structured_output 要求顶层是对象，不能是裸列表
# ═══════════════════════════════════════════════════════════════════════════

class IssueItem(BaseModel):
    """单条诊断问题。"""

    priority: str = Field(description="优先级：high / medium / low")
    dimension: str = Field(description="所属维度")
    description: str = Field(description="问题描述（1句话）")
    location: str = Field(
        description="问题在简历中的定位，如：项目经历-电商系统-第2句"
    )
    suggestion: str = Field(description="具体修改建议（可操作）")


class IssueList(BaseModel):
    """IssueItem 列表的包装类。

    为什么要包一层：with_structured_output 要求顶层是「对象」而非「裸列表」，
    所以不能直接让 LLM 返回 list[IssueItem]，要包成 {items: [...]}。
    """

    items: list[IssueItem]


# ═══════════════════════════════════════════════════════════════════════════
# 四、整体评价（generate_summary 节点）
# ═══════════════════════════════════════════════════════════════════════════

class ResumeSummary(BaseModel):
    """简历整体评价—— generate_summary 节点的输出目标。"""

    highlights: list[str] = Field(description="2-3 条核心亮点")
    core_improvements: list[str] = Field(
        description="2-3 条最重要的改进方向"
    )
    overall_comment: str = Field(description="1-2 句综合评语")
    fit_assessment: str = Field(
        description="对目标岗位的匹配度评估（1句话）"
    )


# ═══════════════════════════════════════════════════════════════════════════
# 五、LangGraph 共享状态 ResumeState
# 字段按数据流阶段分组；节点返回 dict 片段后由图合并进本 TypedDict
# messages 使用 add_messages：新消息追加，而非整表覆盖
# ═══════════════════════════════════════════════════════════════════════════

class ResumeState(TypedDict):
    """简历审查 Agent 完整 State。字段按数据流阶段分组，对应各节点的产出。"""

    # ── 请求上下文（API / 调用方在 invoke 时注入）──
    messages: Annotated[list[BaseMessage], add_messages]  # 对话消息（追加合并）
    student_id: str
    tenant_id: str
    review_id: str         # resume_reviews 表的 UUID（写库主键）
    pdf_minio_path: str    # 对象存储路径（本地模式留空，遗留字段）
    pdf_local_path: str    # 本地临时文件路径（真正用的）

    # ── 解析中间结果（extract_text）──
    raw_text: str          # PDF 全文（含 ---PAGE BREAK---）
    page_count: int        # PDF 页数

    # ── 结构化提取结果（extract_structured）──
    structured: Optional[dict]  # ResumeStructured.model_dump()

    # ── 六维度评审结果（run_six_dimensions）──
    dimension_scores: list[dict]  # 六维度各一条（含 key/score/weight/...）
    weighted_score: float         # 加权综合得分 0-100

    # ── 逐条问题诊断（diagnose_issues）──
    issues: list[dict]  # IssueItem 列表，已按优先级 high→medium→low 排序

    # ── 整体评价（generate_summary）──
    summary: Optional[dict]  # ResumeSummary.model_dump()

    # ── 收尾标记（save_results）──
    fallback_used: bool              # 是否走过兜底路径（当前 save 固定 False）
    structured_output: Optional[dict]  # 完整结果包，供 API 直接返回


# ═══════════════════════════════════════════════════════════════════════════
# 模块自测：验证 Schema 构建、默认值与必填校验（不依赖 LLM / DB）
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    from pydantic import ValidationError

    # ① 嵌套构建一份结构化简历，并 dump 成字典
    r = ResumeStructured(
        name="张三",
        target_position="后端开发",
        education=[
            EducationItem(
                school="某大学",
                major="计算机",
                degree="本科",
                duration="2020.09-2024.06",
            )
        ],
        skills_list=["Java", "Spring Boot", "MySQL"],
        projects=[
            ProjectItem(
                name="电商系统",
                role="后端",
                duration="2023.06-2023.12",
                tech_stack=["Spring Boot", "Redis"],
                description="做了下单与库存",
            )
        ],
    )
    d = r.model_dump()
    print(
        "① 结构化简历 name:",
        d["name"],
        "| 项目数:",
        len(d["projects"]),
        "| 第一个项目技术栈:",
        d["projects"][0]["tech_stack"],
    )

    # ② 维度评分：dimension/weight 留默认，LLM 只给 score
    ds = DimensionScore(
        score=85,
        issues=["缺少量化数据"],
        suggestions=["补充QPS/DAU"],
    )
    print(
        "② 维度评分 score:",
        ds.score,
        "| dimension(默认空):",
        repr(ds.dimension),
        "| weight(默认):",
        ds.weight,
    )

    # ③ IssueList 包装：顶层必须是对象
    il = IssueList(
        items=[
            IssueItem(
                priority="high",
                dimension="项目深度",
                description="项目描述空洞",
                location="项目-电商-第2句",
                suggestion="补充技术难点",
            )
        ]
    )
    print(
        "③ IssueList 条数:",
        len(il.items),
        "| 第一条优先级:",
        il.items[0].priority,
    )

    # ④ 校验：缺必填字段会报 ValidationError
    try:
        EducationItem(school="只有学校")  # 缺 major/degree/duration
    except ValidationError as e:
        print(
            "④ 缺必填字段校验:",
            e.error_count(),
            "个错误（major/degree/duration 必填）",
        )
