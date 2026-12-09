# scripts/manual_tests/4_6_3_test_sort_fallback_summary.py
"""
简历审查 Agent —— 4.6 节三个功能点的单元测试（Mock LLM，不调用真实 API）。

══════════════════════════════════════════════════════════════════════════════
一、背景：被测节点与数据流
══════════════════════════════════════════════════════════════════════════════

被测代码：backend/agents/resume/nodes.py

  diagnose_issues_node（诊断节点）
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 输入 state：raw_text, structured, dimension_scores                  │
  │   ↓                                                                 │
  │ Think 阶段：普通 LLM 宏观分析（失败不阻断）                          │
  │   ↓                                                                 │
  │ 正式诊断：结构化 LLM → IssueList（失败则降级，见功能点②）            │
  │   ↓                                                                 │
  │ 按 priority 排序：high(0) < medium(1) < low(2)  （见功能点①）       │
  │   ↓                                                                 │
  │ 输出：{"issues": [IssueItem dict, ...]}                             │
  └─────────────────────────────────────────────────────────────────────┘

  generate_summary_node（评价节点）
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 输入 state：structured, dimension_scores, weighted_score, issues    │
  │   ↓                                                                 │
  │ 结构化 LLM → ResumeSummary（四字段，见功能点③）                      │
  │   ↓                                                                 │
  │ 输出：{"summary": ResumeSummary.model_dump()}                       │
  └─────────────────────────────────────────────────────────────────────┘

本脚本通过 Monkey Patch 临时替换 get_llm / get_structured_llm，
注入 FakeThink / FakeStructured，在本地离线验证上述逻辑。

══════════════════════════════════════════════════════════════════════════════
二、三个功能点总览（含输入/输出样例）
══════════════════════════════════════════════════════════════════════════════

┌────┬──────────────────────────┬────────────────────────────────────────────┐
│ #  │ 功能点                    │ 一句话说明                                  │
├────┼──────────────────────────┼────────────────────────────────────────────┤
│ ①  │ 问题清单优先级排序         │ LLM 乱序返回也要排成 high→medium→low        │
│ ②  │ 结构化诊断失败降级         │ LLM 报错时用维度评分 issues 拼兜底清单       │
│ ③  │ 整体评价四字段完整性       │ summary 必须含 4 个字段且值非空             │
└────┴──────────────────────────┴────────────────────────────────────────────┘

【功能点 ① 输入样例】
  state = make_base_state()          # 含 raw_text / dimension_scores 等
  unordered_issues = IssueList(items=[
      IssueItem(priority="low",   ...),   # ← Mock LLM 故意先返回 low
      IssueItem(priority="high",  ...),   # ← 再返回 high
      IssueItem(priority="medium", ...),  # ← 最后返回 medium
  ])

【功能点 ① 输出样例（通过时）】
  {
      "passed": True,
      "priorities": ["high", "medium", "low"],   # 节点已重排
      "issues": [
          {"priority": "high",   "dimension": "项目深度", "description": "无量化", ...},
          {"priority": "medium", "dimension": "表达",     "description": "非动词开头", ...},
          {"priority": "low",    "dimension": "结构",     "description": "证书未列", ...},
      ],
      "message": "优先级序列 = ['high', 'medium', 'low']"
  }

【功能点 ② 输入样例】
  state = {
      "dimension_scores": [
          {"dimension": "项目深度",   "issues": ["项目描述空洞"]},
          {"dimension": "技术匹配度", "issues": ["技能无层次"]},
          ...
      ],
      ...
  }
  # Mock：FakeStructured(fail=True) → ainvoke 抛 RuntimeError

【功能点 ② 输出样例（通过时）】
  {
      "passed": True,
      "crashed": False,
      "all_medium": True,
      "issues": [
          {"priority": "medium", "dimension": "项目深度",   "description": "项目描述空洞",
           "location": "简历全文", "suggestion": "请参考评审建议修改"},
          {"priority": "medium", "dimension": "技术匹配度", "description": "技能无层次",
           "location": "简历全文", "suggestion": "请参考评审建议修改"},
      ],
      "message": "问题数=2 | 全 medium=True | 描述=['项目描述空洞', '技能无层次']"
  }

【功能点 ③ 输入样例】
  state = {**make_base_state(), "issues": [...]}   # 需带上 ① 产出的 issues
  summary_obj = ResumeSummary(
      highlights=["有项目经历"],
      core_improvements=["补充量化"],
      overall_comment="中等水平",
      fit_assessment="较匹配",
  )

【功能点 ③ 输出样例（通过时）】
  {
      "passed": True,
      "summary": {
          "highlights": ["有项目经历"],
          "core_improvements": ["补充量化"],
          "overall_comment": "中等水平",
          "fit_assessment": "较匹配",
      },
      "missing_keys": [],
      "empty_keys": [],
      "message": "字段=['highlights', 'core_improvements', ...] | fit='较匹配'"
  }

══════════════════════════════════════════════════════════════════════════════
三、运行方式
══════════════════════════════════════════════════════════════════════════════

  项目根目录执行：
    python scripts/manual_tests/4_6_3_test_sort_fallback_summary.py

  控制台输出样例（全部通过）：
    ================================================================
      4.6 功能点单元测试（Mock LLM）
      ① 排序  ② 降级  ③ 评价
    ================================================================

    ① 排序：LLM 乱序 → high→medium→low
      [PASS] 优先级序列 = ['high', 'medium', 'low']

    ② 降级：结构化失败 → 维度问题拼清单
      [PASS] 问题数=2 | 全 medium=True | 描述=[...]

    ③ 评价：generate_summary 四字段
      [PASS] 字段=[...] | fit='较匹配'

    ================================================================
      结果: 3/3 全部通过
    ================================================================
"""

from __future__ import annotations

import asyncio
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# ── 路径设置：把项目根目录加入 sys.path，以便 import backend.* ──
ROOT = Path(__file__).resolve().parents[3]  # scripts/manual_tests/part_4/ → 上三级 = 项目根
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 被测模块：节点实现与状态 Schema
import backend.agents.resume.nodes as N
from backend.agents.resume.state import IssueItem, IssueList, ResumeSummary

# ResumeSummary 必须包含的四字段（与 state.py 中 ResumeSummary 定义一致）
#   highlights         : list[str]  — 2~3 条核心亮点
#   core_improvements  : list[str]  — 2~3 条最重要改进方向
#   overall_comment    : str        — 1~2 句综合评语
#   fit_assessment     : str        — 对目标岗位的匹配度（1 句话）
SUMMARY_KEYS = ("highlights", "core_improvements", "overall_comment", "fit_assessment")

# diagnose_issues_node 排序后的期望优先级顺序
# 对应 nodes.py 第 655 行：priority_order = {"high": 0, "medium": 1, "low": 2}
PRIORITY_ORDER = ("high", "medium", "low")


# ── Mock 层：模拟 LLM，避免真实 API 调用 ─────────────────────────────────────

class FakeThink:
    """假 Think 模型，模拟 diagnose_issues_node 的「宏观分析」阶段。

    真实流程中，diagnose_issues_node 会先调用普通 LLM（get_llm）做宏观推理，
    把推理结果追加到正式诊断 Prompt 末尾；再调用结构化 LLM 生成 IssueList。
    本类只负责前者，返回固定文本即可，不影响排序/降级测试的断言。

    模拟响应样例：
        SimpleNamespace(content="宏观分析：项目深度不足是核心短板", ...)
    """

    async def ainvoke(self, messages):
        # SimpleNamespace 模拟 LangChain 响应对象，兼容 .content / .text 两种取法
        return SimpleNamespace(
            content="宏观分析：项目深度不足是核心短板",
            text="宏观分析：项目深度不足是核心短板",
        )


class FakeStructured:
    """假结构化模型，模拟 get_structured_llm 的 ainvoke 行为。

    参数
    ----
    obj  : 成功时返回的 Pydantic 对象（IssueList 或 ResumeSummary）
    fail : True 时抛 RuntimeError，触发 diagnose_issues_node 的降级分支

    使用场景
    --------
    - 功能点①：obj=make_unordered_issues()，fail=False
    - 功能点②：fail=True（不关心 obj）
    - 功能点③：obj=make_summary_obj()，fail=False
    """

    def __init__(self, obj=None, fail: bool = False):
        self.obj = obj
        self.fail = fail

    async def ainvoke(self, messages):
        if self.fail:
            # 模拟结构化输出失败，节点应 catch 后走 dimension_scores 兜底
            raise RuntimeError("模拟LLM失败")
        return self.obj


@contextmanager
def _patch_llm(*, think=None, structured=None):
    """上下文管理器：临时替换 nodes 模块的 LLM 工厂，退出时自动还原。

    原理：直接赋值 N.get_llm / N.get_structured_llm，
    让 diagnose_issues_node 内部调用工厂时拿到 Fake 实例而非真实模型。

    用法示例
    --------
    with _patch_llm(think=FakeThink(), structured=FakeStructured(obj=issues)):
        result = await N.diagnose_issues_node(state)
        # result 样例：{"issues": [{"priority": "high", ...}, ...]}

    参数
    ----
    think      : 替换 get_llm 的返回值（FakeThink 实例）
    structured : 替换 get_structured_llm 的返回值（FakeStructured 实例）
    """
    orig_get_llm = N.get_llm
    orig_get_structured_llm = N.get_structured_llm
    try:
        if think is not None:
            N.get_llm = lambda *a, **k: think
        if structured is not None:
            # get_structured_llm(model, schema) 的 schema 参数在此被忽略
            N.get_structured_llm = lambda a, schema: structured
        yield
    finally:
        # 无论测试成功或异常，都必须还原，避免污染其他测试或后续 import
        N.get_llm = orig_get_llm
        N.get_structured_llm = orig_get_structured_llm


# ── 示例输入构造：为三个测试提供最小可用 state ───────────────────────────────

def make_base_state() -> dict:
    """构造 diagnose / summary 共用的最小 ResumeState 片段。

    这是三个测试共享的「简历上下文」基座：
      - 功能点①② 直接用它调用 diagnose_issues_node
      - 功能点③ 在 main() 里会额外塞入 issues 字段

    返回样例（节选）：
    {
        "raw_text": "简历原文 简历原文 ...",          # 重复 50 次
        "structured": {"name": "张三", "target_position": "后端", ...},
        "dimension_scores": [
            {"dimension": "项目深度",   "score": 60, "issues": ["项目描述空洞"]},
            {"dimension": "技术匹配度", "score": 70, "issues": ["技能无层次"]},
        ],
        "weighted_score": 64.0,
        "issues": [],                                 # 初始为空
    }
    """
    return {
        "raw_text": "简历原文 " * 50,
        "structured": {
            "name": "张三",
            "target_position": "后端",
            "projects": [{"name": "电商"}],
        },
        "dimension_scores": [
            {
                "key": "project_depth",
                "dimension": "项目深度",
                "score": 60,
                "weight": 0.3,
                "issues": ["项目描述空洞"],  # 降级时期望出现在 issues 中的描述
            },
            {
                "key": "tech_match",
                "dimension": "技术匹配度",
                "score": 70,
                "weight": 0.25,
                "issues": ["技能无层次"],
            },
        ],
        "weighted_score": 64.0,
        "issues": [],
    }


def make_unordered_issues() -> IssueList:
    """构造故意乱序的 IssueList，用于验证节点内排序逻辑（功能点①专用）。

    Mock LLM 返回顺序（输入）：low → high → medium
    节点排序后期望（输出）：    high → medium → low

    输入样例（Mock 结构化 LLM 的返回值）：
        IssueList(items=[
            IssueItem(priority="low",    dimension="结构",   description="证书未列"),
            IssueItem(priority="high",   dimension="项目深度", description="无量化"),
            IssueItem(priority="medium", dimension="表达",   description="非动词开头"),
        ])

    节点排序后期望的 priorities：
        ["high", "medium", "low"]
    """
    return IssueList(
        items=[
            IssueItem(
                priority="low",
                dimension="结构",
                description="证书未列",
                location="末尾",
                suggestion="补充",
            ),
            IssueItem(
                priority="high",
                dimension="项目深度",
                description="无量化",
                location="项目-电商",
                suggestion="加QPS",
            ),
            IssueItem(
                priority="medium",
                dimension="表达",
                description="非动词开头",
                location="项目第1句",
                suggestion="改写",
            ),
        ]
    )


def make_summary_obj() -> ResumeSummary:
    """构造 Mock 的四字段整体评价对象，供 generate_summary 测试使用（功能点③专用）。

    输入样例（Mock 结构化 LLM 的返回值）：
        ResumeSummary(
            highlights=["有项目经历"],
            core_improvements=["补充量化"],
            overall_comment="中等水平",
            fit_assessment="较匹配",
        )

    节点期望写入 state 的 summary（输出）：
        {
            "highlights": ["有项目经历"],
            "core_improvements": ["补充量化"],
            "overall_comment": "中等水平",
            "fit_assessment": "较匹配",
        }
    """
    return ResumeSummary(
        highlights=["有项目经历"],
        core_improvements=["补充量化"],
        overall_comment="中等水平",
        fit_assessment="较匹配",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 功能点 ①：问题清单优先级排序
# ══════════════════════════════════════════════════════════════════════════════
#
# 【业务背景】
#   真实 LLM 返回的 IssueList 不保证按优先级排列。
#   前端展示需要「先高优、再中优、最后低优」，因此节点在写回 state 前必须排序。
#
# 【被测代码】nodes.py diagnose_issues_node 第 654-656 行：
#   priority_order = {"high": 0, "medium": 1, "low": 2}
#   issues.sort(key=lambda x: priority_order.get(x.get("priority", "low"), 2))
#
# 【测试策略】
#   Mock 结构化 LLM 返回 low→high→medium 乱序数据，
#   断言节点输出 issues 的 priority 字段为 ["high", "medium", "low"]。
#
# 【通过条件】
#   priorities == ["high", "medium", "low"]
# ══════════════════════════════════════════════════════════════════════════════

async def test_sort_priority(
    state: dict,
    unordered_issues: IssueList,
) -> dict[str, Any]:
    """功能点①：无论 LLM 返回什么顺序，最终都按 high→medium→low 排好。

    输入
    ----
    state : dict
        含 raw_text / structured / dimension_scores 的最小 ResumeState 片段。
        样例见 make_base_state()。
    unordered_issues : IssueList
        Mock 结构化 LLM 返回的问题清单（故意打乱优先级）。
        样例见 make_unordered_issues()。

    输出
    ----
    dict，字段含义：
        passed     : bool       — priorities 是否等于 ["high", "medium", "low"]
        priorities : list[str]  — 节点实际产出的优先级序列，如 ["high", "medium", "low"]
        issues     : list[dict] — 节点产出的完整 issues（已排序）
        message    : str        — 可读结论

    输出样例（通过）：
        {
            "passed": True,
            "priorities": ["high", "medium", "low"],
            "issues": [
                {"priority": "high", "description": "无量化", ...},
                {"priority": "medium", "description": "非动词开头", ...},
                {"priority": "low", "description": "证书未列", ...},
            ],
            "message": "优先级序列 = ['high', 'medium', 'low']"
        }

    输出样例（失败）：
        {
            "passed": False,
            "priorities": ["low", "high", "medium"],   # 未排序
            "issues": [...],
            "message": "期望 ['high', 'medium', 'low']，实际 ['low', 'high', 'medium']"
        }
    """
    # 注入 Fake LLM：Think 正常返回，结构化 LLM 返回乱序 IssueList
    with _patch_llm(think=FakeThink(), structured=FakeStructured(obj=unordered_issues)):
        result = await N.diagnose_issues_node(state)
        # result 样例：{"issues": [{"priority": "high", ...}, ...]}

    issues = result.get("issues") or []
    # 只提取 priority 字段组成序列，与 PRIORITY_ORDER 对比
    priorities = [i.get("priority") for i in issues]
    passed = priorities == list(PRIORITY_ORDER)
    message = (
        f"优先级序列 = {priorities}"
        if passed
        else f"期望 {list(PRIORITY_ORDER)}，实际 {priorities}"
    )
    return {
        "passed": passed,
        "priorities": priorities,
        "issues": issues,
        "message": message,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 功能点 ②：结构化诊断失败时的降级兜底
# ══════════════════════════════════════════════════════════════════════════════
#
# 【业务背景】
#   结构化 LLM 可能因网络、限流、Schema 校验失败等原因抛异常。
#   产品要求：诊断节点不能崩溃，必须给出可用的问题清单供后续评价节点使用。
#
# 【被测代码】nodes.py diagnose_issues_node 第 639-652 行 except 分支：
#   遍历 dimension_scores，把各维度的 issues 文本展平为 IssueItem 字典：
#     - priority 统一为 "medium"（降级后无法区分高/低优）
#     - location 固定为 "简历全文"
#     - suggestion 固定为 "请参考评审建议修改"
#
# 【测试策略】
#   Mock 结构化 LLM 设置 fail=True → ainvoke 抛 RuntimeError。
#   断言：节点不向外抛异常；issues 条数/描述与 dimension_scores 一致；全 medium。
#
# 【通过条件】
#   crashed == False
#   len(issues) == len(dimension_scores 中所有 issues 之和)
#   [i["description"] for i in issues] == ["项目描述空洞", "技能无层次"]
#   所有 i["priority"] == "medium"
# ══════════════════════════════════════════════════════════════════════════════

async def test_fallback_from_dimensions(state: dict) -> dict[str, Any]:
    """功能点②：结构化生成失败时，回退到用各维度问题拼清单，节点不崩。

    输入
    ----
    state : dict
        关键是 dimension_scores[].issues 字段；
        降级时节点用这些文本拼兜底清单。
        样例（make_base_state 中的 dimension_scores）：
            [
                {"dimension": "项目深度",   "issues": ["项目描述空洞"]},
                {"dimension": "技术匹配度", "issues": ["技能无层次"]},
            ]

    ---
    成功输出
        IssueList(
        items=[
            IssueItem(
                priority="high",
                dimension="项目深度",
                description="电商项目经历描述空洞，缺少量化成果与技术难点",
                location="项目经历-电商-第2句",
                suggestion="补充并发量、业务规模等指标，例如：'支撑日均订单 10 万+，接口 QPS 2000'",
            ),
            IssueItem(
                priority="medium",
                dimension="技术匹配度",
                description="技能列表无层次，熟练度与项目经历对应关系不清晰",
                location="技能栏",
                suggestion="按「精通/熟悉/了解」分组，并与项目中实际使用的技术对应标注",
            ),
        ]
    )
    ---
    降级输出
    ----
    dict，字段含义：
        passed     : bool       — 不崩 + 条数/描述/全 medium 均符合预期
        crashed    : bool       — 节点是否把异常抛到测试层（应为 False）
        issues     : list[dict] — 降级后产出的 issues
        all_medium : bool       — 是否全部 priority="medium"
        message    : str        — 可读结论

    输出样例（降级通过）：
        {
            "passed": True,
            "crashed": False,
            "all_medium": True,
            "issues": [
                {"priority": "medium", "dimension": "项目深度",
                 "description": "项目描述空洞", "location": "简历全文",
                 "suggestion": "请参考评审建议修改"},
                {"priority": "medium", "dimension": "技术匹配度",
                 "description": "技能无层次", "location": "简历全文",
                 "suggestion": "请参考评审建议修改"},
            ],
            "message": "问题数=2 | 全 medium=True | 描述=['项目描述空洞', '技能无层次']"
        }

    输出样例（失败 - 节点崩溃）：
        {
            "passed": False,
            "crashed": True,
            "issues": [],
            "all_medium": False,
            "message": "节点抛异常: RuntimeError(...)"
        }
    """
    # 从 state 预先计算降级后应有的 description 列表（与 nodes.py 展平逻辑一致）
    expected_descs = [
        issue
        for dim in (state.get("dimension_scores") or [])
        for issue in (dim.get("issues") or [])
    ]
    # 上例 expected_descs = ["项目描述空洞", "技能无层次"]

    crashed = False
    issues: list[dict] = []
    try:
        # fail=True：结构化 LLM 抛错，触发降级分支
        with _patch_llm(think=FakeThink(), structured=FakeStructured(fail=True)):
            result = await N.diagnose_issues_node(state)
        issues = result.get("issues") or []
    except Exception as e:
        # 若异常未被节点内部消化，说明降级逻辑有缺陷
        crashed = True
        return {
            "passed": False,
            "crashed": True,
            "issues": [],
            "all_medium": False,
            "message": f"节点抛异常: {e}",
        }

    actual_descs = [i.get("description") for i in issues]
    all_medium = bool(issues) and all(i.get("priority") == "medium" for i in issues)
    passed = (
        not crashed
        and len(issues) == len(expected_descs)
        and actual_descs == expected_descs
        and all_medium
    )
    message = (
        f"问题数={len(issues)} | 全 medium={all_medium} | 描述={actual_descs}"
        if passed
        else (
            f"期望 {len(expected_descs)} 条 medium、描述={expected_descs}；"
            f"实际数={len(issues)}、描述={actual_descs}、"
            f"优先级={[i.get('priority') for i in issues]}"
        )
    )
    return {
        "passed": passed,
        "crashed": crashed,
        "issues": issues,
        "all_medium": all_medium,
        "message": message,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 功能点 ③：整体评价四字段完整性
# ══════════════════════════════════════════════════════════════════════════════
#
# 【业务背景】
#   简历审查最终结果需要面向学员展示「亮点 / 改进 / 评语 / 匹配度」四块内容。
#   ResumeSummary Schema 定义了这四个字段，节点必须完整写入 state.summary。
#
# 【被测代码】nodes.py generate_summary_node：
#   调用结构化 LLM(ResumeSummary)，将 model_dump() 结果写入 {"summary": ...}
#
# 【测试策略】
#   Mock 结构化 LLM 返回四字段齐全的 ResumeSummary。
#   断言：summary 含全部 SUMMARY_KEYS、值非空、fit_assessment 与 mock 一致。
#
# 【通过条件】
#   missing_keys == []
#   empty_keys == []
#   summary["fit_assessment"] == summary_obj.fit_assessment
# ══════════════════════════════════════════════════════════════════════════════

async def test_generate_summary_four_fields(
    state: dict,
    summary_obj: ResumeSummary,
) -> dict[str, Any]:
    """功能点③：generate_summary 正确产出四字段评价。

    输入
    ----
    state : dict
        需含 structured / dimension_scores / weighted_score / issues。
        main() 中会把功能点①产出的 issues 塞入：
            state_for_summary = {**state, "issues": out1["issues"]}
    summary_obj : ResumeSummary
        Mock 结构化 LLM 返回的评价对象。
        样例见 make_summary_obj()。

    输出
    ----
    dict，字段含义：
        passed       : bool       — 四字段齐全且非空，fit 与 mock 一致
        summary      : dict       — 节点产出的 summary（ResumeSummary.model_dump()）
        missing_keys : list[str] — 缺失的字段名，如 ["fit_assessment"]
        empty_keys   : list[str] — 值为空的字段名，如 ["highlights"]
        message      : str       — 可读结论

    输出样例（通过）：
        {
            "passed": True,
            "summary": {
                "highlights": ["有项目经历"],
                "core_improvements": ["补充量化"],
                "overall_comment": "中等水平",
                "fit_assessment": "较匹配",
            },
            "missing_keys": [],
            "empty_keys": [],
            "message": "字段=['highlights', 'core_improvements', 'overall_comment', 'fit_assessment'] | fit='较匹配'"
        }

    输出样例（失败 - 缺字段）：
        {
            "passed": False,
            "summary": {"highlights": ["有项目经历"], "overall_comment": "中等水平"},
            "missing_keys": ["core_improvements", "fit_assessment"],
            "empty_keys": [],
            "message": "missing=['core_improvements', 'fit_assessment'] empty=[] fit=None (期望 '较匹配')"
        }
    """
    with _patch_llm(structured=FakeStructured(obj=summary_obj)):
        result = await N.generate_summary_node(state)
        # result 样例：{"summary": {"highlights": [...], "core_improvements": [...], ...}}

    summary = result.get("summary") or {}
    # 分别检查「字段是否存在」与「字段值是否非空」
    missing_keys = [k for k in SUMMARY_KEYS if k not in summary]
    empty_keys = [k for k in SUMMARY_KEYS if not summary.get(k)]
    fit_ok = summary.get("fit_assessment") == summary_obj.fit_assessment
    passed = not missing_keys and not empty_keys and fit_ok
    message = (
        f"字段={list(summary.keys())} | fit={summary.get('fit_assessment')!r}"
        if passed
        else (
            f"missing={missing_keys} empty={empty_keys} "
            f"fit={summary.get('fit_assessment')!r} "
            f"(期望 {summary_obj.fit_assessment!r})"
        )
    )
    return {
        "passed": passed,
        "summary": summary,
        "missing_keys": missing_keys,
        "empty_keys": empty_keys,
        "message": message,
    }


# ── 入口：顺序执行三个用例并汇总结果 ─────────────────────────────────────────

def _print_case(title: str, out: dict[str, Any]) -> bool:
    """打印单个用例的 PASS/FAIL 标签与 message，返回是否通过。

    控制台输出样例：
        ① 排序：LLM 乱序 → high→medium→low
          [PASS] 优先级序列 = ['high', 'medium', 'low']
    """
    tag = "PASS" if out["passed"] else "FAIL"
    print(f"\n{title}")
    print(f"  [{tag}] {out['message']}")
    return bool(out["passed"])


async def main() -> None:
    """主流程：构造共享 state → 依次跑 ①②③ → 统计通过数 → 失败时 exit(1)。

    执行顺序与数据依赖
    ------------------
    ① test_sort_priority(state, make_unordered_issues())
       → 产出 out1["issues"]（已排序的问题清单）

    ② test_fallback_from_dimensions(state)
       → 与 ① 独立，复用同一 state

    ③ test_generate_summary_four_fields({**state, "issues": out1["issues"]}, ...)
       → 依赖 ① 的 issues，因为 generate_summary 的 Prompt 会引用问题清单
    """
    print("=" * 64)
    print("  4.6 功能点单元测试（Mock LLM）")
    print("  ① 排序  ② 降级  ③ 评价")
    print("=" * 64)

    state = make_base_state()
    results: list[bool] = []

    # ── 功能点 ①：排序 ──
    # 输入：state + 乱序 IssueList（low→high→medium）
    # 期望输出：priorities == ["high", "medium", "low"]
    out1 = await test_sort_priority(state, make_unordered_issues())
    results.append(_print_case("① 排序：LLM 乱序 → high→medium→low", out1))

    # ── 功能点 ②：降级 ──
    # 输入：state（dimension_scores 含 2 条 issues）
    # 期望输出：2 条 medium 问题，描述为 ["项目描述空洞", "技能无层次"]
    out2 = await test_fallback_from_dimensions(state)
    results.append(_print_case("② 降级：结构化失败 → 维度问题拼清单", out2))

    # ── 功能点 ③：评价 ──
    # 输入：state + out1["issues"] + make_summary_obj()
    # 期望输出：summary 四字段齐全且非空
    state_for_summary = {**state, "issues": out1["issues"]}
    out3 = await test_generate_summary_four_fields(state_for_summary, make_summary_obj())
    results.append(_print_case("③ 评价：generate_summary 四字段", out3))

    passed_n = sum(results)
    total = len(results)
    print("\n" + "=" * 64)
    if passed_n == total:
        print(f"  结果: {total}/{total} 全部通过")
        print("=" * 64)
        return
    # 任一失败则以非零退出码结束，便于 CI / 脚本链检测
    print(f"  结果: {passed_n}/{total} 通过，{total - passed_n} 失败")
    print("=" * 64)
    sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
