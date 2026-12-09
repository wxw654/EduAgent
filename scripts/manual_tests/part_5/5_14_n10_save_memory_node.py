"""save_memory_node 手动测试：条件摘要压缩 + 写回 qa_sessions（纯副作用）。

被测代码：backend/agents/qa/nodes.py → save_memory_node

节点职责：
  图的终点节点。仅当上游生成节点写入 should_summarize=True 时：
    1. trim_messages_to_window(messages, 10) 裁最近窗口
    2. compress_to_summary（LLM）生成 / 增量更新学员画像摘要
    3. UPSERT qa_sessions（thread_id 冲突则更新 summary 并 +1 version）
  should_summarize=False 时整段跳过（不调 LLM、不写库）。
  压缩 / 写库失败均静默（只打 warning），始终返回 {}，不修改 State。

本脚本特点：
  - 覆盖 should_summarize=False / True 两条分支
  - False 分支不依赖 LLM / DB，只断言返回 {}
  - True 分支会调 LLM 压缩，并尝试 UPSERT（DB 不可用时静默）
  - student_id 必须是合法 UUID（qa_sessions.student_id 为 UUID + FK）

运行（项目根目录）：
    python scripts/manual_tests/5_14_test_n10_save_memory_node.py

前置：
  - .env.local 已配置 LLM（情况② 压缩需要）
  - .env.local 已配置数据库（可选；不可用时情况②仍应返回 {}）
  - 建议先跑 scripts/seed_data.py 灌入 student01，便于真实写回摘要
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from pathlib import Path

# 脚本在 scripts/manual_tests/part_5/ 下，上三级才是项目根
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import text

from backend.agents.qa.nodes import save_memory_node
from backend.core.memory import build_thread_id
from backend.dependencies import AsyncSessionLocal

# ── 共用 State 骨架 ──────────────────────────────────────────────
# save_memory_node 实际读取：
#   messages / student_id / session_id / tenant_id /
#   should_summarize / existing_summary
# student_id 为 UUID + FK，测试里须解析为合法 UUID（见 resolve_student_id）
BASE = {
    "tenant_id": "tenant_default",
    "session_id": "sess-test-001",
    "course_id": None,
    "enable_web_search": True,
}


async def resolve_student_id() -> str:
    """解析可写入 qa_sessions.student_id 的 UUID。

    表定义为 UUID REFERENCES users(id)，假字符串会触发 asyncpg DataError；
    不存在的 UUID 会触发外键失败（节点仍静默返回 {}）。

    优先级：
      1. username='student01'（seed_data 演示账号）
      2. users 表任意一条
      3. 随机 UUID（无用户数据时兜底；可能因 FK 写失败，但仍应返回 {}）
    """
    try:
        async with AsyncSessionLocal() as session:
            sid = (
                await session.execute(
                    text("SELECT id FROM users WHERE username='student01' LIMIT 1")
                )
            ).scalar()
            if sid:
                return str(sid)
            sid = (await session.execute(text("SELECT id FROM users LIMIT 1"))).scalar()
            if sid:
                return str(sid)
    except Exception as e:
        print(f"  resolve_student_id 查库失败（将用随机 UUID）: {e}")
    return str(uuid.uuid4())


def build_course_dialogue() -> list:
    """构造约 10 轮有实质内容的课程对话，供 compress_to_summary 压缩。

    每对 HumanMessage + AIMessage 算 1 轮；共 10 轮 = 20 条消息，
    与 should_trigger_summary(threshold=10) 的触发量级一致。
    """
    return [
        HumanMessage(content="商品聚合大模型的双塔召回和 ANN 近似近邻检索有什么关系"),
        AIMessage(
            content="双塔召回离线生成商品向量并存入向量库，ANN 在线阶段用用户向量找最近邻。"
            "双塔生成向量，ANN 完成检索，分工明确。"
        ),
        HumanMessage(content="Hard Negative Sampling 怎么选负样本"),
        AIMessage(
            content="从与正样本语义相近但标签不同的样本中选负例。"
            "BM25 Hard Negative 用关键词召回困难负例，In-Batch Hard Negative 在同批次选最近负例。"
        ),
        HumanMessage(content="LlamaFactory 支持哪些微调方式"),
        AIMessage(
            content="支持 Full Fine-Tuning、LoRA、QLoRA 和 DoRA 四种。"
            "QLoRA 通过 4bit 量化大幅降低显存需求，是主流选择。"
        ),
        HumanMessage(content="Qwen VL 微调的数据格式是什么"),
        AIMessage(
            content="ShareGPT 格式，每条样本含 messages 列表，图文交错内容放 content 数组，"
            "image 字段指本地路径或 base64 编码。"
        ),
        HumanMessage(content="BGE-M3 的三种检索模式分别是什么"),
        AIMessage(
            content="稠密检索（Dense 向量内积）、稀疏检索（类 BM25 关键词权重）和"
            "多向量检索（ColBERT MaxSim）。三种模式可 RRF 融合使用。"
        ),
        HumanMessage(content="混合检索里稀疏和稠密分数怎么融合"),
        AIMessage(
            content="RRF 倒数排名融合：score=1/(k+rank_dense)+1/(k+rank_sparse)，k 取 60。"
            "或线性加权 α*dense+(1-α)*sparse，α 按任务调节。"
        ),
        HumanMessage(content="Reranker 精排阈值怎么定"),
        AIMessage(
            content="在验证集画 P-R 曲线选 F1 最高点。课程默认 0.75："
            "≥0.75 高置信度走 RAG 生成，低于此值走低置信度分支兜底。"
        ),
        HumanMessage(content="多模态对齐训练是什么意思"),
        AIMessage(
            content="让视觉编码器输出空间与 LLM token 空间对齐。"
            "通过 MLP Projector 把图像特征映射为 LLM 可理解向量，"
            "预训练阶段先固定 LLM 只训练 Projector。"
        ),
        HumanMessage(content="课程里 ANN 索引参数 ANN_EF 是什么意思"),
        AIMessage(
            content="ANN_EF 是 HNSW 索引搜索时的 ef 参数，控制搜索范围大小。"
            "ef=64 维护 64 个候选节点，值越大召回率越高但速度越慢。"
        ),
        HumanMessage(content="课程里 ANN 索引参数 ANN_EF 是什么意思"),
        AIMessage(
            content="ANN_EF 是 HNSW 索引搜索时的 ef 参数，控制搜索范围大小。"
                    "ef=64 维护 64 个候选节点，值越大召回率越高但速度越慢。"
        ),
        HumanMessage(content="课程里 ANN 索引参数 ANN_EF 是什么意思"),
        AIMessage(
            content="ANN_EF 是 HNSW 索引搜索时的 ef 参数，控制搜索范围大小。"
                    "ef=64 维护 64 个候选节点，值越大召回率越高但速度越慢。"
        ),
        HumanMessage(content="课程里 ANN 索引参数 ANN_EF 是什么意思"),
        AIMessage(
            content="ANN_EF 是 HNSW 索引搜索时的 ef 参数，控制搜索范围大小。"
                    "ef=64 维护 64 个候选节点，值越大召回率越高但速度越慢。"
        ),
        HumanMessage(content="MemorySaver 和 DB 存摘要有什么区别"),
        AIMessage(
            content="MemorySaver 保存完整 State 对象，进程重启后丢失，是会话级缓存。"
            "DB 存摘要持久化压缩后文本，重启可恢复，是跨会话记忆核心。"
        ),
    ]


async def test_save_memory() -> None:
    """两种触发路径：跳过压缩 vs LLM 压缩后 UPSERT；均应返回 {}。"""
    print("\n" + "=" * 60)
    print("【save_memory_node】摘要保存：两种触发情况")
    print("=" * 60)

    student_id = await resolve_student_id()
    thread_id = build_thread_id(student_id, BASE["session_id"])
    print(f"  student_id : {student_id}")
    print(f"  thread_id  : {thread_id}")

    real_msgs = build_course_dialogue()

    #TODO  ── 情况① should_summarize=False（未到压缩阈值）────────────────
    # 节点内 if 不进入：不调 compress_to_summary，也不 UPSERT qa_sessions
    s1 = {
        **BASE,
        "student_id": student_id,
        "messages": real_msgs[:6],  # 3 轮对话，模拟未满阈值
        "should_summarize": False,
        "existing_summary": None,
    }
    r1 = await save_memory_node(s1)
    print(f"\n情况①  should_summarize=False（3 轮）→ 返回 {r1!r}")
    print("         整段跳过：无 LLM 压缩、无 DB 写入")
    assert r1 == {}

    #TODO ── 情况② should_summarize=True（满阈值，需压缩写库）────────────
    # 1) trim 最近 10 轮 → 2) LLM 压缩为学员画像摘要 → 3) UPSERT qa_sessions
    # DB / LLM 任一步失败：except 静默，仍返回 {}
    s2 = {
        **BASE,
        "student_id": student_id,
        "messages": real_msgs,  # 10 轮有实质内容的对话
        "should_summarize": True,
        "existing_summary": None,
    }
    r2 = await save_memory_node(s2)
    print(f"\n情况②  should_summarize=True（10 轮）→ 返回 {r2!r}")
    print("         已尝试 compress_to_summary + UPSERT qa_sessions")
    print("\n  验证压缩结果（DB 可用且写入成功时执行）：")
    print("  SELECT summary, summary_version FROM qa_sessions")
    print(f"  WHERE thread_id = '{thread_id}';")
    assert r2 == {}

    print("\n✅ save_memory_node 两种情况均返回 {}")


async def main() -> None:
    """脚本入口：覆盖跳过 / 压缩写库两条路径。"""
    await test_save_memory()


if __name__ == "__main__":
    asyncio.run(main())
