"""Hybrid 检索手动测试：查询编码 + Milvus 双路融合召回。

运行（项目根目录）：
    python scripts/manual_tests/5_6_test_hybrid_search.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from backend.core.knowledge_base import BGEMEmbedder, KnowledgeBaseClient

DEFAULT_QUERY = "商品聚合大模型中双塔召回架构是怎么设计的？"
DEFAULT_FILTERS = 'tenant_id == "tenant_default"'
TOP_K = 10


def test_encode_query_for_hybrid(
    query: str = DEFAULT_QUERY,
) -> tuple[list[float], dict]:
    """测试一：查询编码 — 为 Hybrid 检索准备 dense + sparse 向量。"""
    print("=" * 60)
    print("测试一：查询编码")
    print("=" * 60)

    # todo 1.向量模型实例化，单例获取
    embedder = BGEMEmbedder.get_instance()
    # todo 2.query 向量化
    dense, sparse = embedder.encode_query(query)

    assert len(dense) == 1024, f"dense 维度应为 1024，实际 {len(dense)}"
    assert isinstance(sparse, dict) and len(sparse) > 0, "sparse 应为非空字典"

    print(f"  查询：{query}")
    print(f"  dense 维度：{len(dense)}，sparse 词数：{len(sparse)}")
    print("  ✓ 查询编码通过\n")
    return dense, sparse


def test_hybrid_search(
    dense: list[float],
    sparse: dict,
    *,
    top_k: int = TOP_K,
    filters: str = DEFAULT_FILTERS,
) -> list[dict]:
    """测试二：Hybrid 检索 — Dense + Sparse 融合召回候选。"""
    print("=" * 60)
    print("测试二：Hybrid 检索")
    print("=" * 60)

    kb = KnowledgeBaseClient()
    candidates = kb._hybrid_search(
        query_embedding=dense,
        query_sparse=sparse,
        top_k=top_k,
        filters=filters,
    )

    assert isinstance(candidates, list), "应返回候选列表"

    print(f"  过滤条件：{filters}")
    print(f"  召回候选数：{len(candidates)}")
    for i, c in enumerate(candidates[:3]):
        print(f"\n  [{i + 1}] score={c['score']:.4f}  来源：{c['metadata']['source_name']}")
        print(f"       {c['content'][:80]}...")

    print("\n  ✓ Hybrid 检索通过\n")
    return candidates


def main() -> None:
    # TODO 1. 用户输入query的向量化
    dense, sparse = test_encode_query_for_hybrid()
    test_hybrid_search(dense, sparse)
    print("全部测试通过。")


if __name__ == "__main__":
    main()
