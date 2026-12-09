"""BGE-M3 嵌入模型手动测试：单例加载 / 单条查询 / 批量编码。

运行（项目根目录）：
    python scripts/manual_tests/5_4_test_BGEMEmbedder.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env.local")

from backend.core.knowledge_base import BGEMEmbedder


def test_singleton_loading() -> BGEMEmbedder:
    """测试一：单例模型加载 — 首次调用加载，后续复用同一实例。"""
    print("=" * 60)
    print("测试一：单例模型加载")
    print("=" * 60)

    embedder_a = BGEMEmbedder.get_instance()
    embedder_b = BGEMEmbedder.get_instance()

    assert embedder_a is embedder_b, "两次 get_instance() 应返回同一对象"
    assert embedder_a._model is not None, "模型应已加载到 _model"

    print(f"  实例 id：{id(embedder_a)}")
    print(f"  两次调用同一实例：{embedder_a is embedder_b}")
    print("  ✓ 单例加载通过\n")
    return embedder_a


def test_encode_query(embedder: BGEMEmbedder) -> None:
    """测试二：单条查询编码 — encode_query 返回 dense + sparse。"""
    print("=" * 60)
    print("测试二：单条查询编码")
    print("=" * 60)

    query = "商品聚合大模型中双塔召回架构是怎么设计的？"
    dense, sparse = embedder.encode_query(query)

    assert len(dense) == 1024, f"dense 维度应为 1024，实际 {len(dense)}"
    assert isinstance(sparse, dict) and len(sparse) > 0, "sparse 应为非空字典"

    print(f"  查询：{query}")
    print(f"  dense 维度：{len(dense)}，sparse 词数：{len(sparse)}")
    print(f"  dense 前5维：{dense[:5]}")
    print(f"  sparse 前5项：{list(sparse.items())[:5]}")
    print("  ✓ 单条查询编码通过\n")


def test_batch_encode(embedder: BGEMEmbedder) -> None:
    """测试三：批量文本编码 — encode 批量返回 dense + sparse 列表。"""
    print("=" * 60)
    print("测试三：批量文本编码")
    print("=" * 60)

    texts = [
        "双塔召回模型将用户和商品分别编码为向量，通过内积计算相关性。",
        "Hard Negative Sampling 选取与正样本相似但标签不同的样本作为难负例。",
        "LlamaFactory 支持 Qwen VL 多模态大模型的 LoRA 微调。",
    ]
    dense_vecs, sparse_vecs = embedder.encode(texts, batch_size=12)

    assert len(dense_vecs) == len(texts), "dense 条数应与输入一致"
    assert len(sparse_vecs) == len(texts), "sparse 条数应与输入一致"
    assert all(len(d) == 1024 for d in dense_vecs), "每条 dense 应为 1024 维"
    assert all(isinstance(s, dict) and len(s) > 0 for s in sparse_vecs), "每条 sparse 应为非空字典"

    print(f"  批量编码：{len(dense_vecs)} 条，每条 dense={len(dense_vecs[0])} 维")
    for i, (d, s) in enumerate(zip(dense_vecs, sparse_vecs)):
        print(f"  [{i}] sparse 词数：{len(s)}")
    print("  ✓ 批量文本编码通过\n")


def main() -> None:
    embedder = test_singleton_loading()
    test_encode_query(embedder)
    test_batch_encode(embedder)
    print("全部测试通过。")


if __name__ == "__main__":
    main()
