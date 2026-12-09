# backend/core/knowledge_base.py（if __name__ 块中追加）

from pymilvus import MilvusClient as _MilvusClient
from backend.config import get_settings as _get_settings

_s = _get_settings()
_client = _MilvusClient(uri=f"http://{_s.milvus_host}:{_s.milvus_port}")
rows = _client.query(
        collection_name="knowledge_domain",
        filter='tenant_id == "tenant_default"',
        output_fields=["id", "source_name", "chunk_index"],
        limit=5,
    )
print(f"\n验证写入：查到 {len(rows)} 条（展示前5）：")
for r in rows:
    print(f"  [{r['chunk_index']}] {r['source_name']}")
