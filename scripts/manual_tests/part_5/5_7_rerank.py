from backend.core.reranker import  retrieve
query = "商品聚合多模态大模型项目主要讲的是什么内容"
results = retrieve(query, tenant_id="tenant_default")
print(f"results[0]: {results[0]}")
print("*"*80)
print(f"results[1] : {results[1]}")