from fastapi import FastAPI

app = FastAPI(title="路径参数、查询参数演示")

# ========== 路径参数 Path Parameter ==========
# 参数写在URL路径 {review_id}
@app.get("/reviews/{review_id}")
async def get_review(review_id: str):
    """路径参数：URL中 /reviews/xxx，xxx就是review_id"""
    return {"review_id": review_id, "status": "completed"}

# ========== 查询参数 Query Parameter ==========
# URL ?key=value，函数普通参数，带默认值
@app.get("/reviews")
async def list_reviews(page: int = 1, size: int = 10):
    """查询参数：?page=2&size=20，不传使用默认值"""
    return {"page": page, "size": size}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("demo:app", reload=True, use_colors=False)