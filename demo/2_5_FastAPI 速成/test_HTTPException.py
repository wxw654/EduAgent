from fastapi import FastAPI, HTTPException

app = FastAPI(title="HTTPException演示")

# 模拟数据库
mock_db = {
    "r001": {"review_id": "r001", "content": "这份简历很不错"},
    "r002": {"review_id": "r002", "content": "简历需要补充项目经历"}
}

def find_review(review_id: str):
    return mock_db.get(review_id)

@app.get("/reviews/{review_id}")
async def get_review(review_id: str):
    review = find_review(review_id)
    if review is None:
        raise HTTPException(status_code=404, detail="审查记录不存在")
    return review

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)