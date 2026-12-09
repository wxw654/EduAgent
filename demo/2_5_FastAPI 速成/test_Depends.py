from fastapi import FastAPI, Depends
from dependencies import get_db, get_current_user
# 模拟会话类型
from dependencies import MockAsyncSession

app = FastAPI(title="Depends 依赖注入演示")


@app.get("/my-reviews")
async def my_reviews(
    db: MockAsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    """同时使用两个依赖：数据库会话 + 登录鉴权"""
    print(f"接口内部拿到db对象: {db}")
    print(f"当前登录用户信息: {current_user}")
    return {
        "user": current_user["user_id"],
        "role": current_user["role"],
        "data": ["评论1", "评论2"]
    }


# 测试接口：模拟业务报错，观察db回滚逻辑
@app.get("/test-error")
async def test_error(
    db: MockAsyncSession = Depends(get_db),
    current_user: dict = Depends(get_current_user)
):
    raise Exception("模拟业务异常，观察数据库rollback")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("test_Depends:app", reload=True, use_colors=False)