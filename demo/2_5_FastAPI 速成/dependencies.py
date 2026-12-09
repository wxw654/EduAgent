from typing import AsyncGenerator
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

# ---------------------- 模拟数据库会话依赖 get_db (yield型依赖) ----------------------
class MockAsyncSession:
    """模拟异步DB会话"""
    async def commit(self):
        print("✅ db commit 提交事务")

    async def rollback(self):
        print("❌ db rollback 回滚事务")

    async def close(self):
        print("🔌 db session 关闭连接")


async def get_db() -> AsyncGenerator[MockAsyncSession, None]:
    """获取数据库会话，yield依赖：yield前准备资源；接口执行完执行yield之后逻辑"""
    session = MockAsyncSession()
    try:
        yield session          # 把session交给接口使用
        await session.commit() # 接口正常走完：提交
    except Exception:
        await session.rollback() # 接口抛异常：回滚
        raise
    finally:
        await session.close()


# ---------------------- JWT鉴权依赖 get_current_user ----------------------
bearer_scheme = HTTPBearer()

def verify_jwt(token: str):
    """模拟JWT校验伪代码，真实项目用pyjwt"""
    if token == "valid_token_123":
        return {"id": 1001, "role": "admin"}
    return None


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme)
) -> dict:
    token = credentials.credentials
    user = verify_jwt(token)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="无效的认证凭证"
        )
    return {"user_id": user["id"], "role": user["role"]}