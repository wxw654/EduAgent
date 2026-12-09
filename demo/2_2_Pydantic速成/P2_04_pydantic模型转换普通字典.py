'''
需求：构建简单的Pydantic数据模型，并验证数据类型转换
'''
from pydantic import BaseModel,Field # pip install pydantic ==1.13
# TODO 1.构建简单的Pydantic数据模型
class User(BaseModel):
    name: str = Field(description="姓名，比如，姚明是一个姓名")
    age: int = Field(default=18,description="年龄，比如：一个18岁的中学生，18是年龄")
if __name__ == '__main__':
    # 前端的输入
    output = {"name":"张三"}
    # 转成Pydantic数据结构模型
    user =User(**output)
    print(user)

    # 把Pydantic模型转成普通字典
    print(user.model_dump())