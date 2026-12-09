'''
需求：构建简单的Pydantic数据模型，并验证数据类型转换
'''
from pydantic import BaseModel,Field # pip install pydantic ==1.13
# TODO 1.构建简单的Pydantic数据模型
class User(BaseModel):
    name: str = Field(description="姓名，比如，姚明是一个姓名")
    age: int = Field(default=18,description="年龄，比如：一个18岁的中学生，18是年龄")
if __name__ == '__main__':
    # user = User(name="张三",age=18)
    # print(user)

    # TODO 2.证数据类型转换
    user = User(name="张三")
    print(user)