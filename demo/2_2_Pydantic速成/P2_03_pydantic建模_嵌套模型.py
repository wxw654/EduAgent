'''
需求：实现一个嵌套模型
'''
from pydantic import BaseModel,Field # pip install pydantic ==1.13
# TODO 1.构建简单的Pydantic数据模型
class Friend(BaseModel):
    name: str = Field(description="姓名，比如，姚明是一个姓名")

# TODO 2.实现了一个嵌套模型
class User(BaseModel):
    name: str = Field(description="姓名")
    friend: list[Friend] =Field(default_factory=list)


if __name__ == '__main__':
    # user = User(name="张三",age=18)
    # print(user)

    # TODO 2.证数据类型转换
    user = User(name="张三",friend=[{"name":"王五"},{"name":"老六"}])
    print(user)