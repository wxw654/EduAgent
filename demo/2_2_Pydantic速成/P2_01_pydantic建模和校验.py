'''
需求：构建简单的Pydantic数据模型，并验证数据类型转换
'''
from pydantic import BaseModel # pip install pydantic ==1.13
# TODO 1.构建简单的Pydantic数据模型
class User(BaseModel):
    name: str
    age: int
if __name__ == '__main__':
    # user = User(name="张三",age=18)
    # print(user)

    # TODO 2.证数据类型转换
    user = User(name="张三", age="十八")
    print(user)