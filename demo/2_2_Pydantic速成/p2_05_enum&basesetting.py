'''
需求：实现一个Enum和BaseSetting模型
'''
from enum import Enum
from pydantic_settings import BaseSettings
from dotenv import load_dotenv
load_dotenv(r"E:\itcast_work\changsha_AI_1_eduagent\3_code\EduAgent\.env.local")
# TODO 1.实现一个Enum,定义模拟面试Agent状态机
class MyEnum(str,Enum):
    #状态机 阶段1：自我介绍阶段---> 阶段2：技术面试--->阶段3：项目面试--->阶段4：提问环节-->阶段4：结束
    WARM :str = "warm" #阶段1：自我介绍阶段
    TECH :str = "tech" #阶段2：技术面试
    PROJECT :str = "project" #阶段3：项目面试
    QUESTION:str = "question" #阶段4：提问环节
    FINISH :str = "finish" # 阶段5：结束


# TODO 2.实现BaseSetting模型
class MySettings(BaseSettings):
    DB_HOST:str = "localhost"
    DB_PORT:str = "27017"

if __name__ == '__main__':
    # print(MyEnum.WARM.value)
    settings = MySettings()
    print(settings.DB_HOST)
    print(settings.DB_PORT)