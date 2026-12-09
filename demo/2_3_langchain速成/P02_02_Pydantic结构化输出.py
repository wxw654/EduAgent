'''
需求：基于Langchain框架，完成异步调用deepseek LLM，基于Pydantic数据模型，结构化输出
1.实例化一个LLM
2.初始化系统提示词
3.封装用户提示词
4.构建Pydantic数据结构模型
5.将LLM绑定数据结构模型，返回一个绑定好的LLM
6.使用绑定好的LLM异步调用Prompt
7.LLM的输出Pydantic数据模型对象
8.将数据模型对象转成普通的字典
'''
import asyncio
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from pydantic import BaseModel,Field
load_dotenv()
import os
#TODO 1.实例化一个LLM
def get_llm():
    llm =init_chat_model(model=os.getenv("DEEPSEEK_MODEL_CHAT"),
                    model_provider=os.getenv("DEEPSEEK_MODEL_PROVIDER"),
                    api_key=os.getenv("DEEPSEEK_API_KEY"),
                    base_url=os.getenv("DEEPSEEK_BASE_URL"),
                    temperature=0,)
    return llm
#TODO 2.初始化系统提示词
prompt = [SystemMessage(content="你是一个信息抽取专家，擅长从非结构化的文本中抽取结构化信息")]
#TODO 3.封装用户提示词
# 用户输入query
query ="我叫小明，今年 25 岁，住在上海。"
prompt.append(HumanMessage(content=query))

# TODO 4.构建Pydantic数据结构模型
class PersonInfo(BaseModel):
    name: str = Field(description="姓名")
    age:  int = Field(description="年龄（整数）")
    city: str = Field(description="所在城市")

#TODO 5.将LLM绑定数据结构模型，返回一个绑定好的LLM
llm = get_llm()
llm_model = llm.with_structured_output(PersonInfo,method="function_calling")

#TODO 6.使用绑定好的LLM异步调用Prompt
async def main():

    # # todo 7.异步调用
    # response =await llm_model.ainvoke(prompt)
    # print(response)

    # 流式输出：llm.astream()
     async for trunck in  llm_model.astream(prompt):
        print(trunck)

    # # TODO 8.将数据模型对象转成普通的字典
    # response = response.model_dump()
    # print(response)


if __name__ == '__main__':
    asyncio.run(main())