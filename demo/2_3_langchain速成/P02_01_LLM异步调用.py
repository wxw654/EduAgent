'''
需求：基于Langchain框架，使用异步方式调用deepseek LLM
1.实例化一个LLM
2.初始化系统提示词
3.封装用户提示词
4.LLM异步调用Prompt
5.LLM的输出
'''
import asyncio
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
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
prompt = [SystemMessage(content="你是一个数学家，擅长从逻辑推理的角度分析问题")]
#TODO 3.封装用户提示词
# 用户输入query
query ="北京天气不错！"
prompt.append(HumanMessage(content=query))
#TODO 4.LLM异步调用Prompt
async def main():
    # todo 1.实例化模型
    llm = get_llm()
    # todo 2.异步调用
    response =await llm.ainvoke(prompt)
    # TODO 5.LLM的输出
    print(response)

if __name__ == '__main__':
    asyncio.run(main())