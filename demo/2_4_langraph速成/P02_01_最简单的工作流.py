'''
需求：现在把节点连成一张图，搭一个最简单的**直线图**（query → LLM闲聊 → response）
1.初始化Agent的状态
2.实现闲聊节点
2.0 从状态里读取数据（用户输入question）
2.1 实例化一个LLM
2.2 初始化系统提示词
2.3 封装用户提示词(question加入prompt)
2.4 调用prompt,获取LLM的推理结果
2.5 更新状态
3.构建工作流
3.1 初始化一张图（默认有两个节点：START,END）
3.2 在图里增加节点
3.3 增加边，构建工作流
3.4 编译工作流
3.5 调用工作流
'''
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
load_dotenv()
import os
def get_llm():
    llm =init_chat_model(model=os.getenv("DEEPSEEK_MODEL_CHAT"),
                    model_provider=os.getenv("DEEPSEEK_MODEL_PROVIDER"),
                    api_key=os.getenv("DEEPSEEK_API_KEY"),
                    base_url=os.getenv("DEEPSEEK_BASE_URL"),
                    temperature=0,)
    return llm
#TODO 1.初始化Agent的状态
class WFState(TypedDict):
    question: str # 工作流的输入
    answer: str # LLM节点的输出
#TODO 2.实现闲聊节点
def chat_node(state:WFState):
    #todo 2.0 从状态里读取数据（用户输入question）
    question = state["question"]
    #todo 2.1 实例化一个LLM
    llm = get_llm()
    #todo 2.2 初始化系统提示词
    prompt = [SystemMessage("你是一个闲聊专家，擅长个性化的闲聊")]
    #todo 2.3 封装用户提示词(question加入prompt)
    prompt.append(HumanMessage(question))
    #todo 2.4 调用prompt,获取LLM的推理结果
    response = llm.invoke(prompt)
    #todo  2.5 更新状态
    return {"answer": response.content}

#TODO 3.构建工作流
def get_graph():
    #todo 3.1 初始化一张图（默认有两个节点：START,END）
    builder = StateGraph(WFState)
    #todo 3.2 在图里增加节点
    builder.add_node("chat_node", chat_node)
    #todo 3.3 增加边，构建工作流
    builder.add_edge(START,"chat_node")
    builder.add_edge("chat_node",END)
    #todo 3.4 编译工作流
    graph =builder.compile()
    return graph


if __name__ == '__main__':
    # TODO 3.5 调用工作流
    question ="北京的天气真不错！"
    graph = get_graph()
    response =graph.invoke({"question":question})
    print(response)