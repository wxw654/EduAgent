'''
需求：给langraph增加记忆
1.在状态里定义一个数组，保存记忆
2.图编译绑定cherckpoint为内存管理器（短期记忆）
3.图调用时绑定一个threadid,区分不同的会话；
'''
from typing import TypedDict,Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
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
    # TODO 1.在状态里定义一个数组，保存记忆
    message: Annotated[list,add_messages]
    question: str # 工作流的输入
    type:str # 分支节点的输出
    answer: str # LLM节点的输出
# TODO 条件边的路由函数
def route_method(state:WFState):
    type = state["type"] # 从状态里取出最新的状态值（chat、concept、code 三选一）
    return type
#TODO 2.实现节点
#todo 2.1 分支节点
def class_node(state:WFState):
    '''
    作用：根据用户的输入，判断意图
    '''
    question = state["question"]
    type ="chat"
    if "概念" in question:
        type ="concept"
    elif "code" in question:
        type ="code"
    else:
        type ="chat"
    return {"type":type}
#todo 2.2 闲聊节点
def chat_node(state:WFState):
    #todo 2.0 从状态里读取数据（用户输入question）
    question = state["question"]
    message = state["message"]
    #todo 2.1 实例化一个LLM
    llm = get_llm()
    #todo 2.2 初始化系统提示词
    message.append(SystemMessage("你是一个闲聊专家，擅长个性化的闲聊"))
    #todo 2.3 封装用户提示词(question加入prompt)
    message.append(HumanMessage(question))
    #todo 2.4 调用prompt,获取LLM的推理结果
    response = llm.invoke(message)
    #todo  2.5 更新状态
    return {"message":[response],"answer": response.content}
#todo 2.3 概念解读节点
def concept_node(state:WFState):
    #todo 2.0 从状态里读取数据（用户输入question）
    question = state["question"]
    message = state["message"]
    #todo 2.1 实例化一个LLM
    llm = get_llm()
    #todo 2.2 初始化系统提示词
    message.append(SystemMessage("你是一个概念解读专家，擅长从概念原理的角度分析问题"))
    #todo 2.3 封装用户提示词(question加入prompt)
    message.append(HumanMessage(question))
    #todo 2.4 调用prompt,获取LLM的推理结果
    response = llm.invoke(message)
    #todo  2.5 更新状态
    return {"message":[HumanMessage(question),response],"answer": response.content}
#todo 2.4 代码节点
def code_node(state:WFState):
    #todo 2.0 从状态里读取数据（用户输入question）
    question = state["question"]
    message = state["message"]
    #todo 2.1 实例化一个LLM
    llm = get_llm()
    #todo 2.2 初始化系统提示词
    message.append(SystemMessage("你是一个python编程专家，擅长编写python程序"))
    #todo 2.3 封装用户提示词(question加入prompt)
    message.append(HumanMessage(question))
    #todo 2.4 调用prompt,获取LLM的推理结果
    response = llm.invoke(message)
    #todo  2.5 更新状态
    return {"message":[HumanMessage(question),response],"answer": response.content}
#TODO 3.构建工作流
def get_graph():
    #todo 3.1 初始化一张图（默认有两个节点：START,END）
    builder = StateGraph(WFState)
    #todo 3.2 在图里增加节点
    builder.add_node("class_node", class_node)
    builder.add_node("chat_node", chat_node)
    builder.add_node("concept_node", concept_node)
    builder.add_node("code_node", code_node)
    #todo 3.3 增加边，构建工作流
    builder.add_edge(START,"class_node") # 实体边
    builder.add_conditional_edges("class_node", route_method,{"chat":"chat_node","code":"code_node","concept":"concept_node"})
    # 实体边
    builder.add_edge("chat_node",END)
    builder.add_edge("concept_node", END)
    builder.add_edge("code_node", END)
    #todo 3.4 编译工作流
    # TODO 2.图编译绑定cherckpoint为内存管理器（短期记忆）
    graph =builder.compile(checkpointer=MemorySaver())
    return graph


if __name__ == '__main__':
    # TODO 3.5 调用工作流
    question ="冒泡排序"
    graph = get_graph()
    # TODO 3.图调用时绑定一个threadid,区分不同的会话；
    config1={"configurable": {"thread_id": "user-1"}}
    config2 = {"configurable": {"thread_id": "user-2"}}
    response1=graph.invoke({"question": "冒泡排序算法的概念是什么？"},config=config1)
    response2 =graph.invoke({"question":"写一下这个算法的code"},config=config2)
    response3 = graph.invoke({"question": "把这个算法翻译成德文"}, config=config1)
    print(f"response1:{response1}")
    print(f"response2:{response2}")
    print(f"response3:{response3}")