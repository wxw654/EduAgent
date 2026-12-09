from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class S(TypedDict):
    a: int
    b: int

def node1(state: S) -> dict:
    return {"a": 100}        # 只更新 a，不动 b

builder = StateGraph(S)
builder.add_node("n1", node1)
builder.add_edge(START, "n1")
builder.add_edge("n1", END)
graph = builder.compile()

print(graph.invoke({"a": 1, "b": 2}))






