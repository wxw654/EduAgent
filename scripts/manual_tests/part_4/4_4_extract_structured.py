# 需要真实 DEEPSEEK_API_KEY
import asyncio
from backend.agents.resume.nodes import extract_text_node, extract_structured_node

async def main():
    # state = {"pdf_local_path": "/tmp/sample_resume.pdf"}
    state = {"pdf_local_path": r"E:\itcast_work\changsha_AI_1_eduagent\3_code\EduAgent\scripts\tmp\简历-1103.pdf"}
    state.update(await extract_text_node(state))          # 先提取文本
    result = await extract_structured_node(state)         # 再结构化
    s = result["structured"]
    print("姓名:", s["name"])
    print("技能:", s["skills_list"])
    print("项目数:", len(s["projects"]))

if __name__ == '__main__':
    asyncio.run(main())
