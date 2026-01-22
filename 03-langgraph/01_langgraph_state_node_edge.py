from typing import TypedDict
from langgraph.graph import StateGraph, START, END

# 1. กำหนด State (Schema ของข้อมูลที่จะส่งต่อกัน)
class AgentState(TypedDict):
    question: str
    context: str
    answer: str

# 2. กำหนด Nodes (ฟังก์ชันทำงาน)
def retrieve_node(state: AgentState):
    print("---RETRIEVING---")
    # จำลองการค้นหา
    return {"context": "ข้อมูลที่ค้นหาเจอจาก Vector DB"}

def generate_node(state: AgentState):
    print("---GENERATING---")
    # จำลองการตอบคำถาม
    answer = f"ตอบคำถาม: {state['question']} ด้วยข้อมูล: {state['context']}"
    return {"answer": answer}

# 3. สร้าง Graph และเชื่อม Edges
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")   # เริ่มต้น -> ไปค้นหา
workflow.add_edge("retrieve", "generate") # ค้นหาเสร็จ -> ไปสร้างคำตอบ
workflow.add_edge("generate", END) # สร้างคำตอบเสร็จ -> จบ

app = workflow.compile()

# แสดงแผนภาพ Workflow
try:
    png_bytes = app.get_graph().draw_mermaid_png()
    
    # บันทึกลงไฟล์ชื่อ graph_flow1.png
    with open("graph_flow1.png", "wb") as f:
        f.write(png_bytes)
    print("✅ บันทึกแผนภาพลงไฟล์ 'graph_flow1.png' เรียบร้อยแล้ว")
except Exception:
    print(f"ไม่สามารถวาดกราฟได้: {e}")
    # ถ้าวาดรูปไม่ได้ ให้ปริ้นเป็น Text Mermaid แทน
    print(app.get_graph().draw_mermaid())

if __name__ == "__main__":
    # รัน Graph ด้วย State เริ่มต้น
    initial_state: AgentState = {
        "question": "LangGraph คืออะไร?", 
        "context": "", 
        "answer": ""
    }
    final_state = app.invoke(initial_state) 
    print("Final Answer:", final_state["answer"])