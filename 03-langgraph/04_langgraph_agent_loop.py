import operator
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from config import cfg

# 1. Setup LLM
llm = ChatOpenAI(
    base_url=cfg.VLLM_BASE_URL,
    api_key=cfg.VLLM_API_KEY,
    model=cfg.VLLM_MODEL,
    temperature=0.7
)

# 2. Define State (เพิ่ม feedback)
class CodeState(TypedDict):
    requirement: str
    code: str
    iterations: int
    feedback: str

# 3. Define Nodes
def coder_node(state: CodeState):
    current_iter = state['iterations'] + 1
    print(f"\n👨‍💻 Coder: เขียนโค้ดรอบที่ {current_iter}")
    
    # --- Logic ใหม่: เช็คว่าเป็นการแก้ตาม Feedback หรือไม่ ---
    if state.get("feedback"):
        print(f"   (กำลังแก้ตามคอมเมนต์: {state['feedback']})")
        prompt = (
            f"โจทย์: {state['requirement']}\n"
            f"โค้ดเดิมของคุณถูกปฏิเสธเพราะ: {state['feedback']}\n"
            f"จงเขียนใหม่ให้ถูกต้องตามเงื่อนไข (ขอแค่ Code เท่านั้น):"
        )
    else:
        prompt = f"เขียน Python function สำหรับ: {state['requirement']}. ขอแค่ code ไม่ต้องมีคำอธิบาย"
    # ----------------------------------------------------

    code = llm.invoke(prompt).content
    return {"code": code, "iterations": current_iter, "feedback": ""} # เคลียร์ feedback ทิ้งเมื่อแก้แล้ว

def reviewer_node(state: CodeState):
    print("🧐 Reviewer: ตรวจโค้ด...")
    code = state['code']
    
    # เงื่อนไข: ห้ามใช้ 'import math'
    if "import math" in code:
        print("❌ ตรวจไม่ผ่าน: เจอ 'import math' (ผิดกฎ!)")
        # ส่ง Feedback กลับไป และตั้งค่า code เป็น REJECT
        return {"code": "REJECT", "feedback": "ห้ามใช้ library 'math' ให้เขียน logic คำนวณเอง"} 
    else:
        print("✅ ตรวจผ่าน: ไม่เจอ library ต้องห้าม")
        return {"code": "PASS"}

def should_continue(state: CodeState):
    # if state["code"] == "PASS" or state["iterations"] >= 3:
    if state["code"] == "PASS":
        return "end"
    else:
        return "retry"

# 4. Build Graph
workflow = StateGraph(CodeState)
workflow.add_node("coder", coder_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("coder")
workflow.add_edge("coder", "reviewer")

workflow.add_conditional_edges(
    "reviewer",
    should_continue,
    {
        "end": END,
        "retry": "coder"
    }
)

app = workflow.compile()

# 5. Run (เปลี่ยนโจทย์เพื่อล่อเป้า!)
# สั่งให้ "ใช้ import math" เพื่อให้รอบแรกโดนตีกลับแน่นอน
inputs = {
    "requirement": "คำนวณ Square Root ของเลข n โดย'ต้องใช้' import math เท่านั้น", 
    # "requirement": "เขียนโปรแกรมหาค่าต่ำสุดในลิสต์ โดย'ต้องใช้' import math เท่านั้น", 
    "code": "", 
    "iterations": 0,
    "feedback": ""
}

# แสดงแผนภาพ Workflow
try:
    # ดึงข้อมูลรูปภาพ (binary)
    png_bytes = app.get_graph().draw_mermaid_png()
    
    # บันทึกลงไฟล์ชื่อ graph_flow4.png
    with open("graph_flow4.png", "wb") as f:
        f.write(png_bytes)
    print("✅ บันทึกแผนภาพลงไฟล์ 'graph_flow4.png' เรียบร้อยแล้ว")
except Exception:
    print(f"ไม่สามารถวาดกราฟได้: {e}")
    # ถ้าวาดรูปไม่ได้ ให้ปริ้นเป็น Text Mermaid แทน
    print(app.get_graph().draw_mermaid())

print("--- เริ่มการทดสอบ Agent Loop ---")
final = app.invoke(inputs)

if final["code"] == "PASS":
    print("\n🎉 งานสำเร็จ! Agent แก้ไขตัวเองจนผ่านกฎได้")
else:
    print("\n💀 ล้มเหลว! แก้ครบ 3 รอบแล้วยังไม่ผ่าน")