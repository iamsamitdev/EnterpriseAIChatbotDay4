from typing import TypedDict, Literal
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from config import cfg

# 1. Setup LLM (ใช้ vLLM ของคุณ)
llm = ChatOpenAI(
    base_url=cfg.VLLM_BASE_URL,
    api_key=cfg.VLLM_API_KEY,
    model=cfg.VLLM_MODEL,
    temperature=0.7
)

# 2. Define State
class AgentState(TypedDict):
    question: str
    answer: str
    category: str # เก็บประเภทคำถาม (Math / General)

# 3. Define Nodes
def categorize_node(state: AgentState):
    print("🧠 Router: กำลังแยกประเภทคำถาม...")
    
    # 1. Few-Shot Prompt: ให้ตัวอย่างมันดูเลยว่าต้องตอบยังไง (จำเป็นมากสำหรับโมเดลเล็ก)
    system_prompt = """
    คุณคือ Router แยกประเภทคำถาม หน้าที่ของคุณคือตอบแค่คำว่า 'MATH' หรือ 'GENERAL' เท่านั้น ห้ามมีคำอธิบายอื่น
    
    ตัวอย่างการตอบ:
    User: "1+1 เท่ากับเท่าไหร่"
    AI: MATH
    
    User: "สวัสดีครับ"
    AI: GENERAL
    
    User: "ช่วยเขียนโค้ด Python หน่อย"
    AI: GENERAL
    
    User: "ขอสูตรหาพื้นที่วงกลม"
    AI: MATH
    """
    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User: '{state['question']}'"}
    ]
    
    # 2. เรียกใช้งาน
    response_content = llm.invoke(messages).content.strip().upper()
    print(f"   [DEBUG] AI ตอบว่า: {response_content}")

    # 3. Logic การตรวจที่ปลอดภัยขึ้น (Clean ข้อมูลก่อนเช็ค)
    # ลบเครื่องหมายวรรคตอนออกให้หมด เผื่อมันตอบ "MATH." หรือ "'MATH'"
    import re
    clean_response = re.sub(r'[^\w\s]', '', response_content) 
    
    category = "GENERAL" # Default
    
    # เช็คแบบ Exact Match (ตรงตัวเป๊ะๆ) ดีกว่าสำหรับโมเดลเล็กที่ถูกเทรนมาดีแล้ว
    if "MATH" in clean_response.split(): 
        category = "MATH"
    elif "GENERAL" in clean_response.split():
        category = "GENERAL"
        
    print(f"   => สรุปเลือกเส้นทาง: {category}")
    return {"category": category}

def math_expert_node(state: AgentState):
    print("🧮 Math Expert: รับงานคำนวณ...")
    ans = llm.invoke(f"ช่วยคำนวณและแสดงวิธีทำ: {state['question']}")
    return {"answer": ans.content}

def general_chat_node(state: AgentState):
    print("💬 General Bot: รับงานชวนคุย...")
    ans = llm.invoke(f"ตอบคำถามทั่วไปแบบเป็นกันเอง: {state['question']}")
    return {"answer": ans.content}

# 4. Define Logic (เงื่อนไขการไปต่อ)
def route_logic(state: AgentState) -> Literal["math_expert", "general_bot"]:
    if state["category"] == "MATH":
        return "math_expert"
    else:
        return "general_bot"

# 5. Build Graph
workflow = StateGraph(AgentState)

workflow.add_node("router", categorize_node)
workflow.add_node("math_expert", math_expert_node)
workflow.add_node("general_bot", general_chat_node)

workflow.set_entry_point("router")

# เชื่อมเส้นแบบมีเงื่อนไข (Conditional Edge)
workflow.add_conditional_edges(
    "router",          # จุดเริ่มต้น
    route_logic,       # ฟังก์ชันตัดสินใจ
    {                  # แผนที่ปลายทาง
        "math_expert": "math_expert",
        "general_bot": "general_bot"
    }
)

workflow.add_edge("math_expert", END)
workflow.add_edge("general_bot", END)

# 6. Run
app = workflow.compile()

# แสดงแผนภาพ Workflow
try:
    # ดึงข้อมูลรูปภาพ (binary)
    png_bytes = app.get_graph().draw_mermaid_png()
    
    # บันทึกลงไฟล์ชื่อ graph_flow3.png
    with open("graph_flow3.png", "wb") as f:
        f.write(png_bytes)
    print("✅ บันทึกแผนภาพลงไฟล์ 'graph_flow3.png' เรียบร้อยแล้ว")
except Exception:
    print(f"ไม่สามารถวาดกราฟได้: {e}")
    # ถ้าวาดรูปไม่ได้ ให้ปริ้นเป็น Text Mermaid แทน
    print(app.get_graph().draw_mermaid())

# ทดสอบระบบ
# ลองถามคำถามทั่วไป
# inputs = {"question": "สวัสดีครับคุณชื่ออะไร", "answer": "", "category": ""}
# ลองถามคำถามเลข
inputs = {"question": "ขอวิธีหาพื้นที่วงกลมรัศมี 7 เมตร", "answer": "", "category": ""}
result = app.invoke(inputs)
print(f"\n✅ ผลลัพธ์ ({result['category']}):\n{result['answer']}")