from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from config import cfg

# --- ส่วนที่ 0: Setup LLM (ใช้ vLLM ของคุณ) ---
llm = ChatOpenAI(
    base_url=cfg.VLLM_BASE_URL,
    api_key=cfg.VLLM_API_KEY,
    model=cfg.VLLM_MODEL,
    temperature=0.7
)

# --- ส่วนที่ 1: กำหนด State (หน่วยความจำกลาง) ---
# สร้าง Class State เพื่อกำหนดว่าในระบบนี้จะมีการส่งข้อมูลอะไรหากันบ้าง
class State(TypedDict):
    topic: str             # หัวข้อเรื่องตลก (รับค่าเข้ามาตอนเริ่ม)
    joke: str              # มุกตลกที่ AI แต่งมาครั้งแรก
    improved_joke: str     # มุกตลกที่ถูกปรับปรุงให้ดีขึ้น
    final_joke: str        # มุกตลกเวอร์ชันสุดท้าย (หลังจากขัดเกลาแล้ว)

# --- ส่วนที่ 2: กำหนด Nodes (ฟังก์ชันคนทำงาน) ---
def generate_joke(state: State):
    """Node ที่ 1: เรียก LLM เพื่อแต่งมุกตลกเริ่มต้น"""
    # สั่งให้ AI แต่งมุกจากหัวข้อ (topic) ที่อยู่ใน state
    msg = llm.invoke(f"Write a short joke about {state['topic']}")
    # ส่งคืนค่ากลับไปอัปเดตใน state (update key 'joke')
    return {"joke": msg.content}

def check_punchline(state: State):
    """Condition Node: ฟังก์ชันตัดสินใจ (Router) ว่ามุกตลกมีท่อนจบ (Punchline) หรือยัง"""
    
    # ตรวจสอบง่ายๆ: ถ้ามีเครื่องหมาย ? หรือ ! แสดงว่าน่าจะมีท่อนจบแล้ว
    if "?" in state["joke"] or "!" in state["joke"]:
    # if "just kidding" in state["joke"]:
        return "Pass" # ส่งสัญญาณว่า "ผ่าน"
    return "Fail"     # ส่งสัญญาณว่า "ไม่ผ่าน"

def improve_joke(state: State):
    """Node ที่ 2: เรียก LLM เพื่อปรับปรุงมุกให้ตลกขึ้น (ถ้ามุกแรกไม่ผ่าน)"""
    
    # สั่งให้ AI เพิ่มการเล่นคำ (wordplay) เข้าไปในมุกเดิม
    msg = llm.invoke(f"Make this joke funnier by adding wordplay: {state['joke']}")
    # อัปเดต key 'improved_joke' ใน state
    return {"improved_joke": msg.content}

def polish_joke(state: State):
    """Node ที่ 3: เรียก LLM เพื่อขัดเกลาครั้งสุดท้าย"""
    # สั่งให้ AI เติมจุดหักมุม (twist) เข้าไป
    msg = llm.invoke(f"Add a surprising twist to this joke: {state['improved_joke']}")
    # อัปเดต key 'final_joke' ใน state
    return {"final_joke": msg.content}


# --- ส่วนที่ 3: สร้าง Workflow (แผนผังการทำงาน) ---
# สร้างกราฟโดยใช้โครงสร้างข้อมูลจาก class State
workflow = StateGraph(State)

# เพิ่ม Node (จุดทำงาน) เข้าไปในระบบ
workflow.add_node("generate_joke", generate_joke)
workflow.add_node("improve_joke", improve_joke)
workflow.add_node("polish_joke", polish_joke)

# --- ส่วนที่ 4: เชื่อมเส้น (Edges) ---

# 1. เริ่มต้น (START) -> ให้วิ่งไปที่ node 'generate_joke' เป็นที่แรก
workflow.add_edge(START, "generate_joke")

# 2. เส้นทางแบบมีเงื่อนไข (Conditional Edge) จาก 'generate_joke'
# ให้เรียกฟังก์ชัน check_punchline เพื่อตรวจสอบ
# - ถ้าได้ค่า "Fail" ให้วิ่งไปหา node 'improve_joke'
# - ถ้าได้ค่า "Pass" ให้วิ่งไปจบการทำงานเลย (END)
workflow.add_conditional_edges(
    "generate_joke", check_punchline, {"Fail": "improve_joke", "Pass": END}
)

# 3. ถ้าเข้ามาเส้น 'improve_joke' แล้ว ให้วิ่งต่อไปที่ 'polish_joke' เสมอ
workflow.add_edge("improve_joke", "polish_joke")

# 4. จาก 'polish_joke' ให้จบการทำงาน (END)
workflow.add_edge("polish_joke", END)

# Compile (รวบรวมคำสั่งทั้งหมดเป็นแอปพลิเคชันพร้อมใช้งาน)
chain = workflow.compile()

# แสดงแผนภาพ Workflow 
try:
    # ดึงข้อมูลรูปภาพ (binary)
    png_bytes = chain.get_graph().draw_mermaid_png()
    
    # บันทึกลงไฟล์ชื่อ graph_flow2.png
    with open("graph_flow2.png", "wb") as f:
        f.write(png_bytes)
    print("✅ บันทึกแผนภาพลงไฟล์ 'graph_flow2.png' เรียบร้อยแล้ว")
except Exception:
    print(f"ไม่สามารถวาดกราฟได้: {e}")
    # ถ้าวาดรูปไม่ได้ ให้ปริ้นเป็น Text Mermaid แทน
    print(chain.get_graph().draw_mermaid())

# --- ส่วนที่ 5: เริ่มใช้งานจริง (Invoke) ---

# เรียกใช้งานโดยส่งหัวข้อ "cats" (แมว) เข้าไป
state = chain.invoke({"topic": "cats"})

# --- ส่วนที่ 6: แสดงผลลัพธ์ ---
print("Initial joke: (มุกแรก)")
print(state["joke"])
print("\n--- --- ---\n")

# เช็คว่าระบบได้วิ่งเข้าเส้นปรับปรุงมุกหรือไม่ (ถ้ามี key 'improved_joke' แสดงว่ามุกแรกไม่ผ่าน)
if "improved_joke" in state:
    print("Improved joke: (มุกที่ถูกปรับปรุง)")
    print(state["improved_joke"])
    print("\n--- --- ---\n")

    print("Final joke: (มุกสุดท้าย)")
    print(state["final_joke"])
else:
    # ถ้ามุกแรกผ่านเลย ก็จะไม่มี improved_joke
    print("Final joke: (จบที่มุกแรกเลย)")
    print(state["joke"])