## AI Chatbot On-Premise with LangGraph and vLLM - Day 4

### Download Trainging Document

[Click here to download the training document](https://bit.ly/ai-chatbot-python)

### 📋 Content
1. [LangGraph Overview](#langgraph-overview)
2. [สร้าง AI API ด้วย FastAPI และ LangGraph](#สร้าง-ai-api-ด้วย-fastapi-และ-langgraph)

### 1. LangGraph Overview

#### 1.1. ข้อจำกัดของ LangChain แบบเดิม (Chains) vs. LangGraph (Cyclic)
- **LangChain (Chains)**: ทำงานแบบ Linear (เส้นตรง) หรือ DAG (Directed Acyclic Graph) คือ A -> B -> C จบการทำงาน เหมาะกับงานที่ขั้นตอนตายตัว (Deterministic) แต่ "ไม่ยืดหยุ่น" เมื่อต้องการวนลูป (Loop) เช่น การตรวจสอบผลลัพธ์แล้วให้กลับไปแก้ใหม่ (Retry/Correction)

- **LangGraph (Cyclic)**: ทำงานแบบ Cyclic Graph (วงกลม) อนุญาตให้ Flow วนกลับมาที่จุดเดิมได้ (Loops) ซึ่งสำคัญมากสำหรับการสร้าง Agent ที่มีความฉลาด เพราะ Agent ต้องสามารถ "คิด" และ "ลองทำใหม่" ได้จนกว่าจะพอใจ

- **ภาพเปรียบเทียบ**:
    - Chain: รับคำสั่ง -> ค้นหา -> ตอบ (จบ)
    - Graph: รับคำสั่ง -> ค้นหา -> (ข้อมูลไม่พอ?) -> ค้นหาเพิ่ม -> สรุป -> ตอบ

#### 1.2. ทำไมต้องใช้ LangGraph?

**LangGraph** เป็น framework ที่ช่วยให้เราสามารถสร้าง AI application ได้อย่างรวดเร็วและง่ายดาย โดยมีฟีเจอร์เด่น ๆ ดังนี้:
- **Node-based Architecture**: LangGraph ใช้แนวคิดของ node-based architecture ที่ช่วยให้เราสามารถสร้างและจัดการ workflow ของ AI application ได้อย่างมีประสิทธิภาพ
- **Integration with LLMs**: LangGraph รองรับการเชื่อมต่อกับ Large Language Models (LLMs) หลายตัว เช่น OpenAI, Hugging Face, และอื่น ๆ
- **Extensibility**: LangGraph มีความยืดหยุ่นสูง ทำให้เราสามารถเพิ่มฟีเจอร์ใหม่ ๆ หรือปรับแต่ง existing nodes ได้ตามต้องการ
- **Visualization**: LangGraph มีเครื่องมือสำหรับการ visualize workflow ที่ช่วยให้เราสามารถดูภาพรวมของ AI application ได้อย่างชัดเจน

#### 1.3 ทำความเข้าใจ Nodes, Edges, และ State
ส่วนประกอบหัวใจหลักของ LangGraph มี 3 อย่าง ได้แก่ Nodes, Edges, และ State

<img src="https://miro.medium.com/v2/resize:fit:4800/format:webp/0*ERyk481gj7D2ERRh.jpeg" alt="LangGraph Components" width="600"/>

1. **State (หน่วยความจำกลาง):** เปรียบเสมือน "กระดานไวท์บอร์ด" ที่ทุก Node เข้ามาอ่านและเขียนข้อมูลได้ (เช่น ข้อความแชทล่าสุด, เอกสารที่หาเจอ)

2. **Nodes (จุดทำงาน):** ฟังก์ชัน Python ธรรมดาที่รับ State เข้ามาประมวลผล แล้วส่งค่า State ใหม่ออกไป (เช่น Node สำหรับค้นหา Google, Node สำหรับให้ AI ตอบ)

3. **Edges (เส้นเชื่อม):** ตัวกำหนดทิศทางว่าทำ Node นี้เสร็จ จะไป Node ไหนต่อ (มีทั้งแบบไปตามปกติ และแบบมีเงื่อนไข Conditional Edge)

#### 1.4 ตัวอย่างการสร้าง Graph ง่าย ๆ ด้วย LangGraph
##### 1.4.1 สร้างโฟลเดอร์โปรเจค
```bash
mkdir 03-langgraph
cd 03-langgraph
```
##### 1.4.2 ทำการ Initialize uv ในโฟลเดอร์โปรเจกต์
```bash
uv init --python 3.13
```

คำสั่งนี้จะสร้างไฟล์:
- `main.py` (สามารถลบได้)
- `pyproject.toml` (ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์)
- `.python-version` (ระบุเวอร์ชันของ Python ที่ใช้ในโปรเจกต์)
- `.gitignore` (ใช้สำหรับระบุไฟล์หรือโฟลเดอร์ที่ไม่ต้องการให้ Git ติดตาม)
- `README.md` (ไฟล์เอกสารสำหรับโปรเจกต์)

รู้จักกับไฟล์สำคัญ:
- `pyproject.toml`: ไฟล์นี้ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์

```toml
[project]
name = "03-langgraph"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.13"
dependencies = []
```

- `uv.lock`: ไฟล์ล็อกที่บันทึกเวอร์ชันของแพ็กเกจที่ติดตั้งในโปรเจกต์ เพื่อให้แน่ใจว่าโปรเจกต์จะใช้แพ็กเกจเวอร์ชันเดียวกันทุกครั้งที่ติดตั้ง

ทดสอบติดตั้ง Virtual Environment สำเร็จหรือไม่:
```bash
uv run python --version
```
คำสั่งนี้จะสร้าง Virtual Environment และรัน Python ภายในสภาพแวดล้อมนั้น

##### 1.4.3 ติดตั้ง Dependencies
```bash
uv add langchain langchain-openai python-dotenv
```
อธิบาย:
- `langchain`: ไลบรารีหลักสำหรับการสร้างแอปพลิเคชันที่ใช้ LLM
- `langchain-openai`: โมดูลเสริมสำหรับการเชื่อมต่อกับ OpenAI API
- `python-dotenv`: ไลบรารีสำหรับการจัดการตัวแปรสิ่งแวดล้อมจากไฟล์ .env

##### 1.4.4 สร้างไฟล์ .env สำหรับเก็บ API Key
สร้างไฟล์ `.env` ในโฟลเดอร์โปรเจกต์ และเพิ่มบรรทัดนี้ลงไป:
```
# vLLM Configuration
VLLM_BASE_URL="http://147.182.145.101:8000/v1"
VLLM_API_KEY="8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c"
VLLM_MODEL_NAME="Qwen/Qwen3-32B-AWQ"
# VLLM_BASE_URL="http://localhost/v1"
# VLLM_API_KEY="EMPTY"
# VLLM_MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"

# Embedding Configuration
EMBEDDING_URL="http://147.182.145.101:8081"
EMBEDDING_API_KEY="dummy_token"

# Qdrant Configuration
QDRANT_URL="http://147.182.145.101:6333"
QDRANT_API_KEY="ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b"
QDRANT_COLLECTION="my_knowledge_base"
```
##### 1.4.5 สร้างไฟล์ config.py สำหรับโหลดตัวแปร environment
สร้างไฟล์ `config.py` ในโฟลเดอร์โปรเจกต์ และเพิ่มโค้ดนี้ลงไป:
```python
# config.py
import os
from dotenv import load_dotenv

# โหลด .env อัตโนมัติทันทีที่ import ไฟล์นี้
load_dotenv()

class Config:
    # vLLM
    VLLM_BASE_URL = os.getenv("VLLM_BASE_URL")
    VLLM_API_KEY = os.getenv("VLLM_API_KEY")
    VLLM_MODEL = os.getenv("VLLM_MODEL_NAME")
    
    # Embedding
    EMBEDDING_URL = os.getenv("EMBEDDING_URL")
    
    # Qdrant
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION")

# สร้าง Instance ไว้ใช้เลย
cfg = Config()
```
##### 1.4.6 สร้าง Graph ง่าย ๆ
สร้างไฟล์ `01_langgraph_state_node_edge.py` ในโฟลเดอร์โปรเจกต์ และเพิ่ม
โค้ดนี้ลงไป:
```python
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
    # จำลองการตอบ
    answer = f"ตอบคำถาม: {state['question']} ด้วยข้อมูล: {state['context']}"
    return {"answer": answer}

# 3. สร้าง Graph และเชื่อม Edges
workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")   # เริ่มต้น -> ไปค้นหา
workflow.add_edge("retrieve", "generate") # ค้นหาเสร็จ -> ไปสร้างคำตอบ
workflow.add_edge("generate", END)     # สร้างคำตอบเสร็จ -> จบ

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
    initial_state: AgentState = {"question": "LangGraph คืออะไร?", "context": "", "answer": ""}
    final_state = app.invoke(initial_state) 
    print("Final Answer:", final_state["answer"])
```
##### 1.4.7 รัน Graph
```bash
uv run 01_langgraph_state_node_edge.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
---RETRIEVING---
---GENERATING---
Final Answer: ตอบคำถาม: LangGraph คืออะไร? ด้วยข้อมูล: ข้อมูลที่ค้นหาเจอจาก Vector DB
```

#### 1.5 ตัวอย่างการใช้ LangGraph กับ LLM
##### 1.5.1 สร้างไฟล์ 02_langgraph_with_llm.py สำหรับเชื่อมต่อ vLLM
สร้างไฟล์ 02_langgraph_with_llm.py ในโฟลเดอร์โปรเจกต์ และเพิ่มโค้ดนี้ลงไป:
```python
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
```
##### 1.5.2 รัน Graph ที่เชื่อมต่อ vLLM
```bash
uv run 02_langgraph_with_llm.py
```

#### 1.6 ตัวอย่างการใช้ LangGraph Conditional Edges (การตัดสินใจ)
##### 1.6.1 สร้างไฟล์ 03_langgraph_router_node.py
สร้างไฟล์ 03_langgraph_router_node.py ในโฟลเดอร์โปรเจกต์ และเพิ่มโค้ดนี้ลงไป:
```python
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

# ลองถามคำถามเลข
# inputs = {"question": "สวัสดีครับคุณชื่ออะไร", "answer": "", "category": ""}
inputs = {"question": "ขอวิธีหาพื้นที่วงกลมรัศมี 7 เมตร", "answer": "", "category": ""}
result = app.invoke(inputs)
print(f"\n✅ ผลลัพธ์ ({result['category']}):\n{result['answer']}")
```
##### 1.6.2 รัน Graph ที่มี Router Node
```bash
uv run 03_langgraph_router_node.py
```

#### 1.7 The "Loop" (Agent ที่แก้จนกว่าจะถูก)
##### 1.7.1 สร้างไฟล์ 04_langgraph_agent_loop.py
สร้างไฟล์ 04_langgraph_agent_loop.py ในโฟลเดอร์โปรเจกต์ และเพิ่มโค้ดนี้ลงไป:
```python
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
    feedback: str  # <--- เพิ่มตรงนี้ เพื่อส่งคำด่ากลับไปหา Coder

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
    if state["code"] == "PASS" or state["iterations"] >= 3:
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
```
##### 1.7.2 รัน Graph ที่มี Loop
```bash
uv run 04_langgraph_agent_loop.py
```

---
### 2. สร้าง AI API ด้วย FastAPI และ LangGraph
#### 2.1 เตรียมโปรเจกต์
สร้างโฟลเดอร์โปรเจค
```bash
mkdir 04-backend-fastapi
cd 04-backend-fastapi
```
#### 2.2 ทำการ Initialize uv ในโฟลเดอร์โปรเจกต์
```bash
uv init --python 3.13
```

คำสั่งนี้จะสร้างไฟล์:
- `main.py` (สามารถลบได้)
- `pyproject.toml` (ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์)
- `.python-version` (ระบุเวอร์ชันของ Python ที่ใช้ในโปรเจกต์)
- `.gitignore` (ใช้สำหรับระบุไฟล์หรือโฟลเดอร์ที่ไม่ต้องการให้ Git ติดตาม)
- `README.md` (ไฟล์เอกสารสำหรับโปรเจกต์)

รู้จักกับไฟล์สำคัญ:
- `pyproject.toml`: ไฟล์นี้ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์

```toml
[project]
name = "04-backend-fastapi"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.13"
dependencies = []
```

- `uv.lock`: ไฟล์ล็อกที่บันทึกเวอร์ชันของแพ็กเกจที่ติดตั้งในโปรเจกต์ เพื่อให้แน่ใจว่าโปรเจกต์จะใช้แพ็กเกจเวอร์ชันเดียวกันทุกครั้งที่ติดตั้ง

ทดสอบติดตั้ง Virtual Environment สำเร็จหรือไม่:
```bash
uv run python --version
```
คำสั่งนี้จะสร้าง Virtual Environment และรัน Python ภายในสภาพแวดล้อมนั้น

#### 2.3 ติดตั้ง Dependencies
```bash
uv add fastapi uvicorn langchain langchain-openai python-dotenv
```
อธิบาย:
- `fastapi`: เว็บเฟรมเวิร์กสำหรับสร้าง API
- `uvicorn`: ASGI server สำหรับรันแอปพลิเคชัน
- `langchain`: ไลบรารีหลักสำหรับการสร้างแอปพลิเคชันที่ใช้ LLM
- `langchain-openai`: โมดูลเสริมสำหรับการเชื่อมต่อกับ OpenAI API
- `python-dotenv`: ไลบรารีสำหรับการจัดการตัวแปรสิ่งแวดล้อมจากไฟล์ .env

#### 2.4 สร้างไฟล์ .env สำหรับเก็บ API Key
สร้างไฟล์ `.env` ในโฟลเดอร์โปรเจกต์ และเพิ่มบรรทัดนี้ลงไป:
```
# vLLM Configuration
VLLM_BASE_URL="http://147.182.145.101:8000/v1"
VLLM_API_KEY="8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c"
VLLM_MODEL_NAME="Qwen/Qwen3-32B-AWQ"
# VLLM_BASE_URL="http://localhost/v1"
# VLLM_API_KEY="EMPTY"
# VLLM_MODEL_NAME="Qwen/Qwen2.5-1.5B-Instruct"

# Embedding Configuration
EMBEDDING_URL="http://147.182.145.101:8081"
EMBEDDING_API_KEY="dummy_token"

# Qdrant Configuration
QDRANT_URL="http://147.182.145.101:6333"
QDRANT_API_KEY="ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b"
QDRANT_COLLECTION="my_knowledge_base"
```
#### 2.5 สร้างไฟล์ config.py สำหรับโหลดตัวแปร environment
สร้างไฟล์ `config.py` ในโฟลเดอร์ `src` และเพิ่มโค้ดนี้ลงไป:
```python
import os
from dotenv import load_dotenv

# โหลด .env อัตโนมัติทันทีที่ import ไฟล์นี้
load_dotenv()

class Config:
    # vLLM
    VLLM_BASE_URL = os.getenv("VLLM_BASE_URL")
    VLLM_API_KEY = os.getenv("VLLM_API_KEY")
    VLLM_MODEL = os.getenv("VLLM_MODEL_NAME")
    
    # Embedding
    EMBEDDING_URL = os.getenv("EMBEDDING_URL")
    
    # Qdrant
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
    QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION")

# สร้าง Instance ไว้ใช้เลย
cfg = Config()
```

#### 2.6 สร้างไฟล์ schemas.py สำหรับกำหนดโครงสร้างข้อมูล
สร้างไฟล์ `schemas.py` ในโฟลเดอร์ `src` และเพิ่มโค้ดนี้ลงไป:
```python
# schemas.py
from pydantic import BaseModel

# สิ่งที่ Frontend ต้องส่งมา
class ChatRequest(BaseModel):
    question: str
    user_id: str = "guest" # เผื่ออนาคตทำ Memory แยก User

# สิ่งที่เราจะตอบกลับไป
class ChatResponse(BaseModel):
    answer: str
    status: str = "success"
# error message กรณีมีปัญหา
class ErrorResponse(BaseModel):
    error: str
    status: str = "error"
```

#### 2.7 สร้างไฟล์ state.py สำหรับกำหนด State ของ LangGraph
สร้างไฟล์ `state.py` ในโฟลเดอร์ `src/graph` และเพิ่มโค้ดนี้ลงไป:
```python
from typing import TypedDict

class AgentState(TypedDict):
    question: str
    answer: str
    # อนาคตเพิ่ม history: list[str] ได้ง่ายๆ ที่นี่
```

#### 2.8 สร้างไฟล์ nodes.py สำหรับกำหนด Nodes ของ LangGraph
สร้างไฟล์ `nodes.py` ในโฟลเดอร์ `src/graph` และเพิ่มโค้ดนี้ลงไป:
```python
from src.config import cfg
from src.graph.state import AgentState
from langchain_openai import ChatOpenAI

# Setup LLM ครั้งเดียว
llm = ChatOpenAI(
    base_url=cfg.VLLM_BASE_URL,
    api_key=cfg.VLLM_API_KEY,
    model=cfg.VLLM_MODEL
)

def thinking_node(state: AgentState):
    print("🤖 AI: กำลังประมวลผล...")
    response = llm.invoke(state["question"])
    return {"answer": response.content}
```

#### 2.9 สร้างไฟล์ workflow.py สำหรับสร้าง LangGraph Workflow
สร้างไฟล์ `workflow.py` ในโฟลเดอร์ `src/graph` และเพิ่มโค้ดนี้ลงไป:
```python
from langgraph.graph import StateGraph, END
from src.graph.state import AgentState
from src.graph.nodes import thinking_node

# สร้าง Graph
workflow = StateGraph(AgentState)
workflow.add_node("think", thinking_node)
workflow.set_entry_point("think")
workflow.add_edge("think", END)

# Compile เป็น App ที่พร้อมใช้งาน
agent_app = workflow.compile()
```

#### 2.10 สร้างไฟล์ main.py สำหรับรัน FastAPI Server
สร้างไฟล์ `main.py` ในโฟลเดอร์ `src` และเพิ่มโ้ดนี้ลงไป:
```python
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from src.schemas import ChatRequest, ChatResponse
from src.graph.workflow import agent_app  # Import เข้ามา

app = FastAPI(
    title="Sample AI API",
    description="API Gateway สำหรับคุยกับ LangGraph Agent",
    version="1.0.0"
)

@app.get("/")
def health_check():
    return {"status": "ok", "message": "Server is running 🚀"}

# สร้าง Endpoint สำหรับ Chat ปกติ
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        # เรียกใช้ Graph ที่เราประกอบไว้แล้ว
        # 1. เตรียม Input เข้า Graph
        inputs = {"question": request.question, "answer": ""}

        # 2. เรียก LangGraph ทำงาน (Invoke)
        print(f"📩 Received: {request.question}")
        result = await agent_app.ainvoke(inputs) # ใช้ ainvoke (Async) เพื่อประสิทธิภาพ
        
        # 3. ส่งคำตอบกลับ
        return ChatResponse(answer=result["answer"])
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# สร้าง Endpoint ใหม่สำหรับ Stream
@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    try:
        # สร้าง Generator Function (ตัวผลิตข้อมูลทีละชิ้น)
        async def generate():
            inputs = {"question": request.question, "answer": ""}
            
            # ใช้ .astream_events เพื่อดักจับเหตุการณ์ข้างใน Graph
            # version="v1" เป็นมาตรฐานใหม่ของ LangChain
            async for event in agent_app.astream_events(inputs, version="v1"):
                
                # เราสนใจแค่เหตุการณ์ตอนที่ LLM กำลังพ่น Token ออกมา
                kind = event["event"]
                if kind == "on_chat_model_stream":
                    content = event["data"]["chunk"].content
                    if content:
                        # yield คือการส่งข้อมูลออกไปทีละนิด โดยไม่ปิด connection
                        yield content

        # ส่งกลับด้วย StreamingResponse
        return StreamingResponse(generate(), media_type="text/plain")
    except Exception as e:
        print(f"❌ Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
```
#### 2.11 รัน FastAPI Server
```bash
uv run uvicorn src.main:app --host 0.0.0.0 --port 9000 --reload
```
คำสั่งนี้จะรันเซิร์ฟเวอร์ที่อยู่ที่ `http://localhost:9000`

#### 2.12 ทดสอบ API
- เข้าไปที่ `http://localhost:9000/docs` เพื่อดูเอกสาร API
- ทดสอบส่งคำถามผ่าน `/chat` หรือ `/chat/stream` ได้เลย


#### 2.12 ทดสอบ API ด้วย curl
##### 2.12.1 ทดสอบแบบปกติ (ไม่สตรีม)
```bash
curl -X POST "http://localhost:9000/chat" \
     -H "Content-Type: application/json" \
     -d "{\"question\": \"สวัสดีครับ\"}"
```
ผลลัพธ์ที่ได้จะเป็น:
```json
{
  "answer": "สวัสดีครับ! มีอะไรให้ช่วยเหลือหรือเปล่าครับ?",
  "status": "success"
}
```
##### 2.12.2 ทดสอบแบบสตรีม
```bash
curl -N -X POST "http://localhost:9000/chat/stream" \
     -H "Content-Type: application/json" \
     -d "{\"question\": \"Please list the 10 most country pupulation people\"}"
```
ผลลัพธ์ที่ได้จะเป็น:
```
1. China
2. India
3. United States
4. Indonesia
5. Pakistan
6. Brazil
7. Nigeria
8. Bangladesh
9. Russia
10. Mexico
```
