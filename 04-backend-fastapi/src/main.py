from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from src.schemas import ChatRequest, ChatResponse
from src.graph.workflow import agent_app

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