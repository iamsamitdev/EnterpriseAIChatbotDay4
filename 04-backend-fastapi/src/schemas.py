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