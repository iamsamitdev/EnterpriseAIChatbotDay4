from typing import TypedDict

class AgentState(TypedDict):
    question: str
    answer: str
    # อนาคตเพิ่ม history: list[str] ได้ง่ายๆ ที่นี่