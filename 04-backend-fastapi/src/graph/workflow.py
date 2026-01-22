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