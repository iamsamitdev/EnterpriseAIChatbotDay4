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