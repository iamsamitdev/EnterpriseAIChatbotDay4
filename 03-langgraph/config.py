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