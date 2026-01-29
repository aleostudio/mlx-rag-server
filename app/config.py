import os
from pydantic import BaseModel
from dotenv import load_dotenv

# Load .env (if present) at import time
load_dotenv()

class Settings(BaseModel):
    # Server (used by README/run scripts)
    app_host: str = os.getenv("APP_HOST", "127.0.0.1")
    app_port: int = int(os.getenv("APP_PORT", "9000"))

    # MLX model dir
    mlx_model_dir: str = os.getenv("MLX_MODEL_DIR", "models/gemma-3-27b-it-qat-4bit")

    # Embedding model (SentenceTransformers)
    embed_model: str = os.getenv("EMBED_MODEL", "models/all-MiniLM-L6-v2")

    # Persistence
    data_dir: str = os.getenv("DATA_DIR", "data")
    index_dir: str = os.getenv("INDEX_DIR", "data/index")

    # RAG params
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1200"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    top_k: int = int(os.getenv("TOP_K", "6"))

    # Chat/memory params
    max_history_messages: int = int(os.getenv("MAX_HISTORY_MESSAGES", "24"))

    # Generation defaults
    temperature: float = float(os.getenv("TEMP", "0.7"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "1024"))
    context_size: int = int(os.getenv("CONTEXT_SIZE", "16384"))

settings = Settings()
