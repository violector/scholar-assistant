import os
from pathlib import Path

# DeepSeek API 配置
LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY", "your-deepseek-api-key")
LLM_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# ChromaDB 存储路径
CHROMA_PERSIST_DIR = str(Path(__file__).parent / "chroma_db")

# ChromaDB Collection 名称
CHROMA_COLLECTION = "paper_analyses"

# arxiv-mcp-server 配置
ARXIV_STORAGE_PATH = str(Path(__file__).parent / "papers_storage")
