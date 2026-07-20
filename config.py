import os
from pathlib import Path

# DeepSeek API 配置
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-v4-flash")

# ChromaDB 存储路径
CHROMA_PERSIST_DIR = str(Path(__file__).parent / "chroma_db")

# ChromaDB Collection 名称
CHROMA_COLLECTION = "paper_analyses"

# arxiv-mcp-server 配置
ARXIV_STORAGE_PATH = str(Path(__file__).parent / "papers_storage")


def validate_config():
    """验证必需配置项，启动时调用，提前发现配置错误。"""
    missing = []
    if not LLM_API_KEY:
        missing.append("LLM_API_KEY")
    if missing:
        raise RuntimeError(
            f"缺少必需的环境变量: {', '.join(missing)}\n"
            f"请设置: export LLM_API_KEY='your-deepseek-api-key'"
        )


def ensure_directories():
    """创建运行时需要的目录，提前发现权限问题。"""
    for dir_path in [CHROMA_PERSIST_DIR, ARXIV_STORAGE_PATH]:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
