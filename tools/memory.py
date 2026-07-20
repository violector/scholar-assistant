"""ChromaDB 记忆库工具：保存和检索论文分析结果。

使用 sentence-transformers 本地 embedding 模型（all-MiniLM-L6-v2），
因为 DeepSeek API 不支持 /v1/embeddings 端点。
"""

import logging
from datetime import datetime

from langchain_core.tools import tool
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions

from config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION

logger = logging.getLogger(__name__)

# ---- ChromaDB 惰性初始化 ----

_client = None
_collection = None
MAX_N_RESULTS = 50


def _get_collection():
    """惰性初始化 ChromaDB 客户端和 collection，避免 import 时产生副作用。"""
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(
            path=CHROMA_PERSIST_DIR,
            settings=Settings(anonymized_telemetry=False),
        )
        _embeddings = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2",
        )
        _collection = _client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            embedding_function=_embeddings,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


# ---- LangChain Tools ----

@tool
def save_analysis(
    paper_id: str,
    title: str,
    analysis: str,
    summary: str,
    innovation: str,
    method: str,
    experiment: str,
    authors_info: str,
    venue_info: str,
) -> str:
    """将论文分析结果保存到记忆库中，方便后续检索复用。

    参数:
        paper_id: arXiv 论文 ID，如 "2301.12345"
        title: 论文完整标题
        analysis: 完整分析报告（markdown 格式）
        summary: 论文一句话摘要（2-3句话）
        innovation: 核心创新点描述
        method: 框架方法描述
        experiment: 关键实验数据描述
        authors_info: 作者信息和背景
        venue_info: 期刊/会议名称及地位
    返回:
        保存状态
    """
    try:
        # 用于 embedding 的复合文本（仅非空字段）
        parts = [title, summary, innovation, method, authors_info, venue_info]
        search_text = "\n".join(p for p in parts if p)

        # 元数据：完整分析报告截取前 4000 字符避免 ChromaDB 截断
        metadata = {
            "title": title,
            "analysis_preview": analysis[:4000],
            "summary": summary,
            "innovation": innovation,
            "method": method,
            "experiment": experiment,
            "authors_info": authors_info,
            "venue_info": venue_info,
            "timestamp": datetime.now().isoformat(),
        }

        # 完整分析报告存为独立文档
        collection = _get_collection()
        collection.upsert(
            ids=[paper_id, f"{paper_id}_full"],
            documents=[search_text, analysis],
            metadatas=[metadata, {"type": "full_analysis", "paper_id": paper_id}],
        )

        return f"✅ 论文 '{title}' 的分析已保存到记忆库 (paper_id: {paper_id})"
    except Exception as e:
        logger.exception("save_analysis failed for paper_id=%r", paper_id)
        return f"保存分析结果时出错: {str(e)}"


@tool
def recall_analysis(query: str, n_results: int = 5) -> str:
    """从记忆库中语义检索历史论文分析。当用户提到之前分析过的论文时使用。

    参数:
        query: 检索查询，可以是论文标题、关键词、作者名等
        n_results: 返回结果数，默认 5，最大 50
    返回:
        匹配的历史分析记录列表
    """
    try:
        n_results = max(1, min(n_results, MAX_N_RESULTS))

        collection = _get_collection()
        results = collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"type": {"$ne": "full_analysis"}},  # 排除完整分析文档
        )

        if not results["ids"][0]:
            return "📭 记忆库中没有找到相关的历史分析。"

        output_lines = [f"**📚 记忆库中找到以下历史分析：** （查询: '{query}'）\n"]
        for i, (pid, meta, distance) in enumerate(
            zip(results["ids"][0], results["metadatas"][0], results.get("distances", [[0]*n_results])[0]), 1
        ):
            similarity = 1 - distance if distance else 0
            output_lines.append(
                f"### {i}. {meta.get('title', pid)}\n"
                f"- **论文 ID**: {pid}\n"
                f"- **相似度**: {similarity:.2%}\n"
                f"- **摘要**: {meta.get('summary', 'N/A')}\n"
                f"- **创新点**: {meta.get('innovation', 'N/A')}\n"
                f"- **方法**: {meta.get('method', 'N/A')}\n"
                f"- **实验**: {meta.get('experiment', 'N/A')}\n"
                f"- **作者**: {meta.get('authors_info', 'N/A')}\n"
                f"- **会议/期刊**: {meta.get('venue_info', 'N/A')}\n"
                f"- **分析时间**: {meta.get('timestamp', 'N/A')}\n"
            )
        return "\n".join(output_lines)
    except Exception as e:
        logger.exception("recall_analysis failed for query=%r", query)
        return f"检索记忆库时出错: {str(e)}"


def get_memory_tools() -> list:
    """返回记忆库工具列表。"""
    return [save_analysis, recall_analysis]
