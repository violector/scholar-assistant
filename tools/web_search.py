"""DuckDuckGo 联网搜索工具，用于查找作者信息和会议/期刊排名。"""

import logging

from langchain_core.tools import tool
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """在互联网上搜索信息，用于查找作者背景、会议/期刊地位、CCF 排名等。

    参数:
        query: 搜索关键词，可使用中文或英文
        max_results: 最大返回结果数，默认 5
    返回:
        搜索结果，每项包含 title、url、snippet
    """
    if not query or not query.strip():
        return "搜索出错: query 不能为空"
    if max_results < 1:
        max_results = 5

    try:
        with DDGS(timeout=10) as ddgs:
            results = list(ddgs.text(query.strip(), max_results=max_results))
        if not results:
            return f"未找到与 '{query}' 相关的结果。"
        output_lines = []
        for i, r in enumerate(results, 1):
            output_lines.append(
                f"{i}. **{r.get('title', 'N/A')}**\n"
                f"   URL: {r.get('href', 'N/A')}\n"
                f"   摘要: {r.get('body', 'N/A')}\n"
            )
        return "\n".join(output_lines)
    except Exception as e:
        logger.exception("web_search failed for query=%r", query)
        return f"搜索出错: {str(e)}"


def get_web_search_tool():
    """返回联网搜索工具。"""
    return web_search
