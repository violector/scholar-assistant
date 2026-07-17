"""
将 arxiv-mcp-server 的 STDIO 传输封装为 LangChain Tool 列表。

arxiv-mcp-server 提供的工具：
- search_papers: 搜索论文
- download_paper: 下载论文
- read_paper: 读取论文 Markdown 内容
- list_papers: 列出已下载论文
"""

import asyncio
from typing import List, Optional
from langchain_core.tools import tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


# ---- MCP 客户端管理 ----

_server_params = StdioServerParameters(
    command="uv",
    args=[
        "tool", "run", "arxiv-mcp-server",
        "--storage-path", "papers_storage"
    ],
)


class MCPClientManager:
    """管理 MCP 会话的生命周期，通过异步上下文管理器使用。"""

    def __init__(self):
        self._session: Optional[ClientSession] = None

    async def _get_session(self) -> ClientSession:
        if self._session is None:
            # stdio_client 返回 (read, write) 流
            self._ctx = stdio_client(_server_params)
            read, write = await self._ctx.__aenter__()
            self._session = ClientSession(read, write)
            await self._session.__aenter__()
            await self._session.initialize()
        return self._session

    async def call_tool(self, tool_name: str, arguments: dict) -> str:
        session = await self._get_session()
        result = await session.call_tool(tool_name, arguments)
        # 将返回内容拼接为字符串
        parts = []
        for content in result.content:
            if hasattr(content, "text"):
                parts.append(content.text)
            elif hasattr(content, "data"):
                parts.append(f"[binary data: {len(content.data)} bytes]")
            else:
                parts.append(str(content))
        return "\n".join(parts)

    async def close(self):
        if self._session is not None:
            await self._session.__aexit__(None, None, None)
            await self._ctx.__aexit__(None, None, None)
            self._session = None


# 全局单例
_mcp_manager = MCPClientManager()


# ---- 同步包装器（供 LangChain Tool 使用） ----

def _run_async(coro):
    """在同步函数中运行异步协程的辅助函数。"""
    try:
        loop = asyncio.get_running_loop()
        # 已有事件循环，使用 nest_asyncio 或创建新任务
        import nest_asyncio
        nest_asyncio.apply()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ---- LangChain Tools ----

@tool
def search_papers(
    query: str,
    max_results: int = 10,
    date_from: str = "",
    date_to: str = "",
    categories: str = "",
    sort_by: str = "relevance"
) -> str:
    """搜索 arXiv 论文。

    参数:
        query: 搜索关键词，支持布尔查询如 "KAN" OR "Kolmogorov-Arnold"
        max_results: 最大返回结果数，默认10，最大50
        date_from: 起始日期 (YYYY-MM-DD)，可选
        date_to: 结束日期 (YYYY-MM-DD)，可选
        categories: 分类，逗号分隔如 "cs.AI,cs.LG"，可选
        sort_by: 排序方式，"relevance" 或 "date"，默认 relevance
    返回:
        搜索结果的 JSON 字符串，包含论文标题、作者、摘要、arxiv_id 等
    """
    args = {"query": query, "max_results": max_results, "sort_by": sort_by}
    if date_from:
        args["date_from"] = date_from
    if date_to:
        args["date_to"] = date_to
    if categories:
        args["categories"] = [c.strip() for c in categories.split(",")]
    return _run_async(_mcp_manager.call_tool("search_papers", args))


@tool
def download_paper(paper_id: str) -> str:
    """下载 arXiv 论文到本地存储。

    参数:
        paper_id: arXiv 论文 ID，如 "2301.12345"
    返回:
        下载状态信息，包含 content_length、returned_chars 等
    """
    return _run_async(_mcp_manager.call_tool("download_paper", {"paper_id": paper_id}))


@tool
def read_paper(paper_id: str, start: int = 0, max_chars: int = 10000) -> str:
    """读取已下载论文的 Markdown 全文（支持分页）。

    参数:
        paper_id: arXiv 论文 ID
        start: 起始字符位置，默认 0
        max_chars: 最大返回字符数，默认 10000
    返回:
        论文 Markdown 文本内容
    """
    return _run_async(_mcp_manager.call_tool("read_paper", {
        "paper_id": paper_id,
        "start": start,
        "max_chars": max_chars,
    }))


@tool
def list_papers() -> str:
    """列出所有已下载到本地的论文。

    返回:
        已下载论文的 arXiv ID 列表
    """
    return _run_async(_mcp_manager.call_tool("list_papers", {}))


def get_mcp_tools() -> list:
    """获取所有 MCP 工具列表，供 Agent 使用。"""
    return [search_papers, download_paper, read_paper, list_papers]
