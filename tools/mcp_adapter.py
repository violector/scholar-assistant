"""
将 arxiv-mcp-server 的 STDIO 传输封装为 LangChain Tool 列表。

arxiv-mcp-server 提供的工具：
- search_papers: 搜索论文
- download_paper: 下载论文
- read_paper: 读取论文 Markdown 内容
- list_papers: 列出已下载论文

注意：我们没有直接使用 langchain-mcp-adapters 的 MultiServerMCPClient，
因为需要在同步 LangChain Tool 中管理 MCP 的异步 STDIO 生命周期，
并保持对会话和错误处理的精细控制。
"""

import asyncio
import atexit
import logging
from typing import Optional

from langchain_core.tools import tool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from config import ARXIV_STORAGE_PATH

logger = logging.getLogger(__name__)

# ---- nest_asyncio 补丁（模块级，仅施加一次） ----

try:
    import nest_asyncio
    nest_asyncio.apply()
except ImportError:
    pass


# ---- MCP 客户端管理 ----

_server_params = StdioServerParameters(
    command="uv",
    args=[
        "tool", "run", "arxiv-mcp-server",
        "--storage-path", ARXIV_STORAGE_PATH,
    ],
)


class MCPClientManager:
    """管理 MCP 会话的生命周期，通过异步上下文管理器使用。"""

    def __init__(self):
        self._session: Optional[ClientSession] = None
        self._ctx = None
        self._lock = asyncio.Lock()

    async def _get_session(self) -> ClientSession:
        if self._session is not None:
            return self._session
        async with self._lock:
            if self._session is not None:
                return self._session
            logger.info("Initializing MCP session...")
            try:
                self._ctx = stdio_client(_server_params)
                read, write = await self._ctx.__aenter__()
                self._session = ClientSession(read, write)
                await self._session.__aenter__()
                await self._session.initialize()
                logger.info("MCP session initialized")
                return self._session
            except Exception:
                # 部分初始化失败时清理已分配的资源，避免子进程泄漏
                if self._ctx is not None:
                    try:
                        await self._ctx.__aexit__(None, None, None)
                    except Exception:
                        pass
                self._ctx = None
                self._session = None
                raise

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
        async with self._lock:
            if self._session is not None:
                logger.info("Closing MCP session...")
                await self._session.__aexit__(None, None, None)
                await self._ctx.__aexit__(None, None, None)
                self._session = None
                self._ctx = None


# 全局单例
_mcp_manager = MCPClientManager()


# ---- 进程退出清理 ----

def _cleanup_mcp():
    """注册 atexit 钩子，确保 MCP 子进程不会成为僵尸进程。"""
    try:
        loop = asyncio.get_event_loop()
        if not loop.is_running():
            loop.run_until_complete(_mcp_manager.close())
    except Exception:
        logger.debug("MCP cleanup raised an exception", exc_info=True)


atexit.register(_cleanup_mcp)


# ---- 同步包装器（供 LangChain Tool 使用） ----

def _run_async(coro):
    """在同步函数中运行异步协程的辅助函数。"""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # 无事件循环，直接创建新的
        return asyncio.run(coro)
    # 已有事件循环（如 Chainlit 环境），复用
    return loop.run_until_complete(coro)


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
    try:
        args = {"query": query, "max_results": max_results, "sort_by": sort_by}
        if date_from:
            args["date_from"] = date_from
        if date_to:
            args["date_to"] = date_to
        if categories:
            args["categories"] = [c.strip() for c in categories.split(",")]
        return _run_async(_mcp_manager.call_tool("search_papers", args))
    except Exception as e:
        logger.exception("search_papers failed")
        return f"搜索论文时出错: {str(e)}"


@tool
def download_paper(paper_id: str) -> str:
    """下载 arXiv 论文到本地存储。

    参数:
        paper_id: arXiv 论文 ID，如 "2301.12345"
    返回:
        下载状态信息，包含 content_length、returned_chars 等
    """
    try:
        return _run_async(_mcp_manager.call_tool("download_paper", {"paper_id": paper_id}))
    except Exception as e:
        logger.exception("download_paper failed")
        return f"下载论文时出错: {str(e)}"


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
    try:
        return _run_async(_mcp_manager.call_tool("read_paper", {
            "paper_id": paper_id,
            "start": start,
            "max_chars": max_chars,
        }))
    except Exception as e:
        logger.exception("read_paper failed")
        return f"读取论文时出错: {str(e)}"


@tool
def list_papers() -> str:
    """列出所有已下载到本地的论文。

    返回:
        已下载论文的 arXiv ID 列表
    """
    try:
        return _run_async(_mcp_manager.call_tool("list_papers", {}))
    except Exception as e:
        logger.exception("list_papers failed")
        return f"列出论文时出错: {str(e)}"


def get_mcp_tools() -> list:
    """获取所有 MCP 工具列表，供 Agent 使用。"""
    return [search_papers, download_paper, read_paper, list_papers]
