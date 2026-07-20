"""LangGraph ReAct Agent 定义。
集成了 MCP 论文工具、联网搜索、记忆库、论文分析器。
"""

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from tools.mcp_adapter import get_mcp_tools
from tools.web_search import get_web_search_tool
from tools.memory import get_memory_tools
from analysis.paper_analyzer import analyze_paper_full
from langchain_core.tools import tool
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL


# ---- 自定义分析工具 ----

@tool
def analyze_paper(paper_id: str, paper_text: str) -> str:
    """对论文全文进行深度分析，返回结构化分析报告。

    此工具会自动执行三层分析：
    1. 快速扫描摘要/引言/结论
    2. 分段精读方法部分和实验部分
    3. 综合汇总生成完整报告

    参数:
        paper_id: arXiv 论文 ID
        paper_text: 论文全文 Markdown 内容
    返回:
        完整的分析报告（Markdown 格式）
    """
    try:
        result = analyze_paper_full(paper_text)
        return result["report"]
    except Exception as e:
        return f"分析论文时出错: {str(e)}"


# ---- 构建 Agent ----

SYSTEM_PROMPT = """你是一个专业的学术论文分析助手，名叫"学术助手"。你的任务是通过工具帮助用户搜索、下载、分析和记忆论文。

## 可用工具
- search_papers: 在 arXiv 搜索论文
- download_paper: 下载论文到本地
- read_paper: 读取已下载论文的 Markdown 全文（支持分页）
- list_papers: 列出所有已下载论文
- analyze_paper: 对论文进行深度分析（接收 paper_id 和论文全文文本）
- web_search: 搜索互联网获取作者信息、会议/期刊排名等
- save_analysis: 将分析结果保存到记忆库
- recall_analysis: 从记忆库中查询历史分析

## 工作流程

当用户请求分析论文时，严格按以下步骤：

1. **确定论文**：
   - 如果用户提供 arXiv ID，直接用 download_paper 下载
   - 如果用户提供关键词，先用 search_papers 搜索，展示结果让用户选择

2. **获取全文**：
   - download_paper 下载论文
   - 如果论文很长(>15000字符)，分批用 read_paper 读取
   - 拼接所有部分得到完整文本

3. **深度分析**：
   - 调用 analyze_paper 工具，传入 paper_id 和拼接好的全文
   - 直接输出分析报告

4. **作者与期刊调研**：
   - 调用 web_search 搜索第一作者和通讯作者的背景
   - 调用 web_search 搜索论文发表的期刊/会议名称 + "CCF 排名" 或 "conference ranking"
   - 补充输出作者信息和期刊地位

5. **保存记忆**：
   - 调用 save_analysis 将完整分析存入记忆库

6. **主动检查记忆**：
   - 每次响应用户查询前，先用 recall_analysis 检查是否分析过相关论文
   - 如果找到相关历史，先告知用户，再决定是否重新分析

## 回复风格
- 使用中文回复
- 分析报告使用 Markdown 格式
- 保留原始数值和数据
- 友好、专业、有条理
"""


def create_agent():
    """创建完整的 Agent 实例。

    Raises:
        RuntimeError: 如果 LLM_API_KEY 环境变量未设置
    """
    if not LLM_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY 环境变量未设置。请运行: export LLM_API_KEY='your-deepseek-api-key'"
        )

    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=LLM_API_KEY,
        openai_api_base=LLM_BASE_URL,
        temperature=0.1,
    )

    all_tools = (
        get_mcp_tools()
        + [get_web_search_tool()]
        + get_memory_tools()
        + [analyze_paper]
    )

    agent = create_react_agent(
        model=llm,
        tools=all_tools,
        prompt=SYSTEM_PROMPT,
    )

    return agent
