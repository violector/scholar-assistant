# 📚 学术论文助手 (Scholar Assistant)

AI 驱动的学术论文分析助手，基于 LangChain + Chainlit 构建。通过 MCP 协议连接 arXiv 数据库，深度解析论文内容，自动调研作者与期刊信息，并持久化记忆历史分析。

## ✨ 功能特性

- 🔍 **论文搜索与下载**：通过 arxiv-mcp-server 搜索 arXiv 论文，支持关键词、分类、日期过滤
- 📖 **三层深度分析**：Map-Reduce 策略（快速扫描 → 分段精读 → 综合汇总）提取论文核心信息
- 👤 **作者与期刊调研**：自动搜索作者背景、会议/期刊 CCF 排名
- 💾 **语义记忆库**：基于 ChromaDB 的向量存储，已分析论文永久保存，后续可通过语义检索召回
- 🌐 **Web 交互界面**：Chainlit 驱动的 Chat UI，支持实时对话和本地 PDF 上传

## 🏗️ 架构

```
用户浏览器 → Chainlit UI → LangGraph ReAct Agent
                              ├── arxiv-mcp-server (论文搜索/下载/阅读)
                              ├── DuckDuckGo (联网搜索)
                              ├── ChromaDB (向量记忆库)
                              └── DeepSeek LLM (推理分析)
```

## 📦 依赖

| 组件 | 用途 |
|------|------|
| DeepSeek API | LLM 推理引擎 |
| arxiv-mcp-server | arXiv 论文获取 (MCP 协议) |
| ChromaDB + sentence-transformers | 向量记忆库 |
| DuckDuckGo Search | 联网搜索作者/期刊信息 |
| Chainlit | Web 交互界面 |
| LangChain + LangGraph | Agent 编排框架 |

## 🚀 快速开始

### 1. 环境准备

```bash
# Python >= 3.10 推荐
conda create -n scholar-assistant python=3.12
conda activate scholar-assistant

# 安装依赖
pip install -r requirements.txt

# 安装 arxiv-mcp-server
uv tool install arxiv-mcp-server
```

### 2. 配置 API Key

```bash
# 设置 DeepSeek API Key
export LLM_API_KEY="your-deepseek-api-key"
# 可选：自定义 API 地址
export LLM_BASE_URL="https://api.deepseek.com"
# 可选：切换模型
export LLM_MODEL="deepseek-chat"
```

### 3. 启动

```bash
cd scholar-assistant
chainlit run app.py
```

浏览器打开 `http://localhost:8000` 即可使用。

### 4. 使用示例

```
# 搜索论文
搜索 KAN 论文

# 分析指定论文
分析 2304.12345

# 上传本地 PDF
直接拖拽 PDF 文件到对话框
```

## 📂 项目结构

```
scholar-assistant/
├── app.py                  # Chainlit Web 入口
├── agent.py                # LangGraph ReAct Agent 定义
├── config.py               # 全局配置
├── chainlit.md             # Chainlit 欢迎页
├── requirements.txt        # Python 依赖
├── tools/
│   ├── mcp_adapter.py      # arxiv-mcp-server MCP 适配器
│   ├── web_search.py       # DuckDuckGo 联网搜索
│   └── memory.py           # ChromaDB 记忆库
├── analysis/
│   └── paper_analyzer.py   # 三层 Map-Reduce 论文分析器
└── .chainlit/
    └── config.toml         # Chainlit 界面配置
```

## ⚙️ 配置说明

| 环境变量 | 说明 | 默认值 |
|----------|------|--------|
| `LLM_API_KEY` | DeepSeek API Key | 必填 |
| `LLM_BASE_URL` | API 地址 | `https://api.deepseek.com` |
| `LLM_MODEL` | 模型名称 | `deepseek-chat` |

## 📝 分析报告格式

```
## 📌 论文简介
二到三句话概括论文核心内容

## 💡 核心创新点
3-5 个关键创新，每点附解释

## 🏗️ 框架方法
技术路线、模型架构、关键公式

## 📊 关键实验数据
主要结果表格、指标对比、提升幅度

## ⚠️ 局限与展望
论文局限性及未来方向
```

## 🛠️ 技术栈

- **LLM**: DeepSeek (兼容 OpenAI API)
- **Agent 框架**: LangGraph (ReAct 模式)
- **论文获取**: arxiv-mcp-server (MCP STDIO 传输)
- **向量数据库**: ChromaDB + all-MiniLM-L6-v2
- **Web 框架**: Chainlit
- **联网搜索**: DuckDuckGo Search

## 📄 License

MIT
