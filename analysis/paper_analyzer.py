"""长论文三层 Map-Reduce 分析器。
第一层：快速扫描（摘要+引言+结论）
第二层：分段精读（方法+实验）
第三层：综合汇总
"""

from langchain_openai import ChatOpenAI
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

_llm = None


def _get_llm():
    """惰性初始化 LLM 客户端，避免 import 时就需要 API Key。"""
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=LLM_MODEL,
            openai_api_key=LLM_API_KEY,
            openai_api_base=LLM_BASE_URL,
            temperature=0.1,
        )
    return _llm


# ---- 第一层：快速扫描 ----

SCAN_PROMPT = """你是学术论文分析专家。请阅读以下论文的摘要、引言和结论部分，给出：

1. **论文主题**：这篇论文是做什么的？（2-3句话）
2. **问题背景**：解决了什么问题？为什么重要？
3. **整体贡献**：主要贡献是什么？
4. **论文结构**：由哪几部分构成？

论文内容：
{text}

请用中文回复。"""


def scan_paper(text: str) -> str:
    """第一层：快速扫描摘要+引言+结论部分。"""
    response = _get_llm().invoke(SCAN_PROMPT.format(text=text[:15000]))
    return response.content


# ---- 第二层：分段精读 ----

METHOD_PROMPT = """你是学术论文分析专家。请仔细分析以下论文方法部分，提取：

1. **技术路线**：整体方法流程是什么？
2. **核心框架/架构**：模型或系统的关键结构
3. **关键公式/算法**：重要的数学公式或算法步骤
4. **创新设计**：与已有方法的关键区别

论文内容：
{text}

请用中文详细回复。"""


EXPERIMENT_PROMPT = """你是学术论文分析专家。请仔细分析以下论文实验部分，提取：

1. **实验设置**：数据集、基线方法、评估指标
2. **主要结果**：关键实验数据和对比结果（尽可能给出具体数值）
3. **消融实验**：各模块的贡献分析
4. **局限性**：论文自己提到的局限或未来工作

论文内容：
{text}

请用中文详细回复，尽量保留原始数值数据。"""


def analyze_method(text: str) -> str:
    """第二层A：精读方法部分。"""
    response = _get_llm().invoke(METHOD_PROMPT.format(text=text))
    return response.content


def analyze_experiment(text: str) -> str:
    """第二层B：精读实验部分。"""
    response = _get_llm().invoke(EXPERIMENT_PROMPT.format(text=text))
    return response.content


# ---- 第三层：综合汇总 ----

SYNTHESIS_PROMPT = """你是学术论文分析专家。基于以下各层分析结果，生成一份完整的论文分析报告。

## 扫描结果
{scan}

## 方法分析
{method}

## 实验分析
{experiment}

请按以下格式输出最终分析报告：

---

## 📌 论文简介
（2-3句话概括这篇论文）

## 💡 核心创新点
（3-5个核心创新，每点用粗体标题 + 1-2句解释）

## 🏗️ 框架方法
（技术路线、模型架构、关键公式，结构化呈现）

## 📊 关键实验数据
（主要实验结果表格、关键指标对比、提升幅度，尽量保留具体数值）

## ⚠️ 局限与展望
（论文的局限性和未来工作方向）

---

请用中文，保留具体数值数据，Markdown 格式。"""


def synthesize(scan_result: str, method_result: str, experiment_result: str) -> str:
    """第三层：综合汇总。"""
    response = _get_llm().invoke(SYNTHESIS_PROMPT.format(
        scan=scan_result,
        method=method_result,
        experiment=experiment_result,
    ))
    return response.content


# ---- 主入口 ----

def analyze_paper_full(full_text: str) -> dict:
    """对论文全文执行完整的三层分析。

    Args:
        full_text: 论文 Markdown 全文

    Returns:
        dict: {
            "scan": 第一层扫描结果,
            "method": 方法分析结果,
            "experiment": 实验分析结果,
            "report": 综合汇总报告,
        }
    """
    text_len = len(full_text)

    # 分段策略：前 40% 为摘要/引言，中间 30% 为方法，后 30% 为实验
    part1_end = int(text_len * 0.4)
    part2_end = int(text_len * 0.7)

    scan_text = full_text[:part1_end] + full_text[-3000:]  # 开头 + 结论
    method_text = full_text[part1_end:part2_end]
    experiment_text = full_text[part2_end:]

    scan_result = scan_paper(scan_text)
    method_result = analyze_method(method_text)
    experiment_result = analyze_experiment(experiment_text)
    report = synthesize(scan_result, method_result, experiment_result)

    return {
        "scan": scan_result,
        "method": method_result,
        "experiment": experiment_result,
        "report": report,
    }
