"""Chainlit 应用入口：学术论文助手 Web 界面。"""

import chainlit as cl
from agent import create_agent
from langchain_core.messages import HumanMessage

_agent = None


def get_agent():
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent


@cl.on_chat_start
async def start():
    """会话启动时初始化 Agent 并发送欢迎消息。"""
    cl.user_session.set("message_history", [])

    await cl.Message(
        content="👋 你好！我是**学术论文助手**。\n\n"
        "我可以帮你：\n"
        "- 🔍 **搜索论文**：告诉我关键词，我帮你在 arXiv 搜索\n"
        "- 📖 **深度解析**：提取创新点、方法框架、实验数据\n"
        "- 👤 **作者调研**：搜索作者背景和期刊/会议地位\n"
        "- 💾 **记忆复用**：分析过的论文自动保存，随时召回\n\n"
        "直接输入论文关键词或 arXiv ID 开始吧！"
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """处理用户消息，通过 Agent 执行工具调用。"""
    agent = get_agent()
    message_history = cl.user_session.get("message_history")

    user_input = message.content
    message_history.append(HumanMessage(content=user_input))

    processing_msg = cl.Message(content="🤔 正在处理...")
    await processing_msg.send()

    try:
        # 使用 ainvoke 代替 astream，更稳定可靠
        result = await agent.ainvoke(
            {"messages": message_history},
            config={"recursion_limit": 30},
        )

        # 提取最后一条 AI 消息
        messages = result.get("messages", [])
        final_response = ""
        for msg in reversed(messages):
            if hasattr(msg, "content") and msg.content and not hasattr(msg, "tool_calls"):
                # 跳过没有 content 的或 tool_calls 消息
                if getattr(msg, "type", "") == "ai":
                    final_response = msg.content
                    break

        if not final_response and messages:
            # fallback: 取最后一条有内容的消息
            for msg in reversed(messages):
                if hasattr(msg, "content") and msg.content:
                    final_response = msg.content
                    break

        message_history = messages
        cl.user_session.set("message_history", list(message_history))

        processing_msg.content = final_response if final_response else "抱歉，未能获取分析结果。"
        await processing_msg.update()

    except Exception as e:
        import traceback
        traceback.print_exc()
        processing_msg.content = f"❌ 处理出错: {str(e)}"
        await processing_msg.update()
