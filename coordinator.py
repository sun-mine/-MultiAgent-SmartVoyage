"""命令行和 Streamlit 共用的多意图路由。"""
import asyncio
import os
import uuid

from python_a2a import Message, MessageRole, Task, TextContent

from config import Config
from create_logger import logger
from main_prompts import SmartVoyagePrompts
from rag import recommend

AGENTS = Config().intent
SUMMARIZERS = {
    "WeatherQueryAssistant": SmartVoyagePrompts.summarize_weather_prompt,
    "TicketQueryAssistant": SmartVoyagePrompts.summarize_ticket_prompt,
}


def ask_agent(network, name, query, history, llm):
    agent = network.get_agent(name)
    prior_turns = "\n".join(history.split("\n")[-7:-1])
    message = Message(content=TextContent(text=f"{prior_turns}\nUser: {query}"), role=MessageRole.USER)
    task = Task(id=f"task-{uuid.uuid4()}", message=message.to_dict())
    result = asyncio.run(agent.send_task_async(task))
    if result.status.state != "completed":
        return result.status.message["content"]["text"]

    text = result.artifacts[0]["parts"][0]["text"]
    if name in SUMMARIZERS and os.getenv("SMARTVOYAGE_COMPACT") != "1":
        chain = SUMMARIZERS[name]() | llm
        return chain.invoke({"query": query, "raw_response": text}).text.strip()
    return text


def route(prompt, intent_result, history, network, llm):
    intents, queries, follow_up = intent_result
    if follow_up or "out_of_scope" in intents:
        return follow_up or "暂不支持此意图。"

    answers = []
    for intent in dict.fromkeys(intents):
        query = queries.get(intent) or prompt
        if intent == "attraction":
            answers.append(recommend(query, llm))
        elif intent in AGENTS:
            name = AGENTS[intent]
            try:
                answers.append(ask_agent(network, name, query, history, llm))
            except Exception:
                logger.exception("代理 %s 调用失败", name)
                answers.append(f"{name} 暂不可用，请稍后重试。")
        else:
            answers.append("暂不支持此意图。")
    return "\n\n".join(answers) or "请补充具体的旅行需求。"
