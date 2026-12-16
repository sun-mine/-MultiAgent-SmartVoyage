"""命令行和网页共用的多意图路由。"""
import os

from a2a_client import send_task
from config import Config
from create_logger import logger
from main_prompts import SmartVoyagePrompts

AGENTS = Config().intent
SUMMARIZERS = {
    "WeatherQueryAssistant": SmartVoyagePrompts.summarize_weather_prompt,
    "TicketQueryAssistant": SmartVoyagePrompts.summarize_ticket_prompt,
}


def ask_agent(name, query, history, llm):
    prior_turns = "\n".join(history.split("\n")[-7:-1])
    state, text = send_task(name, f"{prior_turns}\nUser: {query}")
    if state != "completed":
        return text
    if name in SUMMARIZERS and os.getenv("SMARTVOYAGE_COMPACT") != "1":
        chain = SUMMARIZERS[name]() | llm
        return chain.invoke({"query": query, "raw_response": text}).text.strip()
    return text


def route(prompt, intent_result, history, llm):
    # 旅行资料检索依赖 numpy 和嵌入模型，按需加载，避免天气、票务问答也吃这份内存。
    from rag import recommend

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
                answers.append(ask_agent(name, query, history, llm))
            except Exception:
                logger.exception("代理 %s 调用失败", name)
                answers.append(f"{name} 暂不可用，请稍后重试。")
        else:
            answers.append("暂不支持此意图。")
    return "\n\n".join(answers) or "请补充具体的旅行需求。"
