"""SmartVoyage 网页端。"""
import os
import base64
import json
from pathlib import Path

import streamlit as st
from python_a2a import AgentNetwork

from config import Config
from coordinator import route
from create_logger import logger
from intent import recognize_intent
from travel_pages import show_feed, show_places

ASSETS = Path(__file__).parent / "assets"
SERVICES = {
    "WeatherQueryAssistant": ("天气查询", "http://localhost:5005"),
    "TicketQueryAssistant": ("票务查询", "http://localhost:5006"),
    "TicketOrderAssistant": ("模拟预订", "http://localhost:5007"),
}
EXAMPLES = [
    ("map", "景点路线", "北京故宫只有半天，怎样少走回头路？"),
    ("partly_cloudy_day", "出行天气", "明天上海会下雨吗？出门要带伞吗？"),
    ("train", "车票查询", "查一下 2026 年 2 月 6 日西安到北京的高铁票"),
    ("family_restroom", "亲子出游", "杭州有哪些适合带小朋友看水鸟的地方？"),
]
if os.getenv("SMARTVOYAGE_COMPACT") == "1":
    EXAMPLES[2] = ("train", "车票查询", "西安到北京有哪些高铁？票价多少？")
state = st.session_state
st.set_page_config(page_title="SmartVoyage · 旅行助手", page_icon=":material/explore:", layout="wide")


@st.cache_data
def theme(css):
    banner = base64.b64encode((ASSETS / "west-lake.jpg").read_bytes()).decode()
    return css.replace("WEST_LAKE_IMAGE", f"data:image/jpeg;base64,{banner}")


def connect_services():
    network = AgentNetwork(name="SmartVoyage")
    for name, (_, url) in SERVICES.items():
        network.add(name, url)
    state.agent_network = network


@st.dialog("服务详情")
def service_details():
    st.caption("服务卡片来自 A2A 专家。启动或重启服务后，可刷新卡片。")
    if st.button("刷新服务卡片", icon=":material/refresh:"):
        connect_services()
    for name, (label, url) in SERVICES.items():
        card = state.agent_network.get_agent_card(name)
        skills = getattr(card, "skills", None)
        status = "已获取卡片" if skills else "未获取卡片"
        with st.expander(f"{label} · {status}"):
            st.write(name)
            st.code(url, language=None)
            if skills:
                st.write(card.description)
                for skill in skills:
                    st.write(f"{skill.name} · {skill.description}")
            else:
                st.caption("请检查对应专家服务是否已启动。")
    st.caption("景点问答使用旅行知识库。预订仅作模拟演示。")


def reset_chat():
    state.route_places = None
    state.messages = []
    state.conversation_history = ""
    state.pending = None
    state.section = "旅行助手"


def plan_route(question, places):
    state.route_places = places
    state.section = "旅行助手"
    state.pending = question


def submit(question=None):
    query = (question or state.get("question") or "").strip()
    if query:
        state.pending = query


def render_message(role, content):
    avatar = ":material/person:" if role == "user" else ":material/explore:"
    with st.chat_message(role, avatar=avatar):
        if role == "user":
            st.text(content)
            return
        body, separator, sources = content.partition("\n\n检索资料：")
        st.markdown(body)
        if separator:
            names, _, rest = sources.partition("\n\n")
            st.caption(":material/menu_book: 检索资料：" + names)
            if rest:
                st.markdown(rest)


def answer(query):
    places = state.pop("route_places", None)
    try:
        if os.getenv("SMARTVOYAGE_COMPACT") == "1":
            from travel_data import reserve_request
            if not reserve_request():
                return "今日智能问答额度已用完，仍可浏览天气、票务和景点资料。"
        if places:
            from rag import recommend
            return recommend(query, state.llm, places)
        result = recognize_intent(state.llm, query, state.conversation_history[-1200:])
        return route(query, result, state.conversation_history, state.agent_network, state.llm)
    except json.JSONDecodeError:
        logger.exception("意图识别 JSON 解析失败")
        return "暂时没能识别你的需求，请换个说法再试一次。"
    except Exception:
        logger.exception("处理旅行请求失败")
        return "暂时无法处理这个问题，请检查模型服务是否可用后重试。"


stylesheet = theme((ASSETS / "app.css").read_text(encoding="utf-8"))
st.html(f"<style>{stylesheet}</style>")
if "messages" not in state:
    reset_chat()
if "agent_network" not in state:
    connect_services()
if "llm" not in state:
    state.llm = Config().chat_model()

with st.container(key="navigation", horizontal=True, vertical_alignment="center"):
    st.markdown(":material/explore: **SmartVoyage**")
    if st.button("服务详情", icon=":material/hub:", key="services"):
        service_details()
    st.button("新对话", icon=":material/add:", on_click=reset_chat, key="new_chat")

section = st.segmented_control("功能", ["旅行助手","天气","票务","景点路线"],
                               key="section", label_visibility="collapsed")
if section in ("天气","票务"):
    show_feed(weather=section == "天气")
    st.stop()
if section == "景点路线":
    show_places(plan_route)
    st.stop()

welcome = st.empty()
if not state.messages and not state.get("pending"):
    with welcome.container():
        st.html("""
            <div class="landscape">
                <h1>下一站，去哪儿？</h1>
                <p>查天气、找车票，或一起规划游览路线。</p>
            </div>
        """)
        with st.container(key="search"):
            st.chat_input("想去哪里？告诉我目的地、日期和偏好…", key="question", max_chars=500, on_submit=submit)
        with st.container(key="examples"):
            st.subheader("试试这样问", anchor=False)
            for col, (icon, title, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES):
                col.button(f"**{title}**\n\n{text}", icon=f":material/{icon}:", key=icon,
                           width="stretch", on_click=submit, args=(text,))
else:
    welcome.empty()
    st.chat_input("继续提问，或补充出行偏好…", key="question", max_chars=500, on_submit=submit)
    with st.container(key="thread"):
        for message in state.messages:
            render_message(message["role"], message["content"])
        if query := state.get("pending"):
            state.pending = None
            state.messages.append({"role": "user", "content": query})
            state.conversation_history += f"\nUser: {query}"
            render_message("user", query)
            with st.spinner("正在整理旅行信息…"):
                response = answer(query)
            state.messages.append({"role": "assistant", "content": response})
            state.conversation_history += f"\nAssistant: {response}"
            render_message("assistant", response)
