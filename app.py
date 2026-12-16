"""SmartVoyage 网页端：Flask 轻量服务，专家能力通过 A2A 协议远程调用。"""
import json
import os
import threading
import uuid
from collections import OrderedDict

import pymysql
from flask import Blueprint, Flask, jsonify, render_template, request, session

from a2a_client import SERVICES, agent_card
from config import Config
from coordinator import route
from create_logger import logger
from intent import recognize_intent
from travel_pages import feed, guides, options, selected

BASE = os.getenv("SMARTVOYAGE_BASE_PATH", "").rstrip("/")
EXAMPLES = [
    ("景点路线", "北京故宫只有半天，怎样少走回头路？"),
    ("出行天气", "明天上海会下雨吗？出门要带伞吗？"),
    ("车票查询", "查一下 2026 年 2 月 6 日西安到北京的高铁票"),
    ("亲子出游", "杭州有哪些适合带小朋友看水鸟的地方？"),
]
MAX_SESSIONS = 200

app = Flask(__name__, static_folder="assets", static_url_path=f"{BASE}/assets")
app.secret_key = os.getenv("SMARTVOYAGE_SECRET", "smartvoyage-demo")
view = Blueprint("main", __name__)

_state = OrderedDict()
_state_lock = threading.Lock()
_llm = None
_llm_lock = threading.Lock()


def llm():
    """对话模型进程内只初始化一次。"""
    global _llm
    with _llm_lock:
        if _llm is None:
            _llm = Config().chat_model()
        return _llm


def conversation():
    """会话内容留在进程内，签名 cookie 只保存随机会话号。"""
    sid = session.get("sid")
    if not sid:
        sid = uuid.uuid4().hex
        session["sid"] = sid
    with _state_lock:
        record = _state.setdefault(sid, {"messages": [], "history": ""})
        _state.move_to_end(sid)
        while len(_state) > MAX_SESSIONS:
            _state.popitem(last=False)
    return record


def answer(query, places=None):
    record = conversation()
    try:
        if os.getenv("SMARTVOYAGE_COMPACT") == "1":
            from travel_data import reserve_request

            if not reserve_request():
                return "今日智能问答额度已用完，仍可浏览天气、票务和景点资料。"
        if places:
            from rag import recommend

            return recommend(query, llm(), places)
        result = recognize_intent(llm(), query, record["history"][-1200:])
        return route(query, result, record["history"], llm())
    except json.JSONDecodeError:
        logger.exception("意图识别 JSON 解析失败")
        return "暂时没能识别你的需求，请换个说法再试一次。"
    except Exception:
        logger.exception("处理旅行请求失败")
        return "暂时无法处理这个问题，请检查模型服务是否可用后重试。"


@view.get("/")
def index():
    return render_template("index.html", base=BASE, examples=EXAMPLES)


@view.post("/api/chat")
def chat():
    body = request.get_json(silent=True) or {}
    query = (body.get("message") or "").strip()[:500]
    if not query:
        return jsonify({"error": "请输入旅行需求"}), 400
    record = conversation()
    record["messages"].append({"role": "user", "content": query})
    record["history"] += f"\nUser: {query}"
    reply = answer(query, selected(body.get("city", ""), body["places"]) if body.get("places") else None)
    record["messages"].append({"role": "assistant", "content": reply})
    record["history"] += f"\nAssistant: {reply}"
    return jsonify({"answer": reply, "messages": record["messages"]})


@view.post("/api/reset")
def reset():
    record = conversation()
    record["messages"].clear()
    record["history"] = ""
    return jsonify({"ok": True})


@view.get("/api/services")
def services():
    cards = []
    for name, (label, url) in SERVICES.items():
        card = agent_card(name)
        cards.append({
            "name": name,
            "label": label,
            "url": url,
            "description": card.get("description", ""),
            "skills": [s.get("name", "") for s in card.get("skills") or []],
        })
    return jsonify(cards)


@view.get("/api/feed")
def records():
    kind = "weather" if request.args.get("kind") == "weather" else "tickets"
    names = options(kind)
    name = request.args.get("name") or names[0]
    try:
        rows, source, updated = feed(kind, name)
    except LookupError:
        return jsonify({"options": names, "name": name, "rows": [], "error": "请先配置 MySQL 并执行数据采集。"})
    except pymysql.MySQLError:
        logger.exception("读取 %s 快照失败", kind)
        return jsonify({"options": names, "name": name, "rows": [], "error": "数据服务暂时不可用，请稍后刷新。"})
    return jsonify({
        "options": names,
        "name": name,
        "rows": rows,
        "source": source,
        "updated": updated.strftime("%Y-%m-%d %H:%M") if updated else "",
    })


@view.get("/api/places")
def places():
    return jsonify(guides())


@view.post("/api/plan")
def plan():
    body = request.get_json(silent=True) or {}
    titles = [title for title in body.get("places") or []][:3]
    if not titles:
        return jsonify({"error": "请至少选择一个景点"}), 400
    city = body.get("city", "")
    query = f"推荐{city}的游览路线，想去{'、'.join(titles)}。{body.get('preference', '')}"
    record = conversation()
    record["messages"].append({"role": "user", "content": query})
    record["history"] += f"\nUser: {query}"
    from rag import plan as route_plan

    try:
        reply, stops = route_plan(query, selected(city, titles), llm())
    except Exception:
        logger.exception("路线规划失败")
        reply, stops = "暂时无法生成路线，请检查模型服务是否可用后重试。", []
    record["messages"].append({"role": "assistant", "content": reply})
    record["history"] += f"\nAssistant: {reply}"
    return jsonify({"answer": reply, "stops": stops, "messages": record["messages"]})


app.register_blueprint(view, url_prefix=BASE)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("SMARTVOYAGE_PORT", "8517")))
