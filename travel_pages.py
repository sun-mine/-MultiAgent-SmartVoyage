"""独立查询页面只读取已采集的数据，按需提交路线规划请求。"""
import streamlit as st
import pymysql

from rag import all_guides
from travel_data import CITIES, ROUTES, snapshot


def show_feed(weather=False):
    st.subheader("三日天气" if weather else "列车时刻与票价")
    key = st.selectbox("城市" if weather else "出发地 → 目的地", list(CITIES if weather else ROUTES))
    try:
        rows, url, updated = snapshot("weather" if weather else "tickets",key)
    except (pymysql.MySQLError, KeyError):
        st.info("请先配置 MySQL 并执行数据采集。")
        return
    if not rows:
        st.info("该选项暂时没有数据，请稍后刷新。")
        return
    source = ("和风天气" if "qweather" in url else "Open-Meteo") if weather else "携程列车时刻表"
    st.caption(f"[{source}]({url}) · 更新于 {updated}（北京时间）")
    if not weather:
        st.caption("参考起价来自公开线路页。请到售票平台核对指定日期的票价和余票。")
        number = st.text_input("筛选车次", placeholder="例如 G 或 G870").strip().upper()
        rows = [r for r in rows if number in r["车次"]]
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("没有匹配车次，请修改筛选条件。")


def show_places(plan):
    st.subheader("景点与路线")
    guides = all_guides()
    city = st.selectbox("目的地", sorted({g.city for g in guides}))
    choices = {g.title:g for g in guides if g.city == city}
    names = st.multiselect("选择想去的景点（最多三个）", list(choices), max_selections=3)
    preference = st.text_input("游览偏好", placeholder="例如 半日游、带长辈、少走路", max_chars=100)
    st.button("生成游览路线", icon=":material/route:", on_click=plan,
              args=(f"推荐{city}的游览路线，想去{'、'.join(names)}。{preference}", [choices[name] for name in names]), disabled=not names)
    for name in names or choices:
        g = choices[name]
        with st.expander(name, expanded=bool(names)):
            for fact in g.passages:
                st.write(fact)
            if g.url:
                st.markdown(f"[携程景点资料]({g.url})")
