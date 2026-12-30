import os
import streamlit as st
from langchain_core.messages import HumanMessage
from data_loader import ETF_UNIVERSE, build_database, DB_PATH
from analytics import get_portfolio_analytics, style_metrics_table
from agent import build_quant_agent

st.set_page_config(page_title="Portfolio Agent", layout="wide")
st.title("📈 Quant Portfolio SQL + ML Agent")

if not os.path.exists(DB_PATH):
    with st.spinner("Downloading 10-year ETF dataset..."):
        build_database(period="10y")

for t in ETF_UNIVERSE:
    if f"w_{t}" not in st.session_state:
        st.session_state[f"w_{t}"] = 10

def set_all_weights(val: int):
    for t in ETF_UNIVERSE:
        st.session_state[f"w_{t}"] = val

with st.sidebar:
    st.subheader("Portfolio Weights (%)")
    c1, c2 = st.columns(2)
    c1.button("Zero All (0%)", on_click=set_all_weights, args=(0,), use_container_width=True)
    c2.button("Equal (10%)", on_click=set_all_weights, args=(10,), use_container_width=True)

    weights = {t: st.slider(f"{t} ({cat})", 0, 100, step=5, key=f"w_{t}") for t, cat in ETF_UNIVERSE.items()}
    total_weight = sum(weights.values())
    st.metric("Total Allocation", f"{total_weight}%", delta=f"{total_weight - 100}% vs 100%" if total_weight != 100 else "Balanced")

def extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")
    return str(content)

if "messages" not in st.session_state:
    st.session_state.messages = []

view = st.segmented_control(
    "Navigation",
    ["📊 Portfolio Analytics", "🤖 Agent Chat"],
    default="📊 Portfolio Analytics",
    label_visibility="collapsed",
)

if view == "📊 Portfolio Analytics":
    if total_weight != 100:
        st.error(f"Portfolio weights currently add up to **{total_weight}%**. Please adjust the sliders in the sidebar to equal **100%**.")
    else:
        metrics_df, fig_growth, fig_corr = get_portfolio_analytics(weights)
        st.subheader("Annualized Performance & Risk Summary")
        st.dataframe(style_metrics_table(metrics_df), height=(len(metrics_df) + 1) * 35 + 3, use_container_width=True)
        st.plotly_chart(fig_growth, use_container_width=True)
        st.plotly_chart(fig_corr, use_container_width=True)

else:
    prompt = None
    if not st.session_state.messages:
        st.markdown("#### 👋 Ask anything about your 10-year ETF dataset or 5-day ML forecasts")
        prompt = st.chat_input("Ask about 10Y returns, correlations, or 5-day ML outlook...")
    else:
        for m in st.session_state.messages:
            st.chat_message(m["role"]).markdown(m["content"])
        prompt = st.chat_input("Ask a follow-up question...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.chat_message("user").markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Analyzing portfolio data..."):
                agent = build_quant_agent(api_key=st.secrets["GOOGLE_API_KEY"])
                res = agent.invoke({"messages": [HumanMessage(content=prompt)]})
                reply = extract_text(res["messages"][-1].content)
            st.markdown(reply)
        st.session_state.messages.append({"role": "assistant", "content": reply})
        st.rerun()
