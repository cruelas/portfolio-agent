from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from tools import QUANT_TOOLS

SYSTEM_PROMPT = """You are a quantitative portfolio analyst with access to a 10-year SQLite database ('etf_prices') and a Scikit-Learn ML forecasting tool.
Rules:
1. Always call `get_db_schema` first if you are unsure of exact column names or ticker categories.
2. Write clean SQLite queries using `query_portfolio_db` for historical returns, drawdowns, volatility, or comparisons. Multiply daily return averages by 252 for annualized return and daily std dev by 15.87 (sqrt(252)) for annualized volatility.
3. Call `forecast_etf` whenever the user asks about outlook, predictions, momentum, or next-5-day direction.
4. Present exact numbers clearly and remind the user that ML signals are educational, not financial advice."""

def build_quant_agent(api_key: str):
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key=api_key, temperature=0)
    return create_agent(model=llm, tools=QUANT_TOOLS, system_prompt=SYSTEM_PROMPT)
