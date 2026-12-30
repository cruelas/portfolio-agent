import sqlite3
import pandas as pd
from langchain_core.tools import tool
from ml_engine import predict_etf_outlook, DB_PATH

@tool
def get_db_schema() -> str:
    """Returns the SQLite table schema, column names, and distinct ETF tickers/categories."""
    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        schema = conn.execute("SELECT sql FROM sqlite_master WHERE type='table';").fetchone()[0]
        etfs = pd.read_sql("SELECT DISTINCT Ticker, Category FROM etf_prices ORDER BY Ticker;", conn)
    return f"Schema:\n{schema}\n\nAvailable ETFs:\n{etfs.to_string(index=False)}"

@tool
def query_portfolio_db(sql_query: str) -> str:
    """Executes a read-only SQLite SELECT query on the 'etf_prices' table and returns results."""
    clean_sql = sql_query.strip().rstrip(";")
    if not clean_sql.upper().startswith(("SELECT", "WITH")):
        return "Error: Only read-only SELECT or WITH queries are permitted."
    try:
        with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
            df = pd.read_sql(clean_sql, conn)
        if df.empty:
            return "Query returned 0 rows."
        return df.head(50).to_string(index=False)
    except Exception as e:
        return f"SQL Error: {e}"

@tool
def forecast_etf(ticker: str) -> dict:
    """Runs the Scikit-Learn Random Forest model to predict 5-day forward return outlook and volatility for an ETF ticker."""
    return predict_etf_outlook(ticker)

QUANT_TOOLS = [get_db_schema, query_portfolio_db, forecast_etf]
