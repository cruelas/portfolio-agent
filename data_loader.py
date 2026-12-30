import sqlite3
import yfinance as yf
import pandas as pd

DB_PATH = "portfolio.db"

ETF_UNIVERSE = {
    "SPY": "US Large Cap Core",
    "QQQ": "US Tech Growth",
    "IWM": "US Small Cap",
    "SCHD": "US Quality Dividend",
    "SPMO": "US Momentum Factor",
    "VEA": "Developed Intl",
    "VWO": "Emerging Markets",
    "TLT": "Long-Term Treasuries",
    "GLD": "Gold",
    "VNQ": "US Real Estate",
}

def build_database(etf_map=ETF_UNIVERSE, period="10y"):
    tickers = list(etf_map.keys())
    print(f"Downloading {period} of data for {len(tickers)} ETFs...")
    raw = yf.download(tickers, period=period, group_by="ticker", auto_adjust=True)

    records = []
    for ticker, category in etf_map.items():
        df = raw[ticker].dropna().reset_index()
        df["Ticker"] = ticker
        df["Category"] = category
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")
        df["Daily_Return"] = df["Close"].pct_change()
        records.append(df[["Date", "Ticker", "Category", "Open", "High", "Low", "Close", "Volume", "Daily_Return"]])

    full_df = pd.concat(records, ignore_index=True).dropna()

    with sqlite3.connect(DB_PATH) as conn:
        full_df.to_sql("etf_prices", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_ticker_date ON etf_prices (Ticker, Date);")

    print(f"Saved {len(full_df):,} rows across {len(tickers)} ETFs to {DB_PATH} (table: etf_prices).")

if __name__ == "__main__":
    build_database()
