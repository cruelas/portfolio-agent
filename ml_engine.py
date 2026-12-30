import sqlite3
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DB_PATH = "portfolio.db"

def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("Date").copy()
    df["Ret_5d"] = df["Close"].pct_change(5)
    df["Ret_20d"] = df["Close"].pct_change(20)
    df["Vol_20d"] = df["Daily_Return"].rolling(20).std() * np.sqrt(252)
    df["SMA_Ratio"] = df["Close"] / df["Close"].rolling(50).mean()
    df["Vol_Ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()
    # Target: 1 if forward 5-day return > 0, else 0
    df["Target"] = (df["Close"].shift(-5) > df["Close"]).astype(int)
    return df

def predict_etf_outlook(ticker: str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql("SELECT * FROM etf_prices WHERE Ticker = ?", conn, params=(ticker.upper(),))
    if df.empty:
        return {"error": f"Ticker '{ticker}' not found in database."}

    df = prepare_features(df)
    features = ["Ret_5d", "Ret_20d", "Vol_20d", "SMA_Ratio", "Vol_Ratio"]
    latest_row = df.iloc[[-1]][features]  # Today's live feature vector
    train_df = df.iloc[:-5].dropna(subset=features + ["Target"])

    # Time-series split (first 80% train, last 20% out-of-sample test—no shuffling!)
    split = int(len(train_df) * 0.8)
    X_train, y_train = train_df[features].iloc[:split], train_df["Target"].iloc[:split]
    X_test, y_test = train_df[features].iloc[split:], train_df["Target"].iloc[split:]

    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    # Retrain on all historical data up to 5 days ago for latest prediction
    model.fit(train_df[features], train_df["Target"])
    prob_up = float(model.predict_proba(latest_row)[0][1])

    return {
        "ticker": ticker.upper(),
        "as_of_date": df["Date"].iloc[-1],
        "latest_close": round(float(df["Close"].iloc[-1]), 2),
        "annualized_vol_20d": round(float(df["Vol_20d"].iloc[-1]) * 100, 2),
        "prob_positive_5d": round(prob_up * 100, 1),
        "signal": "BULLISH" if prob_up >= 0.55 else ("BEARISH" if prob_up <= 0.45 else "NEUTRAL"),
        "out_of_sample_accuracy": round(acc * 100, 1),
    }

if __name__ == "__main__":
    for t in ["QQQ", "SCHD", "TLT", "GLD"]:
        print(predict_etf_outlook(t))

