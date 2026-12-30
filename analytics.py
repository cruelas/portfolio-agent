import sqlite3
import numpy as np
import pandas as pd
import plotly.express as px
from ml_engine import DB_PATH

PERIODS = {"1Y": 252, "3Y": 756, "5Y": 1260, "10Y": None}

def _calc_metrics(ret_series: pd.Series) -> dict:
    rets, vols, r2rs = {}, {}, {}
    for label, n in PERIODS.items():
        sub = ret_series.iloc[-n:] if n else ret_series
        years = len(sub) / 252
        ann_ret = ((1 + sub).prod() ** (1 / years) - 1) * 100
        ann_vol = sub.std() * np.sqrt(252) * 100
        rets[f"{label} Ann. Return (%)"] = round(ann_ret, 2)
        vols[f"{label} Ann. Vol (%)"] = round(ann_vol, 2)
        r2rs[f"{label} Return/Risk"] = round(ann_ret / ann_vol, 2) if ann_vol > 0 else 0.0
    return {**rets, **vols, **r2rs}

def style_metrics_table(df: pd.DataFrame):
    def row_style(row):
        idx = df.index.get_loc(row.name)
        bg = "rgba(59, 130, 246, 0.08)" if idx < 4 else ("rgba(245, 158, 11, 0.08)" if idx < 8 else "rgba(16, 185, 129, 0.08)")
        border = "border-top: 2px solid rgba(128, 128, 128, 0.45);" if idx in (4, 8) else ""
        return [f"background-color: {bg}; {border}"] * len(row)

    return df.style.format("{:.2f}").apply(row_style, axis=1)

def get_portfolio_analytics(weights: dict):
    tickers = [t for t, w in weights.items() if w > 0]
    if not tickers:
        return None, None, None
    norm_w = {t: weights[t] / sum(weights[t] for t in tickers) for t in tickers}

    with sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True) as conn:
        df = pd.read_sql("SELECT Date, Ticker, Daily_Return FROM etf_prices", conn)

    piv_ret = df.pivot(index="Date", columns="Ticker", values="Daily_Return")[tickers].dropna()
    port_ret = sum(piv_ret[t] * norm_w[t] for t in tickers)

    asset_metrics = {t: _calc_metrics(piv_ret[t]) for t in tickers}
    sorted_tickers = sorted(tickers, key=lambda t: asset_metrics[t]["10Y Ann. Return (%)"])
    ordered_cols = {t: asset_metrics[t] for t in sorted_tickers}
    ordered_cols["Custom Portfolio"] = _calc_metrics(port_ret)

    metrics_df = pd.DataFrame(ordered_cols)

    growth = pd.DataFrame({t: (1 + piv_ret[t]).cumprod() * 10000 for t in sorted_tickers})
    growth["Custom Portfolio"] = (1 + port_ret).cumprod() * 10000

    fig_growth = px.line(growth, title="Growth of $10,000 (10-Year Cumulative)", labels={"value": "Value ($)", "variable": "Asset"})
    fig_corr = px.imshow(piv_ret[sorted_tickers].corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Daily Return Correlation Matrix")
    return metrics_df, fig_growth, fig_corr

