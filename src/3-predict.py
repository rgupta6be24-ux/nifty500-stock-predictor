"""Live prediction: fetch the latest bars and rank Nifty 500 stocks by chance of going up next bar.

Usage: python src/predict.py --tf 15m --top 10
"""
import argparse
import pandas as pd, joblib, yfinance as yf
from common import MODELS, TIMEFRAMES, symbols
from features import make_features, FEATURES


def live_predictions(tf, limit=None):
    interval, _ = TIMEFRAMES[tf]
    period = {"5m": "5d", "15m": "5d", "60m": "30d", "1d": "1y"}[interval]
    syms = symbols()[:limit]
    model = joblib.load(MODELS / f"model_{tf}.joblib")
    rows = []
    for i in range(0, len(syms), 50):
        chunk = syms[i:i + 50]
        raw = yf.download(chunk, interval=interval, period=period, group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                d = raw[s][["Close", "Volume"]].dropna().reset_index()
            except KeyError:
                continue
            if len(d) < 30:
                continue
            d.columns = ["time", "close", "volume"]; d["symbol"] = s
            rows.append(d)
    df = make_features(pd.concat(rows), intraday=(tf != "1d"))
    last = df.dropna(subset=FEATURES).groupby("symbol").tail(1).copy()
    last["prob_up"] = model.predict_proba(last[FEATURES])[:, 1]
    return last[["symbol", "time", "close", "prob_up"]].sort_values("prob_up", ascending=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="15m", choices=list(TIMEFRAMES))
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    r = live_predictions(a.tf)
    print(f"\nMost likely UP next {a.tf} bar:\n", r.head(a.top).to_string(index=False))
    print(f"\nMost likely DOWN next {a.tf} bar:\n", r.tail(a.top).iloc[::-1].to_string(index=False))
