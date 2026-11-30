"""Shared settings and helpers."""
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"

# timeframe name -> (yfinance interval, history period)
# Yahoo only keeps ~60 days of 5m/15m data, so those models learn from less history.
TIMEFRAMES = {
    "5m": ("5m", "60d"),
    "15m": ("15m", "60d"),
    "1h": ("60m", "730d"),
    "1d": ("1d", "10y"),
}

N_LAGS = 10  # how many past bars the model looks at


def symbols():
    df = pd.read_csv(ROOT / "data" / "nifty500_list.csv")
    return [s + ".NS" for s in df["Symbol"].tolist()]
