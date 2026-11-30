"""Turn raw prices into model inputs.

No candlesticks and no technical indicators (RSI, MACD, ...). The model only
sees the last N percentage moves of the close price and how traded volume
compares with normal. It learns patterns by itself.
"""
import numpy as np
import pandas as pd
from common import N_LAGS


def make_features(df):
    """df: columns time, close, volume, symbol (sorted by symbol,time)."""
    df = df.sort_values(["symbol", "time"]).copy()
    g = df.groupby("symbol", group_keys=False)
    df["ret"] = g["close"].transform(lambda s: np.log(s).diff())
    # don't let the overnight gap / missing bars pollute intraday returns
    df["vol_rel"] = g["volume"].transform(lambda s: s / (s.rolling(20).mean() + 1)).clip(0, 10)
    for k in range(N_LAGS):
        df[f"ret_{k}"] = g["ret"].shift(k)
    df["vol_rel_0"] = df["vol_rel"]
    df["vol_rel_1"] = g["vol_rel"].shift(1)
    df["ret_std"] = g["ret"].transform(lambda s: s.rolling(N_LAGS).std())
    # target: does the NEXT bar close higher?
    df["next_ret"] = g["ret"].shift(-1)
    df["target"] = (df["next_ret"] > 0).astype(int)
    return df


FEATURES = [f"ret_{k}" for k in range(N_LAGS)] + ["vol_rel_0", "vol_rel_1", "ret_std"]
