"""Turn raw prices into model inputs.

No candlesticks and no named technical indicators (RSI, MACD, moving averages...).
The model sees only: past percentage moves at several horizons, how jumpy the price
has been, how busy trading is versus normal, calendar position (day / time of day),
and how a stock's last move compares with all other stocks at the same moment
(cross-sectional rank). Every feature uses only data available at the bar close.
"""
import numpy as np
import pandas as pd
from common import N_LAGS

HORIZONS = [3, 5, 10, 20, 50]


def _per_symbol(d, intraday):
    d = d.sort_values("time")
    c = np.log(d["close"].astype("float64"))
    r = c.diff()
    o = pd.DataFrame({"time": d["time"], "symbol": d["symbol"]})
    o["next_ret"] = r.shift(-1)
    o["target"] = (o["next_ret"] > 0).astype(np.int8)
    for k in range(N_LAGS):
        o[f"ret_{k}"] = r.shift(k)
    for h in HORIZONS:
        o[f"cum_{h}"] = r.rolling(h).sum()
    for w in (10, 20, 50):
        o[f"std_{w}"] = r.rolling(w).std()
    v = d["volume"].astype("float64")
    o["vol_rel_0"] = (v / (v.rolling(20).mean() + 1)).clip(0, 10)
    o["vol_rel_1"] = o["vol_rel_0"].shift(1)
    o["vol_z"] = (v - v.rolling(50).mean()) / (v.rolling(50).std() + 1)
    o["ret_z"] = o["ret_0"] / (o["std_50"] + 1e-9)
    o["dow"] = d["time"].dt.dayofweek
    o["tod"] = (d["time"].dt.hour * 60 + d["time"].dt.minute) if intraday else 0
    num = [c_ for c_ in o.columns if o[c_].dtype == "float64"]
    o[num] = o[num].astype(np.float32)
    return o.dropna(subset=FEATURES_BASE)


def make_features(df, intraday=True):
    """df: columns time, close, volume, symbol. Returns one row per stock-bar."""
    parts = [_per_symbol(d, intraday) for _, d in df.groupby("symbol")]
    df = pd.concat(parts, ignore_index=True)
    # cross-sectional: same timestamp, all stocks
    t = df.groupby("time")
    df["mkt_ret"] = t["ret_0"].transform("mean")
    df["rel_ret"] = df["ret_0"] - df["mkt_ret"]
    df["rank_ret0"] = t["ret_0"].rank(pct=True)
    df["rank_cum5"] = t["cum_5"].rank(pct=True)
    df["rank_cum20"] = t["cum_20"].rank(pct=True)
    df["mkt_cum5"] = t["cum_5"].transform("mean")
    return df


FEATURES_BASE = ([f"ret_{k}" for k in range(N_LAGS)] + [f"cum_{h}" for h in HORIZONS] +
                 ["std_10", "std_20", "std_50", "vol_rel_0", "vol_rel_1", "vol_z", "ret_z"])
FEATURES = ([f"ret_{k}" for k in range(N_LAGS)] + [f"cum_{h}" for h in HORIZONS] +
            ["std_10", "std_20", "std_50", "vol_rel_0", "vol_rel_1", "vol_z", "ret_z",
             "dow", "tod", "mkt_ret", "rel_ret", "rank_ret0", "rank_cum5", "rank_cum20", "mkt_cum5"])
