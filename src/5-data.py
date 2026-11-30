"""Download price history for every Nifty 500 stock and cache it as parquet/csv."""
import sys, time
import pandas as pd
import yfinance as yf
from common import CACHE, TIMEFRAMES, symbols


def download(tf, limit=None, batch=50):
    interval, period = TIMEFRAMES[tf]
    CACHE.mkdir(parents=True, exist_ok=True)
    syms = symbols()[:limit]
    frames = []
    for i in range(0, len(syms), batch):
        chunk = syms[i:i + batch]
        raw = yf.download(chunk, interval=interval, period=period, group_by="ticker",
                          auto_adjust=True, progress=False, threads=True)
        for s in chunk:
            try:
                d = raw[s][["Close", "Volume"]].dropna()
            except KeyError:
                continue
            if len(d) < 50:
                continue
            d = d.reset_index()
            d.columns = ["time", "close", "volume"]
            d["symbol"] = s
            frames.append(d)
        print(f"{tf}: {min(i + batch, len(syms))}/{len(syms)} symbols", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(CACHE / f"{tf}.csv.gz", index=False)
    print(f"{tf}: saved {len(df):,} rows for {df.symbol.nunique()} stocks")


if __name__ == "__main__":
    tfs = sys.argv[1:] or list(TIMEFRAMES)
    for tf in tfs:
        download(tf)
