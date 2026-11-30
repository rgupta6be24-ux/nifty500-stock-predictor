# Nifty 500 Next-Bar Stock Predictor

Predicts whether each of the 500 Nifty 500 stocks will close **higher or lower on the next bar**,
on 5-minute, 15-minute, 1-hour and 1-day timeframes, **without looking at candlesticks or any
technical indicators** (no RSI, MACD, moving averages, etc.).

## How it works (plain words)
1. **Data** (`src/data.py`): downloads price and volume history for every Nifty 500 stock from Yahoo Finance.
2. **Features** (`src/features.py`): still no candlesticks and no named chart indicators (RSI, MACD, moving averages).
   For each stock the model sees the last 10 percentage moves, total moves over 3 to 50 bars, how jumpy the price has been
   (rolling volatility), how busy trading is compared with normal (volume), the day of week and time of day,
   and how the stock's last move ranks against all other stocks at the same moment.
3. **Model** (`src/train.py`): one gradient-boosted decision-tree model per timeframe, trained on all stocks together,
   compared against a plain logistic regression. The number of boosting rounds is picked on a validation slice taken from the
   end of the training period, never the test set.
4. **Honest testing**: the newest 20% of time is held out. The model never sees it in training (no peeking at the future).
5. **Live use** (`src/predict.py`): fetches the latest bars and ranks all stocks by probability of going up on the next bar.

## Run it
```
pip install -r requirements.txt
cd src
python data.py            # download data (a few minutes)
python train.py           # train 4 models (saved to models/)
python predict.py --tf 15m --top 10   # live ranking (run during market hours, 9:15-15:30 IST)
```
Run `data.py` and `train.py` once before `predict.py`, because the trained models are not stored in the repo.

## Results (out-of-sample, newest 20% of data)
Data was re-downloaded on 30 Nov 2026, so test windows differ from earlier versions of this README.

| Timeframe | Stocks | Accuracy (all bars) | "Always guess the common direction" | Logistic regression | Confident: prob >55% or <45% (share of bars) | Very confident: prob >60% or <40% (share of bars) |
|---|---|---|---|---|---|---|
| 5 min  | 498 | 54.1% | 52.0% | 53.9% | 57.9% (29.0%) | 67.4% (1.16%) |
| 15 min | 497 | 54.1% | 52.7% | 53.1% | 58.1% (8.5%)  | 61.6% (0.27%) |
| 1 hour | 476 | 53.4% | 52.4% | 53.1% | 55.5% (41.1%) | 55.8% (10.5%) |
| 1 day  | 499 | 52.2% | 51.2% | 51.3% | 52.4% (30.2%) | 55.9% (6.8%) |

![accuracy chart](results/accuracy.png)

How to read it: predicting every bar gives about 52 to 54%, a small but real edge over guessing. If you only act when the model is
confident, accuracy goes up (up to about 58% at 55% confidence on 5m/15m, and 62 to 67% at 60% confidence) but you act on far fewer bars.
Thresholds 65% and above are in `results/metrics.csv` but have very few trades, so their accuracy is not reliable.
The 5-minute and 15-minute test windows are only about three weeks, so results there are noisy and can change with new data.

## Honest limits
- Markets are very hard to predict. A few points above 50% is typical and is **not** a guaranteed money-making system.
- Yahoo only provides about 60 days of 5m/15m data, so those models learn from a short window.
- Accuracy ignores brokerage, taxes and slippage, which would remove small edges. Not financial advice.
- Possible next steps: LSTM/Transformer models, more history from a broker API (Zerodha/Upstox), a proper backtest with costs.
