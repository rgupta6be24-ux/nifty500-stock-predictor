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
3. **Models** (`src/train.py`, `src/train_lstm.py`): one gradient-boosted decision-tree model per timeframe, trained on all stocks together,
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
All numbers re-run on 30 Nov 2026 with the same data download, so the three models are compared on (almost) the same test window.
Share of bars acted on is in brackets. The 5m/15m test windows are only about three weeks, so those are noisy.

| Timeframe | Model | Accuracy (all bars) | Guess common direction | Prob >55% or <45% (share of bars) | Prob >60% or <40% (share of bars) |
|---|---|---|---|---|---|
| 5 min | Gradient boosting | 54.1% | 52.0% | 57.4% (35.5%) | 63.1% (2.09%) |
| 5 min | LSTM | 54.0% | 52.0% | 57.2% (35.4%) | 61.9% (2.47%) |
| 5 min | GRU | 54.1% | 52.0% | 57.2% (35.6%) | 62.4% (2.34%) |
| 15 min | Gradient boosting | 53.6% | 52.6% | 56.4% (23.5%) | 58.5% (1.39%) |
| 15 min | LSTM | 52.6% | 52.7% | 55.2% (17.0%) | 58.5% (1.05%) |
| 15 min | GRU | 50.9% | 52.7% | 51.6% (27.5%) | 51.4% (3.25%) |
| 1 hour | Gradient boosting | 53.9% | 52.4% | 56.2% (31.9%) | 56.7% (4.03%) |
| 1 hour | LSTM | 53.9% | 52.4% | 55.4% (39.5%) | 64.9% (1.89%) |
| 1 hour | GRU | 53.9% | 52.4% | 56.1% (33.7%) | 66.2% (1.64%) |
| 1 day | Gradient boosting | 51.7% | 51.2% | 54.0% (37.9%) | 57.3% (10.80%) |
| 1 day | LSTM | 52.1% | 51.4% | 52.4% (33.0%) | 54.2% (10.26%) |
| 1 day | GRU | 52.4% | 51.4% | 54.0% (33.1%) | 56.3% (11.17%) |

![accuracy chart](results/accuracy.png)

Full numbers (AUC, 65%/70% thresholds, trade counts) are in `results/metrics.csv` (column `model` = gbm / lstm / gru).
Logistic regression baseline (GBM run): 5m 53.9%, 15m 53.1%, 1h 53.2%, 1d 51.3%.

## Deep learning models (PyTorch): LSTM and GRU
`src/lstm_model.py` and `src/train_lstm.py` (run `python train_lstm.py lstm 5m 15m 1h 1d`, then the same with `gru`).
- Input: for every stock-bar, the last **20 bars** of that stock (return, relative volume, return vs the market, cross-sectional rank, market return), plus the same snapshot features the GBM uses (volatility, multi-bar returns, time of day, ...) joined to the last hidden state.
- Network: **2-layer LSTM (or GRU), hidden size 64, dropout 0.3**, then a small 32-unit layer and one output (probability of going up). Adam, batch 1024, up to 12 epochs, early stopping on a validation slice from the end of the training period.
- Same discipline as the GBM: newest 20% of time held out, inputs scaled with training statistics only, windows use only bars up to the prediction bar, 600,000 training rows at most. Nothing was tuned on the test set. CPU only; each model trains in a few minutes.
- Because the first 19 bars of each stock cannot form a full window, the deep models' test window starts a little later than the GBM's, so rows differ by under 1 percent for 5m and slightly more on 15m.

**Honest comparison.** The deep models did **not** beat gradient boosting overall. On 5m they tie it (about 54.1%), on 15m they are worse (LSTM 52.6%, GRU 50.9%, below the 52.7% guess baseline), on 1h they tie, and on 1d they are about 0.4 to 0.7 points higher on all-bar accuracy but lower when confident.
The 60%-confidence numbers for 1h (about 65%) look better than GBM but cover under 2% of bars, so treat them as luck-prone.
Validation accuracy peaked after only 1 to 2 epochs and then fell, which means the networks start memorising noise almost immediately.
Why: the signal is tiny and noisy, the features already hold the useful history, and we only have about 60 days of 5m/15m data, which is little for a neural network. Trees handle small tabular data well.

## Honest limits
- Markets are very hard to predict. A few points above 50% is typical and is **not** a guaranteed money-making system.
- Yahoo only provides about 60 days of 5m/15m data, so those models learn from a short window.
- Accuracy ignores brokerage, taxes and slippage, which would remove small edges. Not financial advice.
- Possible next steps: a Transformer model, more history from a broker API (Zerodha/Upstox), a proper backtest with costs.
