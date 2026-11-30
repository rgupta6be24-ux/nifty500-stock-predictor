# Nifty 500 Next-Bar Stock Predictor

Predicts whether each of the 500 Nifty 500 stocks will close **higher or lower on the next bar**,
on 5-minute, 15-minute, 1-hour and 1-day timeframes, **without looking at candlesticks or any
technical indicators** (no RSI, MACD, moving averages, etc.).

## How it works (plain words)
1. **Data** (`src/data.py`): downloads price and volume history for every Nifty 500 stock from Yahoo Finance.
2. **Features** (`src/features.py`): for each stock the model sees only the last 10 percentage price moves,
   how busy trading is compared with normal (volume), and how jumpy the price has been. Nothing hand-made like chart indicators.
3. **Model** (`src/train.py`): one gradient-boosted decision-tree model per timeframe, trained on all stocks together.
   It learns patterns by itself from the raw moves.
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
| Timeframe | Stocks | Accuracy | "Always guess the common direction" | Accuracy when confident (prob >55% or <45%) |
|---|---|---|---|---|
| 5 min  | 498 | 53.6% | 52.0% | 56.5% |
| 15 min | 497 | 53.4% | 52.7% | 55.2% |
| 1 hour | 476 | 52.9% | 52.5% | 55.7% |
| 1 day  | 499 | 51.1% | 51.3% | 53.9% |

Short timeframes beat the simple guess slightly; daily does not. Full numbers are in `results/metrics.csv`.

## Honest limits
- Markets are very hard to predict. A few points above 50% is typical and is **not** a guaranteed money-making system.
- Yahoo only provides about 60 days of 5m/15m data, so those models learn from a short window.
- Accuracy ignores brokerage, taxes and slippage, which would remove small edges. Not financial advice.
- Possible next steps: LSTM/Transformer models, more history from a broker API (Zerodha/Upstox), a proper backtest with costs.
