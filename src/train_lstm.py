"""Train a PyTorch LSTM per timeframe with the SAME honest protocol as train.py.

- Same features, same filtering (drop zero next-bar moves), same test split:
  the newest 20% of time (cut = 80% time quantile) is never used for training or tuning.
- The training part is thinned to MAX_TRAIN random rows (same as the GBM); the newest 20% of
  THAT part is a validation slice used only to pick the number of epochs (early stopping).
- Input scaling uses training-set statistics only.
- Sequences use only bars up to and including the prediction bar (no look-ahead).
Usage: python train_lstm.py [lstm|gru] 5m 15m
"""
import sys, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from common import CACHE, RESULTS, MODELS, TIMEFRAMES
from features import make_features, FEATURES
from lstm_model import LSTMClassifier
from train import conf_stats, MAX_TRAIN, THRESHOLDS

SEQ = 20
SEQ_FEATS = ["ret_0", "vol_rel_0", "rel_ret", "rank_ret0", "mkt_ret"]
STATIC = [f for f in FEATURES if f not in SEQ_FEATS and not f.startswith("ret_") or f == "ret_z"]
HIDDEN, LAYERS, EPOCHS, PATIENCE, BATCH = 64, 2, 12, 3, 1024
KIND = 'lstm'
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))


def batches(idx, seqX, stX, y, shuffle):
    order = np.random.permutation(len(idx)) if shuffle else np.arange(len(idx))
    off = np.arange(-SEQ + 1, 1)
    for i in range(0, len(idx), BATCH):
        b = idx[order[i:i + BATCH]]
        s = torch.from_numpy(seqX[b[:, None] + off[None, :]])
        yield s, torch.from_numpy(stX[b]), torch.from_numpy(y[b]).float()


def predict(model, idx, seqX, stX, y):
    model.eval(); out = []
    with torch.no_grad():
        for s, st, _ in batches(idx, seqX, stX, y, False):
            out.append(torch.sigmoid(model(s, st)).numpy())
    return np.concatenate(out)


def run(tf):
    t0 = time.time()
    df = pd.read_csv(CACHE / f"{tf}.csv.gz", parse_dates=["time"], dtype={"close": "float32", "volume": "float32"})
    df = make_features(df, intraday=(tf != "1d"))
    df = df.sort_values(["symbol", "time"]).reset_index(drop=True)
    # a row can be used if SEQ-1 earlier rows of the same stock exist (so the window never crosses stocks)
    pos = df.groupby("symbol").cumcount().values
    ok = (pos >= SEQ - 1) & df["next_ret"].notna().values & (df["next_ret"].values != 0)
    df["tod"] = df["tod"] / 1440.0; df["dow"] = df["dow"] / 4.0
    seqX = df[SEQ_FEATS].fillna(0).values.astype("float32")
    stX = df[STATIC].fillna(0).values.astype("float32")
    y = df["target"].values.astype("int8")
    times = df["time"]
    cut = times[ok].quantile(0.8)  # same definition as train.py (computed over the usable rows)
    rows = np.where(ok)[0]
    tr_all = rows[(times[rows] <= cut).values]
    te = rows[(times[rows] > cut).values]
    if len(tr_all) > MAX_TRAIN:
        tr_all = np.sort(np.random.RandomState(0).choice(tr_all, MAX_TRAIN, replace=False))
    tr_all = tr_all[np.argsort(times.values[tr_all], kind="stable")]
    vcut = times[tr_all].quantile(0.8)
    tr, va = tr_all[(times[tr_all] <= vcut).values], tr_all[(times[tr_all] > vcut).values]
    # scale with TRAIN statistics only, clip outliers
    mu_s, sd_s = seqX[tr].mean(0), seqX[tr].std(0) + 1e-8
    mu_t, sd_t = stX[tr].mean(0), stX[tr].std(0) + 1e-8
    seqX = np.clip((seqX - mu_s) / sd_s, -5, 5).astype("float32")
    stX = np.clip((stX - mu_t) / sd_t, -5, 5).astype("float32")
    model = LSTMClassifier(len(SEQ_FEATS), len(STATIC), hidden=HIDDEN, layers=LAYERS, kind=KIND)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, best_ep = -1, None, 0, 0
    for ep in range(1, EPOCHS + 1):
        model.train()
        for s, st, yy in batches(tr, seqX, stX, y, True):
            opt.zero_grad(); lossf(model(s, st), yy).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        auc = roc_auc_score(y[va], predict(model, va, seqX, stX, y))
        print(f"{tf} epoch {ep} val_auc {auc:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if auc > best: best, bad, best_ep = auc, 0, ep; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE: break
    model.load_state_dict(best_state)
    yt = y[te].astype(int); p = predict(model, te, seqX, stX, y)
    base = float(max(yt.mean(), 1 - yt.mean()))
    out = dict(timeframe=tf, model=KIND, stocks=int(df.loc[np.concatenate([tr_all, te]), "symbol"].nunique()),
               train_rows=len(tr_all), test_rows=len(te), test_start=str(cut), rounds=best_ep,
               baseline_majority=round(base, 4), logistic_accuracy=None,
               accuracy=round(accuracy_score(yt, p > 0.5), 4), auc=round(roc_auc_score(yt, p), 4))
    for t in THRESHOLDS[1:]:
        n, a = conf_stats(yt, p, t)
        out[f"acc_p{int(t*100)}"] = round(a, 4) if n else None
        out[f"coverage_p{int(t*100)}"] = round(n / len(yt), 4)
        out[f"trades_p{int(t*100)}"] = n
    print(json.dumps(out), flush=True)
    MODELS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS / f"{KIND}_{tf}.pt")
    return out


if __name__ == "__main__":
    f = RESULTS / "metrics.csv"
    m = pd.read_csv(f)
    if "model" not in m.columns: m.insert(1, "model", "gbm")
    args = sys.argv[1:]
    if args and args[0] in ("lstm", "gru"): KIND = args.pop(0)
    for tf in args or ["5m", "15m"]:
        r = run(tf)
        m = m[~((m.timeframe == tf) & (m.model == KIND))]
        m = pd.concat([m, pd.DataFrame([r])], ignore_index=True)
        m.to_csv(f, index=False)
