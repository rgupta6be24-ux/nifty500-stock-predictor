"""Train one model per timeframe and report honest out-of-sample accuracy.

Split is by TIME: the newest 20% is the untouched test set. Number of boosting
rounds is picked on a validation slice taken from the END of the training part
(never the test set), then the model is refit on all training data.
Compares: always-guess-majority, logistic regression, gradient boosting.
"""
import sys, json
import pandas as pd, numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, roc_auc_score
from common import CACHE, MODELS, RESULTS, TIMEFRAMES
from features import make_features, FEATURES

MAX_TRAIN = 600_000
THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]


def conf_stats(y, p, t):
    m = (p >= t) | (p <= 1 - t) if t > 0.5 else np.ones(len(p), bool)
    n = int(m.sum())
    acc = float(((p[m] > 0.5) == (y[m] == 1)).mean()) if n else float("nan")
    return n, acc


def hgb(it, lr=0.05):
    return HistGradientBoostingClassifier(max_iter=it, learning_rate=lr, max_depth=5,
                                          min_samples_leaf=200, l2_regularization=5.0,
                                          early_stopping=False, random_state=0)


def train(tf):
    df = pd.read_csv(CACHE / f"{tf}.csv.gz", parse_dates=["time"], dtype={"close": "float32", "volume": "float32"})
    df = make_features(df, intraday=(tf != "1d"))
    df = df.dropna(subset=["next_ret"])
    df = df[df["next_ret"] != 0]
    df = df[["time", "symbol", "target"] + FEATURES].copy()
    import gc; gc.collect()
    cut = df["time"].quantile(0.8)
    trall, te = df[df.time <= cut], df[df.time > cut]
    del df
    if len(trall) > MAX_TRAIN:  # keep memory modest; random thinning of the OLD part only
        trall = trall.sample(MAX_TRAIN, random_state=0).sort_values("time")
    vcut = trall["time"].quantile(0.8)
    tr, va = trall[trall.time <= vcut], trall[trall.time > vcut]
    # choose rounds on validation (not test)
    best, bit = -1, 100
    m = hgb(400); m.fit(tr[FEATURES], tr["target"])
    for i, p in enumerate(m.staged_predict_proba(va[FEATURES])):
        if (i + 1) % 25 == 0:
            a = roc_auc_score(va["target"], p[:, 1])
            if a > best: best, bit = a, i + 1
    model = hgb(bit); model.fit(trall[FEATURES], trall["target"])
    y = te["target"].values
    p = model.predict_proba(te[FEATURES])[:, 1]
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
    lr.fit(trall[FEATURES], trall["target"])
    plr = lr.predict_proba(te[FEATURES])[:, 1]
    base = float(max(y.mean(), 1 - y.mean()))
    out = dict(timeframe=tf, model="gbm", stocks=int(pd.concat([trall.symbol, te.symbol]).nunique()), train_rows=len(trall), test_rows=len(te),
               test_start=str(cut), rounds=bit,
               baseline_majority=round(base, 4),
               logistic_accuracy=round(accuracy_score(y, plr > 0.5), 4),
               accuracy=round(accuracy_score(y, p > 0.5), 4), auc=round(roc_auc_score(y, p), 4))
    for t in THRESHOLDS[1:]:
        n, a = conf_stats(y, p, t)
        out[f"acc_p{int(t*100)}"] = round(a, 4) if n else None
        out[f"coverage_p{int(t*100)}"] = round(n / len(y), 4)
        out[f"trades_p{int(t*100)}"] = n
    print(json.dumps(out), flush=True)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"model_{tf}.joblib")
    return out


if __name__ == "__main__":
    tfs = sys.argv[1:] or list(TIMEFRAMES)
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "metrics.csv"
    old = pd.read_csv(f) if f.exists() and "acc_p60" in pd.read_csv(f).columns else None
    if old is not None and "model" not in old.columns: old.insert(1, "model", "gbm")
    rows = {(r.model, r.timeframe): r._asdict() for r in old.itertuples(index=False)} if old is not None else {}
    for tf in tfs:
        rows[("gbm", tf)] = train(tf)
        pd.DataFrame(list(rows.values())).to_csv(f, index=False)
