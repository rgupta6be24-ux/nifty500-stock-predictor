"""Train one model per timeframe and report honest out-of-sample accuracy.

Split is by TIME (train on older data, test on the newest 20%), never random,
so the model is never allowed to peek at the future.
"""
import sys, json
import pandas as pd, numpy as np, joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from common import CACHE, MODELS, RESULTS, TIMEFRAMES
from features import make_features, FEATURES


def train(tf):
    df = pd.read_csv(CACHE / f"{tf}.csv.gz", parse_dates=["time"])
    df = make_features(df)
    df = df.dropna(subset=FEATURES + ["next_ret"])
    df = df[df["next_ret"] != 0]
    cut = df["time"].quantile(0.8)
    tr, te = df[df.time <= cut], df[df.time > cut]
    model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05,
                                           max_depth=4, l2_regularization=1.0, random_state=0)
    model.fit(tr[FEATURES], tr["target"])
    p = model.predict_proba(te[FEATURES])[:, 1]
    acc = accuracy_score(te["target"], p > 0.5)
    auc = roc_auc_score(te["target"], p)
    # strategy view: only act when the model is confident
    conf = te[(p > 0.55) | (p < 0.45)]
    pc = p[(p > 0.55) | (p < 0.45)]
    hit_conf = accuracy_score(conf["target"], pc > 0.5) if len(conf) else float("nan")
    out = dict(timeframe=tf, train_rows=len(tr), test_rows=len(te),
               stocks=int(df.symbol.nunique()),
               test_start=str(cut), accuracy=round(acc, 4), auc=round(auc, 4),
               baseline_always_up=round(float(max(te.target.mean(), 1 - te.target.mean())), 4),
               confident_trades=int(len(conf)), confident_accuracy=round(float(hit_conf), 4))
    print(json.dumps(out))
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / f"model_{tf}.joblib")
    return out


if __name__ == "__main__":
    tfs = sys.argv[1:] or list(TIMEFRAMES)
    res = [train(tf) for tf in tfs]
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(res).to_csv(RESULTS / "metrics.csv", index=False)
