"""Train and backtest the monthly call-timing model.

One LightGBM multiclass model predicts the month of the pair's first call within the next 12 months:
class k = first call in month m+k (k = 0..11), class 12 = no call within 12 months. From the 13 probabilities
we read P(call within H months) = sum_{k<H} p_k for any H, and a distribution over publication months.

Splits (declared before fitting; every training label resolves before the first test cutoff):
  fi    train cutoffs 2018-01..2023-06, validation 2023-07..2024-01 (early stopping), refit on 2018-01..2024-01,
        test cutoffs 2025-01..2025-10. Same windows as first_iteration's "main" split, so its y12 numbers are
        a direct comparison.
  late  train ..2024-05, validation 2024-06..2024-11, refit ..2024-11 (labels resolve by 2025-11),
        test cutoffs 2025-12..2026-10, each horizon scored only where its follow-up is complete.
"""
import argparse
import os
import json
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
MODELS = ROOT / "third-iteration" / "models"
PANEL = os.environ.get("PANEL", "panel")
NONE = 12
SPLITS = {
    "fi": dict(train=("2018-01", "2023-06"), valid=("2023-07", "2024-01"), test=("2025-01", "2025-10")),
    "late": dict(train=("2018-01", "2024-05"), valid=("2024-06", "2024-11"), test=("2025-12", "2026-10")),
}
CATEGORICAL = ["cpv4_id", "country_id", "cal_month"]
HORIZONS = (1, 3, 6, 12)


def months(a, b):
    return [p.strftime("%Y-%m") for p in pd.period_range(a, b, freq="M")]


def load(rng, neg_rate=None, seed=0, labelled=True, drop=()):
    parts = []
    r = np.random.default_rng(seed)
    for mo in months(*rng):
        f = DATA / PANEL / f"m={mo}.parquet"
        if not f.exists():
            continue
        x = pd.read_parquet(f)
        if labelled:
            x = x[x.first_k >= 0]
        if neg_rate is not None:
            keep = (x.first_k != NONE) | (r.random(len(x)) < neg_rate)
            x = x[keep]
        x = x.drop(columns=[c for c in drop if c in x])
        parts.append(x)
    x = pd.concat(parts, ignore_index=True)
    x["w"] = np.where((x.first_k == NONE) & (neg_rate is not None), 1 / (neg_rate or 1), 1.0).astype(np.float32)
    return x


def feature_columns(x):
    return [c for c in x.columns if c not in ("pid", "m", "first_k", "follow", "w")]


PARAMS = dict(objective="multiclass", num_class=13, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, max_bin=127,
              verbose=-1, num_threads=20, seed=7)


def fit(train, valid=None, rounds=2000, params=None):
    cols = feature_columns(train)
    p = {**PARAMS, **(params or {})}
    dtr = lgb.Dataset(train[cols], train.first_k, weight=train.w, categorical_feature=CATEGORICAL, free_raw_data=True)
    if valid is None:
        return lgb.train(p, dtr, num_boost_round=rounds), cols
    dva = lgb.Dataset(valid[cols], valid.first_k, weight=valid.w, categorical_feature=CATEGORICAL, reference=dtr)
    b = lgb.train(p, dtr, num_boost_round=rounds, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)])
    return b, cols


def cumulative(prob):
    """P(call within H months) for each horizon."""
    c = np.cumsum(prob[:, :12], axis=1)
    return {h: c[:, h - 1] for h in HORIZONS}


def run(split, neg_rate, out, params=None, drop=()):
    s = SPLITS[split]
    tr = load(s["train"], neg_rate, seed=1, drop=drop)
    va = load(s["valid"], None, drop=drop)
    print(split, "train rows", len(tr), "valid rows", len(va), flush=True)
    b, cols = fit(tr, va, params=params)
    best = b.best_iteration
    print("best iteration", best, flush=True)
    del tr, va
    full = load((s["train"][0], s["valid"][1]), neg_rate, seed=2, drop=drop)
    b, cols = fit(full, rounds=best, params=params)
    del full
    te = load(s["test"], None, labelled=False, drop=drop)
    te_p = b.predict(te[cols], num_threads=20)
    out.mkdir(parents=True, exist_ok=True)
    b.save_model(str(out / "model.txt"))
    pred = te[["pid", "m", "first_k", "follow"]].copy()
    for k in range(13):
        pred[f"p{k}"] = te_p[:, k].astype(np.float32)
    # baseline-relevant features for slices
    for c in ("call_L1", "since_call", "call_all"):
        pred[c] = te[c].to_numpy()
    pred["calls_12m"] = te[[c for c in te if c.startswith("call_L") and c[6:].isdigit() and int(c[6:]) <= 12]].sum(1)
    pred.to_parquet(out / "test_predictions.parquet", index=False)
    imp = pd.DataFrame({"feature": cols, "gain": b.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp.to_csv(out / "feature_importance.csv", index=False)
    json.dump({"split": split, "best_iteration": best, "neg_rate": neg_rate, "params": {**PARAMS, **(params or {})},
               "dropped": list(drop)}, open(out / "fit.json", "w"), indent=1)
    return pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="fi", choices=SPLITS)
    ap.add_argument("--neg-rate", type=float, default=0.3)
    ap.add_argument("--name", default=None)
    ap.add_argument("--drop-prefix", nargs="*", default=[], help="ablation: drop features with these prefixes")
    a = ap.parse_args()
    drop = ()
    if a.drop_prefix:
        cols = pd.read_parquet(next((DATA / PANEL).glob("m=2020-01.parquet"))).columns
        drop = tuple(c for c in cols if any(c.startswith(p) for p in a.drop_prefix))
    run(a.split, a.neg_rate, MODELS / (a.name or a.split), drop=drop)
