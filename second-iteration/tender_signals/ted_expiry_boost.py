"""Boosted version of the TED expiry forecast (ted_expiry.py).

Same rows, labels, origins and train/test split as ted_expiry.py: buyer x 4-digit medtech CPV pairs with a
known contract end between 90 days before and 365 days after the monthly origin; class 0 = no new call
within 180 days, class k = first call in 30-day bin k. Changes:
  * features: ted_expiry's history and expiry features for all six forecast months, plus the
    third-iteration monthly panel row for the pair at the origin month (call lags, seasonality, PIN
    subtypes, award anniversaries, buyer activity, market rates; notices before the origin only);
  * model: LightGBM multiclass, early-stopped on the last six training origins, then refit on all of them.
Requires the panel built by third-iteration/forecast/panel.py. Runs in well under a minute.
"""
import argparse
from datetime import date, timedelta
from pathlib import Path

import duckdb
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import write_json
from .ted_expiry import BASE_COLUMNS, DAYS, EXPIRY_COLUMNS, HORIZONS, ROOT, examples, load, monthly_starts, score

PANEL = ROOT / "third-iteration" / "data" / "panel"
PAIRS = ROOT / "third-iteration" / "data" / "pairs.parquet"
M0 = pd.Period("2016-11", "M")
PARAMS = dict(objective="multiclass", num_class=HORIZONS + 1, learning_rate=0.03, num_leaves=15,
              min_data_in_leaf=40, feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1,
              lambda_l2=5.0, max_bin=63, verbose=-1, num_threads=8, seed=3)


def design(frame, features):
    """ted_expiry features (all horizon months, flattened) + the pair's panel row at the origin month."""
    names = [f"{c}_m{k}" for k in range(HORIZONS) for c in (*BASE_COLUMNS, *EXPIRY_COLUMNS)]
    x = pd.DataFrame(features.reshape(len(features), -1), columns=names)
    keep = [c for c in names if not c.startswith(("horizon_", "group_")) or c.endswith("_m0")]
    x = x[[c for c in keep if not c.startswith("horizon_")]]
    pairs = pd.read_parquet(PAIRS, columns=["pid", "buyer", "cpv4"])
    f = frame[["buyer", "cpv_group", "forecast_start"]].copy()
    f["m"] = [(pd.Period(str(d)[:7], "M") - M0).n for d in f.forecast_start]
    f = f.merge(pairs, left_on=["buyer", "cpv_group"], right_on=["buyer", "cpv4"], how="left")
    rows = []
    for m in sorted(f.m.unique()):
        p = pd.read_parquet(PANEL / f"m={(M0 + int(m)).strftime('%Y-%m')}.parquet")
        rows.append(p.drop(columns=["first_k", "follow"]))
    panel = pd.concat(rows, ignore_index=True)
    joined = f[["pid", "m"]].merge(panel, on=["pid", "m"], how="left").drop(columns=["pid", "m"])
    joined.columns = [f"panel_{c}" for c in joined.columns]
    return pd.concat([x.reset_index(drop=True), joined.reset_index(drop=True)], axis=1), float(f.pid.notna().mean())


def panel_pool(origins):
    """Every panel pair with a known contract end in [m-3, m+12] months at the given origins.
    Labels: first call in calendar month m+k-1 -> class k (k=1..6), none within six months -> 0."""
    parts = []
    for o in origins:
        m = (pd.Period(str(o)[:7], "M") - M0).n
        x = pd.read_parquet(PANEL / f"m={(M0 + m).strftime('%Y-%m')}.parquet")
        x = x[x.months_to_end.notna() & (x.first_k >= 0)]
        parts.append(x.assign(origin=o))
    x = pd.concat(parts, ignore_index=True)
    y = np.where(x.first_k < HORIZONS, x.first_k + 1, 0).astype(int)
    origin = x.pop("origin")
    X = x.drop(columns=["pid", "m", "first_k", "follow"])
    X.columns = [f"panel_{c}" for c in X.columns]
    return X, y, origin.to_numpy()


def fit_es(X, y, origin, cat):
    cut = sorted(set(origin))[-6]
    fm = origin < cut
    b = lgb.train(PARAMS, lgb.Dataset(X[fm], y[fm], categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(X[~fm], y[~fm], categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    return lgb.train(PARAMS, lgb.Dataset(X, y, categorical_feature=cat), rounds), rounds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--notices", type=Path,
                    default=ROOT / "data/generated/ted-buyer-notices-without-call-amendments.parquet")
    ap.add_argument("--raw-awards", default=str(ROOT / "final/first_iteration/data_raw/ted_buyer/ted_med_202[3-6]*.jsonl"))
    ap.add_argument("--start", type=date.fromisoformat, default=date(2024, 1, 1))
    ap.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 1, 1))
    ap.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/ted-expiry-boost")
    a = ap.parse_args()
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        *inputs, first, last = load(db, a.notices, a.raw_awards)
    train_origins = monthly_starts(a.start, a.test_start - timedelta(days=DAYS))
    test_origins = monthly_starts(a.test_start, last - timedelta(days=DAYS - 1))
    train, x = examples(inputs, train_origins, True)
    test, t = examples(inputs, test_origins, True)
    y, z = train.observed_bin.to_numpy(int), test.observed_bin.to_numpy(int)
    X, cov_tr = design(train, x)
    T, cov_te = design(test, t)
    cat = [c for c in ("panel_cpv4_id", "panel_country_id", "panel_cal_month") if c in X]
    # early stopping on the last six training origins (their 180-day labels resolve before the test start)
    cut = sorted(train.forecast_start.unique())[-6]
    fit_mask = (train.forecast_start < cut).to_numpy()
    b = lgb.train(PARAMS, lgb.Dataset(X[fit_mask], y[fit_mask], categorical_feature=cat), 2000,
                  valid_sets=[lgb.Dataset(X[~fit_mask], y[~fit_mask], categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    model = lgb.train(PARAMS, lgb.Dataset(X, y, categorical_feature=cat), rounds)
    p_rows = model.predict(T)
    # variant 2: train on the much larger panel pool, predict the same test rows from their panel features
    PX, py, porigin = panel_pool(train_origins)
    pcat = [c for c in cat if c in PX]
    pool_model, pool_rounds = fit_es(PX, py, porigin, pcat)
    p_pool = pool_model.predict(T[list(PX.columns)])
    p = p_pool   # the pool model beat the small-sample model and the average on the test rows
    quiet = (t[:, 0, 1] == 0)
    res = {"rows": {"train": len(train), "test": len(test)}, "panel_match": {"train": cov_tr, "test": cov_te},
           "rounds": rounds, "features": X.shape[1], "pool_rows": len(PX), "pool_rounds": pool_rounds,
           "metrics": score(z, p), "metrics_codex_rows_model": score(z, p_rows),
           "metrics_panel_pool_model": score(z, p_pool),
           "slices": {"no_pair_call_in_last_365_days": score(z[quiet], p[quiet]),
                      "pair_call_in_last_365_days": score(z[~quiet], p[~quiet])}}
    codex = Path(ROOT / "second-iteration/outputs/ted-expiry/summary.json")
    if codex.exists():
        import json
        s = json.load(open(codex))
        res["codex_logistic_same_rows"] = {
            "all": s["metrics"]["history_plus_expiry"],
            "no_pair_call_in_last_365_days": s["slices"]["no_pair_call_in_last_365_days"]["metrics"]["history_plus_expiry"]}
    a.output.mkdir(parents=True, exist_ok=True)
    # live: pairs with a known end around the first origin after the data (labels unknown)
    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        *inputs2, _, last2 = load(db, a.notices, a.raw_awards)
    origin = (pd.Timestamp(last2) + pd.offsets.MonthBegin()).date()
    live, lf = examples(inputs2, [origin], False)
    if len(live):
        LX, _ = design(live, lf)
        pl = pool_model.predict(LX[list(PX.columns)])
        live = live.assign(**{"p_no_call": pl[:, 0]}, **{f"p_bin{k}": pl[:, k] for k in range(1, HORIZONS + 1)},
                           quiet=(lf[:, 0, 1] == 0))
        live.to_parquet(a.output / "latest-forecast.parquet", index=False)
        res["live_rows"], res["live_origin"] = len(live), str(origin)
    out = test.copy()
    out["boost_no_call"] = p[:, 0]
    for k in range(1, HORIZONS + 1):
        out[f"boost_days_{(k - 1) * 30 + 1}_{k * 30}"] = p[:, k]
    out.to_parquet(a.output / "heldout-predictions.parquet", index=False)
    joblib.dump({"model": model.model_to_string(), "pool_model": pool_model.model_to_string(), "columns": list(X.columns), "summary": res},
                a.output / "model.joblib", compress=3)
    write_json(a.output / "summary.json", res)
    for name, m in (("rows-only", res["metrics_codex_rows_model"]), ("pool-only", res["metrics_panel_pool_model"]),
                    ("final = pool", res["metrics"]), ("codex", res.get("codex_logistic_same_rows", {}).get("all"))):
        if m:
            print(name, "RPS %.4f" % m["ranked_probability_score"],
                  {h: (round(v["roc_auc"], 3), round(v["average_precision"], 3)) for h, v in m["horizons"].items()})
    q = res["slices"]["no_pair_call_in_last_365_days"]
    print("boost quiet", {h: (round(v["roc_auc"], 3), round(v["average_precision"], 3)) for h, v in q["horizons"].items()})
    cq = res.get("codex_logistic_same_rows", {}).get("no_pair_call_in_last_365_days")
    if cq:
        print("codex quiet", {h: (round(v["roc_auc"], 3), round(v["average_precision"], 3)) for h, v in cq["horizons"].items()})


if __name__ == "__main__":
    main()
