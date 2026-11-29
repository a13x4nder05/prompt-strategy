"""Notice detection: score every newly published non-call notice as a precursor of a call.

Unit: (notice n, CPV group g of n) for PINs, market consultations, awards, modifications/corrigenda and
direct awards. Scored on n's publication day t, so an alert can fire the same day. Label: the buyer
publishes a call in group g within (t, t+D] days; we fit lead-time classes
    0: <=30d  1: 31-90d  2: 91-180d  3: 181-365d  4: none within 365d
so the model gives both P(call within 30/90/180/365 days) and a lead distribution.

Features:
  notice   kind, eForms subtype, weekday, day of month, number of groups, value, framework, renewals, EU funds,
           months from t to the notice's own contract end, title present
  text     out-of-fold char n-gram logistic score of the title (multilingual), eForms-era notices only
  context  the pair's monthly panel row at month(t) (all notices before that month) and the pair model's
           own monthly forecast is NOT used, so the two models stay separate and comparable
  recency  the buyer's other notices in the 30 days before t (any group, by kind)

Splits: train notices published 2018-01..2024-06, validation 2024-07..2024-12 (early stopping), refit
2018-01..2024-12 (365-day labels resolve by 2025-12), test 2025-01..2026-05 (scored on horizons whose
follow-up is complete by 2026-11-27).
"""
import argparse
import json
import os
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
MODELS = ROOT / "third-iteration" / "models"
PANEL = os.environ.get("PANEL", "panel_v2")
M0 = pd.Period("2016-11", "M")
DATA_END = pd.Timestamp("2026-11-27")
BINS = [30, 90, 180, 365]
KINDS = ["pin", "other", "award", "change", "direct"]
SUBTYPES = ["none", "1", "4", "7", "10", "E1", "E2", "29", "30", "33", "38", "E4", "25", "16"]


def build():
    d = pd.read_parquet(DATA / "notices.parquet")
    e = pd.read_parquet(DATA / "events.parquet").drop_duplicates(["nid", "pid"])
    calls = e[e.kind == "call"][["pid", "nid"]].merge(d[["nid", "pub"]], on="nid")[["pid", "pub"]]
    calls = calls.drop_duplicates().sort_values("pub")
    src = d[d.kind.isin(KINDS) & (d.m >= 14)][["nid", "pub", "m", "kind", "subtype", "groups", "value", "framework",
                                                "renewals", "eu_funds", "ends", "title", "buyer", "pubno"]]
    x = src.merge(e[["nid", "pid"]], on="nid")
    # label: first call in pair strictly after the notice's publication day
    c = calls.rename(columns={"pub": "cpub"})
    j = x[["nid", "pid", "pub"]].merge(c, on="pid")
    j = j[j.cpub > j.pub]
    lead = j.groupby(["nid", "pid"]).cpub.min()
    x = x.join(lead, on=["nid", "pid"])
    x["lead_days"] = (x.cpub - x.pub).dt.days
    x["follow_days"] = (DATA_END - x.pub).dt.days
    cls = np.full(len(x), len(BINS), np.int8)
    for i, b in reversed(list(enumerate(BINS))):
        cls = np.where(x.lead_days <= b, i, cls)
    x["cls"] = cls
    # notice features
    sub = x.subtype.fillna("none").astype(str)
    x["subtype_id"] = pd.Categorical(sub.where(sub.isin(SUBTYPES), "other"), categories=SUBTYPES + ["other"]).codes
    x["kind_id"] = pd.Categorical(x.kind, categories=KINDS).codes
    x["weekday"] = x.pub.dt.weekday
    x["day_of_month"] = x.pub.dt.day
    x["n_groups"] = x.groups.str.len()
    x["value_log"] = np.log1p(x.value.clip(lower=0))
    x["framework"] = x.framework.astype(float)
    x["eu_funds"] = x.eu_funds.astype(float)
    x["has_title"] = x.title.notna().astype(float)
    ends = x.ends.apply(lambda l: [pd.Timestamp(s) for s in l] if len(l) else [])
    x["months_to_own_end"] = [(max(l) - p).days / 30.44 if l else np.nan for l, p in zip(ends, x.pub)]
    # buyer's other notices in the previous 30 days, by kind
    bd = d[["buyer", "pub", "kind", "nid"]].sort_values("pub")
    for k in ("call", "pin", "award"):
        s = bd[bd.kind == k].groupby("buyer").pub.apply(lambda v: v.to_numpy()).to_dict()
        x[f"buyer_{k}_prev30d"] = [
            int(np.searchsorted(s.get(b, np.array([], "datetime64[ns]")), p.to_datetime64())
                - np.searchsorted(s.get(b, np.array([], "datetime64[ns]")), (p - pd.Timedelta(days=30)).to_datetime64()))
            for b, p in zip(x.buyer, x.pub)]
    # pair context from the monthly panel (notices before the publication month)
    ctx = []
    for m, g in x.groupby("m"):
        f = DATA / PANEL / f"m={(M0 + int(m)).strftime('%Y-%m')}.parquet"
        if f.exists():
            p = pd.read_parquet(f).drop(columns=["first_k", "follow"])
            ctx.append(g[["nid", "pid"]].merge(p.drop(columns="m"), on="pid", how="left"))
    ctx = pd.concat(ctx, ignore_index=True)
    x = x.merge(ctx, on=["nid", "pid"], how="left")
    x = x.drop(columns=["groups", "ends", "value", "subtype"])
    x.to_parquet(DATA / "precursor.parquet", index=False)
    print("precursor rows", len(x), x.kind.value_counts().to_dict(), flush=True)
    return x


def text_scores(x, train_mask):
    """out-of-fold (train) / fitted (others) logit of P(call within 180d) from the title alone."""
    has = x.title.notna().to_numpy()
    y = (x.lead_days <= 180).to_numpy()
    score = np.full(len(x), np.nan, np.float32)
    tr = np.flatnonzero(train_mask & has)
    if len(tr) < 1000:
        return score
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=200000, sublinear_tf=True)
    T = vec.fit_transform(x.title.fillna("").str.lower())
    groups = x.buyer.to_numpy()[tr]
    print(f"text model: {len(tr)} titled training notices, {T.shape[1]} n-grams", flush=True)
    for i, (a, b) in enumerate(GroupKFold(5).split(tr, groups=groups)):
        lr = LogisticRegression(C=2.0, max_iter=300).fit(T[tr[a]], y[tr[a]])
        score[tr[b]] = lr.decision_function(T[tr[b]])
        print(f"  text fold {i + 1}/5 done", flush=True)
    lr = LogisticRegression(C=2.0, max_iter=300).fit(T[tr], y[tr])
    print("  text model fitted", flush=True)
    rest = np.flatnonzero(~train_mask & has)
    score[rest] = lr.decision_function(T[rest])
    return score


DROP = {"nid", "pid", "pub", "m", "kind", "title", "buyer", "pubno", "cpub", "lead_days", "follow_days", "cls"}
CAT = ["kind_id", "subtype_id", "cpv4_id", "country_id", "cal_month"]
PARAMS = dict(objective="multiclass", num_class=len(BINS) + 1, learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              max_bin=127, verbose=-1, num_threads=20, seed=11)


def run(name="precursor", use_text=True):
    x = pd.read_parquet(DATA / "precursor.parquet")
    t = x.pub
    tr = (t >= "2018-01-01") & (t < "2024-07-01")
    va = (t >= "2024-07-01") & (t < "2025-01-01")
    te = (t >= "2025-01-01") & (t < "2026-06-01")
    if use_text:
        x["title_score"] = text_scores(x, (tr | va).to_numpy())
    cols = [c for c in x.columns if c not in DROP]
    cat = [c for c in CAT if c in cols]
    dtr = lgb.Dataset(x.loc[tr, cols], x.cls[tr], categorical_feature=cat)
    dva = lgb.Dataset(x.loc[va, cols], x.cls[va], categorical_feature=cat, reference=dtr)
    print(f"training detector: {int(tr.sum())} train / {int(va.sum())} valid rows, {len(cols)} features", flush=True)
    b = lgb.train(PARAMS, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)])
    print(f"best iteration {b.best_iteration}; refitting on train+valid", flush=True)
    best = b.best_iteration
    b = lgb.train(PARAMS, lgb.Dataset(x.loc[tr | va, cols], x.cls[tr | va], categorical_feature=cat), best)
    out = MODELS / name
    out.mkdir(parents=True, exist_ok=True)
    b.save_model(str(out / "model.txt"))
    p = b.predict(x.loc[te, cols])
    cum = np.cumsum(p[:, :len(BINS)], 1)
    test = x.loc[te, ["nid", "pid", "pub", "pubno", "kind", "title", "buyer", "lead_days", "follow_days"]].copy()
    sub = x.loc[te, "subtype_id"].to_numpy()
    for i, bnd in enumerate(BINS):
        test[f"p{bnd}"] = cum[:, i]
    test["subtype_id"] = sub
    test.to_parquet(out / "test_predictions.parquet", index=False)
    # live: score the most recent notices (no labels yet) for the dashboard
    lv = t >= "2026-09-01"
    pl = b.predict(x.loc[lv, cols])
    live = x.loc[lv, ["nid", "pid", "pub", "pubno", "kind", "title", "buyer"]].copy()
    live["calls_12m"] = x.loc[lv, [f"call_L{k}" for k in range(1, 13)]].sum(axis=1).to_numpy()
    for i, bnd in enumerate(BINS):
        live[f"p{bnd}"] = np.cumsum(pl[:, :len(BINS)], 1)[:, i]
    for i in range(len(BINS) + 1):
        live[f"c{i}"] = pl[:, i]
    live.to_parquet(out / "live_predictions.parquet", index=False)
    quiet = (x.loc[te, [f"call_L{k}" for k in range(1, 13)]].sum(axis=1) == 0).to_numpy()
    # baselines: (a) the training rate of the notice's kind x subtype, (b) the pair's call frequency
    trn = x[tr | va]
    res = {"best_iteration": best, "rows": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum())},
           "use_text": use_text}
    freq = (x.loc[te, [c for c in x if c.startswith("call_L") and c[6:].isdigit() and int(c[6:]) <= 12]].sum(1)
            + 0.01 * x.loc[te, "call_all"].fillna(0).clip(upper=99)).fillna(0).to_numpy()
    for bnd in BINS:
        ok = (test.follow_days >= bnd).to_numpy()
        y = (test.lead_days <= bnd).to_numpy()[ok]
        rate = (trn.lead_days <= bnd).groupby([trn.kind_id, trn.subtype_id]).mean()
        base = pd.Series(list(zip(x.loc[te, "kind_id"], x.loc[te, "subtype_id"]))).map(rate.to_dict()).fillna(
            (trn.lead_days <= bnd).mean()).to_numpy()[ok]
        sc = test[f"p{bnd}"].to_numpy()[ok]
        r = {"rows": int(ok.sum()), "base_rate": float(y.mean()), "auc": roc_auc_score(y, sc),
             "ap": average_precision_score(y, sc), "auc_type_rate": roc_auc_score(y, base),
             "ap_type_rate": average_precision_score(y, base), "auc_pair_freq": roc_auc_score(y, freq[ok]),
             "ap_pair_freq": average_precision_score(y, freq[ok])}
        q = quiet[ok]
        if len(set(y[q])) == 2:
            r["quiet_rows"], r["quiet_base_rate"] = int(q.sum()), float(y[q].mean())
            r["quiet_auc"], r["quiet_ap"] = roc_auc_score(y[q], sc[q]), average_precision_score(y[q], sc[q])
            r["quiet_auc_type_rate"] = roc_auc_score(y[q], base[q])
            r["quiet_ap_type_rate"] = average_precision_score(y[q], base[q])
        kinds = test.kind.to_numpy()[ok]
        for k in ("pin", "award", "change"):
            mk = kinds == k
            if mk.sum() and len(set(y[mk])) == 2:
                r[f"{k}_auc"] = roc_auc_score(y[mk], sc[mk])
                r[f"{k}_ap"] = average_precision_score(y[mk], sc[mk])
                r[f"{k}_base_rate"] = float(y[mk].mean())
        # precision of the top 100 notices per test month
        tm = test[ok].assign(y=y, s=sc)
        r["precision_top100_per_month"] = float(tm.groupby(tm.pub.dt.to_period("M")).apply(
            lambda g: g.nlargest(100, "s").y.mean()).mean())
        hits = tm.nlargest(100 * tm.pub.dt.to_period("M").nunique(), "s")
        r["median_lead_days_top_hits"] = float(hits[hits.y].lead_days.median())
        res[f"D{bnd}"] = r
    imp = pd.DataFrame({"feature": cols, "gain": b.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp.to_csv(out / "feature_importance.csv", index=False)
    json.dump(res, open(out / "evaluation.json", "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--no-text", action="store_true")
    ap.add_argument("--name", default="precursor")
    a = ap.parse_args()
    if a.build or not (DATA / "precursor.parquet").exists():
        build()
    print(json.dumps(run(a.name, not a.no_text), indent=1))
