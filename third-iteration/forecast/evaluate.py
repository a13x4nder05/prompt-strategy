"""Backtest metrics for a trained call-timing model (reads models/<name>/test_predictions.parquet).

For each horizon H (months): rows whose follow-up covers H months, label = a call in months m..m+H-1.
Reports AUC, average precision, Brier, precision/recall in the top K per cutoff, on all rows and on quiet
pairs (no call in the 12 months before the cutoff). Baseline: rank by calls in the last 12 months, then all
calls (first iteration's frequency baseline). Timing: for pairs with a call within 12 months, how well the
predicted month distribution places the actual first call month.
"""
import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[2]
MODELS = ROOT / "third-iteration" / "models"
DATA = ROOT / "third-iteration" / "data"
M0 = pd.Period("2016-11", "M")


def topk(df, score, y, k):
    prec, rec = [], []
    for _, g in df.groupby("m"):
        top = g.nlargest(k, score)
        prec.append(top[y].mean())
        rec.append(top[y].sum() / max(g[y].sum(), 1))
    return float(np.mean(prec)), float(np.mean(rec))


def block(df, score, y, k):
    if df[y].nunique() < 2:
        return None
    p_at, r_at = topk(df, score, y, k)
    out = {"rows": len(df), "base_rate": float(df[y].mean()), "auc": float(roc_auc_score(df[y], df[score])),
           "ap": float(average_precision_score(df[y], df[score])), f"precision_at_{k}": p_at, f"recall_at_{k}": r_at}
    if df[score].between(0, 1).all():
        out["brier"] = float(brier_score_loss(df[y], df[score]))
    return out


def horizon_metrics(pred, horizons=(1, 3, 6, 12), k=None):
    res = {}
    cum = np.cumsum(pred[[f"p{i}" for i in range(12)]].to_numpy(), axis=1)
    pred = pred.copy()
    pred["freq"] = pred.calls_12m + 0.01 * pred.call_all.clip(upper=99)
    for h in horizons:
        d = pred[pred.follow >= h].copy()
        if d.empty:
            continue
        d["y"] = ((d.first_k >= 0) & (d.first_k < h)).astype(int)
        d["p"] = cum[pred.follow.to_numpy() >= h, h - 1]
        kk = k or (1000 if h >= 6 else 300)
        quiet = d[d.calls_12m == 0]
        res[f"H{h}"] = {"cutoffs": int(d.m.nunique()),
                        "model": block(d, "p", "y", kk), "freq_baseline": block(d, "freq", "y", kk),
                        "quiet_model": block(quiet, "p", "y", kk // 2),
                        "quiet_freq_baseline": block(quiet, "freq", "y", kk // 2),
                        "quiet_share": float(len(quiet) / len(d))}
    return res


def timing(pred):
    d = pred[(pred.follow >= 12) & (pred.first_k >= 0) & (pred.first_k < 12)]
    if d.empty:
        return None
    p = d[[f"p{i}" for i in range(12)]].to_numpy()
    q = p / p.sum(1, keepdims=True)
    k = d.first_k.to_numpy()
    nll = -np.log(np.clip(q[np.arange(len(k)), k], 1e-9, 1))
    top3 = np.argsort(-q, 1)[:, :3]
    exp_month = (q * np.arange(12)).sum(1)
    cdf = np.cumsum(q, 1)
    med = (cdf >= 0.5).argmax(1)
    # discrete ranked probability score against the one-hot actual month
    actual_cdf = (np.arange(12)[None, :] >= k[:, None]).astype(float)
    rps = ((cdf - actual_cdf) ** 2).sum(1) / 11
    uni = np.full(12, 1 / 12)
    rps_uniform = ((np.cumsum(uni)[None, :] - actual_cdf) ** 2).sum(1) / 11
    # an empirical baseline: the training-free "first month" prior = average q over all rows is not leak-free,
    # so compare with uniform and with "same month as last year's call" where that exists.
    return {"positives": int(len(d)), "nll_bits": float(nll.mean() / np.log(2)),
            "nll_bits_uniform": float(np.log2(12)), "top1_month_hit": float((q.argmax(1) == k).mean()),
            "top3_month_hit": float((top3 == k[:, None]).any(1).mean()), "top3_uniform": 0.25,
            "within_1_month_of_median": float((np.abs(med - k) <= 1).mean()),
            "mae_months_expected": float(np.abs(exp_month - k).mean()),
            "rps": float(rps.mean()), "rps_uniform": float(rps_uniform.mean())}


def first_iteration_rows(pred):
    """Score first_iteration's own test rows (pairs x 2025 quarterly cutoffs, label y12) for a like-for-like check."""
    fi = pd.read_parquet(ROOT / "final" / "first_iteration" / "data" / "panel_buyer_cpv_quarter.parquet",
                         columns=["pair", "cutoff", "y12", "A_calls_1y"])
    fi = fi[(fi.cutoff >= "2025-01-01") & (fi.cutoff <= "2025-10-01")]
    pairs = pd.read_parquet(DATA / "pairs.parquet")
    pairs["pair"] = pairs.buyer + "#" + pairs.cpv4
    fi = fi.merge(pairs[["pair", "pid"]], on="pair", how="left")
    fi["m"] = ((fi.cutoff.dt.year - M0.year) * 12 + fi.cutoff.dt.month - M0.month).astype("int16")
    p = pred.assign(p12=pred[[f"p{i}" for i in range(12)]].sum(1))
    j = fi.merge(p[["pid", "m", "p12"]], on=["pid", "m"], how="left")
    cov = float(j.p12.notna().mean())
    j["p12"] = j.p12.fillna(0)
    j["quiet"] = j.A_calls_1y == 0
    out = {"rows": len(j), "matched_share": cov, "all": block(j, "p12", "y12", 1000),
           "quiet": block(j[j.quiet], "p12", "y12", 1000)}
    fi_res = json.load(open(ROOT / "final" / "first_iteration" / "results" / "buyer_level" / "model_summary.json"))["main"]["y12"]["A"]
    out["first_iteration_A"] = {k: fi_res[k] for k in ("auc", "avg_precision", "precision_at_k", "quiet_auc",
                                                       "quiet_avg_precision", "quiet_precision_at_k")}
    return out


def main(name):
    d = MODELS / name
    pred = pd.read_parquet(d / "test_predictions.parquet")
    res = {"horizons": horizon_metrics(pred), "timing": timing(pred)}
    if name.startswith("fi"):
        res["vs_first_iteration"] = first_iteration_rows(pred)
    json.dump(res, open(d / "evaluation.json", "w"), indent=1)
    return res


def show(res):
    for h, r in res["horizons"].items():
        for arm in ("model", "freq_baseline", "quiet_model", "quiet_freq_baseline"):
            v = r.get(arm)
            if v:
                print(f"{h:4s} {arm:20s} " + " ".join(f"{k}={v[k]:.4f}" if isinstance(v[k], float) else f"{k}={v[k]}"
                                                 for k in v))
    print("timing", json.dumps(res["timing"], indent=None))
    if "vs_first_iteration" in res:
        print("vs first iteration", json.dumps(res["vs_first_iteration"], indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    show(main(ap.parse_args().name))
