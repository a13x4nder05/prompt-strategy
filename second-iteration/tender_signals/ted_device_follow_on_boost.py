"""Boosted version of the TED device follow-on forecast (ted_device_follow_on.py).

Same cached TED extract, candidate rows, labels and chronological split as ted_device_follow_on.py
(award date + horizon < test start for training; award date >= test start for the test). Changes:
  * features: Codex's base + device features, plus longer buyer history in the follow-on category from the
    same extract (counts over 180/365/730 days, uncapped recency, distinct call months, the same window one
    and two years earlier, median gap between calls, prior awards in the category = renewal timing), the
    buyer's overall activity and breadth, and country;
  * model: LightGBM binary, early-stopped on the last 90 days of training awards, then refit.
Use --horizon-days to test longer follow-on windows (e.g. 180). Runs in seconds from the cache.
"""
import argparse
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import call_events, write_json
from .device_follow_on import DEVICE, FOLLOW_ON, RELATIONS, ROOT, all_codes, construct_examples, groups
from .ted_device_follow_on import adapt, month_ranges

TARGETS = list(FOLLOW_ON)
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, max_bin=63, verbose=-1, num_threads=8, seed=5)


def history_index(notices):
    events = call_events(notices, Counter())
    calls, buyer_calls, awards = defaultdict(list), defaultdict(list), defaultdict(list)
    buyer_targets = defaultdict(list)
    for i in events:
        n = notices[i]
        buyer_calls[n.buyer].append(n.date)
        for g in groups(all_codes(n), FOLLOW_ON):
            calls[n.buyer, g].append(n.date)
            buyer_targets[n.buyer].append((n.date, g))
    for n in notices:
        if n.kind == "award":
            for g in groups(all_codes(n), FOLLOW_ON):
                awards[n.buyer, g].append(n.date)
    for d in (calls, buyer_calls, awards):
        for k in d:
            d[k].sort()
    return calls, buyer_calls, awards, buyer_targets


def count(v, lo, hi):
    """number of dates in [lo, hi)"""
    return bisect_left(v, hi) - bisect_left(v, lo)


def extra_features(row, notices, idx, horizon, countries):
    calls, buyer_calls, awards, buyer_targets = idx
    a = notices[row["award_idx"]]
    t, b, g = a.date, a.buyer, row["target"]
    c = calls.get((b, g), [])
    past = c[:bisect_right(c, t)]
    gaps = np.diff(sorted(set(past)))
    gaps = gaps[gaps > 30]
    aw = awards.get((b, g), [])
    paw = aw[:bisect_left(aw, t)]
    bc = buyer_calls.get(b, [])
    since = t - past[-1] if past else 2000
    med = float(np.median(gaps)) if len(gaps) else np.nan
    return [
        count(c, t - 180, t + 1), count(c, t - 365, t + 1), count(c, t - 730, t + 1),
        since, len({d // 30 for d in past if d > t - 730}),
        count(c, t - 365, t - 365 + horizon + 1), count(c, t - 730, t - 730 + horizon + 1),
        med, since / med if med == med and med > 0 else np.nan,
        (med - since) if med == med else np.nan,
        count(aw, t - 365, t), count(aw, t - 730, t), t - paw[-1] if paw else 2000,
        count(bc, t - 365, t + 1), len({x for d, x in buyer_targets.get(b, []) if t - 365 < d <= t}),
        countries.setdefault(a.country, len(countries)), date.fromordinal(t).month,
        TARGETS.index(g), sum(1 << i for i, f in enumerate(DEVICE) if f in row["families"]),
    ]


EXTRA = ["tc_180d", "tc_365d", "tc_730d", "days_since_tc", "tc_months_730d", "tc_same_window_1y",
         "tc_same_window_2y", "tc_median_gap", "tc_dueness", "tc_due_in", "ta_365d", "ta_730d",
         "days_since_target_award", "buyer_calls_365d", "buyer_targets_365d", "country_id", "month",
         "target_id", "family_mask"]


def metrics(y, p, budget=20):
    order = np.argsort(-p, kind="stable")[:budget]
    return {"roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)), f"top_{budget}_hits": int(y[order].sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coverage-start", type=date.fromisoformat, default=date(2024, 1, 1))
    ap.add_argument("--coverage-end", type=date.fromisoformat, default=date(2026, 11, 26))
    ap.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 1, 1))
    ap.add_argument("--horizon-days", type=int, default=60)
    ap.add_argument("--min-monthly-calls", type=int, default=2)
    ap.add_argument("--cache", type=Path, default=ROOT / "second-iteration/outputs/device-follow-on-ted/ted-cache")
    ap.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/device-follow-on-ted-boost")
    a = ap.parse_args()
    spans = list(month_ranges(a.coverage_start, a.coverage_end + timedelta(days=1)))
    paths = [a.cache / f"v1-{s}_{e}.jsonl.gz" for s, e in spans]
    if missing := [p.name for p in paths if not p.is_file()]:
        ap.error(f"{len(missing)} cached months missing; run ted_device_follow_on --fetch first.")
    notices, awarded, _ = adapt(paths)
    rows, _ = construct_examples(notices, awarded, a.coverage_start.toordinal(), a.coverage_end.toordinal(),
                                 a.horizon_days, a.min_monthly_calls)
    ts = a.test_start.toordinal()
    train = [r for r in rows if notices[r["award_idx"]].date + a.horizon_days < ts]
    test = [r for r in rows if notices[r["award_idx"]].date >= ts]
    idx, countries = history_index(notices), {}

    def design(rs):
        return np.array([list(r["full"]) + extra_features(r, notices, idx, a.horizon_days, countries) for r in rs],
                        dtype=np.float32)
    X, T = design(train), design(test)
    y = np.array([r["label"] for r in train])
    z = np.array([r["label"] for r in test])
    n_full = len(train[0]["full"])
    names = [f"codex_{i}" for i in range(n_full)] + EXTRA
    cat = [names.index(c) for c in ("country_id", "target_id", "family_mask")]
    dates = np.array([notices[r["award_idx"]].date for r in train])
    fm = dates < dates.max() - 90
    b = lgb.train(PARAMS, lgb.Dataset(X[fm], y[fm], categorical_feature=cat), 3000,
                  valid_sets=[lgb.Dataset(X[~fm], y[~fm], categorical_feature=cat)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    rounds = max(b.best_iteration, 50)
    model = lgb.train(PARAMS, lgb.Dataset(X, y, categorical_feature=cat), rounds)
    p = model.predict(T)
    # Codex's logistic models refit on the same rows, for a like-for-like comparison at this horizon
    codex = {}
    for name, col in (("codex_buyer_history", "base"), ("codex_history_plus_device", "full")):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
        lr.fit([r[col] for r in train], y)
        codex[name] = lr.predict_proba([r[col] for r in test])[:, 1]
    specific = np.array([r["target"] != "medical_equipment_service" for r in test])
    paired = specific & np.array([any(r["target"] in RELATIONS[f] for f in r["families"]) for r in test])
    res = {"horizon_days": a.horizon_days, "rows": {"train": len(train), "test": len(test)},
           "test_prevalence": float(z.mean()), "rounds": rounds, "models": {}}
    for name, q in {"boost": p, **codex}.items():
        res["models"][name] = {"all": metrics(z, q)}
        for sl, m in (("specific_categories", specific), ("paired_with_device_family", paired)):
            if len(set(z[m])) == 2:
                res["models"][name][sl] = metrics(z[m], q[m])
    imp = sorted(zip(names, model.feature_importance("gain")), key=lambda x: -x[1])[:12]
    res["top_features"] = [(n, round(float(v), 1)) for n, v in imp]
    a.output.mkdir(parents=True, exist_ok=True)
    write_json(a.output / f"summary-h{a.horizon_days}.json", res)
    with open(a.output / f"heldout-predictions-h{a.horizon_days}.jsonl", "w") as f:
        for r, q in zip(test, p):
            n = notices[r["award_idx"]]
            f.write(json.dumps({"award": n.ref, "buyer": n.buyer_name, "published": date.fromordinal(n.date).isoformat(),
                                "families": r["families"], "candidate": r["target"], "label": r["label"],
                                "p_boost": float(q)}, ensure_ascii=False) + "\n")
    # live: recent awards whose follow-on window is still open (labels unknown; calls seen so far reported)
    end_live = a.coverage_end.toordinal()
    live_rows, _ = construct_examples(notices, awarded, a.coverage_start.toordinal(), end_live + 400,
                                      a.horizon_days, 0)
    live_rows = [r for r in live_rows if notices[r["award_idx"]].date + a.horizon_days > end_live
                 and notices[r["award_idx"]].date <= end_live]
    if live_rows:
        L = design(live_rows)
        pl = model.predict(L)
        with open(a.output / f"live-predictions-h{a.horizon_days}.jsonl", "w") as f:
            for r, q in zip(live_rows, pl):
                n = notices[r["award_idx"]]
                seen = [notices[j] for j in r["matches"] if notices[j].date <= end_live]
                f.write(json.dumps({"award": n.ref.split(":")[-1], "buyer": n.buyer_name, "country": n.country,
                                    "published": date.fromordinal(n.date).isoformat(), "title": n.title,
                                    "url": n.url, "families": r["families"], "candidate": r["target"],
                                    "window_end": date.fromordinal(n.date + a.horizon_days).isoformat(),
                                    "p": float(q), "calls_seen": [{"ref": c.ref.split(":")[-1], "date":
                                    date.fromordinal(c.date).isoformat(), "title": c.title, "url": c.url} for c in seen]},
                                   ensure_ascii=False) + "\n")
        res["live_rows"] = len(live_rows)
        write_json(a.output / f"summary-h{a.horizon_days}.json", res)
    for name, m in res["models"].items():
        print(f"h={a.horizon_days} {name:28s}", {k: (round(v["roc_auc"], 3), round(v["average_precision"], 3))
                                                for k, v in m.items()})
    print("prevalence", round(res["test_prevalence"], 3), "rows", res["rows"], "top features", [n for n, _ in imp[:6]])


if __name__ == "__main__":
    main()
