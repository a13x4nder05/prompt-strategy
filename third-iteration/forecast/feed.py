"""Alert feed and notice-detection backtest.

backtest: replay the test cutoffs of a trained model. At each cutoff take the top `budget` alerts by
P(call within H months), separately for all pairs and for quiet pairs (no call in the previous 12 months:
the early warnings a supplier would not get from watching frequent buyers). Each alert cites its evidence
notices (evidence.py). We then check whether the pair published a call in the window, and measure
  alert lead     = call publication - cutoff date
  evidence lead  = call publication - publication of the cited evidence notice
Hits are written as dated case cards with TED links for the evidence and the later call.

live: score the cutoff after the last data month and write the feed of current alerts with evidence.
"""
import argparse
import os
import json
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

from evidence import M0, TED_URL, Notices, explain

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
MODELS = ROOT / "third-iteration" / "models"
PANEL = os.environ.get("PANEL", "panel")


def panel_rows(m, pids):
    x = pd.read_parquet(DATA / PANEL / f"m={(M0 + int(m)).strftime('%Y-%m')}.parquet")
    return x[x.pid.isin(set(pids))].set_index("pid").loc[list(pids)].reset_index()


def pick(pred, horizon, budget, quiet):
    cum = pred[[f"p{i}" for i in range(horizon)]].sum(1)
    d = pred.assign(score=cum)
    if quiet:
        d = d[d.calls_12m == 0]
    return d.sort_values("score", ascending=False).groupby("m").head(budget)


def later_calls(notices, pid, m, horizon):
    ids = notices.by_pid.get(int(pid), np.array([], int))
    x = notices.n.loc[ids]
    return x[(x.kind == "call") & (x.m >= m) & (x.m < m + horizon)].sort_values("pub")


def backtest(name, horizon=3, budget=25, quiet=True):
    out = MODELS / name
    booster = lgb.Booster(model_file=str(out / "model.txt"))
    cols = booster.feature_name()
    pred = pd.read_parquet(out / "test_predictions.parquet")
    pred = pred[pred.follow >= horizon]
    pairs = pd.read_parquet(DATA / "pairs.parquet").set_index("pid")
    notices = Notices()
    alerts = pick(pred, horizon, budget, quiet)
    cards, rows = [], []
    for m, g in alerts.groupby("m"):
        panel = panel_rows(m, g.pid.tolist())
        why = explain(booster, cols, panel, horizon=horizon, notices=notices)
        cutoff = (M0 + int(m)).to_timestamp()
        for (pid, score, fk), w in zip(g[["pid", "score", "first_k"]].itertuples(index=False), why):
            hit = 0 <= fk < horizon
            fam = w["families"][0][0] if w["families"] else "none"
            rec = {"m": int(m), "pid": int(pid), "score": float(score), "hit": bool(hit), "top_family": fam,
                   "has_evidence_notice": bool(w["evidence"])}
            if hit:
                calls = later_calls(notices, pid, m, horizon)
                first = calls.iloc[0]
                rec["alert_lead_days"] = int((first.pub - cutoff).days)
                if w["evidence"]:
                    ev = pd.Timestamp(w["evidence"][0]["published"])
                    rec["evidence_lead_days"] = int((first.pub - ev).days)
                    cards.append({"cutoff": str(cutoff.date()), "buyer": pairs.loc[pid, "buyer"],
                                  "cpv4": pairs.loc[pid, "cpv4"], "p_call_within_h": round(float(score), 3),
                                  "horizon_months": horizon, "why": w["families"], "evidence": w["evidence"],
                                  "call": {"pubno": first.pubno, "published": str(first.pub.date()),
                                           "title": first.title, "url": TED_URL.format(first.pubno)},
                                  "alert_lead_days": rec["alert_lead_days"],
                                  "evidence_lead_days": rec["evidence_lead_days"]})
            rows.append(rec)
    r = pd.DataFrame(rows)
    base = pred[pred.calls_12m == 0] if quiet else pred
    base_rate = float(((base.first_k >= 0) & (base.first_k < horizon)).mean())
    summary = {"horizon_months": horizon, "budget_per_cutoff": budget, "quiet_only": quiet,
               "cutoffs": int(r.m.nunique()), "alerts": len(r), "hits": int(r.hit.sum()),
               "precision": float(r.hit.mean()), "base_rate_in_pool": base_rate,
               "lift": float(r.hit.mean() / base_rate) if base_rate else None,
               "alerts_with_cited_notice": float(r.has_evidence_notice.mean()),
               "median_alert_lead_days": float(r.alert_lead_days.median()) if "alert_lead_days" in r else None,
               "median_evidence_lead_days": float(r.evidence_lead_days.median()) if "evidence_lead_days" in r else None,
               "by_top_family": r.groupby("top_family").agg(alerts=("hit", "size"), precision=("hit", "mean")).round(3)
               .to_dict("index")}
    tag = f"{'quiet' if quiet else 'all'}-H{horizon}-k{budget}"
    json.dump(summary, open(out / f"alerts-backtest-{tag}.json", "w"), indent=1)
    with open(out / f"case-cards-{tag}.jsonl", "w") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
    return summary


def live(name, horizon=3, budget=200, quiet_budget=200):
    out = MODELS / name
    booster = lgb.Booster(model_file=str(out / "model.txt"))
    cols = booster.feature_name()
    files = sorted((DATA / PANEL).glob("m=*.parquet"))
    x = pd.read_parquet(files[-1])
    p = booster.predict(x[cols])
    cum = np.cumsum(p[:, :12], 1)
    calls12 = x[[c for c in x if c.startswith("call_L") and c[6:].isdigit() and int(c[6:]) <= 12]].sum(axis=1)
    x = x.assign(p1=cum[:, 0], p3=cum[:, 2], p6=cum[:, 5], p12=cum[:, 11], quiet=(calls12 == 0).to_numpy(),
                 peak_month=p[:, :12].argmax(1))
    pick_rows = pd.concat([x.nlargest(budget, f"p{horizon}"), x[x.quiet].nlargest(quiet_budget, f"p{horizon}")])
    pick_rows = pick_rows.drop_duplicates("pid")
    pairs = pd.read_parquet(DATA / "pairs.parquet").set_index("pid")
    names = pd.read_parquet(DATA / "notices.parquet", columns=["buyer", "buyer_name"]).groupby("buyer").buyer_name.agg(
        lambda s: s.value_counts().index[0])
    why = explain(booster, cols, pick_rows, horizon=horizon)
    cutoff = (M0 + int(x.m.iloc[0])).to_timestamp()
    feed = []
    for (_, r), w in zip(pick_rows.iterrows(), why):
        b = pairs.loc[r.pid, "buyer"]
        dist = p[x.index.get_loc(_), :12]
        feed.append({"cutoff": str(cutoff.date()), "buyer": names.get(b, b), "buyer_key": b,
                     "country": b.split("|")[0], "cpv4": pairs.loc[r.pid, "cpv4"], "quiet": bool(r.quiet),
                     "p_1m": round(float(r.p1), 3), "p_3m": round(float(r.p3), 3), "p_6m": round(float(r.p6), 3),
                     "p_12m": round(float(r.p12), 3),
                     "month_distribution": {str((M0 + int(x.m.iloc[0]) + k)): round(float(dist[k]), 3) for k in range(12)},
                     "most_likely_month": str(M0 + int(x.m.iloc[0]) + int(r.peak_month)),
                     "why": w["families"], "evidence": w["evidence"]})
    with open(out / "feed-live.jsonl", "w") as f:
        for c in feed:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")
    return len(feed)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["backtest", "live"])
    ap.add_argument("name")
    ap.add_argument("--horizon", type=int, default=3)
    ap.add_argument("--budget", type=int, default=25)
    ap.add_argument("--all-pairs", action="store_true")
    a = ap.parse_args()
    if a.mode == "backtest":
        print(json.dumps(backtest(a.name, a.horizon, a.budget, not a.all_pairs), indent=1))
    else:
        print(live(a.name, a.horizon))
