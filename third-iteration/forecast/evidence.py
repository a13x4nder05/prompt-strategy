"""Notice detection: attribute each forecast to the dated notices that caused it.

For a scored (pair, cutoff) row, LightGBM's per-feature contributions (TreeSHAP, per class) are combined into
the log-odds of "a call within H months":  logit_H = log(sum_{k<H} e^{r_k}) - log(sum_{k>=H} e^{r_k}).
A first-order expansion gives each feature's contribution  sum_k (w_k - v_k) * c_{k,j}, with w and v the
softmax weights inside / outside the horizon. Features are grouped into evidence families, and each family
points to the concrete earlier notices it was computed from:

  contract_end  award/call notices whose recorded contract end falls in [m-3, m+12]
  pin           prior-information / market-consultation notices in the last 24 months
  call_cycle    past calls in the same calendar months as the forecast window (anniversaries), else the last call
  award_cycle   past awards 1-5 years before the forecast window
  buyer         the buyer's recent calls in other groups
  market        no notice (country / category base rate, season)

Every cited notice was published before the cutoff, so (cutoff -> call) is the advance notice a supplier gets
from the alert, and (evidence publication -> call) is how early the signal itself was public.
"""
import pathlib

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "third-iteration" / "data"
M0 = pd.Period("2016-11", "M")
TED_URL = "https://ted.europa.eu/en/notice/-/detail/{}"


def family(col):
    if col.startswith(("end_k", "months_to_end", "ends_known")):
        return "contract_end"
    if col.startswith(("pin_", "since_pin")):
        return "pin"
    if col.startswith(("call_", "since_call", "median_gap", "dueness", "due_in")):
        return "call_cycle"
    if col.startswith(("award_", "since_award")):
        return "award_cycle"
    if col.startswith("buyer_"):
        return "buyer"
    if col.startswith(("mkt_", "cpv4_id", "country_id", "cal_month")):
        return "market"
    if col.startswith("precursor_"):
        return "precursor"
    return "other"


def horizon_contributions(booster, X, horizon):
    """(n, n_features) contributions to logit P(call within `horizon` months)."""
    n, f = X.shape
    raw = booster.predict(X, raw_score=True)
    con = booster.predict(X, pred_contrib=True).reshape(n, 13, f + 1)
    e = np.exp(raw - raw.max(1, keepdims=True))
    inside = np.zeros(13, bool)
    inside[:horizon] = True
    w = np.where(inside, e, 0)
    w /= w.sum(1, keepdims=True)
    v = np.where(~inside, e, 0)
    v /= v.sum(1, keepdims=True)
    return np.einsum("nk,nkf->nf", w - v, con)[:, :f]


class Notices:
    def __init__(self):
        self.n = pd.read_parquet(DATA / "notices.parquet",
                                 columns=["nid", "pubno", "pub", "kind", "title", "ends", "m", "buyer_name"])
        self.e = pd.read_parquet(DATA / "events.parquet").drop_duplicates(["pid", "nid"])
        self.by_pid = self.e.groupby("pid").nid.apply(np.array).to_dict()
        self.n = self.n.set_index("nid")

    def cite(self, pid, m, fam, horizon):
        ids = self.by_pid.get(pid, np.array([], int))
        x = self.n.loc[ids]
        x = x[x.m < m]
        if fam == "contract_end":
            em = x.ends.apply(lambda l: [(pd.Period(s[:7], "M") - M0).n for s in l] if len(l) else [])
            hit = em.apply(lambda l: any(m - 3 <= v <= m + 12 for v in l))
            x = x[hit].assign(end=x.ends[hit].apply(lambda l: max(l)))
            return x.sort_values("pub", ascending=False).head(3)
        if fam == "pin":
            return x[(x.kind == "pin") & (x.m >= m - 24)].sort_values("pub", ascending=False).head(3)
        if fam == "call_cycle":
            c = x[x.kind == "call"]
            window = {(m + k) % 12 for k in range(horizon)}
            ann = c[(c.m % 12).isin(window) & (c.m >= m - 60)]
            return (ann if len(ann) else c).sort_values("pub", ascending=False).head(3)
        if fam == "award_cycle":
            a = x[(x.kind == "award") & (x.m >= m - 60) & (x.m < m - 6)]
            return a.sort_values("pub", ascending=False).head(3)
        return x.iloc[:0]


def explain(booster, cols, rows, horizon=3, top_families=2, notices=None):
    """rows: panel rows (DataFrame with pid, m and feature columns). Returns one record per row."""
    notices = notices or Notices()
    contrib = horizon_contributions(booster, rows[cols], horizon)
    fams = np.array([family(c) for c in cols])
    names = sorted(set(fams))
    F = np.stack([contrib[:, fams == f].sum(1) for f in names], 1)
    out = []
    for i, (pid, m) in enumerate(zip(rows.pid.to_numpy(), rows.m.to_numpy())):
        order = np.argsort(-F[i])
        fam_list = [(names[j], float(F[i, j])) for j in order if F[i, j] > 0][:top_families]
        cited = []
        for fam, val in fam_list:
            for nid, r in notices.cite(int(pid), int(m), fam, horizon).iterrows():
                cited.append({"family": fam, "pubno": r.pubno, "kind": r.kind,
                              "published": str(pd.Timestamp(r.pub).date()), "title": r.title,
                              "contract_end": r.get("end") if fam == "contract_end" else None,
                              "url": TED_URL.format(r.pubno)})
        out.append({"families": fam_list, "evidence": cited})
    return out
