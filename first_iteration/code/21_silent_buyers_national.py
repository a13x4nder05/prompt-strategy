"""Step 21: silent buyers with national data (Italy ANAC CIG, Poland BZP) plus TED.

Question: a buyer with no medtech call for 12 months ("silent") -- will it publish one in the
next 12 months? Steps 10-13 found these are most of the quiet pairs and the hardest to rank.
TED alone calls a buyer silent when it may be calling nationally, and TED's institution signals
(building works, maintenance, IT) miss the national tenders. This step rebuilds the question at
buyer level, keyed by official ID, on TED + national notices, and tests the B families the
national data makes possible.

Unit: buyer (national tax ID: Italian codice fiscale, Polish NIP) x quarterly cutoff.
Universe: any medtech event (TED or national) in the 6 years before the cutoff.
Silent: no medtech call (open/restricted/negotiated competition) in the 12 months before it.
Target: a medtech call in the 12 months after it (TED or national).

Feature families (all from notices published before the cutoff):
- A_ted   history from TED notices only (what steps 7-13 could see)
- A       history from TED + national: calls, awards, direct awards, any events, gaps, recency
- mode    how the buyer buys: framework call-offs, direct awards, programme (CUI) links  [IT mostly]
- deleg   delegation: who bought on the buyer's behalf, and whether those purchasers are active [IT]
- ends    national + eForms contract ends in the next 0-6, 6-12, 12-18 months
- inst    health building works, equipment maintenance, hospital IT (TED + national)
- pnrr    EU recovery-fund (PNRR) flagged contracts [IT]
- placebo 5 random buyer-constant columns

Splits: test 2025 (IT + PL; train cutoffs whose 12-month label closes before 2025) and
test 2022 (IT only; Poland's national data starts 2021).

Outputs: results/silent_buyers/*.csv, summary.json
Usage: python 21_silent_buyers_national.py
"""
import glob, json, re, unicodedata, pathlib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
import os
NAT = pathlib.Path(os.environ.get("SILENT_NAT_DIR", ROOT / "data_raw/national"))
TED, TEDI = ROOT / "data_raw/ted_buyer", ROOT / "data_raw/ted_inst"
OUT = pathlib.Path(os.environ.get("SILENT_OUT_DIR", ROOT / "results/silent_buyers"))
OUT.mkdir(parents=True, exist_ok=True)
CTRY = {"ITA": "IT", "POL": "PL"}
ID_LEN = {"IT": 11, "PL": 10}
INST_CPV = {"45215": "building", "50421": "maintenance", "48814": "it"}
M = 30.44


def norm_name(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or None


def norm_id(v, c):
    d = re.sub(r"\D", "", str(v or ""))
    n = ID_LEN[c]
    if c == "IT" and len(d) >= n:
        return d[-n:]
    return d if len(d) == n else None


def first(v):
    return v[0] if isinstance(v, list) and v else v


def kind_of(t):
    t = t or ""
    return ("call" if t.startswith("cn-") else "direct" if t == "veat" else "callof" if t == "callof"
            else "award" if t.startswith(("can-standard", "can-social")) else "pin" if t.startswith("pin")
            else "other")


def medtech_groups(codes):
    return sorted({c[:4] if c.startswith("331") else "3300" for c in codes or []
                   if isinstance(c, str) and (c.startswith("331") or c[:8] == "33000000")})


from jsonl_io import read_jsonl  # reads plain .jsonl or the .jsonl.gz copies kept in git LFS


# ---------------------------------------------------------------- load
def load():
    rows, name_ids = [], {}

    def add_name(c, name, bid):
        n = norm_name(name)
        if n and bid:
            name_ids.setdefault((c, n), set()).add(bid)

    # national medtech
    for pat, c in ((NAT / "it_cig_*.jsonl", "IT"), (NAT / "pl_bzp_*.jsonl", "PL")):
        for x in read_jsonl(pat):
            bid = norm_id(first(x.get("buyer-identifier")), c)
            add_name(c, first(x.get("buyer-name")), bid)
            ends = [e for e in x.get("contract-duration-end-date-lot") or [] if e]
            rows.append(dict(src="nat", country=c, bid=bid, name=first(x.get("buyer-name")),
                             pub=(x.get("publication-date") or "")[:10], kind=kind_of(x.get("notice-type")),
                             groups=medtech_groups(x.get("classification-cpv")), end=min(ends) if ends else None,
                             value=pd.to_numeric(first(x.get("tender-value")), errors="coerce"),
                             deleg_from=norm_id(x.get("delegating-buyer-id"), c) if x.get("delegating-buyer-id") else None,
                             cui=bool(x.get("programme-cui")), pnrr=bool(x.get("eu-funds-programme-lot")),
                             pubno=x.get("publication-number")))
    # TED medtech, IT and PL buyers
    for x in read_jsonl(TED / "ted_med_*.jsonl"):
        c = CTRY.get(first(x.get("buyer-country")))
        if not c:
            continue
        bid = norm_id(first(x.get("buyer-identifier")), c) if x.get("buyer-identifier") else None
        add_name(c, first(x.get("buyer-name")), bid)
        ends = [e[:10] for e in x.get("contract-duration-end-date-lot") or [] if isinstance(e, str)]
        rows.append(dict(src="ted", country=c, bid=bid, name=first(x.get("buyer-name")),
                         pub=(x.get("publication-date") or "")[:10], kind=kind_of(x.get("notice-type")),
                         groups=medtech_groups(x.get("classification-cpv")), end=min(ends) if ends else None,
                         value=pd.to_numeric(first(x.get("tender-value")), errors="coerce"), deleg_from=None,
                         cui=False, pnrr=bool(x.get("eu-funds-programme-lot")), pubno="TED-" + str(x.get("publication-number"))))
    ev = pd.DataFrame(rows)
    # name -> id, only where a name points to exactly one id (pre-eForms TED notices carry no id)
    uniq = {k: next(iter(v)) for k, v in name_ids.items() if len(v) == 1}
    miss = ev.bid.isna()
    ev.loc[miss, "bid"] = [uniq.get((c, norm_name(n))) for c, n in zip(ev.country[miss], ev.name[miss])]
    ev["pub"] = pd.to_datetime(ev.pub, errors="coerce")
    ev["end"] = pd.to_datetime(ev.end, errors="coerce")
    ev["value"] = pd.to_numeric(ev.value, errors="coerce").astype(float)
    ev = ev.dropna(subset=["bid", "pub"]).drop_duplicates("pubno")
    ev = ev[ev.groups.map(len) > 0]
    ev["buyer"] = ev.country + "|" + ev.bid

    # institution precursors
    inst = []
    for pat, c in ((NAT / "it_inst_*.jsonl", "IT"),):
        for x in read_jsonl(pat):
            bid = norm_id(x.get("buyer-identifier"), c)
            d = pd.to_datetime(x.get("publication-date"), errors="coerce")
            end = d + pd.Timedelta(days=x["duration-days"]) if x.get("duration-days") and 0 < x["duration-days"] < 3650 and pd.notna(d) else pd.NaT
            inst.append(dict(country=c, bid=bid, pub=d, family=x["family"], end=end, pnrr=x.get("pnrr", False),
                             key="IT-" + str(x.get("cig"))))
    for x in read_jsonl(NAT / "pl_inst_*.jsonl"):
        fam = next((f for p, f in INST_CPV.items() for cc in x.get("classification-cpv") or [] if cc.startswith(p)), None)
        inst.append(dict(country="PL", bid=norm_id(first(x.get("buyer-identifier")), "PL"),
                         pub=pd.to_datetime(x.get("publication-date"), errors="coerce"), family=fam, end=pd.NaT,
                         pnrr=False, key=x.get("publication-number"), name=first(x.get("buyer-name"))))
    for x in read_jsonl(TEDI / "*.jsonl"):
        c = CTRY.get(first(x.get("buyer-country")))
        if not c:
            continue
        fam = next((f for p, f in INST_CPV.items() for cc in x.get("classification-cpv") or [] if cc.startswith(p)), None)
        bid = norm_id(first(x.get("buyer-identifier")), c) if x.get("buyer-identifier") else uniq.get((c, norm_name(first(x.get("buyer-name")))))
        inst.append(dict(country=c, bid=bid, pub=pd.to_datetime((x.get("publication-date") or "")[:10], errors="coerce"),
                         family=fam, end=pd.NaT, pnrr=bool(x.get("eu-funds-programme-lot")),
                         key="TED-" + str(x.get("publication-number"))))
    ins = pd.DataFrame(inst).dropna(subset=["bid", "pub", "family"]).drop_duplicates("key")
    ins["buyer"] = ins.country + "|" + ins.bid
    return ev, ins


# ---------------------------------------------------------------- features
def months_since(t, s):
    return (t - s).dt.days / M


def hist_feats(e, t, prefix):
    """Buying-clock history for every buyer in e (events before t)."""
    e = e[e.pub < t]
    age = (t - e.pub).dt.days / M
    g = pd.DataFrame(index=pd.Index(e.buyer.unique(), name="buyer"))
    calls, awards = e[e.kind == "call"], e[e.kind.isin(["award", "direct"])]
    ca = age[calls.index]
    for lo, hi in ((12, 24), (24, 36), (36, 72)):
        g[f"{prefix}calls_{lo}_{hi}"] = calls[(ca >= lo) & (ca < hi)].groupby("buyer").size()
    g[f"{prefix}awards_12"] = awards[age[awards.index] < 12].groupby("buyer").size()
    g[f"{prefix}awards_36"] = awards[age[awards.index] < 36].groupby("buyer").size()
    g[f"{prefix}events_12"] = e[age < 12].groupby("buyer").size()
    g[f"{prefix}events_72"] = e[age < 72].groupby("buyer").size()
    g[f"{prefix}m_since_call"] = ca.groupby(calls.buyer).min()
    g[f"{prefix}m_since_any"] = age.groupby(e.buyer).min()
    cd = calls.drop_duplicates(["buyer", "pub"]).sort_values("pub")
    gap = cd.groupby("buyer").pub.diff().dt.days / M
    gap = gap[gap > 1]
    g[f"{prefix}gap_median"] = gap.groupby(cd.buyer).median()
    g[f"{prefix}overdue"] = g[f"{prefix}m_since_call"] / g[f"{prefix}gap_median"]
    g[f"{prefix}ncpv"] = e[age < 72].explode("groups").groupby("buyer")["groups"].nunique()
    g[f"{prefix}value_log_36"] = np.log1p(e[age < 36].groupby("buyer").value.sum())
    cnt = [c for c in g.columns if re.search(r"calls_|awards_|events_|ncpv", c)]
    g[cnt] = g[cnt].fillna(0)
    return g


def build_panel(ev, ins, cutoffs):
    rng = np.random.default_rng(0)
    buyers = ev.buyer.unique()
    placebo = pd.DataFrame(rng.normal(size=(len(buyers), 5)), index=buyers,
                           columns=[f"placebo_{i}" for i in range(5)])
    calls_all = ev[ev.kind == "call"]
    # delegation: who bought for whom (row buyer = purchaser, deleg_from = the buyer it bought for)
    dl = ev.dropna(subset=["deleg_from"]).copy()
    dl["client"] = dl.country + "|" + dl.deleg_from
    dl = dl[dl.client != dl.buyer]
    out = []
    for t in cutoffs:
        past = ev[ev.pub < t]
        uni = past[past.pub >= t - pd.DateOffset(years=6)].buyer.unique()
        recent_call = set(calls_all[(calls_all.pub < t) & (calls_all.pub >= t - pd.DateOffset(months=12))].buyer)
        silent = [b for b in uni if b not in recent_call]
        if not silent:
            continue
        f = pd.DataFrame(index=pd.Index(silent, name="buyer"))
        f["cutoff"] = t
        f["country_pl"] = [b.startswith("PL") for b in silent]
        f["quarter"] = t.quarter
        fut = calls_all[(calls_all.pub >= t) & (calls_all.pub < t + pd.DateOffset(months=12))]
        f["y"] = f.index.isin(set(fut.buyer)).astype(int)
        f["y_nat_only"] = f.index.isin(set(fut[fut.src == "nat"].buyer) - set(fut[fut.src == "ted"].buyer)).astype(int)
        f["ted_silent_but_nat_active"] = f.index.isin(set(past[(past.src == "nat") & (past.pub >= t - pd.DateOffset(months=12))].buyer))
        # A
        f = f.join(hist_feats(past, t, "")).join(hist_feats(past[past.src == "ted"], t, "ted_"))
        tedcols = [c for c in f.columns if c.startswith("ted_") and re.search(r"calls_|awards_|events_|ncpv", c)]
        f[tedcols] = f[tedcols].fillna(0)
        # mode
        p36 = past[past.pub >= t - pd.DateOffset(months=36)]
        grp = p36.groupby("buyer")
        f["callof_36"] = p36[p36.kind == "callof"].groupby("buyer").size()
        f["direct_36"] = p36[p36.kind == "direct"].groupby("buyer").size()
        f["callof_share_36"] = f.callof_36 / grp.size()
        f["direct_share_36"] = f.direct_36 / grp.size()
        f["cui_share_36"] = grp.cui.mean()
        f["callof_12"] = past[(past.kind == "callof") & (past.pub >= t - pd.DateOffset(months=12))].groupby("buyer").size()
        # deleg
        d = dl[dl.pub < t]
        d24 = d[d.pub >= t - pd.DateOffset(months=24)]
        f["deleg_bought_for_me_24"] = d24.groupby("client").size()
        f["deleg_i_bought_for_others_24"] = d24.groupby("buyer").size()
        pur = d.groupby("client").buyer.agg(set)
        act = set(calls_all[(calls_all.pub < t) & (calls_all.pub >= t - pd.DateOffset(months=12))].buyer)
        f["deleg_n_purchasers"] = pur.map(len)
        f["deleg_purchaser_active_12"] = pur.map(lambda s: len(s & act))
        # ends (known at t: from notices published before t)
        en = past.dropna(subset=["end"])
        ahead = (en.end - t).dt.days / M
        for lo, hi in ((0, 6), (6, 12), (12, 18)):
            f[f"ends_{lo}_{hi}"] = en[(ahead >= lo) & (ahead < hi)].groupby("buyer").size()
        # pnrr
        f["pnrr_24"] = past[(past.pnrr) & (past.pub >= t - pd.DateOffset(months=24))].groupby("buyer").size()
        # inst
        ip = ins[ins.pub < t]
        iage = (t - ip.pub).dt.days / M
        for fam in ("building", "maintenance", "it"):
            x = ip[ip.family == fam]
            a = iage[x.index]
            f[f"inst_{fam}_12"] = x[a < 12].groupby("buyer").size()
            f[f"inst_{fam}_36"] = x[a < 36].groupby("buyer").size()
            f[f"inst_{fam}_m_since"] = a.groupby(x.buyer).min()
        ie = ip.dropna(subset=["end"])
        ia = (ie.end - t).dt.days / M
        f["inst_maint_ends_12"] = ie[(ie.family == "maintenance") & (ia >= 0) & (ia < 12)].groupby("buyer").size()
        f["inst_pnrr_36"] = ip[ip.pnrr & (iage < 36)].groupby("buyer").size()
        zero = [c for c in f.columns if re.match(r"(callof_|direct_36|deleg_(bought|i_bought|n_pur|purch)|ends_|pnrr_|inst_.*_(12|36)$|inst_maint|inst_pnrr)", c)]
        f[zero] = f[zero].fillna(0)
        f = f.join(placebo)
        for i in range(3):  # row-level noise: no buyer identity in it
            f[f"placebo_row_{i}"] = rng.normal(size=len(f))
        out.append(f.reset_index())
    return pd.concat(out, ignore_index=True)


FAM = {
    "A_ted": lambda c: c.startswith("ted_") or c in ("quarter", "country_pl"),
    "A": lambda c: (not c.startswith(("ted_", "callof", "direct_", "cui", "deleg", "ends", "pnrr", "inst", "placebo"))
                    and c not in ("buyer", "cutoff", "y", "y_nat_only", "ted_silent_but_nat_active")),
}
FAM_B = {
    "mode": lambda c: c.startswith(("callof", "direct_", "cui")),
    "deleg": lambda c: c.startswith("deleg"),
    "ends": lambda c: c.startswith("ends"),
    "inst": lambda c: c.startswith("inst"),
    "pnrr": lambda c: c.startswith("pnrr"),
    "placebo": lambda c: c.startswith("placebo_") and not c.startswith("placebo_row"),
    "placebo_row": lambda c: c.startswith("placebo_row"),
}


def fit_score(tr, te, cols, seeds=(0, 1, 2, 3, 4)):
    """Average of models each fit on a random 80% of training buyers (cuts variance, so small
    family gains are not just one model's noise)."""
    p = np.zeros(len(te))
    buyers = tr.buyer.unique()
    for s in seeds:
        keep = set(np.random.default_rng(s).choice(buyers, int(0.8 * len(buyers)), replace=False))
        sub = tr[tr.buyer.isin(keep)]
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=s)
        m.fit(sub[cols].astype(float), sub.y)
        p += m.predict_proba(te[cols].astype(float))[:, 1] / len(seeds)
    return p


def metrics(y, p, k=None):
    k = k or max(1, int(0.05 * len(y)))
    top = np.argsort(-p)[:k]
    return dict(n=len(y), base=round(float(y.mean()), 4), auc=round(roc_auc_score(y, p), 4),
                ap=round(average_precision_score(y, p), 4), prec_top5pct=round(float(np.asarray(y)[top].mean()), 4))


def boot_delta(te, p_new, p_base, mask, reps=300, seed=0):
    """Paired bootstrap over buyers of AP(new) - AP(base): 5th, 50th, 95th percentile."""
    y = te.y.values[mask]; a, b = p_new[mask], p_base[mask]
    buyers = te.buyer.values[mask]
    ub, inv = np.unique(buyers, return_inverse=True)
    idx_by = [np.where(inv == i)[0] for i in range(len(ub))]
    rng, out = np.random.default_rng(seed), []
    for _ in range(reps):
        pick = np.concatenate([idx_by[i] for i in rng.integers(0, len(ub), len(ub))])
        if y[pick].min() == y[pick].max():
            continue
        out.append(average_precision_score(y[pick], a[pick]) - average_precision_score(y[pick], b[pick]))
    q = np.percentile(out, [5, 50, 95])
    return dict(d_ap_p05=round(q[0], 4), d_ap_p50=round(q[1], 4), d_ap_p95=round(q[2], 4))


def run_split(panel, name, test_year, countries):
    t0 = pd.Timestamp(f"{test_year}-01-01")
    d = panel[panel.buyer.str[:2].isin(countries)]
    tr = d[d.cutoff + pd.DateOffset(months=12) <= t0]
    te = d[(d.cutoff >= t0) & (d.cutoff < t0 + pd.DateOffset(years=1))]
    cols = [c for c in d.columns]
    A = [c for c in cols if FAM["A"](c)]
    sets = {"A_ted": [c for c in cols if FAM["A_ted"](c)], "A": A}
    for fam, fn in FAM_B.items():
        sets[f"A+{fam}"] = A + [c for c in cols if fn(c)]
    sets["A+all_B"] = A + [c for c in cols if any(fn(c) for f, fn in FAM_B.items() if not f.startswith("placebo"))]
    res, preds = [], {}
    for sname, sc in sets.items():
        p = fit_score(tr, te, sc)
        preds[sname] = p
        for seg, mask in (("all_silent", np.ones(len(te), bool)),
                          ("IT", te.buyer.str.startswith("IT").values), ("PL", te.buyer.str.startswith("PL").values),
                          ("ted_silent_nat_active", te.ted_silent_but_nat_active.values),
                          ("silent_everywhere", ~te.ted_silent_but_nat_active.values)):
            if mask.sum() < 200 or te.y.values[mask].min() == te.y.values[mask].max():
                continue
            row = dict(split=name, features=sname, segment=seg, n_feats=len(sc), **metrics(te.y.values[mask], p[mask]))
            if sname != "A" and "A" in preds:
                row.update(boot_delta(te, p, preds["A"], mask))
            elif sname == "A":  # national history vs TED-only history
                row.update(boot_delta(te, p, preds["A_ted"], mask))
            res.append(row)
    r = pd.DataFrame(res)
    return r, tr, te, preds


def main():
    print("loading...", flush=True)
    ev, ins = load()
    print(f"events {len(ev):,} ({ev.src.value_counts().to_dict()}), buyers {ev.buyer.nunique():,}, "
          f"inst {len(ins):,}", flush=True)
    print(ev.groupby(["country", "src", ev.pub.dt.year]).size().unstack(0).fillna(0).astype(int).to_string(), flush=True)
    cutoffs = list(pd.date_range("2019-07-01", "2025-10-01", freq="QS"))
    panel = build_panel(ev, ins, cutoffs)
    panel.to_parquet(OUT / "panel.parquet")
    print(f"panel {len(panel):,} silent buyer-quarters, call rate {panel.y.mean():.3f}", flush=True)

    # profile: how many TED-silent buyers are actually calling nationally?
    prof = panel.groupby([panel.buyer.str[:2], panel.cutoff.dt.year]).agg(
        n=("y", "size"), call_rate=("y", "mean"), nat_only_share_of_calls=("y_nat_only", "sum"),
        ted_silent_nat_active=("ted_silent_but_nat_active", "mean"))
    prof["nat_only_share_of_calls"] = prof.nat_only_share_of_calls / panel.groupby([panel.buyer.str[:2], panel.cutoff.dt.year]).y.sum()
    prof.round(3).to_csv(OUT / "profile_country_year.csv")
    print(prof.round(3).to_string(), flush=True)

    allres = []
    # Poland's national notices start in 2021, so it joins from the 2023 test (1 year of history)
    for name, yr, ctry in (("test2022", 2022, ["IT"]), ("test2023", 2023, ["IT", "PL"]),
                           ("test2024", 2024, ["IT", "PL"]), ("test2025", 2025, ["IT", "PL"])):
        r, tr, te, preds = run_split(panel, name, yr, ctry)
        print(f"\n{name}: train {len(tr):,} rows ({tr.cutoff.min().date()}..{tr.cutoff.max().date()}), test {len(te):,}", flush=True)
        print(r.pivot_table(index="features", columns="segment", values="ap").round(4).to_string(), flush=True)
        allres.append(r)
        te.assign(**{f"p_{k}": v for k, v in preds.items()})[["buyer", "cutoff", "y", "p_A_ted", "p_A", "p_A+all_B"]] \
            .to_parquet(OUT / f"predictions_{name}.parquet")
    res = pd.concat(allres)
    res.to_csv(OUT / "family_test.csv", index=False)
    # gains over A and over placebo
    base = res[res.features == "A"].set_index(["split", "segment"])
    plac = res[res.features == "A+placebo"].set_index(["split", "segment"])
    g = res.set_index(["split", "segment"])
    g = g.assign(d_ap_vs_A=g.ap - base.ap.reindex(g.index).values, d_auc_vs_A=g.auc - base.auc.reindex(g.index).values,
                 d_ap_vs_placebo=g.ap - plac.ap.reindex(g.index).values).reset_index()
    g.round(4).to_csv(OUT / "family_gain.csv", index=False)
    # across test years: a family counts only if it beats the row placebo in most years
    pr = res[res.features == "A+placebo_row"].set_index(["split", "segment"]).d_ap_p50
    agg = res.dropna(subset=["d_ap_p50"]).assign(
        beats_noise=lambda r: r.d_ap_p50 > pr.reindex(pd.MultiIndex.from_frame(r[["split", "segment"]])).values,
        ci_above_0=lambda r: r.d_ap_p05 > 0)
    agg = agg.groupby(["segment", "features"]).agg(
        years=("split", "nunique"), d_ap_median=("d_ap_p50", "median"), d_ap_min=("d_ap_p50", "min"),
        years_beat_noise=("beats_noise", "sum"), years_ci_above_0=("ci_above_0", "sum"),
        auc_mean=("auc", "mean"), ap_mean=("ap", "mean")).round(4)
    agg.to_csv(OUT / "family_across_years.csv")
    print(agg.to_string(), flush=True)
    summary = dict(events=int(len(ev)), buyers=int(ev.buyer.nunique()), panel_rows=int(len(panel)),
                   results=g.round(4).to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print("\nwritten", OUT, flush=True)


if __name__ == "__main__":
    main()
