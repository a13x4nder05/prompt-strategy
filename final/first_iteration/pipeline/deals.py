"""The three deal types: open renewals, new category at a known buyer, new buyers.

Stages (run with `python run.py <stage>`): build_deals.
"""
import json, pathlib, time, warnings
import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from . import common, feed
from . import panel
from . import incumbents


# ----------------------------------------------------------------------------------------------------
# build_deals  (was code/25_new_groups_and_new_buyers.py)
# ----------------------------------------------------------------------------------------------------
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent
OUT = common.RESULTS / "deals"
OUT.mkdir(parents=True, exist_ok=True)
FEED_CUT = pd.Timestamp("2026-12-01")
CUTOFFS = list(pd.date_range("2019-01-01", "2025-10-01", freq="QS")) + [FEED_CUT]
TRAIN_LAST, TEST_FROM, TEST_TO = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"), pd.Timestamp("2025-10-01")
LOOKBACK = pd.DateOffset(years=6)
NAT_LAG, NAT_WIN = 24, 36
NEW_BUYER_M = 12
GROUPS = ["3300", "3310", "3311", "3312", "3313", "3314", "3315", "3316", "3317", "3318", "3319"]
KEEP_MAX, P_NEW_GROUP_MIN, P_NEW_BUYER_MIN = 0.25, 0.3, 0.3
RENAME_SIM = 90


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mago(c, s):
    return (c - s).dt.days / 30.44


HGB_ROUNDS = {"max_iter": 300}


def hgb(seed=0):
    return HistGradientBoostingClassifier(max_iter=HGB_ROUNDS["max_iter"], learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=200,
                                          l2_regularization=1.0, random_state=seed)


# ---------------- inputs ----------------
def national_history(n):
    """OpenTender national-only records linked to TED buyers, one row per (buyer, cpv4, date, open call?)."""
    ot = pd.read_parquet(ROOT / "data" / "opentender_medtech.parquet",
                         columns=["country", "date", "groups", "buyer", "buyer_norm", "proc_class", "national_only"])
    ot = ot[ot.national_only & ot.date.notna()]
    tb = n[["country", "buyer"]].drop_duplicates("buyer")
    tb["buyer_norm"] = tb.buyer.str.split("|", n=1).str[1]
    bmap = panel.best_match(ot, tb)
    ot = ot[ot.buyer.isin(bmap)].assign(buyer=lambda x: x.buyer.map(bmap))
    ot = ot.explode("groups").rename(columns={"groups": "cpv4"}).dropna(subset=["cpv4"])
    ot["open"] = ot.proc_class == "open_call"
    log(f"national history: {len(ot):,} records for {ot.buyer.nunique():,} TED buyers")
    return ot[["buyer", "cpv4", "date", "open"]]


# ---------------- (a) type 2: new group at a known buyer ----------------
def rows_at(c, e, nb, nat, inst, first_buyer):
    pre = e[e.pub < c]
    rec = pre[pre.pub >= c - LOOKBACK]
    buyers = pd.Index(rec.buyer.unique())
    have = rec.drop_duplicates(["buyer", "cpv4"])
    M = (pd.crosstab(have.buyer, have.cpv4).reindex(index=buyers, columns=GROUPS, fill_value=0) > 0).astype(float)
    # basket: P(g | g') over active buyers
    co = M.T @ M
    cv = co.div(np.diag(co).clip(min=1), axis=0).values.copy()
    np.fill_diagonal(cv, 0)
    cond = pd.DataFrame(cv, index=GROUPS, columns=GROUPS)
    nG = M.sum(axis=1).clip(lower=1)
    cf_mean = (M @ cond).div(nG, axis=0)
    cf_max = pd.DataFrame(np.max(M.values[:, :, None] * cond.values[None, :, :], axis=1), index=buyers, columns=GROUPS)
    c12 = pre[(pre.kind == "call") & (pre.pub >= c - pd.DateOffset(months=12))]
    C12 = pd.crosstab(c12.buyer, c12.cpv4).reindex(index=buyers, columns=GROUPS, fill_value=0)
    cf_calls = C12 @ cond
    # rows: buyer x group with no notice in 6 years
    r = M.stack().reset_index()
    r.columns = ["buyer", "cpv4", "has"]
    r = r[r.has == 0].drop(columns="has")
    ix = (r.buyer.values, r.cpv4.values)
    look = lambda df: df.stack().reindex(pd.MultiIndex.from_arrays(ix)).values
    r["cf_mean"], r["cf_max"], r["cf_calls_12m"] = look(cf_mean), look(cf_max), look(cf_calls)
    # buyer activity (notices, not exploded)
    p = nb[nb.pub < c]
    a = mago(c, p.pub)
    bc = lambda m: p[m].groupby("buyer").size()
    feats = {"b_notices_12m": bc(a < 12), "b_notices_36m": bc(a < 36), "b_calls_12m": bc((a < 12) & (p.kind == "call")),
             "b_calls_36m": bc((a < 36) & (p.kind == "call")), "b_awards_36m": bc((a < 36) & (p.kind == "award")),
             "b_pins_12m": bc((a < 12) & (p.kind == "pin"))}
    for k, v in feats.items():
        r[k] = r.buyer.map(v).fillna(0).values
    r["b_groups_active"] = r.buyer.map(M.sum(axis=1)).values
    r["b_months_since_first"] = mago(c, r.buyer.map(first_buyer))
    r["b_months_since_last"] = r.buyer.map(mago(c, rec.groupby("buyer").pub.max())).values
    # group popularity
    country = r.buyer.str.split("|").str[0]
    bc_ = pd.Series(buyers.str.split("|").str[0], index=buyers)
    pop_c = M.groupby(bc_).mean()
    r["g_pop_country"] = pop_c.stack().reindex(pd.MultiIndex.from_arrays([country.values, r.cpv4.values])).values
    r["g_pop_all"] = r.cpv4.map(M.mean()).values
    # national history, lagged
    w = nat[(nat.date < c - pd.DateOffset(months=NAT_LAG)) & (nat.date >= c - pd.DateOffset(months=NAT_LAG + NAT_WIN))]
    ng = w.groupby(["buyer", "cpv4"]).size()
    no = w[w.open].groupby(["buyer", "cpv4"]).size()
    mi = pd.MultiIndex.from_arrays(ix)
    r["nat_group_3y"] = ng.reindex(mi).fillna(0).values
    r["nat_group_open_3y"] = no.reindex(mi).fillna(0).values
    r["nat_buyer_3y"] = r.buyer.map(w.groupby("buyer").size()).fillna(0).values
    # institution notices
    iw = inst[(inst.pub < c) & (inst.pub >= c - pd.DateOffset(months=36))]
    for k in ("build", "maint", "it"):
        r[f"i_{k}_36m"] = r.buyer.map(iw[iw[k]].groupby("buyer").size()).fillna(0).values
    bcalls = p[p.kind == "call"].drop_duplicates(["buyer", "pub"])
    brel = (bcalls.pub.dt.month - c.month) % 12
    r["b_season_share_next3m"] = r.buyer.map((brel < 3).groupby(bcalls.buyer).mean()).values
    r["cutoff_month"] = c.month
    r["country_code"] = country.map({k: i for i, k in enumerate(sorted(country.unique()))}).values
    r["cpv4_code"] = r.cpv4.astype(int)
    # label
    fut = e[(e.kind == "call") & (e.pub >= c) & (e.pub < c + pd.Timedelta(days=365))]
    called = set(zip(fut.buyer, fut.cpv4))
    r["y12"] = [int(k in called) for k in zip(r.buyer, r.cpv4)]
    r["cutoff"] = c
    r["new_buyer"] = (r.b_months_since_first < NEW_BUYER_M).values
    return r


FEATS2 = ["cf_mean", "cf_max", "cf_calls_12m", "b_notices_12m", "b_notices_36m", "b_calls_12m", "b_calls_36m",
          "b_awards_36m", "b_pins_12m", "b_groups_active", "b_months_since_first", "b_months_since_last",
          "g_pop_country", "g_pop_all", "nat_group_3y", "nat_group_open_3y", "nat_buyer_3y", "i_build_36m",
          "i_maint_36m", "i_it_36m", "cpv4_code", "b_season_share_next3m", "cutoff_month"]
# country_code is left out: codes are re-numbered per cutoff from the buyers active then, so they are not stable;
# the country's popularity columns carry its level.


def reliability(y, p, bins=(0, .05, .1, .2, .3, .5, 1.0001)):
    b = pd.cut(p, bins, right=False)
    t = pd.DataFrame({"y": y, "p": p, "b": b}).groupby("b", observed=True).agg(n=("y", "size"), pred=("p", "mean"), obs=("y", "mean"))
    return [{"band": str(k), "n": int(v.n), "pred": round(float(v.pred), 3), "obs": round(float(v.obs), 3)} for k, v in t.iterrows()]


def scores(y, s, cut, k=500):
    d = pd.DataFrame({"y": y, "s": s, "c": cut})
    prec = d.groupby("c").apply(lambda g: g.nlargest(k, "s").y.mean()).mean()
    return {"rows": int(len(d)), "base_rate": float(d.y.mean()), "auc": float(roc_auc_score(d.y, d.s)),
            "avg_precision": float(average_precision_score(d.y, d.s)), f"precision_top{k}_per_quarter": float(prec)}


# ---------------- (b) type 3: new buyers ----------------
def possible_renames(nb, first_buyer, last_buyer, new):
    """For each new buyer, the most similar buyer in the same country that was first seen before it
    (token-sort similarity >= RENAME_SIM): a renamed or re-spelled buyer, not a new one."""
    out = {}
    names = pd.Series(nb.drop_duplicates("buyer").set_index("buyer").buyer_name)
    for cc, g in pd.Series(new, index=new).groupby(lambda b: b.split("|")[0]):
        gs = set(g.index)
        old = [b for b in first_buyer.index if b.startswith(cc + "|") and b not in gs]
        if not old:
            continue
        on = [b.split("|", 1)[1] for b in old]
        nn = [b.split("|", 1)[1] for b in g.index]
        sim = process.cdist(nn, on, scorer=fuzz.token_sort_ratio, workers=-1)
        for i, b in enumerate(g.index):
            ok = np.where((sim[i] >= RENAME_SIM) & (first_buyer.reindex(old).values < first_buyer[b]))[0]
            if len(ok):
                j = ok[np.argmax(sim[i][ok])]
                out[b] = names.get(old[j], old[j])
    return pd.Series(out, dtype=object)


def premedtech(inst, first_buyer, e, c):
    """Health buyers with building / maintenance / medical-IT notices in 36 months and no medtech notice yet."""
    iw = inst[(inst.pub < c) & (inst.pub >= c - pd.DateOffset(months=36)) & (inst.activity.isin(["health", "hc-am"]) | inst.it | inst.maint)]
    seen = set(first_buyer[first_buyer < c].index)
    g = iw[~iw.buyer.isin(seen)].groupby("buyer").agg(build=("build", "sum"), maint=("maint", "sum"), it=("it", "sum"),
                                                       last=("pub", "max"), eu=("eu", "any"))
    fut = e[(e.kind == "call") & (e.pub >= c) & (e.pub < c + pd.Timedelta(days=365))]
    g["y12"] = g.index.isin(fut.buyer).astype(int)
    g["signal"] = np.where(g.build > 0, "health building", np.where(g.it > 0, "medical IT", "equipment maintenance"))
    return g


# ---------------- market context ----------------
def market_context(n):
    """Top suppliers in country x group (TED eForms winners, 3 years before the feed cutoff), and each buyer's
    own suppliers (any group) with their groups."""
    a = n[(n.kind == "award") & (n.pub >= FEED_CUT - pd.DateOffset(years=3)) & (n.pub < FEED_CUT)][["buyer", "country", "groups", "winners"]]
    a = a.explode("groups").explode("winners").dropna(subset=["groups", "winners"]).rename(columns={"groups": "cpv4"})
    a["sup"] = a.winners.map(incumbents.norm_supplier)
    a = a.dropna(subset=["sup"])
    disp = a.groupby("sup").winners.agg(lambda s: s.value_counts().index[0])
    mk = a.groupby(["country", "cpv4", "sup"]).size().rename("wins").reset_index()
    top = (mk.sort_values("wins", ascending=False).groupby(["country", "cpv4"]).head(3)
             .assign(name=lambda x: x.sup.map(disp)).groupby(["country", "cpv4"]).name.agg("; ".join))
    sells = mk.groupby(["country", "cpv4"]).sup.agg(set)
    own = a.groupby("buyer").sup.agg(set)
    return top, sells, own, disp


def build_deals():
    """Step 25: the deals the pair panel cannot see, and one list of all three deal types.

The goal set after iteration 1 asks for three kinds of deal:
  1. Open renewals: a call is likely and the current supplier is unlikely to keep the business
     (steps 9 and 23 already rank these: stage "outstanding", low p(incumbent keeps)).
  2. New category at a known buyer: the buyer has bought medtech (CPV 33) before, but never the CPV group in
     which a call is now likely. Nobody holds that business at the buyer.
  3. New buyer: an organisation that has just started buying medtech.

Steps 7-9 cannot produce types 2 and 3: a panel row exists only for a buyer x group pair with a TED notice in
the last 6 years, so a first call in a new group, or by a new buyer, is never scored. In 2024-25 these were
about 17% and 16% of the pairs that called within 12 months (the third the README calls "coverage").

(a) Type 2 model. One row per (active buyer, group with no notice by that buyer in 6 years, quarterly cutoff).
    Active = any medtech TED notice in the 6 years before the cutoff. Label: the buyer publishes a call in that
    group within 12 months. Features, all from before the cutoff:
      buyer       notices, calls, awards and PINs (12 / 36 months), groups active, months since its first and
                  last notice, country
      group       its code; share of active buyers in the country (and in Europe) that buy it
      basket      what buyers with the same groups also buy: P(g | g') averaged and maximised over the buyer's
                  groups g' (co-occurrence across active buyers), and the buyer's calls in the last 12 months
                  weighted by P(g | g') ("it is buying next to this group now")
      national    OpenTender national-only records of the buyer in the group and in all groups, 3 years ending
                  24 months before the cutoff (as old as the data will be at the feed cutoff, as step 21)
      institution the buyer's TED notices for health buildings (45215), equipment maintenance (50421) and
                  medical IT (48814) in 36 months (step 10's pull)
    Gradient boosting (as step 8). Train: cutoffs 2019-01 to 2024-01 (labels close before 2025). Test: the four
    2025 cutoffs. Baselines: the group's popularity in the country, and the basket score alone.

(b) Type 3. A new buyer at a cutoff = first medtech TED notice in the 12 months before it. Checked here:
      - how often new buyers call again, against established buyers
      - how well step 11's pair scores and the type-2 model rank new buyers' calls
      - how many "new" buyers look like a renamed older buyer (same country, name similarity >= 90 to a buyer
        last seen before the new one's first notice); these are flagged, not dropped
    Pre-medtech leads: health buyers with building, maintenance or medical IT notices on TED (step 10) but no
    medtech notice yet. Their rate of a first medtech call within 12 months is measured on 2021-25 cutoffs.

(c) One list, results/deals/deals_2027.csv (cutoff 2026-12-01):
      type 1  step 23 "outstanding" pairs with p(incumbent keeps) < KEEP_MAX, or no known incumbent
      type 2  new-group rows with p >= P_NEW_GROUP_MIN
      type 3  new buyers' scored pairs (step 9 feed) and new groups (this step) with p >= P_NEW_BUYER_MIN, and
              the pre-medtech leads, scored with their backtest rate
    Each row has p_call_12m, the incumbent fields where they exist, a deal score and a plain "why".

Buyer and company names only; no contact details are read or written (dataset terms).
Inputs: steps 6, 9, 10, 11, 16, 23. Runtime: about 5 minutes.

    Former code/25_new_groups_and_new_buyers.py."""
    n = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet",
                        columns=["pub", "kind", "buyer", "buyer_name", "country", "buyer_nuts2", "groups", "winners"])
    nb = n[["pub", "kind", "buyer", "buyer_name"]]
    e = n[["pub", "kind", "buyer", "groups"]].explode("groups").rename(columns={"groups": "cpv4"}).dropna(subset=["cpv4"])
    e = e[e.cpv4.isin(GROUPS)]
    first_buyer, last_buyer = e.groupby("buyer").pub.min(), e.groupby("buyer").pub.max()
    nat = national_history(n)
    inst = panel.load_inst()
    log(f"institution notices: {len(inst):,}")

    # coverage: what share of called pairs each type is
    cov = []
    for c in pd.date_range("2024-01-01", "2025-10-01", freq="QS"):
        fut = e[(e.kind == "call") & (e.pub >= c) & (e.pub < c + pd.Timedelta(days=365))].drop_duplicates(["buyer", "cpv4"])
        lastp = e[e.pub < c].groupby(["buyer", "cpv4"]).pub.max()
        known = pd.Series(pd.MultiIndex.from_frame(fut[["buyer", "cpv4"]]).map(lastp), index=fut.index) >= c - LOOKBACK
        newb = fut.buyer.map(first_buyer) >= c
        cov.append({"cutoff": str(c.date()), "pairs_called": int(len(fut)), "type1_known_pair": float(known.mean()),
                    "type2_known_buyer_new_group": float((~known & ~newb).mean()), "type3_buyer_first_seen_after_cutoff": float(newb.mean())})
    log("coverage", json.dumps(cov[-1]))

    # (a) type 2 dataset
    parts = []
    for c in CUTOFFS:
        r = rows_at(c, e, nb, nat, inst, first_buyer)
        parts.append(r)
        log(f"  {c.date()}: {len(r):,} new-group rows, call rate {r.y12.mean():.3f}")
    D = pd.concat(parts, ignore_index=True)
    val_info = None
    if common.SCHEME == "asis":
        tr = D[D.cutoff <= TRAIN_LAST]
        te = D[(D.cutoff >= TEST_FROM) & (D.cutoff <= TEST_TO)]
    else:
        lab = D[D.cutoff <= common.DATA_END - pd.DateOffset(months=12)]
        trm_, vam_, tem_, split_info = common.chrono_blocks(lab.cutoff, pd.DateOffset(months=12))
        tr, va, te = lab[trm_], lab[vam_], lab[tem_]
        grid = {}
        for it in (100, 300, 600):
            HGB_ROUNDS["max_iter"] = it
            grid[it] = float(average_precision_score(va.y12, hgb(0).fit(tr[FEATS2], tr.y12).predict_proba(va[FEATS2])[:, 1]))
        HGB_ROUNDS["max_iter"] = max(grid, key=grid.get)
        val_info = {"split": split_info, "avg_precision_by_rounds": grid, "chosen_rounds": HGB_ROUNDS["max_iter"]}
        log("type 2 validation", json.dumps(val_info))
    s = np.mean([hgb(k).fit(tr[FEATS2], tr.y12).predict_proba(te[FEATS2])[:, 1] for k in (0, 1, 2)], axis=0)
    te = te.assign(score=s)
    res2 = {"model": scores(te.y12, te.score, te.cutoff), "baseline_country_popularity": scores(te.y12, te.g_pop_country, te.cutoff),
            "baseline_basket": scores(te.y12, te.cf_mean, te.cutoff), "reliability": reliability(te.y12.values, te.score.values),
            "brier": float(brier_score_loss(te.y12, te.score)), "validation": val_info,
            "test_range": [str(te.cutoff.min().date()), str(te.cutoff.max().date())]}
    nbm = te.new_buyer.values
    res2["new_buyers_only"] = scores(te.y12[nbm], te.score[nbm], te.cutoff[nbm], k=100)
    # ablation: drop each family
    fam = {"basket": ["cf_mean", "cf_max", "cf_calls_12m"], "national": ["nat_group_3y", "nat_group_open_3y", "nat_buyer_3y"],
           "institution": ["i_build_36m", "i_maint_36m", "i_it_36m"]}
    res2["ablation_avg_precision"] = {}
    for k, cols in fam.items():
        fs = [f for f in FEATS2 if f not in cols]
        sk = hgb(0).fit(tr[fs], tr.y12).predict_proba(te[fs])[:, 1]
        res2["ablation_avg_precision"][f"without_{k}"] = float(average_precision_score(te.y12, sk))
    log("type 2 test", json.dumps({k: v for k, v in res2.items() if k not in ("reliability",)}, default=float))
    final2 = hgb(0).fit(D[D.cutoff < FEED_CUT - pd.DateOffset(years=1)][FEATS2], D[D.cutoff < FEED_CUT - pd.DateOffset(years=1)].y12)
    F2 = D[D.cutoff == FEED_CUT].copy()
    F2["p_call_12m"] = final2.predict_proba(F2[FEATS2])[:, 1]

    # (b) type 3 checks
    tp = pd.read_parquet(common.RESULTS / "quiet_pairs" / "test_predictions.parquet")
    tp["new_buyer"] = mago(tp.cutoff, tp.buyer.map(first_buyer)) < NEW_BUYER_M
    res3 = {"step11_pair_model_on_new_buyers": scores(tp.y12[tp.new_buyer], tp.score[tp.new_buyer], tp.cutoff[tp.new_buyer], k=100),
            "step11_pair_model_on_established": scores(tp.y12[~tp.new_buyer], tp.score[~tp.new_buyer], tp.cutoff[~tp.new_buyer], k=100)}
    beh = []
    for c in pd.date_range("2021-01-01", "2025-10-01", freq="QS"):
        act = e[(e.pub < c) & (e.pub >= c - LOOKBACK)].buyer.unique()
        fut = set(e[(e.kind == "call") & (e.pub >= c) & (e.pub < c + pd.Timedelta(days=365))].buyer)
        isnew = mago(c, pd.Series(first_buyer.reindex(act).values)) < NEW_BUYER_M
        called = np.array([b in fut for b in act])
        beh.append({"cutoff": c, "new": int(isnew.sum()), "new_call_rate": float(called[isnew.values].mean()),
                    "established_call_rate": float(called[~isnew.values].mean())})
    beh = pd.DataFrame(beh)
    res3["any_call_next_12m"] = {"new_buyers": float(np.average(beh.new_call_rate, weights=beh.new)),
                                 "established_buyers": float(beh.established_call_rate.mean())}
    yr_new = first_buyer[(first_buyer >= "2021-01-01") & (first_buyer < "2026-01-01")]
    ren = possible_renames(nb, first_buyer, last_buyer, yr_new.index)
    res3["new_buyers_2021_25"] = int(len(yr_new))
    res3["look_like_renames"] = float(len(ren) / max(len(yr_new), 1))
    pm = pd.concat([premedtech(inst, first_buyer, e, c).assign(cutoff=c) for c in pd.date_range("2021-01-01", "2025-10-01", freq="QS")])
    res3["premedtech_backtest"] = {"rows": int(len(pm)), "first_call_rate_12m": float(pm.y12.mean()),
                                   "by_signal": pm.groupby("signal").y12.agg(["size", "mean"]).round(4).to_dict("index")}
    log("type 3", json.dumps(res3, default=float))
    pm_rate = pm.groupby("signal").y12.mean()

    # (c) one list for 2027
    info = n.groupby("buyer").agg(buyer_name=("buyer_name", lambda s: s.value_counts().index[0]),
                                  country=("country", "first"), nuts2=("buyer_nuts2", "first"))
    top, sells, own, disp = market_context(n)
    names = {g: None for g in GROUPS}
    s3 = pd.read_csv(common.RESULTS / "step3" / "step3_tenders_2027.csv", dtype={"cpv_group": str})
    names = dict(zip(s3.cpv_group.str[:4], s3.cpv_group))
    new_now = first_buyer[mago(FEED_CUT, first_buyer) < NEW_BUYER_M].index
    ren_now = possible_renames(nb, first_buyer, last_buyer, new_now)

    def ctx(b, g, country):
        lead = top.get((country, g))
        ins = sorted(own.get(b, set()) & sells.get((country, g), set()))
        return lead, "; ".join(disp.get(x, x) for x in ins[:3]) or None

    # type 1
    t1 = s3[(s3.stage == "outstanding") & ((s3.p_incumbent_keeps_step3 < KEEP_MAX) | s3.p_incumbent_keeps_step3.isna())].copy()
    t1 = t1.merge(info.reset_index()[["buyer", "buyer_name", "country"]].drop_duplicates(["buyer_name", "country"]),
                  on=["buyer_name", "country"], how="left")
    t1["deal_type"] = "1 open renewal"
    t1["deal_score"] = t1.opportunity_score
    t1["why"] = ("call likely (" + t1.p_call_12m.round(2).astype(str) + "); incumbent " + t1.incumbent_step3.fillna("unknown")
                 + " keeps with p " + t1.p_incumbent_keeps_step3.round(2).astype(str))
    t1["market_leaders"] = t1.likely_suppliers_top5
    # type 2 (known buyers, not new)
    t2 = F2[(F2.p_call_12m >= P_NEW_GROUP_MIN) & ~F2.new_buyer].copy()
    # type 3: new buyers' panel pairs + new groups
    allp = pd.read_csv(common.RESULTS / "buyer_level" / "feed_2027_all_pairs.csv", dtype={"cpv_group": str})
    allp = allp.merge(info.reset_index()[["buyer", "buyer_name", "country"]].drop_duplicates(["buyer_name", "country"]),
                      on=["buyer_name", "country"], how="left")
    t3a = allp[allp.buyer.isin(new_now) & (allp.p_call_12m >= P_NEW_BUYER_MIN)].copy()
    t3a["cpv4"] = t3a.cpv_group.str[:4]
    t3b = F2[(F2.p_call_12m >= P_NEW_BUYER_MIN) & F2.new_buyer].copy()
    rows = []
    for df, kind in ((t2, "2 new category, known buyer"), (t3b, "3 new buyer")):
        for x in df.itertuples():
            co = x.buyer.split("|")[0]
            lead, ins = ctx(x.buyer, x.cpv4, co)
            why = (f"buyer active in {int(x.b_groups_active)} other groups, never this one; "
                   f"basket score {x.cf_mean:.2f}" + (f"; {int(x.nat_group_3y)} national records in this group" if x.nat_group_3y else "")
                   + (f"; {int(x.i_build_36m)} health-building notices" if x.i_build_36m else ""))
            rows.append({"deal_type": kind, "buyer": x.buyer, "cpv4": x.cpv4, "p_call_12m": x.p_call_12m,
                         "deal_score": x.p_call_12m, "why": why, "market_leaders": lead, "buyer_suppliers_in_group": ins})
    for x in t3a.itertuples():
        lead, ins = ctx(x.buyer, x.cpv4, x.country)
        rows.append({"deal_type": "3 new buyer", "buyer": x.buyer, "cpv4": x.cpv4, "p_call_12m": x.p_call_12m,
                     "deal_score": x.p_call_12m * (1 - (x.p_incumbent_keeps if pd.notna(x.p_incumbent_keeps) else 0)),
                     "why": f"first medtech notice {first_buyer[x.buyer].date()}; " + str(x.evidence),
                     "market_leaders": lead, "buyer_suppliers_in_group": ins})
    pmn = premedtech(inst, first_buyer, e, FEED_CUT)
    for b, x in pmn.iterrows():
        rows.append({"deal_type": "3 new buyer (no medtech notice yet)", "buyer": b, "cpv4": None,
                     "p_call_12m": float(pm_rate[x.signal]), "deal_score": float(pm_rate[x.signal]),
                     "why": f"{x.signal} notices on TED ({int(x.build)} building, {int(x.maint)} maintenance, {int(x.it)} IT), "
                            f"last {x['last'].date()}, no medtech notice yet", "market_leaders": None, "buyer_suppliers_in_group": None})
    R = pd.DataFrame(rows)
    R = R.join(info, on="buyer")
    R["buyer_name"] = R.buyer_name.fillna(R.buyer.str.split("|", n=1).str[1])
    R["country"] = R.country.fillna(R.buyer.str.split("|").str[0])
    R["cpv_group"] = R.cpv4.map(names).fillna(R.cpv4).fillna("any medtech")
    R["possible_earlier_name"] = R.buyer.map(ren_now)
    t1o = t1.assign(buyer_suppliers_in_group=None, possible_earlier_name=None)
    cols = ["deal_type", "buyer", "buyer_name", "country", "nuts2", "cpv_group", "p_call_12m", "deal_score", "why",
            "market_leaders", "buyer_suppliers_in_group", "possible_earlier_name"]
    t1o = t1o[["deal_type", "buyer", "buyer_name", "country", "nuts2", "cpv_group", "p_call_12m", "deal_score",
                                  "why", "market_leaders", "buyer_suppliers_in_group", "possible_earlier_name",
                                  "p_incumbent_keeps_step3", "p_new_supplier_wins", "single_bid_rate", "expected_window"]]
    deals = pd.concat([t1o, R[cols]], ignore_index=True).sort_values(["deal_type", "deal_score"], ascending=[True, False])
    deals.to_csv(OUT / "deals_2027.csv", index=False)
    F2.drop(columns=["y12"]).to_csv(OUT / "new_group_scores_2027.csv", index=False)
    counts = deals.deal_type.value_counts().to_dict()
    summary = {"coverage_of_called_pairs": cov, "type2_new_group_model": res2, "type3_new_buyers": res3,
               "deals_2027": counts, "thresholds": {"type1_keep_max": KEEP_MAX, "type2_p_min": P_NEW_GROUP_MIN,
                                                    "type3_p_min": P_NEW_BUYER_MIN}}
    (OUT / "deals_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("deals", counts)
