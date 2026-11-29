"""Incumbent model (TED only), challenge check and the 2027 call feed.

Stages (run with `python run.py <stage>`): build_feed, build_quiet_pairs.
"""
import json, os, pathlib, re, sys, unicodedata, warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from . import common
from sklearn.metrics import average_precision_score, roc_auc_score


# ----------------------------------------------------------------------------------------------------
# build_feed  (was code/09_incumbents_and_feed.py)
# ----------------------------------------------------------------------------------------------------
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = common.RESULTS / "buyer_level"
CH = ROOT.parent / "data/win-before-the-tender-drops/data/notices.parquet"
THRESH_CALL, THRESH_KEEP = 0.5, 0.5
CPV_LABEL = {"3300": "medical equipment, pharma and personal care (general)", "3310": "medical equipment",
             "3311": "imaging (X-ray, MRI, CT, ultrasound)", "3312": "recording and exploration",
             "3313": "dental", "3314": "medical consumables", "3315": "radiotherapy and therapy devices",
             "3316": "operating techniques", "3317": "anaesthesia and resuscitation", "3318": "functional support",
             "3319": "miscellaneous medical devices"}
ISO_FIX = {"GR": "EL", "UK": "GB"}


def norm(s):
    if not isinstance(s, str):
        return None
    s = unicodedata.normalize("NFKD", s.replace("&quot;", '"').replace("&amp;", "&"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip() or None


def norm_company(s):
    s = norm(s)
    if not s:
        return None
    s = re.sub(r"\b(sp z o o|s r o|spa|s p a|srl|s r l|gmbh|ag|ab|oy|oyj|as|a s|sa|s a|bv|b v|nv|n v|ltd|limited|"
               r"inc|sas|sarl|kft|zrt|d o o|doo|uab|sia|ou|aps|asa|plc|co kg|kg|se)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip() or None


def hgb(seed=0, **kw):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                          l2_regularization=1.0, categorical_features="from_dtype",
                                          random_state=seed, **kw)


# ---------------- (a) incumbent model ----------------
def award_table(notices):
    a = notices[(notices.kind == "award") & notices.winners.apply(lambda w: w is not None and len(w) > 0)]
    a = a[["buyer", "groups", "pub", "winners", "single_bid"]].explode("groups").explode("winners")
    a["supplier"] = a.winners.apply(norm_company)
    a["supplier_display"] = a.winners.str.replace("&quot;", '"').str.replace("&amp;", "&").str.strip()
    a = a.dropna(subset=["supplier"]).rename(columns={"groups": "cpv4"})
    a["pair"] = a.buyer + "#" + a.cpv4
    return a.drop_duplicates(["pair", "pub", "supplier"]).sort_values("pub").reset_index(drop=True)


class Network:
    """Time-indexed buyer-supplier graph, so each feature 'before time t' is a binary search."""
    def __init__(self, a):
        first = lambda keys: a.groupby(keys).pub.min().reset_index()
        bs = first(["buyer", "supplier"])
        self.sup_buyers = {k: np.sort(v.pub.values) for k, v in bs.groupby("supplier")}
        self.buy_sups = {k: np.sort(v.pub.values) for k, v in bs.groupby("buyer")}
        w = a.drop_duplicates(["buyer", "supplier", "pub"])
        self.wins_bs = {k: np.sort(v.pub.values) for k, v in w.groupby(["buyer", "supplier"])}

    @staticmethod
    def before(arr, t):
        return int(np.searchsorted(arr, np.datetime64(t), side="left")) if arr is not None else 0

    def features(self, hp, buyer, supplier, t):
        """hp: the pair's awards strictly before t."""
        n_awards = hp.pub.nunique()
        wins = hp.loc[hp.supplier == supplier, "pub"]
        return dict(f_prior_wins=wins.nunique(), f_share=wins.nunique() / max(n_awards, 1), f_pair_awards=n_awards,
                    f_pair_suppliers=hp.supplier.nunique(),
                    f_wins_at_buyer=self.before(self.wins_bs.get((buyer, supplier)), t),
                    f_buyer_suppliers=self.before(self.buy_sups.get(buyer), t),
                    f_supplier_buyers=self.before(self.sup_buyers.get(supplier), t),
                    f_months_since_win=(t - wins.max()).days / 30.44 if len(wins) else np.nan,
                    f_single_bid_rate=hp.single_bid.mean())


def incumbent_dataset(a, net):
    rows = []
    for pair, g in a.groupby("pair"):
        pubs = np.sort(g.pub.unique())
        for t in pubs[1:]:
            hp = g[g.pub < t]
            inc = hp.supplier.value_counts().index[0]
            f = net.features(hp, g.buyer.iloc[0], inc, pd.Timestamp(t))
            f.update(pair=pair, pub=pd.Timestamp(t), incumbent=inc, y=int(inc in set(g.loc[g.pub == t, "supplier"])))
            rows.append(f)
    return pd.DataFrame(rows)


def incumbent_model(a, net):
    ds = incumbent_dataset(a, net)
    F = [c for c in ds if c.startswith("f_")]
    tr, te = ds[ds.pub < "2025-09-01"], ds[ds.pub >= "2025-09-01"]
    m = hgb(0).fit(tr[F], tr.y)
    s = m.predict_proba(te[F])[:, 1]
    base = te.f_share.values  # baseline: the incumbent's historical share alone
    res = dict(rows_train=len(tr), rows_test=len(te), keep_rate_test=te.y.mean(),
               auc=roc_auc_score(te.y, s), avg_precision=average_precision_score(te.y, s),
               auc_share_baseline=roc_auc_score(te.y, base))
    return hgb(0).fit(ds[F], ds.y), F, res


def current_incumbents(a, net, model, F, at):
    out = []
    for pair, hp in a[a.pub < at].groupby("pair"):
        inc = hp.supplier.value_counts().index[0]
        f = net.features(hp, hp.buyer.iloc[0], inc, at)
        f.update(pair=pair, incumbent=hp.loc[hp.supplier == inc, "supplier_display"].value_counts().index[0],
                 incumbent_last_win=hp.loc[hp.supplier == inc, "pub"].max().date())
        out.append(f)
    df = pd.DataFrame(out)
    df["p_incumbent_keeps"] = model.predict_proba(df[F])[:, 1]
    return df


# ---------------- (b) challenge check ----------------
def challenge_pairs():
    n = pd.read_parquet(CH, columns=["notice_type", "published_at", "source", "country", "buyer_name", "cpv_codes"])
    n = n[n.notice_type == "competition"].copy()
    n["groups"] = n.cpv_codes.apply(lambda cs: sorted({("3300" if c == "33000000" else c[:4]) for c in (cs if cs is not None else [])
                                                       if c.startswith("331") or c == "33000000"}))
    n = n[n.groups.str.len() > 0].explode("groups")
    n["country"] = n.country.replace(ISO_FIX)
    n["pair"] = n.country.fillna("XX") + "|" + n.buyer_name.apply(norm).fillna("") + "#" + n.groups
    n["pub"] = n.published_at.dt.tz_localize(None)
    return n


def challenge_check(p, cols, cut="2026-04-01"):
    c = pd.Timestamp(cut)
    tr = p[(p.cutoff >= "2019-01-01") & (p.cutoff <= c - pd.DateOffset(months=6))]
    te = p[p.cutoff == c].copy()
    te["s"] = np.mean([hgb(s).fit(tr[cols], tr.y6).predict_proba(te[cols])[:, 1] for s in (0, 1, 2)], axis=0)
    ch = challenge_pairs()
    w = ch[(ch.pub >= c) & (ch.pub < c + pd.DateOffset(months=6))]
    buyers = set(ch.pair.str.split("#").str[0])
    te["challenge_buyer"] = te.buyer.isin(buyers)
    te["challenge_call"] = te.pair.isin(set(w.pair))
    sub = te[te.challenge_buyer]
    out = {"cutoff": cut, "challenge_calls_in_window": int(w.pair.nunique()),
           "share_of_challenge_calls_from_known_pairs": float(w.drop_duplicates("pair").pair.isin(set(te.pair)).mean()),
           "share_known_ted_source": float(w[w.source == "ted"].drop_duplicates("pair").pair.isin(set(te.pair)).mean()),
           "share_known_national_source": float(w[w.source != "ted"].drop_duplicates("pair").pair.isin(set(te.pair)).mean()),
           "challenge_buyer_pairs_scored": int(len(sub))}
    if sub.challenge_call.nunique() == 2:
        out.update(auc_on_challenge_buyers=roc_auc_score(sub.challenge_call, sub.s),
                   avg_precision_on_challenge_buyers=average_precision_score(sub.challenge_call, sub.s),
                   base_rate=float(sub.challenge_call.mean()),
                   precision_top100=float(sub.nlargest(100, "s").challenge_call.mean()),
                   auc_freq_baseline=roc_auc_score(sub.challenge_call, sub.A_calls_3y - 0.001 * sub.A_months_since_call.fillna(999)),
                   # ceiling: score with what TED itself shows happened (perfect foresight on TED). The sample covers
                   # each buyer's calls only partly, so even this cannot rank the sample's calls perfectly
                   auc_ceiling_ted_truth=roc_auc_score(sub.challenge_call, sub.y6),
                   auc_model_vs_ted_truth_same_pairs=roc_auc_score(sub.y6, sub.s))
        nat = w[w.source != "ted"].pair
        sn = sub[~sub.pair.isin(set(w[w.source == "ted"].pair))]
        if sn.pair.isin(set(nat)).nunique() == 2:
            out["auc_national_only_calls"] = roc_auc_score(sn.pair.isin(set(nat)), sn.s)
    return out


# ---------------- (c) feed ----------------
def window_and_evidence(r):
    ev = []
    if pd.notna(r.A_months_to_contract_end) and -3 <= r.A_months_to_contract_end <= 15:
        end = r.cutoff + pd.DateOffset(months=int(round(r.A_months_to_contract_end)))
        ev.append(f"contract ends about {end:%Y-%m}")
        start = end - pd.DateOffset(months=9)  # re-tender typically 6-12 months before expiry (industry guidance)
        win = f"{max(start, r.cutoff):%Y-%m} to {max(end - pd.DateOffset(months=3), r.cutoff + pd.DateOffset(months=3)):%Y-%m}"
    elif pd.notna(r.A_due_in_months):
        mid = r.cutoff + pd.DateOffset(months=int(max(round(r.A_due_in_months), 0)))
        win = f"{max(mid - pd.DateOffset(months=3), r.cutoff):%Y-%m} to {mid + pd.DateOffset(months=3):%Y-%m}"
    else:
        win = "within 12 months"
    if pd.notna(r.A_median_gap) and r.A_calls_all >= 2:
        ev.append(f"buys about every {r.A_median_gap:.0f} months, last call {r.A_months_since_call:.0f} months ago")
    if r.Bd_pins_12m:
        ev.append(f"{int(r.Bd_pins_12m)} PIN or consultation in the last 12 months")
    if r.Bd_changes_12m >= 2:
        ev.append(f"{int(r.Bd_changes_12m)} modifications or corrections in 12 months")
    if r.Bd_direct_12m:
        ev.append("direct award (VEAT) in the last 12 months")
    if r.A_imaging_7_10y and r.cpv4 == "3311":
        ev.append("imaging bought 7-10 years ago (replacement cycle)")
    if r.Bd_eu_funds_any:
        ev.append("EU-funded notices")
    return win, "; ".join(ev)


CALL_MODEL = os.environ.get("CALL_MODEL", "third")   # "third" (default) or "iter1" (this module's own model)


def third_iteration_call_model(te, cutoff):
    """Whiteboard step 2 with the third-iteration call forecaster (third-iteration/forecast/live.py).

    For every pair the forecaster scores at the cutoff, p_call_6m / p_call_12m become its probabilities, the
    expected window becomes the central 80% of its month-by-month timing distribution, and the evidence starts with
    the dated TED notices behind its forecast. This module's own probabilities stay in p_call_*_iter1. Pairs the
    forecaster does not score (not active in its 6-year universe) keep this module's values. On the same 2025 rows
    the forecaster scores AUC 0.885 / AP 0.727 against 0.883 / 0.724 for this module's model (12 months), and adds
    1- and 3-month probabilities and the month. Set CALL_MODEL=iter1 to switch it off."""
    te = te.copy()
    te["p_call_6m_iter1"], te["p_call_12m_iter1"] = te.p_call_6m, te.p_call_12m
    te["p_call_1m"], te["p_call_3m"], te["most_likely_month"] = np.nan, np.nan, None
    te["call_model"] = "iteration 1"
    if CALL_MODEL != "third":
        return te
    sys.path.insert(0, str(common.ROOT.parent / "third-iteration" / "forecast"))
    try:
        import live
        s = live.score(f"{cutoff:%Y-%m}")
    except Exception as e:  # missing lightgbm, model files or panel: keep iteration 1 rather than lose the feed
        print(f"third-iteration call model unavailable ({type(e).__name__}: {e}); keeping iteration 1", flush=True)
        return te
    m = te[["pair"]].merge(s.drop(columns=[c for c in s if c.startswith("p_month_")]), on="pair", how="left")
    have = m.p_call_12m.notna().to_numpy()
    print(f"third-iteration call model scores {have.sum()} of {len(te)} pairs; the rest keep iteration 1", flush=True)
    for col in ("p_call_1m", "p_call_3m", "p_call_6m", "p_call_12m", "most_likely_month"):
        te.loc[have, col] = m.loc[have, col].to_numpy()
    te.loc[have, "expected_window"] = (m.window_start + " to " + m.window_end)[have].to_numpy()
    te.loc[have, "call_model"] = "third iteration"
    # dated evidence for the pairs the later steps keep (p12 >= 0.3, the early-warning cut)
    need = s.pair.isin(set(te.pair[have & (te.p_call_12m >= 0.3).to_numpy()]))
    if need.any():
        why = live.evidence_text(s, need).rename("why3")
        w = te[["pair"]].merge(pd.DataFrame({"pair": s.pair[need], "why3": why}), on="pair", how="left").why3
        old = te.evidence.fillna("")
        te["evidence"] = np.where(w.notna(), w.fillna("") + np.where(old != "", "; " + old, ""), te.evidence)
    return te


def feed(p, cols, inc):
    c = pd.Timestamp("2026-12-01")
    te = p[p.cutoff == c].copy()
    for y, months in (("y12", 12), ("y6", 6)):
        tr = p[(p.cutoff >= "2019-01-01") & (p.cutoff <= c - pd.DateOffset(months=months + 1))]
        te[f"p_call_{months}m"] = np.mean([hgb(s).fit(tr[cols], tr[y]).predict_proba(te[cols])[:, 1] for s in (0, 1, 2)], axis=0)
    te = te.merge(inc[["pair", "incumbent", "incumbent_last_win", "p_incumbent_keeps", "f_single_bid_rate"]],
                  on="pair", how="left")
    we = te.apply(window_and_evidence, axis=1, result_type="expand")
    te["expected_window"], te["evidence"] = we[0], we[1]
    te = third_iteration_call_model(te, c)
    te["stage"] = np.where(te.p_call_12m < THRESH_CALL, "below threshold",
                           np.where(te.p_incumbent_keeps >= THRESH_KEEP, "incumbent renewal", "outstanding"))
    keep_rate = inc.p_incumbent_keeps.mean()
    te["opportunity_score"] = te.p_call_12m * (1 - te.p_incumbent_keeps.fillna(keep_rate))
    ch = challenge_pairs()
    te["buyer_in_challenge_data"] = te.buyer.isin(set(ch.pair.str.split("#").str[0]))
    te["cpv_group"] = te.cpv4 + " " + te.cpv4.map(CPV_LABEL).fillna("")
    te["quiet_pair"] = te.A_calls_1y == 0  # no call in the last 12 months: the early warnings
    out = te[["buyer_name", "country", "buyer_nuts2", "cpv_group", "p_call_6m", "p_call_12m", "expected_window",
              "evidence", "stage", "incumbent", "incumbent_last_win", "p_incumbent_keeps", "f_single_bid_rate",
              "opportunity_score", "quiet_pair", "buyer_in_challenge_data",
              "call_model", "p_call_1m", "p_call_3m", "most_likely_month", "p_call_6m_iter1", "p_call_12m_iter1"]].rename(columns={"f_single_bid_rate": "single_bid_rate",
                                                                                "buyer_nuts2": "nuts2"})
    return out.sort_values("opportunity_score", ascending=False)


def build_feed():
    """Refinement step 9: whiteboard step 3 (filter, match, label incumbents) and the output feed, plus a check
against the challenge sample.

(a) Incumbent model, after the OECD OPSI Greece approach: for each award in a buyer x CPV group pair that had
    an earlier award, does the pair's main earlier supplier win again? Features are buyer-supplier network
    features: the supplier's earlier wins and share in the pair, its wins at the buyer in other groups, its
    number of buyers (preferential attachment), the buyer's number of suppliers, the pair's single-bid rate.
    Awards with winner names exist on TED only from eForms (about Nov 2023), so it trains on 2023-11..2025-08
    and tests on 2025-09..2026-11.
(b) Challenge check: score every pair at cutoff 2026-04-01 with the 6-month model (trained on cutoffs whose
    windows closed before that), then ask how well it ranks the challenge sample's medtech calls of
    2026-04..2026-09, split into calls TED also has and national-only calls (an out-of-source test).
(c) Feed for 2027 (cutoff 2026-12-01): probability of a call in 6 and 12 months, expected window, evidence,
    incumbent and its chance to keep the contract, single-bid history, and the whiteboard's stage:
      below threshold (p12 < 0.5, the board's standing guess) -> dropped
      incumbent renewal (p_keep >= 0.5) -> reported only (board's standing guess), not passed to matching
      outstanding -> passed on to supplier matching (whiteboard step 4, not built yet)
    Early warnings: quiet pairs (no call in 12 months) with p12 >= 0.3, i.e. calls the market is not expecting.
    The 0.3 cut is a guess: quiet pairs have a 9% base rate, and in the 2025 backtest about half of the
    top-ranked quiet pairs did publish a call.
    Buyer names only; no contact details are read or written (dataset terms).

    Former code/09_incumbents_and_feed.py."""
    notices = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet")
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    p["A_country"] = p.A_country.astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    cols = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    summary = json.loads((RES / "model_summary.json").read_text()) if (RES / "model_summary.json").exists() else {}

    a = award_table(notices)
    net = Network(a)
    m_inc, F, inc_res = incumbent_model(a, net)
    print("incumbent model", {k: round(v, 3) if isinstance(v, float) else v for k, v in inc_res.items()})
    inc = current_incumbents(a, net, m_inc, F, pd.Timestamp("2026-12-01"))

    chk = challenge_check(p, cols)
    print("challenge check", {k: round(v, 3) if isinstance(v, float) else v for k, v in chk.items()})

    f = feed(p, cols, inc)
    f.to_csv(RES / "feed_2027_all_pairs.csv", index=False)
    probable = f[f.stage != "below threshold"]
    probable.to_csv(RES / "feed_2027_probable.csv", index=False)
    probable[probable.buyer_in_challenge_data].to_csv(RES / "feed_2027_challenge_buyers.csv", index=False)
    early = f[f.quiet_pair & (f.p_call_12m >= 0.3) & (f.stage != "incumbent renewal")]
    early.to_csv(RES / "feed_2027_early_warnings.csv", index=False)
    stages = f.stage.value_counts().to_dict()
    print("feed stages", stages)
    print(probable[probable.stage == "outstanding"].head(15).to_string())
    summary.update(incumbent_model=inc_res, challenge_check=chk, feed_stages=stages,
                   feed_probable_challenge_buyers=int(probable.buyer_in_challenge_data.sum()),
                   feed_early_warnings=int(len(early)))
    (RES / "model_summary.json").write_text(json.dumps(summary, indent=2, default=float))


# ----------------------------------------------------------------------------------------------------
# build_quiet_pairs  (was the data half of code/15_build_quiet_pairs_page.py)
# ----------------------------------------------------------------------------------------------------
def build_quiet_pairs():
    """List every quiet pair for 2027: results/buyer_level/quiet_pairs_2027.csv.

A quiet pair is a buyer x CPV group with no medtech call in the 12 months before the 1 Dec 2026 cutoff.
For each one: the 2027 chance of a call (step 9's model), whether the whole buyer is silent in medtech or
still buys in other groups, the buyer type, how long the pair has been silent, its call history, and the
institution signals from steps 10-12 (health building works, equipment maintenance, hospital IT, EU funds)."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = ROOT / "results" / "buyer_level"
    f = pd.read_csv(RES / "feed_2027_all_pairs.csv")
    f = f[f.quiet_pair].copy()
    f["cpv4"] = f.cpv_group.str[:4]
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    p = p[p.cutoff == "2026-12-01"][["pair", "buyer_name", "country", "cpv4", "A_months_since_call", "A_calls_all",
                                     "A_months_since_any", "A_buyer_calls_12m", "Bd_months_since_pin"]]
    i = pd.read_parquet(ROOT / "data" / "panel_institution.parquet")
    i = i[i.cutoff == "2026-12-01"].drop(columns=["buyer", "cutoff"])
    q = f.merge(p, on=["buyer_name", "country", "cpv4"], how="left").merge(i, on="pair", how="left")
    q["buyer_state"] = np.where(q.A_buyer_calls_12m > 0, "Active in other groups", "Silent in all medtech")
    TYPE = {"other": "Other or unknown", "hospital": "Hospital", "university hospital": "University hospital",
            "central purchasing": "Central purchasing", "regional health authority": "Regional health authority",
            "municipality": "Municipality", "university or research": "University or research",
            "defence or ministry": "Defence or ministry"}
    q["buyer_type"] = q.I_type.map(TYPE).fillna("Other or unknown")

    def inst(r):
        out = []
        if r.I_build_calls + r.I_build_awards > 0:
            out.append(f"health building works in 3 y ({int(r.I_build_calls)} calls, {int(r.I_build_awards)} awards)")
        if r.I_maint_ends_next12 > 0:
            out.append("equipment maintenance contract ends within 12 months")
        if r.I_maint_calls + r.I_maint_awards > 0:
            out.append(f"equipment maintenance tendered in 2 y ({int(r.I_maint_calls + r.I_maint_awards)})")
        if r.I_it_calls + r.I_it_awards > 0:
            out.append(f"hospital IT tendered in 2 y ({int(r.I_it_calls + r.I_it_awards)})")
        if r.I_eu_funds > 0:
            out.append("EU-funded building, maintenance or IT notice")
        return "; ".join(out)
    q["institution_signals"] = q.apply(inst, axis=1)
    q = q.sort_values("p_call_12m", ascending=False).reset_index(drop=True)
    cols = ["buyer_name", "country", "nuts2", "cpv_group", "buyer_type", "buyer_state", "p_call_12m", "p_call_6m",
            "A_months_since_call", "A_calls_all", "A_months_since_any", "A_buyer_calls_12m", "institution_signals",
            "expected_window", "evidence", "stage", "incumbent", "p_incumbent_keeps", "single_bid_rate",
            "buyer_in_challenge_data"]
    out = q[cols].rename(columns={"A_months_since_call": "months_since_pair_call", "A_calls_all": "pair_calls_history",
                                  "A_months_since_any": "months_since_pair_notice",
                                  "A_buyer_calls_12m": "buyer_calls_other_groups_12m"})
    out.to_csv(RES / "quiet_pairs_2027.csv", index=False)
    return out
