"""Whiteboard step 4: match the outstanding tenders to suppliers.

The board: "for each outstanding tender, a cascade scores how relevant it is to each supplier's profile:
products, certificates, countries and size. Cheap filter first (CPV, country, value range), then LLM agents for
fit and eligibility, then a final relevance score" (after Tikshaev and Sidorov 2026), evaluated with
"precision at k on a time-based split", since the authors give no evidence of ranking accuracy.

Built here as:
  1. Cheap filter. Candidates for a tender (buyer b, CPV group g, country c): every supplier among the top
     TOP_MARKET in g in c over 5 years, b's top 25 suppliers in any group, and the pair's earlier winners
     (step 3's candidate builder with a wider market list). Value range is not used: TED gives award values
     only for some eForms notices.
  2. Fit and eligibility, as features (a deterministic stand-in for the LLM agents, which would need the call
     text; a predicted call has none yet):
       products     the supplier's wins in g and in its other groups, in c and Europe-wide
       countries    countries the supplier has won in; whether it already supplies b
       size         its buyers and wins (degree), recent activity
       certificates EUDAMED: whether the supplier's name matches an active actor (manufacturer, importer,
                    authorised representative), and one in c. Certificates themselves are not public in the
                    API (see README), so this is registration, not certification
       content      title fit: TF-IDF cosine between the pair's earlier call titles and the titles of the
                    supplier's won contracts in c (eForms titles, from about Nov 2023)
  3. Relevance score: XGBoost on step 3's link features plus the fit features (label: the supplier wins the
     award), then a logistic blend with title fit fitted on the validation block (titles are too recent for
     the training block to learn them).

Evaluation (test block of the scheme in common.py; awards scored with the graph HORIZON before them):
  supplier view  for each supplier with a test win, rank the test awards it was a candidate for; precision
                 and recall at 10, averaged over suppliers; also for "new to the pair" matches only, the case
                 step 4 is for (the supplier had no earlier win in the pair)
  tender view    for awards won by a supplier new to the pair: is that winner among the top 10 newcomers?
  Baseline: market share in country x group (then wins at the buyer).

2027 output (cutoff 2026-12-01), for the deals of types 1-3 with a CPV group (results/deals/deals_2027.csv):
  step4_matches_2027.csv   per tender, the top 10 suppliers with relevance, flags and a reason
  step4_supplier_feed_2027.csv  per supplier, its top 25 tenders where it is NOT the incumbent, ranked by
                           p(call) x relevance: the feed a company would see
Company and buyer names only; no contact details (dataset terms)."""
import json, sys, warnings
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from . import common
from . import incumbents as inc

warnings.filterwarnings("ignore")
OUT = common.RESULTS / "step4"
OUT.mkdir(parents=True, exist_ok=True)
TOP_MARKET_STEP4 = 60
K = 10
FIT_FEATS = ["f_sup_groups", "f_sup_countries", "f_sup_wins_g_eu", "f_sup_wins_other_g_c", "f_eu_any", "f_eu_mf",
             "f_eu_in_country", "f_title_sim", "f_has_title"]
FEATS4 = inc.FEATS + FIT_FEATS
log = inc.log


# ---------------- fit features ----------------
def eudamed_index():
    a = pd.read_parquet(common.DATA / "eudamed_actors.parquet", columns=["name", "actor_type", "status", "country"])
    a = a[a.status == "Active"].assign(supplier=lambda x: x.name.map(inc.norm_supplier)).dropna(subset=["supplier"])
    g = a.groupby("supplier")
    return pd.DataFrame({"eu_mf": g.actor_type.apply(lambda s: int((s == "Manufacturer").any())),
                         "eu_countries": g.country.agg(lambda s: frozenset(s))})


class Titles:
    """TF-IDF over eForms call and award titles. Fitted once on all titles: unsupervised, no labels, so it adds
    no label leakage (the vocabulary and idf weights do see future titles)."""

    def __init__(self, n):
        t = n[n.title.notna() & n.kind.isin(["call", "award"])][["pub", "kind", "buyer", "country", "groups", "title", "winners"]]
        t = t.reset_index(drop=True)
        self.X = TfidfVectorizer(min_df=3, max_df=0.3, ngram_range=(1, 2), sublinear_tf=True,
                                 max_features=300_000).fit_transform(t.title.str.lower())
        t["row"] = np.arange(len(t))
        c = t[t.kind == "call"].explode("groups").dropna(subset=["groups"])
        self.calls = pd.DataFrame({"row": c.row, "key": c.buyer + "#" + c.groups, "pub": c.pub})
        a = t[t.kind == "award"].explode("winners").dropna(subset=["winners"])
        a = a.assign(supplier=a.winners.map(inc.norm_supplier)).dropna(subset=["supplier"])
        self.awards = pd.DataFrame({"row": a.row, "key": a.supplier + "|" + a.country.fillna("XX"), "pub": a.pub})

    def _profiles(self, rows, keys):
        idx = pd.Index(keys.unique())
        M = sparse.csr_matrix((np.ones(len(rows)), (idx.get_indexer(keys), rows)), shape=(len(idx), self.X.shape[0]))
        P = M @ self.X
        norm = np.sqrt(np.asarray(P.multiply(P).sum(axis=1)).ravel())
        return idx, sparse.diags(1 / np.maximum(norm, 1e-12)) @ P

    def sim(self, c, snap):
        """Cosine between the pair's call titles and the supplier's won titles in the country, before snap."""
        pk = c.buyer + "#" + c.cpv4
        sk = c.supplier + "|" + c.country
        pc = self.calls[(self.calls.pub < snap) & self.calls.key.isin(set(pk))]
        sa = self.awards[(self.awards.pub < snap) & self.awards.key.isin(set(sk))]
        out = np.full(len(c), np.nan)
        if pc.empty or sa.empty:
            return out
        pi, P = self._profiles(pc.row.values, pc.key)
        si, S = self._profiles(sa.row.values, sa.key)
        a, b = pi.get_indexer(pk), si.get_indexer(sk)
        ok = (a >= 0) & (b >= 0)
        if ok.any():
            out[ok] = np.asarray(P[a[ok]].multiply(S[b[ok]]).sum(axis=1)).ravel()
        return out


def add_fit_features(c, e, snap, eud, titles):
    H = e[(e.date < snap) & ((e.src != "national") | (e.date < snap - pd.DateOffset(months=inc.NATIONAL_LAG_M)))]
    H = H[H.date >= snap - pd.DateOffset(years=inc.MARKET_YEARS)]
    sg = H.groupby("supplier").agg(f_sup_groups=("cpv4", "nunique"), f_sup_countries=("country", "nunique"))
    g_eu = H.groupby(["supplier", "cpv4"]).date.nunique().rename("f_sup_wins_g_eu")
    c_all = H.groupby(["supplier", "country"]).date.nunique()
    c_g = H.groupby(["supplier", "country", "cpv4"]).date.nunique()
    c = c.join(sg, on="supplier").join(g_eu, on=["supplier", "cpv4"])
    tot_c = pd.MultiIndex.from_arrays([c.supplier, c.country]).map(c_all)
    in_g = pd.MultiIndex.from_arrays([c.supplier, c.country, c.cpv4]).map(c_g)
    c["f_sup_wins_other_g_c"] = np.nan_to_num(np.asarray(tot_c, dtype=float)) - np.nan_to_num(np.asarray(in_g, dtype=float))
    c[["f_sup_groups", "f_sup_countries", "f_sup_wins_g_eu"]] = c[["f_sup_groups", "f_sup_countries", "f_sup_wins_g_eu"]].fillna(0)
    c["f_eu_any"] = c.supplier.isin(eud.index).astype(int)
    c["f_eu_mf"] = c.supplier.map(eud.eu_mf).fillna(0).astype(int)
    ec = c.supplier.map(eud.eu_countries)
    c["f_eu_in_country"] = [int(isinstance(s, frozenset) and k in s) for s, k in zip(ec, c.country)]
    c["f_title_sim"] = titles.sim(c, snap)
    c["f_has_title"] = c.f_title_sim.notna().astype(int)
    return c


def build(e, ev, eud, titles):
    parts = []
    for snap, g in ev.groupby("snap"):
        c = inc.candidates_and_features(e, g, snap)
        c = add_fit_features(c, e, snap, eud, titles)
        w = g[["qid", "winners"]].explode("winners").rename(columns={"winners": "supplier"}).assign(y=1)
        c = c.merge(w, on=["qid", "supplier"], how="left")
        c["y"] = c.y.fillna(0).astype(int)
        parts.append(c)
        log(f"  snapshot {snap.date()}: {len(g):,} awards, {len(c):,} candidate rows")
    d = pd.concat(parts, ignore_index=True)
    return d.merge(ev[["qid", "date", "src"]], on="qid")


# ---------------- evaluation ----------------
def supplier_view(d, s, newcomers_only):
    x = d.assign(s=s)
    if newcomers_only:
        x = x[x.f_pair_wins == 0]
    wins = x.groupby("supplier").y.sum()
    x = x[x.supplier.isin(wins[wins > 0].index)]
    x["rk"] = x.groupby("supplier").s.rank(ascending=False, method="first")
    top = x[x.rk <= K].groupby("supplier").y.agg(["sum", "size"])
    return {"suppliers": int(len(top)), f"precision_at_{K}": float((top["sum"] / top["size"]).mean()),
            f"recall_at_{K}": float((top["sum"] / wins.reindex(top.index)).mean()),
            "base_rate": float(x.y.mean())}


def tender_view(d, s):
    """Awards won by a supplier new to the pair: is a winner among the top K newcomers?"""
    x = d[d.f_pair_wins == 0].assign(s=s[(d.f_pair_wins == 0).values])
    won = x.groupby("qid").y.max()
    x = x[x.qid.isin(won[won == 1].index)]
    x["rk"] = x.groupby("qid").s.rank(ascending=False, method="first")
    best = x[x.y == 1].groupby("qid").rk.min()
    return {"awards_with_newcomer_winner_in_candidates": int(len(best)), f"hit_at_{K}": float((best <= K).mean()),
            "mrr": float((1 / best).mean())}


def all_views(d, s):
    return {"supplier_all": supplier_view(d, s, False), "supplier_newcomer": supplier_view(d, s, True),
            "tender_newcomer": tender_view(d, s), "auc_rows": float(roc_auc_score(d.y, s)),
            "avg_precision_rows": float(average_precision_score(d.y, s))}


def blend_fit(p, d):
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    return np.c_[lg, d.f_title_sim.fillna(0).values, d.f_has_title.values]


def match_suppliers():
    """Whiteboard step 4 (see the module docstring). Usage: python run.py match_suppliers [n_train] [n_val] [n_test]."""
    a = sys.argv[1:]
    n_tr, n_va, n_te = (int(a[i]) if len(a) > i else dflt for i, dflt in enumerate((40_000, 15_000, 20_000)))
    rng = np.random.default_rng(0)
    pick = lambda x, k: x.iloc[rng.choice(len(x), size=min(k, len(x)), replace=False)]
    inc.TOP_MARKET = TOP_MARKET_STEP4
    n = pd.read_parquet(common.DATA / "ted_buyer_notices.parquet")
    e = inc.edges(n)
    ev = inc.award_events(e)
    ev = ev[(ev.date >= "2019-01-01") & (ev.date < inc.FEED_CUT)]
    if common.SCHEME == "asis":
        trm = ev.date < inc.TEST_START - inc.HORIZON
        vam = (ev.date >= inc.TEST_START - inc.HORIZON) & (ev.date < inc.TEST_START) & (ev.src == "ted")
        tem = (ev.date >= inc.TEST_START) & (ev.src == "ted")
        info = {"scheme": "asis", "validation": "TED awards in the purge gap before the test (not used to train)",
                "test_start": str(inc.TEST_START.date())}
    else:
        trm, vam, tem, info = common.chrono_blocks(ev.date, pd.DateOffset(months=3 * inc.HORIZON_Q + 3))
        info["scheme"] = "70_15_15"
    tr_ev, va_ev, te_ev = pick(ev[trm], n_tr), pick(ev[vam], n_va), pick(ev[tem], n_te)
    log(f"step 4 awards: train {len(tr_ev):,}, validation {len(va_ev):,}, test {len(te_ev):,}", json.dumps(info))
    eud = eudamed_index()
    titles = Titles(n)
    d = build(e, pd.concat([tr_ev, va_ev, te_ev]).sort_values("date"), eud, titles)
    TR, VA, TE = (d.qid.isin(set(x.qid)) for x in (tr_ev, va_ev, te_ev))
    log(f"EUDAMED match: {d[TE].drop_duplicates('supplier').f_eu_any.mean():.3f} of test candidate suppliers")

    fit = lambda cols, seed: inc.xgb(seed).fit(d[TR][cols], d[TR].y)
    models = {"link features (step 3)": inc.FEATS, "link + fit features": FEATS4}
    res = {"split": info, "candidate_recall_test": float(d[TE].groupby("qid").y.max().mean())}
    scores_te, scores_va = {}, {}
    for name, cols in models.items():
        ms = [fit(cols, k) for k in (0, 1, 2)]
        scores_te[name] = np.mean([m.predict_proba(d[TE][cols])[:, 1] for m in ms], axis=0)
        scores_va[name] = np.mean([m.predict_proba(d[VA][cols])[:, 1] for m in ms], axis=0)
        res[name] = all_views(d[TE], scores_te[name])
        log(name, json.dumps(res[name]))
    # stage 3: blend with title fit, fitted on validation
    blend = LogisticRegression(C=1.0, max_iter=1000).fit(blend_fit(scores_va["link + fit features"], d[VA]), d[VA].y)
    s_bl = blend.predict_proba(blend_fit(scores_te["link + fit features"], d[TE]))[:, 1]
    res["cascade (fit features + title blend)"] = all_views(d[TE], s_bl)
    res["blend_coefficients"] = dict(zip(["logit_model", "title_sim", "has_title"], blend.coef_[0].round(4).tolist()))
    base = d[TE].f_mkt_share_cg + 1e-6 * d[TE].f_buyer_wins
    res["baseline market share"] = all_views(d[TE], base.values)
    log("cascade", json.dumps(res["cascade (fit features + title blend)"]))
    log("baseline", json.dumps(res["baseline market share"]))

    # 2027: the deals with a CPV group
    final = inc.xgb(0).fit(d[FEATS4], d.y)
    deals = pd.read_csv(common.RESULTS / "deals" / "deals_2027.csv", dtype={"cpv_group": str})
    deals = deals[deals.cpv_group.str[:4].str.fullmatch(r"\d{4}", na=False) & deals.buyer.notna()].reset_index(drop=True)
    q = pd.DataFrame({"qid": np.arange(len(deals)), "buyer": deals.buyer, "cpv4": deals.cpv_group.str[:4],
                      "country": deals.buyer.str.split("|").str[0]})
    c = add_fit_features(inc.candidates_and_features(e, q, inc.FEED_CUT), e, inc.FEED_CUT, eud, titles)
    p = final.predict_proba(c[FEATS4])[:, 1]
    c["relevance"] = blend.predict_proba(blend_fit(p, c))[:, 1]
    disp = e[e.date < inc.FEED_CUT].groupby("supplier").supplier_display.agg(lambda s: s.value_counts().index[0])
    c["supplier_name"] = c.supplier.map(disp).fillna(c.supplier)
    c["is_incumbent"] = c.f_pair_wins > 0
    c["supplies_buyer"] = c.f_buyer_wins > 0

    def reason(r):
        bits = [f"{int(r.f_sup_wins_cg_1y)} wins in this group in {r.country} last year" if r.f_sup_wins_cg_1y else
                f"market rank {int(r.f_mkt_rank_cg)} in this group in {r.country}" if r.f_mkt_rank_cg < 999 else
                f"active in {int(r.f_sup_groups)} medtech groups"]
        if r.is_incumbent:
            bits.append(f"incumbent ({int(r.f_pair_wins)} earlier wins in the pair)")
        elif r.supplies_buyer:
            bits.append(f"already supplies this buyer ({int(r.f_buyer_wins)} wins, other groups)")
        if r.f_has_title and r.f_title_sim >= 0.1:
            bits.append(f"title fit {r.f_title_sim:.2f}")
        if r.f_eu_mf:
            bits.append("EUDAMED manufacturer")
        return "; ".join(bits)

    c = c.sort_values(["qid", "relevance"], ascending=[True, False])
    c["rank"] = c.groupby("qid").cumcount() + 1
    top = c[c["rank"] <= K].copy()
    top["reason"] = top.apply(reason, axis=1)
    m = top.merge(deals[["deal_type", "buyer_name", "country", "cpv_group", "p_call_12m", "deal_score"]].assign(qid=np.arange(len(deals))), on="qid", suffixes=("_c", ""))
    m["expected_value"] = m.p_call_12m * m.relevance
    cols = ["deal_type", "buyer_name", "country", "cpv_group", "p_call_12m", "deal_score", "rank", "supplier_name",
            "relevance", "expected_value", "is_incumbent", "supplies_buyer", "f_title_sim", "f_eu_mf", "reason"]
    m[cols].rename(columns={"f_title_sim": "title_fit", "f_eu_mf": "eudamed_manufacturer"}).to_csv(OUT / "step4_matches_2027.csv", index=False)
    sf = c[~c.is_incumbent].merge(deals[["deal_type", "buyer_name", "cpv_group", "p_call_12m"]].assign(qid=np.arange(len(deals))), on="qid")
    sf["expected_value"] = sf.p_call_12m * sf.relevance
    sf = sf.sort_values(["supplier", "expected_value"], ascending=[True, False]).groupby("supplier").head(25)
    sf["reason"] = sf.apply(reason, axis=1)
    sf[["supplier_name", "deal_type", "buyer_name", "country", "cpv_group", "p_call_12m", "relevance", "expected_value",
        "supplies_buyer", "reason"]].to_csv(OUT / "step4_supplier_feed_2027.csv", index=False)
    res["feed_2027"] = {"tenders": int(len(deals)), "match_rows": int(len(m)), "suppliers_in_feed": int(sf.supplier.nunique()),
                        "by_deal_type": deals.deal_type.value_counts().to_dict()}
    (OUT / "step4_summary.json").write_text(json.dumps(res, indent=2, default=float))
    log("step 4 done", json.dumps(res["feed_2027"]))
