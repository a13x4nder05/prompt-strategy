"""Step 23: whiteboard step 3, "Filter, match, label incumbents", built in full.

Step 9 built only part of it: the 0.5 probability cut, and one model for whether the pair's main earlier
supplier wins again. This step adds the rest of the board's step 3:

(a) Filters. The board lists four. Each is tested on the 2025 test quarters (out-of-sample scores from step 11)
    before it may drop anything:
      - probability below 0.5 (the board's open-question guess): dropped, as in step 9
      - direct awards (eForms subtype 25, VEAT): the call model's target already counts only competitive
        calls (cn-*), so a direct award is never a predicted call. Pairs whose recent route was a direct award
        with no call since are flagged, not dropped
      - calls already published: the target only counts calls published after the cutoff, so a call already
        out on TED is never the prediction. A call on a national portal (challenge data) in the last 3 months
        is flagged
      - categories under a central framework: a central purchasing body (CPB) in the buyer's country, or
        its region for regional CPBs, published a call or award in the group in the last 48 months. Flagged
        with the CPB's name, since the call may come from the CPB instead
    The flags are kept as labels unless the backtest shows the flagged probable pairs call clearly less
    often than the rest (see `filter_backtest` in the summary).

(b) Buyer-supplier match, after the OECD OPSI Greece 2026 case: a link model over the buyer-supplier award
    network predicts which suppliers win the pair's next award. The graph joins TED eForms winners (Nov 2023
    on) and OpenTender's supplier names (2017-24, national portals and TED), so it reaches back 6 years
    further than step 9's TED-only incumbent model.
      Candidates for an award in pair (buyer b, CPV group g) at time t, from awards before t's quarter:
        the pair's earlier winners, b's top 25 suppliers in any group, and the top 25 suppliers in g in
        b's country over 5 years.
      Features: pair history (wins, share, recency, rank), buyer history (wins in any group, groups won),
        preferential attachment (buyer degree x supplier degree), market share in country x group,
        supplier activity, and Adamic-Adar on the country's buyer-supplier graph, all groups and group g.
      Model: XGBoost, as on the board (the OECD OPSI case). Main test: TED awards Sep 2025 to Nov 2026, as
        step 9. Early test: OpenTender and TED awards 2023-24, trained on awards before 2023.
      On macOS XGBoost needs the OpenMP runtime: `brew install libomp`.

(c) Labels for the 2027 feed (cutoff 2026-12-01), for every pair step 9 scored with p12 >= 0.3:
      below threshold     p12 < 0.5, dropped (early warnings stay listed, as in step 9)
      incumbent renewal   the main earlier supplier's chance to win again >= 0.5: reported only
      outstanding         passed to step 4 (supplier matching) with the ranked likely suppliers
    Buyer names and company names only; no contact details are read or written (dataset terms).

Inputs: data/ted_buyer_notices.parquet (step 6), data/opentender_medtech.parquet (step 16),
data/panel_buyer_cpv_quarter.parquet (step 7), results/buyer_level/feed_2027_all_pairs.csv (step 9),
results/quiet_pairs/test_predictions.parquet (step 11), the challenge notices.
Outputs: results/step3/ (see the README). Runtime: about 10-15 minutes."""
import importlib.util, json, pathlib, re, sys, time, warnings
import numpy as np, pandas as pd
from scipy import sparse
from xgboost import XGBClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "results" / "step3"
OUT.mkdir(parents=True, exist_ok=True)
FEED_CUT = pd.Timestamp("2026-12-01")
TEST_START = pd.Timestamp("2025-09-01")
EARLY_CUT, EARLY_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")
TED_WINNERS_FROM = pd.Timestamp("2023-11-01")   # eForms winner names on TED; OpenTender's TED rows before that
THRESH_CALL, THRESH_KEEP, EARLY_WARN = 0.5, 0.5, 0.3
TOP_BUYER, TOP_MARKET, MARKET_YEARS = 25, 25, 5
N_TRAIN_EVENTS = int(sys.argv[1]) if len(sys.argv) > 1 else 90_000  # a smaller number gives a quick trial run
N_TEST_EVENTS = int(sys.argv[2]) if len(sys.argv) > 2 else None
RNG = np.random.default_rng(0)


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, CODE / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s9 = load("s9", "09_incumbents_and_feed.py")
s21 = load("s21", "21_new_signal_features.py")

# Central purchasing bodies seen in the TED pull (names normalised as in step 7). Scope: "national" covers the
# country, "nuts2" the CPB's own NUTS2 region (Italian regional CPBs, the Vaud-Geneva centrale).
CPB = [(r"\bconsip\b", "national"), (r"\bso ?re ?sa\b", "nuts2"), (r"\bintercent er\b", "nuts2"),
       (r"azienda regionale per l innovazione e gli acquisti", "nuts2"), (r"\bestar\b", "nuts2"),
       (r"societa di committenza regione piemonte", "nuts2"), (r"^azienda zero\b", "nuts2"),
       (r"\binnovapuglia\b", "nuts2"), (r"stazione unica appaltante", "nuts2"), (r"\bugap\b", "national"),
       (r"\bresah\b", "national"), (r"\buniha\b", "national"), (r"\bcaih\b", "national"),
       (r"\bhelpevia\b", "national"), (r"servicos partilhados do ministerio da saude|\bspms\b", "national"),
       (r"sykehusinnkj", "national"), (r"\bamgros\b", "national"), (r"\bhansel oy\b", "national"),
       (r"\bsansia\b", "national"), (r"hankinta suomi", "national"), (r"\badda inkopscentral\b", "national"),
       (r"\bkammarkollegiet\b", "national"), (r"bundesbeschaffung", "national"), (r"\bekapy\b", "national"),
       (r"kozbeszerzesi es ellatasi", "national"), (r"centrine perkanciu", "national"),
       (r"einkaufsgemeinschaft kommunaler krankenhauser", "national"),
       (r"centrale d achats et d ingenierie biomedicale", "nuts2")]
CPB_RE = [(re.compile(p), s) for p, s in CPB]


def cpb_scope(buyer):
    name = buyer.split("|", 1)[1] if "|" in buyer else buyer
    for p, s in CPB_RE:
        if p.search(name):
            return s
    return None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------- (a) filters ----------------
def explode_notices(n):
    ne = n.explode("groups").rename(columns={"groups": "cpv4"}).dropna(subset=["cpv4"])
    ne["pair"] = ne.buyer + "#" + ne.cpv4
    return ne


def cpb_events(ne):
    cb = ne.drop_duplicates("buyer")[["buyer"]].copy()
    cb["scope"] = cb.buyer.map(cpb_scope)
    cb = cb.dropna()
    ce = ne[ne.buyer.isin(cb.buyer) & ne.kind.isin(["call", "award"])].merge(cb, on="buyer")
    ce["area"] = np.where(ce.scope == "national", ce.country, ce.buyer_nuts2)
    return ce.dropna(subset=["area"]), set(cb.buyer)


def flags_at(df, c, ne, ce, cpbs):
    """Flags for rows of df (pair, buyer, cpv4, country, buyer_nuts2) at cutoff c."""
    w24 = ne[(ne.pub < c) & (ne.pub >= c - pd.DateOffset(months=24))]
    last_direct = w24[w24.kind == "direct"].groupby("pair").pub.max()
    last_call = w24[w24.kind == "call"].groupby("pair").pub.max()
    ld, lc = df.pair.map(last_direct), df.pair.map(last_call)
    direct = ld.notna() & (lc.isna() | (lc < ld))
    w48 = ce[(ce.pub < c) & (ce.pub >= c - pd.DateOffset(months=48))]
    names = (w48.groupby(["area", "cpv4"]).buyer_name.agg(lambda s: "; ".join(s.value_counts().index[:2])))
    by_c = [names.get((co, g)) for co, g in zip(df.country, df.cpv4)]
    by_r = [names.get((nu, g)) if isinstance(nu, str) else None for nu, g in zip(df.buyer_nuts2, df.cpv4)]
    cpb = [a or b for a, b in zip(by_c, by_r)]
    cpb = pd.Series(cpb, index=df.index).where(~df.buyer.isin(cpbs))
    return direct, cpb


def filter_backtest(ne, ce, cpbs):
    """Call rate of flagged vs other probable pairs (out-of-sample score >= 0.5) on the 2025 test quarters."""
    t = pd.read_parquet(ROOT / "results" / "quiet_pairs" / "test_predictions.parquet")
    t = t[t.score >= THRESH_CALL].copy()
    parts = []
    for c, g in t.groupby("cutoff"):
        d, cpb = flags_at(g, pd.Timestamp(c), ne, ce, cpbs)
        parts.append(g.assign(f_direct=d.values, f_cpb=cpb.notna().values, is_cpb=g.buyer.isin(cpbs).values))
    r = pd.concat(parts)
    r = r[~r.is_cpb]
    out = {"probable_rows": int(len(r)), "call_rate_probable": float(r.y12.mean())}
    for f in ("f_direct", "f_cpb"):
        m = r[f]
        out[f] = {"flagged_rows": int(m.sum()), "call_rate_flagged": float(r[m].y12.mean()) if m.any() else None,
                  "call_rate_rest": float(r[~m].y12.mean())}
    return out


def national_calls_recent(c, months=3):
    ch = s9.challenge_pairs()
    w = ch[(ch.source != "ted") & (ch.pub < c) & (ch.pub >= c - pd.DateOffset(months=months))]
    return w.groupby("pair").pub.max()


# ---------------- (b) the buyer-supplier graph ----------------
def edges(n):
    """One row per (buyer, cpv4, date, supplier) win, TED eForms and OpenTender joined."""
    a = s9.award_table(n)
    a = a[a.pub >= TED_WINNERS_FROM]
    ted = a.rename(columns={"pub": "date"})[["buyer", "cpv4", "date", "supplier", "supplier_display"]].assign(src="ted")
    ot = pd.read_parquet(ROOT / "data" / "opentender_medtech.parquet",
                         columns=["country", "date", "source", "groups", "buyer", "buyer_norm", "suppliers"])
    ot = ot[ot.suppliers.apply(lambda s: s is not None and len(s) > 0) & ot.date.notna()]
    ot = ot[(ot.source != "ted") | (ot.date < TED_WINNERS_FROM)]
    tb = n[["country", "buyer"]].drop_duplicates("buyer")
    tb["buyer_norm"] = tb.buyer.str.split("|", n=1).str[1]
    bmap = s21.best_match(ot, tb)
    ot["buyer"] = ot.buyer.map(bmap).fillna(ot.buyer)  # unmatched OpenTender buyers keep their own key
    ot = ot.explode("groups").explode("suppliers").rename(columns={"groups": "cpv4", "suppliers": "supplier_display"})
    ot["supplier"] = ot.supplier_display.map(s9.norm_company)
    ot = ot.dropna(subset=["supplier", "cpv4"])
    ot = ot[["buyer", "cpv4", "date", "supplier", "supplier_display"]].assign(src=np.where(ot.source == "ted", "ted", "national"))
    e = pd.concat([ted, ot], ignore_index=True)
    e["date"] = e.date.dt.normalize()
    e["country"] = e.buyer.str.split("|").str[0]
    e = e.drop_duplicates(["buyer", "cpv4", "date", "supplier"]).reset_index(drop=True)
    log(f"edges: {len(e):,} wins, {e.buyer.nunique():,} buyers, {e.supplier.nunique():,} suppliers; "
        f"matched OpenTender buyers to TED: {len(bmap):,}")
    return e


def months_between(a, b):
    return (a - b).dt.days / 30.44


def adamic_adar(H, q, keys):
    """Adamic-Adar for (buyer, supplier) rows of q on the graph H, within each block given by `keys`
    (country, or country + group). AA(b, s) = sum over buyers z != b that won with s, of
    sum over suppliers s' shared by b and z of 1 / log(1 + buyers of s'). Returns an array aligned to q."""
    out = np.zeros(len(q))
    tup = lambda k: k if isinstance(k, tuple) else (k,)
    hb = H.drop_duplicates(["buyer", "supplier"] + [k for k in keys if k not in ("buyer", "supplier")])
    hg = {tup(k): g for k, g in hb.groupby(keys)}
    pos = np.arange(len(q))
    for k, qi in q.groupby(keys).indices.items():
        h = hg.get(tup(k))
        if h is None:
            continue
        bi = pd.Index(h.buyer.unique())
        si = pd.Index(h.supplier.unique())
        B = sparse.csr_matrix((np.ones(len(h)), (bi.get_indexer(h.buyer), si.get_indexer(h.supplier))),
                              shape=(len(bi), len(si)))
        deg = np.asarray(B.sum(axis=0)).ravel()
        Bw = B @ sparse.diags(1.0 / np.log1p(np.maximum(deg, 1)))
        qq = q.iloc[qi]
        rb, rs = bi.get_indexer(qq.buyer), si.get_indexer(qq.supplier)
        ok = (rb >= 0) & (rs >= 0)
        if not ok.any():
            continue
        rows, rb, rs = pos[qi][ok], rb[ok], rs[ok]
        ub = np.unique(rb)
        for j in range(0, len(ub), 256):            # chunks keep the dense blocks small
            chunk = ub[j:j + 256]
            W = (Bw[chunk] @ B.T).toarray()         # event buyers x buyers: weighted shared suppliers
            W[np.arange(len(chunk)), chunk] = 0.0   # drop the buyer itself
            AA = np.asarray(B.T @ W.T).T            # event buyers x suppliers
            m = np.isin(rb, chunk)
            out[rows[m]] = AA[np.searchsorted(chunk, rb[m]), rs[m]]
    return out


def candidates_and_features(e, queries, snap):
    """queries: rows (qid, buyer, cpv4, country) to score with the graph as of `snap` (edges before it)."""
    H = e[e.date < snap]
    Hm = H[H.date >= snap - pd.DateOffset(years=MARKET_YEARS)]
    ev = H.drop_duplicates(["buyer", "cpv4", "date"])
    # pair history
    pw = H.groupby(["buyer", "cpv4", "supplier"]).agg(f_pair_wins=("date", "nunique"), last_pair=("date", "max")).reset_index()
    pe = ev.groupby(["buyer", "cpv4"]).agg(f_pair_events=("date", "size")).reset_index()
    ps = H.groupby(["buyer", "cpv4"]).supplier.nunique().rename("f_pair_suppliers").reset_index()
    # buyer history
    bw = H.groupby(["buyer", "supplier"]).agg(f_buyer_wins=("date", "nunique"), f_buyer_groups_won=("cpv4", "nunique")).reset_index()
    be = ev.drop_duplicates(["buyer", "date"]).groupby("buyer").size().rename("f_buyer_events").reset_index()
    bdeg = H.groupby("buyer").supplier.nunique().rename("f_buyer_deg").reset_index()
    # suppliers
    sdeg = H.groupby("supplier").buyer.nunique().rename("f_sup_deg").reset_index()
    sdeg_g = H.groupby(["supplier", "cpv4"]).buyer.nunique().rename("f_sup_deg_g").reset_index()
    slast = H.groupby("supplier").date.max().rename("last_any").reset_index()
    s1y = H[H.date >= snap - pd.DateOffset(years=1)].groupby(["country", "cpv4", "supplier"]).date.nunique().rename("f_sup_wins_cg_1y").reset_index()
    mk = Hm.groupby(["country", "cpv4", "supplier"]).date.nunique().rename("mk_wins").reset_index()
    mk["f_mkt_share_cg"] = mk.mk_wins / mk.groupby(["country", "cpv4"]).mk_wins.transform("sum")
    mk["f_mkt_rank_cg"] = mk.groupby(["country", "cpv4"]).mk_wins.rank(ascending=False, method="min")

    q = queries[["qid", "buyer", "cpv4", "country"]]
    c1 = q.merge(pw[["buyer", "cpv4", "supplier"]], on=["buyer", "cpv4"])
    topb = bw.sort_values("f_buyer_wins", ascending=False).groupby("buyer").head(TOP_BUYER)
    c2 = q.merge(topb[["buyer", "supplier"]], on="buyer")
    topm = mk[mk.f_mkt_rank_cg <= TOP_MARKET]
    c3 = q.merge(topm[["country", "cpv4", "supplier"]], on=["country", "cpv4"])
    c = pd.concat([c1, c2, c3], ignore_index=True).drop_duplicates(["qid", "supplier"]).reset_index(drop=True)

    c = (c.merge(pw, on=["buyer", "cpv4", "supplier"], how="left").merge(pe, on=["buyer", "cpv4"], how="left")
          .merge(ps, on=["buyer", "cpv4"], how="left").merge(bw, on=["buyer", "supplier"], how="left")
          .merge(be, on="buyer", how="left").merge(bdeg, on="buyer", how="left").merge(sdeg, on="supplier", how="left")
          .merge(sdeg_g, on=["supplier", "cpv4"], how="left").merge(slast, on="supplier", how="left")
          .merge(s1y, on=["country", "cpv4", "supplier"], how="left")
          .merge(mk[["country", "cpv4", "supplier", "f_mkt_share_cg", "f_mkt_rank_cg"]], on=["country", "cpv4", "supplier"], how="left"))
    for f in ("f_pair_wins", "f_pair_events", "f_pair_suppliers", "f_buyer_wins", "f_buyer_groups_won", "f_buyer_events",
              "f_buyer_deg", "f_sup_deg", "f_sup_deg_g", "f_sup_wins_cg_1y", "f_mkt_share_cg"):
        c[f] = c[f].fillna(0)
    c["f_mkt_rank_cg"] = c.f_mkt_rank_cg.fillna(999)
    c["f_pair_share"] = c.f_pair_wins / c.f_pair_events.clip(lower=1)
    c["f_buyer_share"] = c.f_buyer_wins / c.f_buyer_events.clip(lower=1)
    c["f_pair_months_since_win"] = months_between(pd.Series(snap, index=c.index), c.last_pair)
    c["f_sup_months_since_win"] = months_between(pd.Series(snap, index=c.index), c.last_any)
    c["f_pref_attach"] = c.f_buyer_deg * c.f_sup_deg
    c["f_pair_rank"] = c.groupby("qid").f_pair_wins.rank(ascending=False, method="min").where(c.f_pair_wins > 0, 999)
    c["f_aa"] = adamic_adar(H, c, ["country"])
    c["f_aa_g"] = adamic_adar(H, c, ["country", "cpv4"])
    c["f_aa_rank"] = c.groupby("qid").f_aa.rank(ascending=False, method="min")
    c["f_n_candidates"] = c.groupby("qid").supplier.transform("size")
    return c.drop(columns=["last_pair", "last_any"])


FEATS = ["f_pair_wins", "f_pair_share", "f_pair_events", "f_pair_suppliers", "f_pair_months_since_win", "f_pair_rank",
         "f_buyer_wins", "f_buyer_share", "f_buyer_groups_won", "f_buyer_events", "f_buyer_deg", "f_sup_deg",
         "f_sup_deg_g", "f_pref_attach", "f_mkt_share_cg", "f_mkt_rank_cg", "f_sup_wins_cg_1y",
         "f_sup_months_since_win", "f_aa", "f_aa_g", "f_aa_rank", "f_n_candidates"]


def award_events(e):
    ev = e.groupby(["buyer", "cpv4", "date"]).agg(winners=("supplier", lambda s: frozenset(s)),
                                                  src=("src", "first"), country=("country", "first")).reset_index()
    ev["qid"] = np.arange(len(ev))
    ev["snap"] = ev.date.dt.to_period("Q").dt.start_time
    return ev


def build_dataset(e, ev):
    parts = []
    for snap, g in ev.groupby("snap"):
        c = candidates_and_features(e, g, snap)
        w = g[["qid", "winners"]].explode("winners").rename(columns={"winners": "supplier"}).assign(y=1)
        c = c.merge(w, on=["qid", "supplier"], how="left")
        c["y"] = c.y.fillna(0).astype(int)
        parts.append(c)
        log(f"  snapshot {snap.date()}: {len(g):,} awards, {len(c):,} candidate rows")
    d = pd.concat(parts, ignore_index=True)
    return d.merge(ev[["qid", "date", "src"]], on="qid")


def xgb(seed=0):
    """Leaf-wise trees with 31 leaves, as before; row and column subsampling make the three seeds differ."""
    return XGBClassifier(n_estimators=300, learning_rate=0.06, tree_method="hist", grow_policy="lossguide",
                         max_leaves=31, max_depth=0, min_child_weight=5, reg_lambda=1.0, subsample=0.8,
                         colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, random_state=seed)


def rank_metrics(d, score, ev_all):
    """Per award: hit@1, hit@5 and reciprocal rank of the best-ranked winner. Over awards whose winner is among
    the candidates, and over all awards (a winner outside the candidates counts as a miss)."""
    d = d.assign(s=score)
    d["rk"] = d.groupby("qid").s.rank(ascending=False, method="first")
    best = d[d.y == 1].groupby("qid").rk.min()
    n_all = len(ev_all)
    r = {"awards": int(n_all), "awards_with_winner_in_candidates": int(len(best)),
         "candidate_recall": float(len(best) / max(n_all, 1)),
         "hit1_in_candidates": float((best <= 1).mean()), "hit5_in_candidates": float((best <= 5).mean()),
         "mrr_in_candidates": float((1 / best).mean()),
         "hit1_all": float((best <= 1).sum() / n_all), "hit5_all": float((best <= 5).sum() / n_all),
         "auc_rows": float(roc_auc_score(d.y, d.s)), "avg_precision_rows": float(average_precision_score(d.y, d.s))}
    return r


def baselines(d):
    return {"history": d.f_pair_wins * 1e6 + d.f_buyer_wins * 1e3 + d.f_mkt_share_cg,
            "market_share": d.f_mkt_share_cg + 1e-6 * d.f_buyer_wins}


def incumbent_check(d, score):
    """The board's diamond: does the pair's main earlier supplier win again? Main supplier = most earlier wins
    in the pair, then the latest win."""
    d = d.assign(s=score)
    inc = d[d.f_pair_wins > 0].sort_values(["qid", "f_pair_wins", "f_pair_months_since_win"], ascending=[True, False, True])
    inc = inc.drop_duplicates("qid")
    if inc.y.nunique() < 2:
        return {}
    return {"awards_with_incumbent": int(len(inc)), "incumbent_keeps_rate": float(inc.y.mean()),
            "auc_link_model": float(roc_auc_score(inc.y, inc.s)),
            "avg_precision_link_model": float(average_precision_score(inc.y, inc.s)),
            "auc_pair_share_baseline": float(roc_auc_score(inc.y, inc.f_pair_share))}


def evaluate(d, ev, train_mask, test_mask, name):
    tr, te = d[train_mask(d)], d[test_mask(d)]
    ev_te = ev[test_mask(ev)]
    seeds = (0, 1, 2)
    s = np.mean([xgb(k).fit(tr[FEATS], tr.y).predict_proba(te[FEATS])[:, 1] for k in seeds], axis=0)
    res = {"train_rows": int(len(tr)), "train_awards": int(tr.qid.nunique()), "test_rows": int(len(te)),
           "model": rank_metrics(te, s, ev_te), "incumbent": incumbent_check(te, s)}
    for b, bs in baselines(te).items():
        res[f"baseline_{b}"] = rank_metrics(te, bs.values, ev_te)
    log(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["model"].items()}))
    log(name, "incumbent", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res["incumbent"].items()}))
    return res, s, te


# ---------------- (c) labels for the 2027 feed ----------------
def feed_pairs(p):
    f = pd.read_csv(ROOT / "results" / "buyer_level" / "feed_2027_all_pairs.csv")
    f = f[f.p_call_12m >= EARLY_WARN].copy()
    f["cpv4"] = f.cpv_group.astype(str).str[:4]
    k = p[p.cutoff == FEED_CUT][["pair", "buyer", "cpv4", "country", "buyer_name", "buyer_nuts2"]]
    f = f.merge(k, on=["buyer_name", "country", "cpv4"], how="left")
    miss = f.pair.isna().sum()
    if miss:
        log(f"warning: {miss} feed rows not matched to the panel")
    return f.dropna(subset=["pair"]).reset_index(drop=True)


def label_feed(f, model, e, ne, ce, cpbs):
    q = f[["pair", "buyer", "cpv4", "country"]].copy()
    q["qid"] = np.arange(len(q))
    c = candidates_and_features(e, q, FEED_CUT)
    c["p_win"] = model.predict_proba(c[FEATS])[:, 1]
    disp = e[e.date < FEED_CUT].groupby("supplier").supplier_display.agg(lambda s: s.value_counts().index[0])
    c["supplier_name"] = c.supplier.map(disp)
    c = c.sort_values(["qid", "p_win"], ascending=[True, False])
    c["rank"] = c.groupby("qid").cumcount() + 1
    inc = c[c.f_pair_wins > 0].sort_values(["qid", "f_pair_wins", "f_pair_months_since_win"], ascending=[True, False, True]).drop_duplicates("qid")
    f["qid"] = np.arange(len(f))
    f = f.merge(inc[["qid", "supplier_name", "p_win", "f_pair_wins", "f_pair_months_since_win"]].rename(
        columns={"supplier_name": "incumbent_step3", "p_win": "p_incumbent_keeps_step3",
                 "f_pair_wins": "incumbent_pair_wins", "f_pair_months_since_win": "incumbent_months_since_win"}),
        on="qid", how="left")
    c5 = c[c["rank"] <= 5]
    top = (c5.supplier_name.fillna(c5.supplier) + " (" + c5.p_win.map("{:.2f}".format) + ")").groupby(c5.qid).agg("; ".join)
    f["likely_suppliers_top5"] = f.qid.map(top)
    f["n_candidate_suppliers"] = f.qid.map(c.groupby("qid").size()).fillna(0).astype(int)
    f["p_new_supplier_wins"] = 1 - f.qid.map(c.groupby("qid").p_win.max()).fillna(0)

    direct, cpb = flags_at(f, FEED_CUT, ne, ce, cpbs)
    f["flag_direct_award_route"] = direct.values
    f["flag_central_framework"] = cpb.values
    nat = national_calls_recent(FEED_CUT)
    f["flag_national_call_last_3m"] = f.pair.map(nat).dt.date

    keep = f.p_incumbent_keeps_step3
    f["stage"] = np.where(f.p_call_12m < THRESH_CALL, "below threshold",
                          np.where(keep >= THRESH_KEEP, "incumbent renewal", "outstanding"))
    f["early_warning"] = f.quiet_pair & (f.stage != "incumbent renewal")
    f["opportunity_score"] = f.p_call_12m * (1 - keep.fillna(keep.mean()))
    cols = ["buyer_name", "country", "nuts2", "cpv_group", "p_call_6m", "p_call_12m", "expected_window", "evidence",
            "stage", "early_warning", "quiet_pair", "incumbent_step3", "incumbent_pair_wins",
            "incumbent_months_since_win", "p_incumbent_keeps_step3", "likely_suppliers_top5", "n_candidate_suppliers",
            "p_new_supplier_wins", "flag_central_framework", "flag_direct_award_route", "flag_national_call_last_3m",
            "single_bid_rate", "opportunity_score", "buyer_in_challenge_data"]
    f = f.sort_values("opportunity_score", ascending=False)
    long = c.drop(columns=["country"]).merge(f[["qid", "buyer_name", "country", "cpv_group", "stage", "p_call_12m"]], on="qid")
    long = long[long["rank"] <= 10][["buyer_name", "country", "cpv_group", "stage", "p_call_12m", "rank", "supplier_name",
                                     "p_win", "f_pair_wins", "f_buyer_wins", "f_mkt_share_cg", "f_aa"]]
    long = long.rename(columns={"f_pair_wins": "wins_in_pair", "f_buyer_wins": "wins_at_buyer",
                                "f_mkt_share_cg": "market_share_country_group", "f_aa": "adamic_adar"})
    return f[cols], long


if __name__ == "__main__":
    n = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet")
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet",
                        columns=["pair", "buyer", "cpv4", "country", "buyer_name", "buyer_nuts2", "cutoff"])
    ne = explode_notices(n)
    ce, cpbs = cpb_events(ne)
    log(f"central purchasing bodies found: {len(cpbs)}")
    fb = filter_backtest(ne, ce, cpbs)
    log("filter backtest", json.dumps(fb))

    e = edges(n)
    ev = award_events(e)
    ev = ev[(ev.date >= "2019-01-01") & (ev.date < FEED_CUT)]
    test = ev[(ev.date >= TEST_START) & (ev.src == "ted")]
    if N_TEST_EVENTS:
        test = test.iloc[RNG.choice(len(test), size=min(N_TEST_EVENTS, len(test)), replace=False)]
    pool = ev[ev.date < TEST_START]
    pool = pool.iloc[RNG.choice(len(pool), size=min(N_TRAIN_EVENTS, len(pool)), replace=False)]
    use = pd.concat([pool, test]).sort_values("date")
    log(f"awards: {len(ev):,} in 2019-2026; using {len(pool):,} sampled before {TEST_START.date()} and "
        f"{len(test):,} TED awards after")
    d = build_dataset(e, use)
    ev_use = use

    main, s_main, te_main = evaluate(d, ev_use, lambda x: x.date < TEST_START,
                                     lambda x: (x.date >= TEST_START) & (x.src == "ted"), "main split")
    early, _, _ = evaluate(d, ev_use, lambda x: x.date < EARLY_CUT,
                           lambda x: (x.date >= EARLY_CUT) & (x.date < EARLY_END), "early split")

    final = xgb(0).fit(d[FEATS], d.y)
    pi = permutation_importance(xgb(0).fit(d[d.date < TEST_START][FEATS], d[d.date < TEST_START].y),
                                te_main[FEATS].iloc[:200_000], te_main.y.iloc[:200_000],
                                scoring="average_precision", n_repeats=3, random_state=0)
    imp = pd.DataFrame({"feature": FEATS, "importance": pi.importances_mean, "sd": pi.importances_std})
    imp.sort_values("importance", ascending=False).to_csv(OUT / "link_model_feature_importance.csv", index=False)

    f = feed_pairs(p)
    feed, long = label_feed(f, final, e, ne, ce, cpbs)
    feed.to_csv(OUT / "step3_tenders_2027.csv", index=False)
    long.to_csv(OUT / "step3_likely_suppliers_2027.csv", index=False)
    feed[feed.stage == "outstanding"].to_csv(OUT / "step3_outstanding_to_step4.csv", index=False)
    stages = feed.stage.value_counts().to_dict()
    probable = feed[feed.stage != "below threshold"]
    summary = {
        "filter_backtest_2025": fb, "graph": {"wins": int(len(e)), "buyers": int(e.buyer.nunique()),
                                              "suppliers": int(e.supplier.nunique()),
                                              "wins_by_source": e.src.value_counts().to_dict()},
        "link_model_main_split": main, "link_model_early_split": early,
        "feed_2027": {"pairs_p12_ge_0_3": int(len(feed)), "stages": stages,
                      "early_warnings": int(feed.early_warning.sum()),
                      "probable_with_incumbent": int(probable.incumbent_step3.notna().sum()),
                      "probable_flag_central_framework": int(probable.flag_central_framework.notna().sum()),
                      "probable_flag_direct_award_route": int(probable.flag_direct_award_route.sum()),
                      "probable_flag_national_call_last_3m": int(probable.flag_national_call_last_3m.notna().sum())},
        "thresholds": {"call": THRESH_CALL, "incumbent_keeps": THRESH_KEEP, "early_warning": EARLY_WARN}}
    (OUT / "step3_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log("feed stages", stages)
    print(feed[feed.stage == "outstanding"].head(10)[["buyer_name", "cpv_group", "p_call_12m", "incumbent_step3",
                                                       "p_incumbent_keeps_step3", "likely_suppliers_top5"]].to_string())
