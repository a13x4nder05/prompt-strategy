"""Iteration 1, region x year: panel, B-feature relevance, challenge check and 2027 outlook.

Stages (run with `python run.py <stage>`): build_region_panel, region_relevance, region_outlook.
"""
import glob, json, matplotlib, os, pathlib, warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


# ----------------------------------------------------------------------------------------------------
# build_region_panel  (was code/03_build_panel.py)
# ----------------------------------------------------------------------------------------------------
def build_region_panel():
    """Build the region x year panel.
Unit: NUTS2 region (from TED place-of-performance), years 2018-2026.
Target y: number of medtech CALLS (TED cn-* notices with a CPV under 331xxxxx / 33000000) in region r and year t.
A features (from tender history itself, i.e. the 'obvious' cycle signals): lagged calls, lagged awards 4-7y ago
  (equipment replacement cycle), PINs last year, pharma activity, corrections/modifications.
B features (external, data/B_long.parquet): regional NUTS2 value if present, else country value; taken as the
  latest value available up to t-2 (statistics are published with ~2 years delay, so this avoids look-ahead).

    Former code/03_build_panel.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
    ISO3 = {"AUT":"AT","BEL":"BE","BGR":"BG","HRV":"HR","CYP":"CY","CZE":"CZ","DNK":"DK","EST":"EE","FIN":"FI","FRA":"FR","DEU":"DE","GRC":"EL","HUN":"HU","ISL":"IS","IRL":"IE","ITA":"IT","LVA":"LV","LTU":"LT","LUX":"LU","MLT":"MT","NLD":"NL","NOR":"NO","POL":"PL","PRT":"PT","ROU":"RO","SVK":"SK","SVN":"SI","ESP":"ES","SWE":"SE","CHE":"CH","GBR":"GB"}

    def load_ted():
        fs = sorted(glob.glob(str(ROOT / "data_raw/ted/ted_cpv33_*.jsonl")))
        d = pd.concat([pd.read_json(f, lines=True, dtype=False) for f in fs], ignore_index=True)
        d = d.drop_duplicates("publication-number")
        d["year"] = d["publication-date"].str[:4].astype(int)
        cpv = d["classification-cpv"].apply(lambda x: x if isinstance(x, list) else [])
        d["is_medtech"] = cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))
        d["is_pharma"] = cpv.apply(lambda c: any(x.startswith("336") for x in c))
        pop = d["place-of-performance"].apply(lambda x: [p for p in x if isinstance(p, str) and len(p) >= 4 and p[:2].isalpha() and p[2:].isalnum() and p[:3] not in ISO3] if isinstance(x, list) else [])
        d["nuts2"] = pop.apply(lambda x: x[0][:4] if x else None)
        d["country"] = d["buyer-country"].apply(lambda x: ISO3.get(x[0]) if isinstance(x, list) and x else None)
        d["nuts2"] = d.nuts2.str.replace("^GR", "EL", regex=True).str.replace("^UK", "GB", regex=True)
        t = d["notice-type"].fillna("")
        d["kind"] = np.select([t.str.startswith("cn-"), t.str.startswith("can-standard") | t.str.startswith("can-social"),
                               t.str.startswith("pin"), t.isin(["corr", "can-modif"]), t == "veat"],
                              ["call", "award", "pin", "change", "direct"], "other")
        return d

    def counts(d):
        d = d[d.nuts2.notna()]
        g = d.groupby(["nuts2", "year"])
        c = pd.DataFrame({
            "calls_med": g.apply(lambda x: ((x.kind == "call") & x.is_medtech).sum()),
            "awards_med": g.apply(lambda x: ((x.kind == "award") & x.is_medtech).sum()),
            "pins_med": g.apply(lambda x: ((x.kind == "pin") & x.is_medtech).sum()),
            "direct_med": g.apply(lambda x: ((x.kind == "direct") & x.is_medtech).sum()),
            "changes_med": g.apply(lambda x: ((x.kind == "change") & x.is_medtech).sum()),
            "calls_pharma": g.apply(lambda x: ((x.kind == "call") & x.is_pharma).sum()),
            "buyers_med": g.apply(lambda x: x.loc[x.is_medtech, "buyer-name"].nunique()),
        }).reset_index()
        regions = c.nuts2.unique(); years = range(2017, 2027)   # TED search returns CPV-coded notices only from Nov 2016
        full = pd.MultiIndex.from_product([regions, years], names=["nuts2", "year"]).to_frame(index=False)
        return full.merge(c, how="left").fillna(0)

    def add_A(p):
        p = p.sort_values(["nuts2", "year"]).copy(); g = p.groupby("nuts2")
        for k in (1, 2, 3): p[f"A_calls_lag{k}"] = g.calls_med.shift(k)
        p["A_calls_mean_lag1_3"] = p[["A_calls_lag1", "A_calls_lag2", "A_calls_lag3"]].mean(axis=1)
        p["A_calls_hist_mean"] = g.calls_med.transform(lambda s: s.shift(1).expanding().mean())   # long-run level (region 'fixed effect')
        p["A_awards_hist_mean"] = g.awards_med.transform(lambda s: s.shift(1).expanding().mean())
        p["A_calls_trend"] = p.A_calls_lag1 - p.A_calls_lag2
        for k in (4, 5, 6, 7): p[f"A_awards_lag{k}"] = g.awards_med.shift(k)   # replacement cycle (TED CPV history usable from 2017)
        p["A_awards_lag1"] = g.awards_med.shift(1)
        p["A_pins_lag1"] = g.pins_med.shift(1)
        p["A_direct_lag1"] = g.direct_med.shift(1)
        p["A_changes_lag1"] = g.changes_med.shift(1)
        p["A_pharma_calls_lag1"] = g.calls_pharma.shift(1)
        p["A_buyers_lag1"] = g.buyers_med.shift(1)
        return p

    def add_B(p):
        B = pd.read_parquet(DATA / "B_long.parquet").dropna(subset=["value"])
        B = B.groupby(["geo", "feature", "year"], as_index=False).value.mean()
        feats = sorted(B.feature.unique()); out = {}
        p["country"] = p.nuts2.str[:2]
        for f in feats:
            b = B[B.feature == f]
            reg = b[b.geo.str.len() == 4].pivot(index="geo", columns="year", values="value")
            cty = b[b.geo.str.len() == 2].pivot(index="geo", columns="year", values="value")
            def latest(tab, key, yr):
                if key not in tab.index: return np.nan
                s = tab.loc[key]; s = s[(s.index <= yr - 2)].dropna()          # as of t-2: no look-ahead
                return s.iloc[-1] if len(s) else np.nan
            def change(tab, key, yr):
                if key not in tab.index: return np.nan
                s = tab.loc[key].dropna(); s = s[s.index <= yr - 2]
                return (s.iloc[-1] - s.iloc[-4]) / abs(s.iloc[-4]) if len(s) >= 4 and s.iloc[-4] else np.nan
            v = [latest(reg, r, y) for r, y in zip(p.nuts2, p.year)]
            vc = [latest(cty, c, y) for c, y in zip(p.country, p.year)]
            out[f"B_{f}"] = np.where(pd.isna(v), vc, v)
            if not f.startswith("cohesion"):
                ch = [change(reg, r, y) for r, y in zip(p.nuts2, p.year)]
                chc = [change(cty, c, y) for c, y in zip(p.country, p.year)]
                out[f"B_{f}_chg3y"] = np.where(pd.isna(ch), chc, ch)
        Bdf = pd.DataFrame(out, index=p.index)
        # per-capita versions of totals where it matters
        if "B_beds_total" in Bdf and "B_population" in Bdf:
            Bdf["B_beds_per_100k_derived"] = Bdf.B_beds_total / Bdf.B_population * 1e5
        for c in [c for c in Bdf if c.startswith("B_cohesion") and not c.endswith("chg3y")]:
            Bdf[c] = Bdf[c].fillna(0)  # no selected/planned health investment recorded = 0
            Bdf[c + "_per_cap"] = Bdf[c] / Bdf.get("B_population")
        return pd.concat([p, Bdf], axis=1)

    d = load_ted()
    d[["publication-number", "year", "notice-type", "kind", "is_medtech", "is_pharma", "nuts2", "country"]].to_parquet(DATA / "ted_notices_slim.parquet")
    print("TED notices", len(d), "with NUTS2", d.nuts2.notna().mean().round(3), d.groupby("year").size().to_dict())
    p = add_B(add_A(counts(d)))
    p.to_parquet(DATA / "panel_region_year.parquet")
    print("panel", p.shape, "regions", p.nuts2.nunique(), "B cols", sum(c.startswith("B_") for c in p))
    print(p.groupby("year").calls_med.sum().to_dict())


# ----------------------------------------------------------------------------------------------------
# region_relevance  (was code/04_feature_relevance.py)
# ----------------------------------------------------------------------------------------------------
def region_relevance():
    """Which B features help predict medtech calls beyond the A (history/cycle) signals?
Methods: (1) model comparison A vs A+B with a time split, (2) permutation importance,
(3) mutual information with the target and with the A-model residual, (4) PCA on B,
(5) grouped ablation by source family, (6) 'surge' classification AUC.

    Former code/04_feature_relevance.py."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore")
    SPLIT = os.environ.get("SPLIT", "late")   # late: train 2021-23 / test 2024-25 (main). early: train 2019-21 / test 2022-23 (pre-eForms check)
    ROOT = pathlib.Path(__file__).resolve().parents[1]; RES = ROOT / "results" / ("" if SPLIT == "late" else "split_early"); RES.mkdir(exist_ok=True, parents=True)
    Y0, YTR, YTE = (2021, 2023, 2025) if SPLIT == "late" else (2019, 2021, 2023)
    p = pd.read_parquet(ROOT / "data/panel_region_year.parquet")
    act = p.groupby("nuts2").calls_med.sum(); p = p[p.nuts2.isin(act[act >= 5].index)]
    p = p[(p.year >= Y0) & (p.year <= YTE)].copy()
    p["y"] = np.log1p(p.calls_med)
    p["surge"] = ((p.calls_med >= 3) & (p.calls_med > 1.5 * p.A_calls_mean_lag1_3)).astype(int)
    A = [c for c in p if c.startswith("A_")]
    B = [c for c in p if c.startswith("B_") and p[c].notna().mean() > 0.3 and p[c].nunique() > 5]
    tr, te = p.year <= YTR, p.year > YTR
    p[B] = p[B].replace([np.inf, -np.inf], np.nan).astype(float)
    B = [c for c in B if p.loc[tr, c].nunique() > 5 and p.loc[te, c].nunique() > 5]
    A = [c for c in A if p.loc[tr, c].notna().any() and p.loc[te, c].notna().any()]
    SEEDS = range(5)
    def hgb(**k): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, **k)

    def fit_eval(cols, target="y"):
        preds = np.mean([hgb(random_state=s).fit(p.loc[tr, cols], p.loc[tr, target]).predict(p.loc[te, cols]) for s in SEEDS], axis=0)
        yt = p.loc[te, target]
        return dict(r2=r2_score(yt, preds), mae=mean_absolute_error(yt, preds), spearman=spearmanr(yt, preds).correlation), preds

    # placebo: region-constant random columns, to see how much any extra column helps just by letting trees tell regions apart
    rng = np.random.default_rng(0); rid = {r: rng.normal(size=5) for r in p.nuts2.unique()}
    for i in range(5): p[f"placebo_{i}"] = p.nuts2.map(lambda r: rid[r][i])
    PLC = [f"placebo_{i}" for i in range(5)]
    res = {}
    for name, cols in {"A_only": A, "A_plus_placebo": A + PLC, "B_only": B, "A_plus_B": A + B}.items():
        res[name], _ = fit_eval(cols)
    print(pd.DataFrame(res).T.round(3))

    # --- residual of A-only model (out-of-time: fit on other years) ---
    resid = pd.Series(index=p.index, dtype=float)
    for yr in sorted(p.year.unique()):
        m = p.year != yr
        resid[~m] = p.loc[~m, "y"] - hgb(random_state=0).fit(p.loc[m, A], p.loc[m, "y"]).predict(p.loc[~m, A])
    p["resid_A"] = resid

    # --- mutual information ---
    X = p[B].fillna(p[B].median())
    mi_y = mutual_info_regression(X, p.y, random_state=0, n_neighbors=5)
    mi_r = mutual_info_regression(X, p.resid_A, random_state=0, n_neighbors=5)
    sp_r = [spearmanr(X[c], p.resid_A).correlation for c in B]

    # --- permutation importance on held-out years, model A+B ---
    m = hgb(random_state=0).fit(p.loc[tr, A + B], p.loc[tr, "y"])
    pi = permutation_importance(m, p.loc[te, A + B], p.loc[te, "y"], n_repeats=15, random_state=0, scoring="r2")
    pim = pd.Series(pi.importances_mean, index=A + B); pis = pd.Series(pi.importances_std, index=A + B)

    # --- B on residual model (does B explain what A misses?) ---
    mr = hgb(random_state=0).fit(p.loc[tr, B], p.loc[tr, "resid_A"])
    r2_resid = r2_score(p.loc[te, "resid_A"], mr.predict(p.loc[te, B]))
    pir = permutation_importance(mr, p.loc[te, B], p.loc[te, "resid_A"], n_repeats=15, random_state=0, scoring="r2")

    imp = pd.DataFrame({"feature": B, "mi_with_target": mi_y, "mi_with_A_residual": mi_r, "spearman_with_A_residual": sp_r,
                        "perm_importance_AplusB": pim[B].values, "perm_importance_std": pis[B].values,
                        "perm_importance_on_residual": pir.importances_mean, "coverage": p[B].notna().mean().values})
    for c in ["mi_with_A_residual", "perm_importance_AplusB", "perm_importance_on_residual"]:
        imp[c + "_rank"] = imp[c].rank(ascending=False)
    imp["mean_rank"] = imp[[c for c in imp if c.endswith("_rank")]].mean(axis=1)
    imp = imp.sort_values("mean_rank"); imp.to_csv(RES / "B_feature_relevance.csv", index=False)
    pd.DataFrame({"feature": A, "perm_importance_AplusB": pim[A].values}).sort_values("perm_importance_AplusB", ascending=False).to_csv(RES / "A_feature_importance.csv", index=False)

    # --- grouped ablation by source family ---
    fam = {"capacity (beds, staff, discharges)": ["beds", "physicians", "nurses", "discharges"],
           "demography & health status": ["share_65", "population", "life_exp", "death_rate", "pop_65"],
           "economy & fiscal": ["gdp", "unemployment", "gov_balance", "gov_debt", "inflation"],
           "imaging/radiotherapy installed base": ["units_", "exams_"],
           "public health spending & capex": ["gov_capex", "gov_spend", "health_exp", "wb_health", "wb_gov_health"],
           "EU cohesion health investment": ["cohesion"]}
    abl = {}
    for fname, keys in fam.items():
        cols = [c for c in B if any(k in c for k in keys)]
        if not cols: continue
        with_only, _ = fit_eval(A + cols); without, _ = fit_eval(A + [c for c in B if c not in cols])
        abl[fname] = dict(n_features=len(cols), r2_A_plus_family=with_only["r2"], gain_over_A=with_only["r2"] - res["A_only"]["r2"],
                          gain_over_placebo=with_only["r2"] - res["A_plus_placebo"]["r2"],
                          loss_when_removed_from_AplusB=res["A_plus_B"]["r2"] - without["r2"])
    abl = pd.DataFrame(abl).T.sort_values("gain_over_A", ascending=False); abl.to_csv(RES / "B_family_ablation.csv")
    print(abl.round(4))

    # --- PCA on B levels ---
    Bl = [c for c in B if not c.endswith("_chg3y")]
    Z = StandardScaler().fit_transform(p[Bl].fillna(p[Bl].median()))
    pca = PCA(n_components=10, random_state=0).fit(Z); PCs = pca.transform(Z)
    load = pd.DataFrame(pca.components_.T, index=Bl, columns=[f"PC{i+1}" for i in range(10)])
    load.to_csv(RES / "pca_loadings.csv")
    pcs = pd.DataFrame({"PC": [f"PC{i+1}" for i in range(10)], "explained_var": pca.explained_variance_ratio_,
                        "spearman_with_target": [spearmanr(PCs[:, i], p.y).correlation for i in range(10)],
                        "spearman_with_A_residual": [spearmanr(PCs[:, i], p.resid_A).correlation for i in range(10)],
                        "top_loadings": [", ".join(f"{k.replace('B_','')}({v:+.2f})" for k, v in load[f"PC{i+1}"].sort_values(key=abs, ascending=False).head(4).items()) for i in range(10)]})
    pcs.to_csv(RES / "pca_components.csv", index=False); print(pcs.round(3).to_string())
    for k in (3, 5, 10):
        for i in range(k): p[f"PC{i+1}"] = PCs[:, i]
        res[f"A_plus_PC1-{k}"], _ = fit_eval(A + [f"PC{i+1}" for i in range(k)])

    # --- surge classification ---
    def auc(cols):
        s = [HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, random_state=r).fit(p.loc[tr, cols], p.loc[tr, "surge"]).predict_proba(p.loc[te, cols])[:, 1] for r in SEEDS]
        return roc_auc_score(p.loc[te, "surge"], np.mean(s, axis=0))
    surge = {"A_only": auc(A), "A_plus_B": auc(A + B), "A_plus_top10_B": auc(A + imp.feature.head(10).tolist()), "base_rate": p.surge.mean()}
    print("surge", surge)

    summary = {"rows": int(len(p)), "regions": int(p.nuts2.nunique()), "train_years": f"{Y0}-{YTR}", "test_years": f"{YTR+1}-{YTE}",
               "n_A": len(A), "n_B": len(B), "models": res, "B_on_A_residual_r2": r2_resid, "surge_auc": surge}
    (RES / "model_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=1, default=float))

    # --- figures ---
    top = imp.head(20)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    ax[0].barh(top.feature.str.replace("B_", ""), top.perm_importance_AplusB, xerr=top.perm_importance_std, color="#3b6ea5"); ax[0].set_title("Permutation importance (R² drop, A+B model, 2024-25)")
    ax[1].barh(top.feature.str.replace("B_", ""), top.mi_with_A_residual, color="#c26a2b"); ax[1].set_title("Mutual information with A-model residual")
    plt.tight_layout(); plt.savefig(RES / "B_feature_relevance_top20.png", dpi=130)
    plt.figure(figsize=(6, 4)); plt.bar(range(1, 11), pca.explained_variance_ratio_, color="#3b6ea5"); plt.plot(range(1, 11), np.cumsum(pca.explained_variance_ratio_), "o-", color="#c26a2b")
    plt.xlabel("Principal component"); plt.ylabel("explained variance"); plt.title("PCA of B features"); plt.tight_layout(); plt.savefig(RES / "pca_scree.png", dpi=130)
    if SPLIT == "late": p.to_parquet(ROOT / "data/panel_model_ready.parquet")


# ----------------------------------------------------------------------------------------------------
# region_outlook  (was code/05_challenge_check_and_2027_outlook.py)
# ----------------------------------------------------------------------------------------------------
def region_outlook():
    """(a) Check: does the TED-trained model rank regions the same way the challenge sample's 2026 medtech calls do?
(b) Output: 2027 outlook per NUTS2 region = model prediction (A+B, trained on 2021-2026) next to the challenge data's
    own A signal (medtech lots whose contract ends in 2026-2028).

    Former code/05_challenge_check_and_2027_outlook.py."""
    warnings.filterwarnings("ignore")
    ROOT = pathlib.Path(__file__).resolve().parents[1]; RES = ROOT / "results"
    CH = __import__("pipeline.common", fromlist=["REPO"]).REPO / "data/win-before-the-tender-drops/data/notices.parquet"
    n = pd.read_parquet(CH, columns=["tender_id", "notice_type", "published_at", "cpv_codes", "nuts_codes", "lots"])
    cpv = n.cpv_codes.apply(lambda x: list(x) if x is not None else [])
    n["med"] = cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))
    n["nuts2"] = n.nuts_codes.apply(lambda x: next((c[:4] for c in (x if x is not None else []) if len(c) >= 4), None))
    calls = n[n.med & (n.notice_type == "competition") & n.nuts2.notna()].groupby("nuts2").tender_id.nunique().rename("challenge_calls_2026")
    # A signal from the challenge data: medtech lots with a contract end date
    rows = []
    for _, r in n[n.med & n.nuts2.notna() & n.lots.notna()].iterrows():
        for l in r.lots:
            if l.get("contract_end") is not None: rows.append((r.nuts2, r.tender_id, pd.to_datetime(l["contract_end"], errors="coerce", utc=True)))
    ce = pd.DataFrame(rows, columns=["nuts2", "tender_id", "end"]).dropna()
    ce = ce[(ce.end.dt.year >= 2026) & (ce.end.dt.year <= 2028)].drop_duplicates(["nuts2", "tender_id"])
    ends = ce.groupby("nuts2").size().rename("challenge_A_contract_ends_2026_28")

    p = pd.read_parquet(ROOT / "data/panel_region_year.parquet")
    act = p.groupby("nuts2").calls_med.sum(); p = p[p.nuts2.isin(act[act >= 5].index)].copy()
    p.loc[p.year == 2026, "calls_med"] *= 12 / 11      # TED 2026 pulled to end of November
    p["y"] = np.log1p(p.calls_med)
    imp = pd.read_csv(RES / "B_feature_relevance.csv")
    A = [c for c in p if c.startswith("A_")]; B = imp.feature.tolist(); Btop = imp.feature.head(10).tolist()
    def model(cols, train_years, pred_year, data):
        tr = data[data.year.isin(train_years)]; te = data[data.year == pred_year]
        pr = np.mean([HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=s).fit(tr[cols], tr.y).predict(te[cols]) for s in range(5)], axis=0)
        return pd.Series(np.expm1(pr), index=te.nuts2.values)

    # (a) 2026 check (train 2021-2025)
    chk = pd.DataFrame({"pred_A": model(A, range(2021, 2026), 2026, p), "pred_A_B": model(A + B, range(2021, 2026), 2026, p),
                        "pred_A_Btop10": model(A + Btop, range(2021, 2026), 2026, p),
                        "ted_calls_2026": p[p.year == 2026].set_index("nuts2").calls_med}).join(calls, how="inner").fillna(0)
    out = {c: spearmanr(chk[c], chk.challenge_calls_2026).correlation for c in ["pred_A", "pred_A_B", "pred_A_Btop10"]}
    out["ted_vs_challenge_2026"] = spearmanr(chk.ted_calls_2026, chk.challenge_calls_2026).correlation
    out["regions"] = len(chk)
    pd.Series(out).to_csv(RES / "challenge_2026_rank_check.csv"); print(out)

    # (b) 2027 outlook: rebuild lag features for 2027 rows
    last = p[p.year == 2026].copy(); nxt = last.copy(); nxt["year"] = 2027
    g = p.set_index(["nuts2", "year"]).calls_med
    for k in (1, 2, 3): nxt[f"A_calls_lag{k}"] = [g.get((r, 2027 - k), 0) for r in nxt.nuts2]
    nxt["A_calls_mean_lag1_3"] = nxt[["A_calls_lag1", "A_calls_lag2", "A_calls_lag3"]].mean(axis=1)
    nxt["A_calls_trend"] = nxt.A_calls_lag1 - nxt.A_calls_lag2
    ga = p.set_index(["nuts2", "year"])
    for k in (1, 4, 5, 6, 7): nxt[f"A_awards_lag{k}"] = [ga.awards_med.get((r, 2027 - k), np.nan) for r in nxt.nuts2]
    for a, src in [("A_pins_lag1", "pins_med"), ("A_direct_lag1", "direct_med"), ("A_changes_lag1", "changes_med"), ("A_pharma_calls_lag1", "calls_pharma"), ("A_buyers_lag1", "buyers_med")]:
        nxt[a] = last[src].values
    # B: keep the 2026 row's values (as of 2024) - GUESS: B moves slowly; a proper rebuild would take values as of 2025
    pp = pd.concat([p, nxt]); pred = model(A + B, range(2021, 2027), 2027, pp)
    outlook = pd.DataFrame({"pred_medtech_calls_2027": pred.round(1), "ted_calls_2026": last.set_index("nuts2").calls_med.round(0),
                            "avg_calls_2023_25": p[p.year.between(2023, 2025)].groupby("nuts2").calls_med.mean().round(1)}).join(ends).join(calls).fillna(0)
    outlook["pred_change_vs_2026"] = (outlook.pred_medtech_calls_2027 - outlook.ted_calls_2026).round(1)
    outlook.sort_values("pred_medtech_calls_2027", ascending=False).to_csv(RES / "outlook_2027_by_region.csv")
    print(outlook.sort_values("pred_medtech_calls_2027", ascending=False).head(15))
