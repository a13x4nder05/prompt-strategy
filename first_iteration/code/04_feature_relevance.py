"""Which B features help predict medtech calls beyond the A (history/cycle) signals?
Methods: (1) model comparison A vs A+B with a time split, (2) permutation importance,
(3) mutual information with the target and with the A-model residual, (4) PCA on B,
(5) grouped ablation by source family, (6) 'surge' classification AUC."""
import pathlib, json, warnings, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import mutual_info_regression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
import os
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
