"""Per-tender feature contributions (SHAP via XGBoost pred_contribs) for August 2026 test rows."""
import json, numpy as np, pandas as pd, xgboost as xgb
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "training-data/output"
A = ["A_pin","A_expiry","A_cycle","A_mdr","A_equip_age","A_contract_end_365","A_contract_end_180"]
B = ["B_single_bid","B_rrf_pressure","B_health_growth","B_fiscal_spike","B_maintenance","B_election_freeze",
     "B_recent_award","B_hhi","B_mod_count_12m","B_region_cascade_90","B_region_cascade_180","B_region_cascade_365"]
T = ["eval_month","mdr_deadline_within_365d","mdr_past_deadline","rrf_days_to_deadline","amp_q_pressure"]
PC = [f"PC{i}" for i in range(1,13)]
FEATS = A + B + T + PC
fam = {**{f:"A-signal (trigger)" for f in A}, **{f:"B-signal (amplifier/dampener)" for f in B},
       **{f:"Temporal" for f in T}, **{f:"PCA component" for f in PC}}

df = pd.read_csv(OUT/"model_training_data.csv", parse_dates=["eval_date"]).dropna(subset=["buyer_key"])
aug = df[(df.eval_date >= "2026-08-01") & (df.eval_date < "2026-09-01")].copy().reset_index(drop=True)
m = xgb.Booster(); m.load_model(str(OUT/"model.json"))
assert m.num_features() == len(FEATS), (m.num_features(), len(FEATS))
dm = xgb.DMatrix(aug[FEATS].fillna(0).values)
contrib = m.predict(dm, pred_contribs=True)          # log-odds; last col = bias
margin = contrib.sum(1); prob = 1/(1+np.exp(-margin))
aug["prob"] = prob
# sanity vs saved predictions
tp = pd.read_csv(OUT/"test_predictions.csv", parse_dates=["eval_date"])
chk = aug.merge(tp, on=["buyer_key","eval_date","horizon_days","cpv_prefix"], suffixes=("","_saved"))
print("max |prob diff| vs test_predictions.csv:", float((chk.prob-chk.prob_saved).abs().max()), "rows", len(chk))

thr = [0,.40,.55,.70,.85,1.01]
aug["stars"] = pd.cut(aug.prob, bins=thr, labels=[1,2,3,4,5], right=False).astype(int)
aug["base_logodds"] = contrib[:,-1]
long = []
for i, r in aug.iterrows():
    for j, f in enumerate(FEATS):
        long.append({"row": i, "buyer_name": r.buyer_name, "country": r.country, "cpv_prefix": r.cpv_prefix,
                     "eval_date": r.eval_date.date(), "horizon_days": r.horizon_days, "feature": f, "family": fam[f],
                     "value": r[f], "contribution_logodds": float(contrib[i,j])})
long = pd.DataFrame(long)
long.to_csv(OUT/"august_explain/august_feature_contributions_long.csv", index=False)
wide = aug[["buyer_key","buyer_name","country","cpv_prefix","eval_date","horizon_days","label_tender_appeared",
            "label_tender_date","prob","stars","base_logodds"]+FEATS].copy()
for j,f in enumerate(FEATS): wide[f"shap_{f}"] = contrib[:,j]
wide.sort_values("prob", ascending=False).to_csv(OUT/"august_explain/august_predictions_explained.csv", index=False)

# JSON for the page
rows = []
for i, r in aug.sort_values("prob", ascending=False).iterrows():
    rows.append({"buyer": r.buyer_name, "key": str(r.buyer_key), "country": r.country, "cpv": str(r.cpv_prefix),
                 "date": str(r.eval_date.date()), "h": int(r.horizon_days), "label": int(r.label_tender_appeared),
                 "tdate": None if pd.isna(r.label_tender_date) else str(r.label_tender_date)[:10],
                 "prob": float(r.prob), "stars": int(r.stars), "base": float(contrib[i,-1]),
                 "c": [round(float(x),4) for x in contrib[i,:-1]],
                 "v": [None if pd.isna(r[f]) else round(float(r[f]),4) for f in FEATS]})
json.dump({"features": FEATS, "family": [fam[f] for f in FEATS], "rows": rows},
          open(OUT/"august_explain/august_explain.json","w"), ensure_ascii=False)
print(aug[["buyer_name","country","cpv_prefix","eval_date","horizon_days","label_tender_appeared","prob","stars"]].sort_values("prob").to_string())
mean_abs = pd.Series(np.abs(contrib[:,:-1]).mean(0), index=FEATS).sort_values(ascending=False)
print(mean_abs.head(15)); print("base", contrib[0,-1])

# ── PCA loadings: refit on the same signal matrix so PCs get readable names ──
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
SIG = A + B + T
full = pd.read_csv(OUT/"model_training_data.csv")
Xs = StandardScaler().fit_transform(full[SIG].fillna(0).values.astype(float))
p = PCA(n_components=12).fit(Xs)
Z = p.transform(Xs)
corr_sign = [np.sign(np.corrcoef(Z[:,k], full[f"PC{k+1}"])[0,1]) for k in range(12)]
print("PC reproduction |corr|:", [round(abs(np.corrcoef(Z[:,k], full[f'PC{k+1}'])[0,1]),4) for k in range(12)])
load = pd.DataFrame((p.components_.T * np.array(corr_sign)), index=SIG, columns=PC)
load.to_csv(OUT/"august_explain/pca_loadings_current.csv")
pcinfo = {}
for k,c in enumerate(PC):
    s = load[c].reindex(load[c].abs().sort_values(ascending=False).index)
    pcinfo[c] = {"var": round(float(p.explained_variance_ratio_[k]),4),
                 "top": [[i, round(float(s[i]),2)] for i in s.index[:3]]}
    print(c, pcinfo[c])
j = json.load(open(OUT/"august_explain/august_explain.json")); j["pca"] = pcinfo
json.dump(j, open(OUT/"august_explain/august_explain.json","w"), ensure_ascii=False)
