"""(a) Check: does the TED-trained model rank regions the same way the challenge sample's 2026 medtech calls do?
(b) Output: 2027 outlook per NUTS2 region = model prediction (A+B, trained on 2021-2026) next to the challenge data's
    own A signal (medtech lots whose contract ends in 2026-2028)."""
import pathlib, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]; RES = ROOT / "results"
CH = ROOT.parent / "data/win-before-the-tender-drops/data/notices.parquet"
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
