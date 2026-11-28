"""Step 22: do the new sources (national-only history, COCIR equipment age, RRF funding) improve the model?


Base model = step 8's full model (A + Bd + Br). Each test adds one family of step 21's features, all of
them, or a placebo. Two placebos, because the families differ in kind:
  + placebo (buyer)     5 random columns, constant per buyer (the control for the buyer-level N_ family)
  + placebo (country)   5 random columns, constant per country and year (the control for C_ and R_,
                        which are country-level and change over time)
Splits as step 8 (12-month window): train 2019..2024-01 / test 2025, and train 2019..2021-01 / test 2022.
Scores are averaged over 3 seeds. Segments of the test rows:
  all            every pair
  quiet          pairs with no call in 12 months
  quiet buyers   the buyer had no medtech call in any group in 12 months
  national data  rows in countries where OpenTender has national-only records for the whole lag window
  quiet buyers, national data   the two above together, where national history should matter most
  imaging 3311   CPV group 3311, the only rows with COCIR values
The 2022 test cannot measure the 24-month-lag national family: its training cutoffs (2019-21) would need
national data from before 2017, so the family is empty there and the model ignores it.
Output: results/new_signals/new_signal_test.csv"""
import pathlib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "new_signals"
RES.mkdir(parents=True, exist_ok=True)
SPLITS = {"2025": ("2019-01-01", "2024-01-01", "2025-01-01", "2025-10-01"),
          "2022": ("2019-01-01", "2021-01-01", "2022-01-01", "2022-10-01")}


def load():
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    n = pd.read_parquet(ROOT / "data" / "panel_new_signals.parquet")
    p = p.merge(n, on=["pair", "cutoff"], how="left")
    p["A_country"] = p.A_country.astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    rng = np.random.default_rng(1)
    b = p.buyer.unique()
    for k in range(5):
        p[f"placebo_b{k}"] = p.buyer.map(dict(zip(b, rng.normal(size=len(b)))))
    cy = (p.country.astype(str) + "|" + p.cutoff.dt.year.astype(str))
    u = cy.unique()
    for k in range(5):
        p[f"placebo_c{k}"] = cy.map(dict(zip(u, rng.normal(size=len(u)))))
    return p


def run(p):
    base = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    N = [c for c in p if c.startswith("N_")]
    NF = [c for c in p if c.startswith("NF_")]
    C = [c for c in p if c.startswith("C_")]
    R = [c for c in p if c.startswith("R_")]
    sets = {"base (A + all B)": base,
            "+ placebo (buyer)": base + [f"placebo_b{k}" for k in range(5)],
            "+ placebo (country)": base + [f"placebo_c{k}" for k in range(5)],
            "+ national history (N)": base + N,
            "+ national history, 12-month lag (NF, sensitivity)": base + NF,
            "+ COCIR age (C)": base + C}
    if R:
        sets["+ RRF health (R)"] = base + R
    sets["+ all new (N + C" + (" + R)" if R else ")")] = base + N + C + R
    rows, imp = [], []
    for split, (t0, t1, s0, s1) in SPLITS.items():
        tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
        te = p[(p.cutoff >= s0) & (p.cutoff <= s1)]
        segs = {"all": pd.Series(True, index=te.index), "quiet": te.A_calls_1y == 0,
                "quiet buyers": te.A_buyer_calls_12m == 0, "national data": te.N_covered == 1,
                "quiet buyers, national data": (te.A_buyer_calls_12m == 0) & (te.N_covered == 1),
                "imaging 3311": te.cpv4 == "3311"}
        for name, cols in sets.items():
            cols = [c for c in cols if tr[c].notna().any()]
            s = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                         min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                         random_state=k).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for k in range(3)], axis=0)
            for seg, m in segs.items():
                m = m.values
                y, sc = te.y12.values[m], s[m]
                top = (pd.DataFrame({"y": y, "s": sc, "c": te.cutoff.values[m]})
                       .sort_values("s", ascending=False).groupby("c").head(500))
                rows.append(dict(test=split, segment=seg, model=name, rows=int(m.sum()), base_rate=y.mean(),
                                 auc=roc_auc_score(y, sc), avg_precision=average_precision_score(y, sc),
                                 precision_top500=top.y.mean()))
            print(split, name, [(r["segment"], round(r["avg_precision"], 4), round(r["auc"], 4)) for r in rows[-len(segs):]],
                  flush=True)
    out = pd.DataFrame(rows)
    b = out[out.model == "base (A + all B)"].set_index(["test", "segment"])
    out["gain_ap"] = out.apply(lambda r: r.avg_precision - b.loc[(r.test, r.segment), "avg_precision"], axis=1)
    out["gain_auc"] = out.apply(lambda r: r.auc - b.loc[(r.test, r.segment), "auc"], axis=1)
    return out


if __name__ == "__main__":
    out = run(load())
    out.round(4).to_csv(RES / "new_signal_test.csv", index=False)
    print(out.round(4).to_string())
