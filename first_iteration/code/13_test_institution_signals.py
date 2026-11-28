"""Quiet-pairs study, step 13: do institution-level features help find the quiet pairs that will publish a call?

Base model = step 8's full model (A + Bd + Br). Each test adds one family of step 12's I_ features, all of them,
or a placebo (5 random buyer-constant columns). Splits as step 8 (12-month window): train 2019..2024-01 / test
2025, and train 2019..2021-01 / test 2022. Scores are averaged over 3 seeds. Reported on:
  quiet          pairs with no call in 12 months
  quiet buyers   the hardest part: the buyer had no medtech call in any group in 12 months
UK buyers are left out (the UK left TED after Brexit, so their pairs are trivially negative).
Output: results/quiet_pairs/institution_test.csv"""
import pathlib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "quiet_pairs"
SPLITS = {"2025": ("2019-01-01", "2024-01-01", "2025-01-01", "2025-10-01"),
          "2022": ("2019-01-01", "2021-01-01", "2022-01-01", "2022-10-01")}


def load():
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    i = pd.read_parquet(ROOT / "data" / "panel_institution.parquet").drop(columns=["buyer"])
    p = p.merge(i, on=["pair", "cutoff"], how="left")
    p = p[p.country != "GB"].copy()
    for c in ("A_country", "I_type", "I_legal", "I_activity"):
        p[c] = p[c].astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    rng = np.random.default_rng(1)
    b = p.buyer.unique()
    for k in range(5):
        p[f"placebo_{k}"] = p.buyer.map(dict(zip(b, rng.normal(size=len(b)))))
    return p


def run(p):
    base = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    I = [c for c in p if c.startswith("I_")]
    sets = {"base (A + all B)": base,
            "+ placebo": base + [f"placebo_{k}" for k in range(5)],
            "+ buyer type": base + ["I_type", "I_legal", "I_activity"],
            "+ health building works": base + [c for c in I if c.startswith("I_build")],
            "+ equipment maintenance": base + [c for c in I if c.startswith("I_maint")],
            "+ hospital IT systems": base + [c for c in I if c.startswith("I_it")],
            "+ all institution features": base + I}
    rows = []
    for split, (t0, t1, s0, s1) in SPLITS.items():
        tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
        te = p[(p.cutoff >= s0) & (p.cutoff <= s1)]
        segs = {"quiet": te.A_calls_1y == 0, "quiet buyers": te.A_buyer_calls_12m == 0}
        for name, cols in sets.items():
            cols = [c for c in cols if tr[c].notna().any()]
            s = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                         min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                         random_state=k).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for k in range(3)], axis=0)
            for seg, m in segs.items():
                y, sc = te.y12.values[m.values], s[m.values]
                top = pd.DataFrame({"y": y, "s": sc, "c": te.cutoff.values[m.values]}).sort_values("s", ascending=False).groupby("c").head(500)
                rows.append(dict(test=split, segment=seg, model=name, rows=int(m.sum()), base_rate=y.mean(),
                                 auc=roc_auc_score(y, sc), avg_precision=average_precision_score(y, sc),
                                 precision_top500=top.y.mean()))
            print(split, name, [(r["segment"], round(r["avg_precision"], 4), round(r["auc"], 4)) for r in rows[-2:]], flush=True)
    out = pd.DataFrame(rows)
    b = out[out.model == "base (A + all B)"].set_index(["test", "segment"])
    out["gain_ap"] = out.apply(lambda r: r.avg_precision - b.loc[(r.test, r.segment), "avg_precision"], axis=1)
    out["gain_auc"] = out.apply(lambda r: r.auc - b.loc[(r.test, r.segment), "auc"], axis=1)
    return out


if __name__ == "__main__":
    out = run(load())
    out.round(4).to_csv(RES / "institution_test.csv", index=False)
    print(out.round(4).to_string())
