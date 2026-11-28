"""Refinement step 8: predict "this buyer publishes a medtech call in this CPV group within 6 / 12 months"
(whiteboard step 2: signal A + signal B, out = probability and window per buyer x CPV).

Models (all gradient boosting, like iteration 1, so the families can be compared):
  freq baseline  rank by calls in the last 3 years, then by recency (no model)
  A              the clock: history, intervals, anniversaries, contract ends, imaging cycle, buyer size, country
  A + placebo    A plus 5 random pair-constant columns (how much any extra column helps)
  A + Bd         plus in-data extra signals (PINs, modifications, direct awards, EU funds, framework, single bids)
  A + Br         plus iteration 1's regional prior (imaging base, economy, cohesion money, region trend)
  A + Bd + Br    everything
Splits (no look-ahead: every training window ends before the first test cutoff):
  main   train cutoffs 2019-01..2024-01, test 2025-01..2025-10 (y12) / train ..2024-07, test 2025-01..2026-04 (y6).
         Test is in the eForms era, where contract end dates exist.
  early  train 2019-01..2021-01, test 2022-01..2022-10 (y12), all pre-eForms. A check that results hold.
Metrics: ROC AUC, average precision, precision and recall in the top 1,000 pairs per cutoff, and coverage
(share of all calls in the window that come from a pair the panel already knew). The same metrics on "quiet"
pairs (no call in the last 12 months): frequent buyers are easy to predict, the quiet ones are where an early
signal is worth something."""
import json, os, pathlib, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "buyer_level"
RES.mkdir(parents=True, exist_ok=True)
K = 1000
SEEDS = (0, 1, 2)
SPLITS = {"main": {"y12": ("2019-01-01", "2024-01-01", "2025-01-01", "2025-10-01"),
                   "y6": ("2019-01-01", "2024-07-01", "2025-01-01", "2026-04-01")},
          "early": {"y12": ("2019-01-01", "2021-01-01", "2022-01-01", "2022-10-01"),
                    "y6": ("2019-01-01", "2021-04-01", "2022-01-01", "2022-07-01")}}


def load():
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    p["A_country"] = p.A_country.astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    rng = np.random.default_rng(0)
    pairs = p.pair.unique()
    for i in range(5):
        p[f"placebo_{i}"] = p.pair.map(dict(zip(pairs, rng.normal(size=len(pairs)))))
    return p


def families(p):
    A = [c for c in p if c.startswith("A_")]
    Bd = [c for c in p if c.startswith("Bd_")]
    Br = [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    PL = [f"placebo_{i}" for i in range(5)]
    return A, Bd, Br, PL


def model(seed):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                          l2_regularization=1.0, categorical_features="from_dtype", random_state=seed)


def fit_predict(tr, te, cols, y, seeds=SEEDS):
    cols = [c for c in cols if tr[c].notna().any()]  # e.g. contract-end fields before eForms
    return np.mean([model(s).fit(tr[cols], tr[y]).predict_proba(te[cols])[:, 1] for s in seeds], axis=0)


def scores(te, s, y):
    t = te[[y, "cutoff"]].assign(s=s)
    top = t.sort_values("s", ascending=False).groupby("cutoff").head(K)
    pos = t.groupby("cutoff")[y].sum()
    q = (te.A_calls_1y == 0).values  # quiet pairs: no call in the last 12 months, where early warning matters
    tq = t[q]
    topq = tq.sort_values("s", ascending=False).groupby("cutoff").head(K)
    return dict(auc=roc_auc_score(t[y], s), avg_precision=average_precision_score(t[y], s),
                precision_at_k=top[y].mean(),
                recall_at_k=(top.groupby("cutoff")[y].sum() / pos).mean(), base_rate=t[y].mean(),
                quiet_share_of_rows=q.mean(), quiet_base_rate=tq[y].mean(),
                quiet_auc=roc_auc_score(tq[y], tq.s), quiet_avg_precision=average_precision_score(tq[y], tq.s),
                quiet_precision_at_k=topq[y].mean())


def coverage(p, notices, a, b, months):
    """Share of calls in the test windows made by pairs that were already in the panel at the cutoff."""
    calls = notices[notices.kind == "call"][["buyer", "groups", "pub"]].explode("groups")
    calls["pair"] = calls.buyer + "#" + calls.groups
    out = []
    for c in pd.date_range(a, b, freq="QS"):
        w = calls[(calls.pub >= c) & (calls.pub < c + pd.DateOffset(months=months))]
        known = set(p.loc[p.cutoff == c, "pair"])
        out.append(w.pair.drop_duplicates().isin(known).mean())
    return float(np.mean(out))


def run(p, notices, split):
    A, Bd, Br, PL = families(p)
    sets = {"A": A, "A_plus_placebo": A + PL, "A_plus_Bd": A + Bd, "A_plus_Br": A + Br, "A_plus_Bd_Br": A + Bd + Br}
    out, imp, abl = {}, None, {}
    for y, (t0, t1, s0, s1) in SPLITS[split].items():
        tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
        te = p[(p.cutoff >= s0) & (p.cutoff <= s1)]
        r = {"freq_baseline": scores(te, te.A_calls_3y.values - 0.001 * te.A_months_since_call.fillna(999).values, y)}
        preds = {}
        for name, cols in sets.items():
            preds[name] = fit_predict(tr, te, cols, y, SEEDS if name in ("A", "A_plus_Bd_Br") else (0,))
            r[name] = scores(te, preds[name], y)
            print(split, y, name, {k: round(v, 4) for k, v in r[name].items()}, flush=True)
        r["coverage_of_calls_by_known_pairs"] = coverage(p, notices, s0, s1, 12 if y == "y12" else 6)
        r["rows_train"], r["rows_test"] = len(tr), len(te)
        out[y] = r
        if y == "y12":
            # family ablation: A plus one family of extra signals at a time
            fams = {"PINs and consultations": [c for c in Bd if "pin" in c],
                    "modifications and direct awards": [c for c in Bd if "change" in c or "direct" in c],
                    "single bids, EU funds, framework": [c for c in Bd if any(k in c for k in ("single", "eu_funds", "framework"))],
                    "regional prior (iteration 1 B)": Br}
            base = r["A"]["avg_precision"]
            for fname, cols in fams.items():
                s = scores(te, fit_predict(tr, te, A + cols, y, (0,)), y)
                abl[fname] = dict(n_features=len(cols), avg_precision=s["avg_precision"], auc=s["auc"],
                                  gain_ap_over_A=s["avg_precision"] - base,
                                  gain_ap_over_placebo=s["avg_precision"] - r["A_plus_placebo"]["avg_precision"])
            # the eForms clock: what the contract end fields add on top of the rest of A
            ce = [c for c in A if "contract" in c]
            s = scores(te, fit_predict(tr, te, [c for c in A if c not in ce], y, (0,)), y)
            abl["(A without contract-end fields)"] = dict(n_features=-len(ce), avg_precision=s["avg_precision"],
                                                         auc=s["auc"], gain_ap_over_A=s["avg_precision"] - base)
            # permutation importance of the full model on a test sample
            cols = sets["A_plus_Bd_Br"]
            cols = [c for c in cols if tr[c].notna().any()]
            m = model(0).fit(tr[cols], tr[y])
            smp = te.sample(min(len(te), 150_000), random_state=0)
            pi = permutation_importance(m, smp[cols], smp[y], scoring="average_precision", n_repeats=5,
                                        random_state=0)
            imp = pd.DataFrame({"feature": cols, "perm_importance_ap": pi.importances_mean,
                                "std": pi.importances_std}).sort_values("perm_importance_ap", ascending=False)
            imp["family"] = imp.feature.str.split("_").str[0]
    return out, imp, pd.DataFrame(abl).T


def plot(imp, path):
    top = imp.head(20)[::-1]
    col = top.family.map({"A": "#3b6ea5", "Bd": "#c26a2b", "Br": "#5b9a68"}).fillna("#888888")
    plt.figure(figsize=(8, 7))
    plt.barh(top.feature, top.perm_importance_ap, xerr=top["std"], color=col)
    plt.title("Permutation importance (drop in average precision)\nblue = A clock, orange = B in data, green = B regional")
    plt.tight_layout()
    plt.savefig(path, dpi=130)


if __name__ == "__main__":
    p = load()
    notices = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet")
    out_json = RES / "model_summary.json"
    summary = json.loads(out_json.read_text()) if out_json.exists() else {}
    for split in (os.environ.get("SPLITS", "main,early").split(",")):
        res, imp, abl = run(p, notices, split)
        summary[split] = res
        sub = RES if split == "main" else RES / "split_early"
        sub.mkdir(exist_ok=True)
        imp.to_csv(sub / "feature_importance.csv", index=False)
        abl.to_csv(sub / "family_ablation.csv")
        plot(imp, sub / "feature_importance_top20.png")
        print(abl.round(4).to_string())
        out_json.write_text(json.dumps(summary, indent=2, default=float))
