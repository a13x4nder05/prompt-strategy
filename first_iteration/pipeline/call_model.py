"""The call model (buyer x CPV group x quarter): evaluation, quiet-pair profile, signal tests.

Stages (run with `python run.py <stage>`): profile_quiet_pairs, evaluate_call_model, test_institution_signals, test_new_signals,
test_hannes_signals.
"""
import json, matplotlib, os, pathlib, re, warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from . import common
from sklearn.metrics import average_precision_score, roc_auc_score


# ----------------------------------------------------------------------------------------------------
# profile_quiet_pairs  (was code/11_quiet_pairs_profile.py)
# ----------------------------------------------------------------------------------------------------
warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = common.RESULTS / "quiet_pairs"
RES.mkdir(parents=True, exist_ok=True)

TYPES = [  # first match wins
    ("central purchasing", r"purchas|procure|zakup|zamowien|centrale d.?achat|achats|hansel|sykehusinnkjop|amgros|consip|"
                           r"ugap|resah|estar\b|soresa|aria\b|intercommunal|nhs supply|supply chain|beschaffung|einkauf|"
                           r"aankoop|inkoop|compras|acquisti|stazione unica|centrala|nakup|beszerz|hankinta|upphandling|"
                           r"indkob|innkjop|innkjøp|department of contracts|education procurement"),
    ("university hospital", r"univers|uniklin|klinik der|clinic|klinick|kliniczn|fakultn|universitair|universitari|"
                            r"\bchu\b|\bchru\b|policlinico|teaching hospital|academic|akademisk|medical center|medisch centrum|"
                            r"yliopist|ospedaliero.?universitar|szpital kliniczny"),
    ("defence or ministry", r"defen|bundeswehr|military|militar|wojsk|army|ministr|minist[eè]re|ministerstvo|"
                            r"ministerio|ministero|ministarstvo|bundesamt|agency|agentura|agencja"),
    ("regional health authority", r"\bregion|county|landsting|kraj\b|wojewodztw|azienda sanitaria|azienda usl|\basl\b|"
                                  r"\bausl\b|\basst\b|\bats\b|servicio de salud|servicio .*salud|sairaanhoitopiiri|"
                                  r"hyvinvointialue|health board|health service executive|hse\b|\bars\b|"
                                  r"agence regionale|helse .*rhf|\bhf\b|regionen|krajsk"),
    ("hospital", r"hospital|szpital|nemocnic|sykehus|sjukhus|krankenhaus|ospedal|spital|ziekenhuis|korhaz|kórház|"
                 r"bolnic|ligonin|slimnic|haigla|nemocnica|bolnišnic|ziekenhuizen|centre hospitalier|\bch\b|klinikum|"
                 r"zoz\b|spzoz|zespol opieki|zespół opieki|zaklad opieki|clinique|santé|zdrav|egeszseg|terveys"),
    ("municipality", r"municip|gmina|commune|kommune|kommun\b|stadt|city of|miasto|comune|ayuntamiento|"
                     r"concello|obec|mesto|grad\b|gemeente|kunta|kaupunki|dimos|varos"),
    ("university or research", r"universit|instytut|institut|institute|research|forschung|academy|akadem"),
]


def buyer_type(name):
    n = str(name).lower()
    for t, pat in TYPES:
        if re.search(pat, n):
            return t
    return "other"


def fit_predict():
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    p["A_country"] = p.A_country.astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    cols = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    (t0, t1), (s0, s1) = test_ranges()["main"]
    tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
    te = p[(p.cutoff >= s0) & (p.cutoff <= s1)].copy()
    cols = [c for c in cols if tr[c].notna().any()]   # e.g. eForms contract ends, empty before Nov 2023
    te["score"] = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                           min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                           random_state=s).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for s in (0, 1, 2)], axis=0)
    return te


def test_ranges(months=12):
    """(train, test) cutoff ranges of the evaluation scheme: 'main' and, under asis, the pre-eForms 'early'
    check. Under 70_15_15 there is one split; its validation block is in common.panel_ranges(months)['val']."""
    if common.SCHEME == "asis":
        if months == 12:
            return {"main": (("2019-01-01", "2024-01-01"), ("2025-01-01", "2025-10-01")),
                    "early": (("2019-01-01", "2021-01-01"), ("2022-01-01", "2022-10-01"))}
        return {"main": (("2019-01-01", "2024-07-01"), ("2025-01-01", "2026-04-01")),
                "early": (("2019-01-01", "2021-04-01"), ("2022-01-01", "2022-07-01"))}
    r = common.panel_ranges(months)
    return {"main": (r["train"], r["test"])}


def seg_table(q, by):
    def f(g):
        out = {"rows": len(g), "pairs": g.pair.nunique(), "base_rate": g.y12.mean(), "mean_score": g.score.mean(),
               "avg_precision": np.nan, "auc": np.nan, "lift_ap": np.nan}
        if g.y12.nunique() == 2 and len(g) >= 200:
            out.update(avg_precision=average_precision_score(g.y12, g.score), auc=roc_auc_score(g.y12, g.score),
                       lift_ap=average_precision_score(g.y12, g.score) / g.y12.mean())
        return pd.Series(out)
    return q.groupby(by, observed=True).apply(f).sort_values("rows", ascending=False)


def profile_quiet_pairs():
    """Quiet-pairs study, step 11: who are the quiet pairs, and where does the model rank them well or badly?

Quiet pair = buyer x CPV group with no medtech call in the 12 months before the cutoff. Uses the 2025 test
(cutoffs 2025-01..2025-10, 12-month window) of the full model (A + Bd + Br), trained on cutoffs up to 2024-01,
as in step 8. Buyer type is read from the buyer name with multilingual keywords (a guess at the institution
type; TED's own buyer-legal-type field was not in the medtech pull).
Outputs: results/quiet_pairs/profile_*.csv and test_predictions.parquet (used by step 13).

    Former code/11_quiet_pairs_profile.py."""
    te = fit_predict()
    te["buyer_type"] = te.buyer_name.apply(buyer_type)
    te["quiet"] = te.A_calls_1y == 0
    te[["pair", "buyer", "cpv4", "cutoff", "buyer_name", "country", "buyer_nuts2", "buyer_type", "quiet", "score", "y12",
        "A_buyer_calls_12m", "A_months_since_call", "A_months_since_any", "A_calls_all"]].to_parquet(RES / "test_predictions.parquet")
    q = te[te.quiet].copy()
    # how quiet: the whole buyer quiet in medtech, or only this CPV group
    q["buyer_state"] = np.where(q.A_buyer_calls_12m == 0, "buyer quiet in all medtech", "buyer active in other groups")
    q["history"] = pd.cut(q.A_calls_all, [-1, 0, 1, 3, 1e9], labels=["no call ever (only awards/PINs)", "1 call", "2-3 calls", "4+ calls"])
    q["silence"] = pd.cut(q.A_months_since_any, [-1, 12, 24, 48, 1e9], labels=["any notice < 1 y", "1-2 y", "2-4 y", "4-6 y"])
    print("quiet rows", len(q), "pairs", q.pair.nunique(), "base", round(q.y12.mean(), 3),
          "AP", round(average_precision_score(q.y12, q.score), 3))
    for by in ("buyer_type", "buyer_state", "history", "silence", "cpv4", "country"):
        t = seg_table(q, by)
        t.round(3).to_csv(RES / f"profile_{by}.csv")
        print("\n==", by); print(t.round(3).head(14).to_string())
    # misses: quiet pairs that called but sat in the bottom half of scores at their cutoff
    q["rank_pct"] = q.groupby("cutoff").score.rank(pct=True)
    miss = q[(q.y12 == 1) & (q.rank_pct < 0.5)]
    print("\ncalls from quiet pairs ranked in the bottom half:", round(len(miss) / q.y12.sum(), 3))
    print(miss.buyer_type.value_counts(normalize=True).round(3).to_string())
    print(miss.buyer_state.value_counts(normalize=True).round(3).to_string())


# ----------------------------------------------------------------------------------------------------
# evaluate_call_model  (was code/08_buyer_model.py)
# ----------------------------------------------------------------------------------------------------
def evaluate_call_model():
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
signal is worth something.

    Former code/08_buyer_model.py."""
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = common.RESULTS / "buyer_level"
    RES.mkdir(parents=True, exist_ok=True)
    K = 1000
    SEEDS = (0, 1, 2)
    SPLITS = {}
    for y, m in (("y12", 12), ("y6", 6)):
        for k, ((t0, t1), (s0, s1)) in test_ranges(m).items():
            SPLITS.setdefault(k, {})[y] = (t0, t1, s0, s1)
    PARAMS = {"max_iter": 250}
    GRID = (100, 250, 500, 800)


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
        return HistGradientBoostingClassifier(max_iter=PARAMS["max_iter"], learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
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
            val = {}
            if common.SCHEME != "asis":
                # validation block: pick the boosting rounds for this window by average precision (full model)
                v0, v1 = common.panel_ranges(12 if y == "y12" else 6)["val"]
                va = p[(p.cutoff >= v0) & (p.cutoff <= v1)]
                full = [c for c in A + Bd + Br if tr[c].notna().any()]
                for it in GRID:
                    PARAMS["max_iter"] = it
                    val[it] = float(average_precision_score(va[y], model(0).fit(tr[full], tr[y]).predict_proba(va[full])[:, 1]))
                PARAMS["max_iter"] = max(val, key=val.get)
                print(split, y, "validation AP by rounds", val, "chosen", PARAMS["max_iter"], flush=True)
            r = {"freq_baseline": scores(te, te.A_calls_3y.values - 0.001 * te.A_months_since_call.fillna(999).values, y)}
            preds = {}
            for name, cols in sets.items():
                preds[name] = fit_predict(tr, te, cols, y, SEEDS if name in ("A", "A_plus_Bd_Br") else (0,))
                r[name] = scores(te, preds[name], y)
                print(split, y, name, {k: round(v, 4) for k, v in r[name].items()}, flush=True)
            r["coverage_of_calls_by_known_pairs"] = coverage(p, notices, s0, s1, 12 if y == "y12" else 6)
            r["rows_train"], r["rows_test"] = len(tr), len(te)
            r["ranges"] = {"train": [t0, t1], "test": [s0, s1]}
            if val:
                r["validation"] = {"range": list(common.panel_ranges(12 if y == "y12" else 6)["val"]),
                                   "avg_precision_by_rounds": val, "chosen_rounds": PARAMS["max_iter"],
                                   "split_info": common.panel_ranges(12 if y == "y12" else 6)["info"]}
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


    p = load()
    notices = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet")
    out_json = RES / "model_summary.json"
    summary = json.loads(out_json.read_text()) if out_json.exists() else {}
    for split in (os.environ.get("SPLITS", ",".join(SPLITS)).split(",")):
        res, imp, abl = run(p, notices, split)
        summary[split] = res
        sub = RES if split == "main" else RES / "split_early"
        sub.mkdir(exist_ok=True)
        imp.to_csv(sub / "feature_importance.csv", index=False)
        abl.to_csv(sub / "family_ablation.csv")
        plot(imp, sub / "feature_importance_top20.png")
        print(abl.round(4).to_string())
        out_json.write_text(json.dumps(summary, indent=2, default=float))


# ----------------------------------------------------------------------------------------------------
# test_institution_signals  (was code/13_test_institution_signals.py)
# ----------------------------------------------------------------------------------------------------
def test_institution_signals():
    """Quiet-pairs study, step 13: do institution-level features help find the quiet pairs that will publish a call?

Base model = step 8's full model (A + Bd + Br). Each test adds one family of step 12's I_ features, all of them,
or a placebo (5 random buyer-constant columns). Splits as step 8 (12-month window): train 2019..2024-01 / test
2025, and train 2019..2021-01 / test 2022. Scores are averaged over 3 seeds. Reported on:
  quiet          pairs with no call in 12 months
  quiet buyers   the hardest part: the buyer had no medtech call in any group in 12 months
UK buyers are left out in step 7 (they left TED at Brexit).
Output: results/quiet_pairs/institution_test.csv

    Former code/13_test_institution_signals.py."""
    warnings.filterwarnings("ignore")
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = common.RESULTS / "quiet_pairs"
    SPLITS = {("2025" if k == "main" else "2022") if common.SCHEME == "asis" else "70_15_15_test": (t0, t1, s0, s1)
              for k, ((t0, t1), (s0, s1)) in test_ranges(12).items()}


    def load():
        p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
        i = pd.read_parquet(ROOT / "data" / "panel_institution.parquet").drop(columns=["buyer"])
        p = p.merge(i, on=["pair", "cutoff"], how="left")
        p = p.copy()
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


    out = run(load())
    out.round(4).to_csv(RES / "institution_test.csv", index=False)
    print(out.round(4).to_string())


# ----------------------------------------------------------------------------------------------------
# test_new_signals  (was code/22_test_new_signals.py)
# ----------------------------------------------------------------------------------------------------
def test_new_signals():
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
Output: results/new_signals/new_signal_test.csv

    Former code/22_test_new_signals.py."""
    warnings.filterwarnings("ignore")
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = common.RESULTS / "new_signals"
    RES.mkdir(parents=True, exist_ok=True)
    SPLITS = {("2025" if k == "main" else "2022") if common.SCHEME == "asis" else "70_15_15_test": (t0, t1, s0, s1)
              for k, ((t0, t1), (s0, s1)) in test_ranges(12).items()}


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


    out = run(load())
    out.round(4).to_csv(RES / "new_signal_test.csv", index=False)
    print(out.round(4).to_string())


# ----------------------------------------------------------------------------------------------------
# test_hannes_signals  (new: Hannes's Predikt signals, built by panel.build_hannes_signal_features)
# ----------------------------------------------------------------------------------------------------
def test_hannes_signals():
    """Step 27: do Hannes's Predikt signals (training-data/RESEARCH.md) improve the call model?

Base model = step 8's full model (A + Bd + Br), as in steps 13 and 22. Each test adds one family of step 26's
features, or all of them, or a placebo with the family's grain (5 random columns, constant within it):
  + placebo (country x year)        control for HE_ elections, HF_ fiscal quarter, HH_ health spending
  + placebo (group x year)          control for HM_ / HMh_ MDR (same value for every buyer in a CPV group)
  + placebo (country x group x yr)  control for HK_ regional cascade
A family helps only if its gain is above its placebo's in both splits. Splits as step 8 (12-month window):
train 2019..2024-01 / test 2025, and train 2019..2021-01 / test 2022 (under 70_15_15, the one test block).
Scores are averaged over 3 seeds. Segments: all pairs, quiet pairs (no call in 12 months), quiet buyers
(no medtech call in any group in 12 months).
Output: results/hannes_signals/hannes_signal_test.csv"""
    warnings.filterwarnings("ignore")
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RES = common.RESULTS / "hannes_signals"
    RES.mkdir(parents=True, exist_ok=True)
    SPLITS = {("2025" if k == "main" else "2022") if common.SCHEME == "asis" else "70_15_15_test": (t0, t1, s0, s1)
              for k, ((t0, t1), (s0, s1)) in test_ranges(12).items()}
    p = pd.read_parquet(ROOT / "data" / "panel_buyer_cpv_quarter.parquet")
    p = p.merge(pd.read_parquet(ROOT / "data" / "panel_hannes_signals.parquet"), on=["pair", "cutoff"], how="left")
    p["A_country"] = p.A_country.astype("category")
    p["A_cpv4"] = p.cpv4.astype("category")
    rng = np.random.default_rng(1)
    yr = p.cutoff.dt.year.astype(str)
    grains = {"c": p.country.astype(str) + "|" + yr, "g": p.cpv4.astype(str) + "|" + yr,
              "k": p.country.astype(str) + "|" + p.cpv4.astype(str) + "|" + yr}
    for g, key in grains.items():
        u = key.unique()
        for k in range(5):
            p[f"placebo_{g}{k}"] = key.map(dict(zip(u, rng.normal(size=len(u)))))
    base = [c for c in p if c.startswith(("A_", "Bd_"))] + [c for c in p if c.startswith("Br_") and p[c].notna().mean() > 0.3]
    fam = lambda pre: [c for c in p if c.startswith(pre)]
    PL = lambda g: [f"placebo_{g}{k}" for k in range(5)]
    sets = {"base (A + all B)": base,
            "+ placebo (country x year)": base + PL("c"),
            "+ placebo (group x year)": base + PL("g"),
            "+ placebo (country x group x year)": base + PL("k"),
            "+ elections (HE)": base + fam("HE_"),
            "+ fiscal quarter (HF)": base + fam("HF_"),
            "+ MDR, as known then (HM)": base + fam("HM_"),
            "+ MDR, Hannes's fixed dates (HMh)": base + fam("HMh_"),
            "+ health spending (HH)": base + fam("HH_"),
            "+ regional cascade (HK)": base + fam("HK_"),
            "+ all Hannes (HE + HF + HM + HH + HK)": base + fam(("HE_", "HF_", "HM_", "HH_", "HK_"))}
    rows, imps = [], []
    for split, (t0, t1, s0, s1) in SPLITS.items():
        tr = p[(p.cutoff >= t0) & (p.cutoff <= t1)]
        te = p[(p.cutoff >= s0) & (p.cutoff <= s1)]
        segs = {"all": np.ones(len(te), bool), "quiet": (te.A_calls_1y == 0).values,
                "quiet buyers": (te.A_buyer_calls_12m == 0).values}
        for name, cols in sets.items():
            cols = [c for c in cols if tr[c].notna().any()]
            s = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                         min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                         random_state=k).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for k in range(3)], axis=0)
            for seg, m in segs.items():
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
    out.round(4).to_csv(RES / "hannes_signal_test.csv", index=False)
    print(out.round(4).to_string())
