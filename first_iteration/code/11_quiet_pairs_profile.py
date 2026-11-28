"""Quiet-pairs study, step 11: who are the quiet pairs, and where does the model rank them well or badly?

Quiet pair = buyer x CPV group with no medtech call in the 12 months before the cutoff. Uses the 2025 test
(cutoffs 2025-01..2025-10, 12-month window) of the full model (A + Bd + Br), trained on cutoffs up to 2024-01,
as in step 8. Buyer type is read from the buyer name with multilingual keywords (a guess at the institution
type; TED's own buyer-legal-type field was not in the medtech pull).
Outputs: results/quiet_pairs/profile_*.csv and test_predictions.parquet (used by step 13)."""
import pathlib, re, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "quiet_pairs"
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
    tr = p[(p.cutoff >= "2019-01-01") & (p.cutoff <= "2024-01-01")]
    te = p[(p.cutoff >= "2025-01-01") & (p.cutoff <= "2025-10-01")].copy()
    te["score"] = np.mean([HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                           min_samples_leaf=100, l2_regularization=1.0, categorical_features="from_dtype",
                           random_state=s).fit(tr[cols], tr.y12).predict_proba(te[cols])[:, 1] for s in (0, 1, 2)], axis=0)
    return te


def seg_table(q, by):
    def f(g):
        out = {"rows": len(g), "pairs": g.pair.nunique(), "base_rate": g.y12.mean(), "mean_score": g.score.mean(),
               "avg_precision": np.nan, "auc": np.nan, "lift_ap": np.nan}
        if g.y12.nunique() == 2 and len(g) >= 200:
            out.update(avg_precision=average_precision_score(g.y12, g.score), auc=roc_auc_score(g.y12, g.score),
                       lift_ap=average_precision_score(g.y12, g.score) / g.y12.mean())
        return pd.Series(out)
    return q.groupby(by, observed=True).apply(f).sort_values("rows", ascending=False)


if __name__ == "__main__":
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
