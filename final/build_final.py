"""Collect the finished outputs into final/results/ and write metrics.json from their source files.

Run from the repository root after the pipeline:  .venv/bin/python final/build_final.py
"""
import json, pathlib, shutil
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
FI, TI, OUT = ROOT / "first_iteration", ROOT / "third-iteration", ROOT / "final" / "results"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.loads(p.read_text())

bl = J(FI / "results/buyer_level/model_summary.json")
y12 = bl["main"]["y12"]
deals = J(FI / "results/deals/deals_summary.json")
s4 = J(FI / "results/step4/step4_summary.json")
s5 = J(FI / "results/step5/step5_summary.json")
alerts = J(TI / "models/late-rescored/alerts-backtest-quiet-H3-k25.json")
cc = bl["challenge_check"]
r3 = lambda x: round(float(x), 3)

metrics = {
    "call_model_12m_test_2025": {
        "model_auc": r3(y12["A"]["auc"]), "model_ap": r3(y12["A"]["avg_precision"]),
        "frequency_baseline_auc": r3(y12["freq_baseline"]["auc"]), "frequency_baseline_ap": r3(y12["freq_baseline"]["avg_precision"]),
        "base_rate": r3(y12["A"]["base_rate"]),
    },
    "quiet_pairs_12m_test_2025": {
        "model_auc": r3(y12["A"]["quiet_auc"]), "model_ap": r3(y12["A"]["quiet_avg_precision"]),
        "frequency_baseline_auc": r3(y12["freq_baseline"]["quiet_auc"]), "frequency_baseline_ap": r3(y12["freq_baseline"]["quiet_avg_precision"]),
        "base_rate": r3(y12["A"]["quiet_base_rate"]),
        "b_signals_all_ap": r3(y12.get("A_plus_B", y12["A_plus_Bd"])["quiet_avg_precision"]),
    },
    "early_warning_alerts": {k: alerts[k] for k in ["horizon_months", "budget_per_cutoff", "cutoffs", "alerts", "hits", "precision",
                                                     "base_rate_in_pool", "lift", "alerts_with_cited_notice",
                                                     "median_alert_lead_days", "median_evidence_lead_days"]},
    "deal_type_2_new_category": {k: r3(v) for k, v in deals["type2_new_group_model"]["model"].items() if k != "rows"},
    "deal_type_2_baseline": {k: r3(v) for k, v in deals["type2_new_group_model"]["baseline_country_popularity"].items() if k != "rows"},
    "deals_2027": deals["deals_2027"],
    "supplier_match_precision_at_10": r3(s4["link features (step 3)"]["supplier_all"]["precision_at_10"]),
    "supplier_match_base_rate": r3(s4["link features (step 3)"]["supplier_all"]["base_rate"]),
    "graph_2027": {"nodes": s5["nodes"], "tenders_by_deal_type": s5["tenders_by_deal_type"]},
    "challenge_sample_check": {k: cc[k] for k in ["auc_on_challenge_buyers", "auc_freq_baseline", "auc_ceiling_ted_truth",
                                                  "auc_national_only_calls", "share_of_challenge_calls_from_known_pairs"]},
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

# curated outputs, small enough to read
feed = pd.read_csv(FI / "results/buyer_level/feed_2027_probable.csv", low_memory=False)
feed.head(500).to_csv(OUT / "feed_2027_top500.csv", index=False)
ew = pd.read_csv(FI / "results/buyer_level/feed_2027_early_warnings.csv", low_memory=False)
ew.head(300).to_csv(OUT / "early_warnings_2027_top300.csv", index=False)
d = pd.read_csv(FI / "results/deals/deals_2027.csv", low_memory=False)
d.groupby(d.columns[d.columns.str.contains("deal_type")][0] if d.columns.str.contains("deal_type").any() else d.columns[0],
          group_keys=False).head(100).to_csv(OUT / "deals_2027_top100_per_type.csv", index=False)
with open(FI / "results/step6/step6_briefs_2027.jsonl") as f, open(OUT / "call_briefs_2027_sample.jsonl", "w") as g:
    for i, line in enumerate(f):
        if i >= 50:
            break
        g.write(line)
shutil.copy(TI / "models/late-rescored/case-cards-quiet-H3-k25.jsonl", OUT / "dated_cases_backtest.jsonl")
print(json.dumps(metrics, indent=2)[:3000])
print("wrote", sorted(p.name for p in OUT.iterdir()))
