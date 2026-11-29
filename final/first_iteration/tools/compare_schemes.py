"""Side-by-side test scores of the two evaluation schemes, from the summaries the stages write.
Writes results/review/scheme_comparison.csv. Run after `python run.py heavy`."""
import json, pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = {"asis": ROOT / "results", "70_15_15": ROOT / "results" / "split_70_15_15"}


def get(path, *keys):
    try:
        x = json.loads(path.read_text())
        for k in keys:
            x = x[k]
        return x
    except (FileNotFoundError, KeyError, TypeError):
        return None


rows = []
for sch, b in BASE.items():
    ms = b / "buyer_level" / "model_summary.json"
    split = "main"
    for y in ("y12", "y6"):
        for fs in ("freq_baseline", "A", "A_plus_Bd_Br"):
            for m in ("auc", "avg_precision", "quiet_auc", "quiet_avg_precision", "precision_at_k"):
                rows.append((sch, f"call model {y}", fs, m, get(ms, split, y, fs, m)))
        rows.append((sch, f"call model {y}", "test cutoffs", "range", str(get(ms, split, y, "ranges", "test"))))
        rows.append((sch, f"call model {y}", "train cutoffs", "range", str(get(ms, split, y, "ranges", "train"))))
    s3 = b / "step3" / "step3_summary.json"
    for m in ("hit5_in_candidates", "candidate_recall", "auc_rows"):
        rows.append((sch, "link model (step 3)", "model", m, get(s3, "link_model_main_split", "model", m)))
    for m in ("incumbent_keeps_rate", "auc_link_model", "auc_pair_share_baseline", "mean_p_incumbent"):
        rows.append((sch, "incumbent", "model", m, get(s3, "link_model_main_split", "incumbent", m)))
    rows.append((sch, "incumbent", "model", "ece", get(s3, "link_model_main_split", "incumbent", "reliability_raw", "ece")))
    rows.append((sch, "incumbent", "calibration", "used", get(s3, "incumbent_calibration", "used")))
    for m in ("newcomer_rate_test", "auc"):
        rows.append((sch, "newcomer model", "model", m, get(s3, "newcomer_model", m)))
    rows.append((sch, "newcomer model", "pairs with history", "auc", get(s3, "newcomer_model", "with_pair_history", "auc")))
    rows.append((sch, "step 3 feed", "stages", "counts", str(get(s3, "feed_2027", "stages"))))
    dl = b / "deals" / "deals_summary.json"
    for m in ("auc", "avg_precision", "base_rate", "precision_top500_per_quarter"):
        rows.append((sch, "type 2 new-category model", "model", m, get(dl, "type2_new_group_model", "model", m)))
        rows.append((sch, "type 2 new-category model", "baseline country popularity", m,
                     get(dl, "type2_new_group_model", "baseline_country_popularity", m)))
    rows.append((sch, "deals 2027", "counts", "by type", str(get(dl, "deals_2027"))))
    s4 = b / "step4" / "step4_summary.json"
    for v in ("cascade (fit features + title blend)", "link features (step 3)", "baseline market share"):
        rows.append((sch, "step 4 match", v, "supplier precision@10", get(s4, v, "supplier_all", "precision_at_10")))
        rows.append((sch, "step 4 match", v, "supplier recall@10", get(s4, v, "supplier_all", "recall_at_10")))
        rows.append((sch, "step 4 match", v, "newcomer precision@10", get(s4, v, "supplier_newcomer", "precision_at_10")))
        rows.append((sch, "step 4 match", v, "newcomer winner in top 10", get(s4, v, "tender_newcomer", "hit_at_10")))
d = pd.DataFrame(rows, columns=["scheme", "model", "variant", "metric", "value"])
w = d.pivot_table(index=["model", "variant", "metric"], columns="scheme", values="value", aggfunc="first").reset_index()
out = ROOT / "results" / "review" / "scheme_comparison.csv"
out.parent.mkdir(parents=True, exist_ok=True)
w.to_csv(out, index=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 200)
print(w.to_string())
