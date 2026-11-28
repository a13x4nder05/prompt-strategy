"""Evaluate a frozen linked-evidence checkpoint on its reserved anchors."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from .data import Timeline, cpvs_of, day, read_config, read_jsonl, string_hash, write_json, write_jsonl
from .evaluate import date_label
from .linked import BIN_ENDS, Evidence, pair_examples, planning, smooth_pool


def _rank_metrics(data, enc, cfg, bundle, destination):
    evidence = Evidence(enc, data.vocabulary, bundle["categories"], cfg)
    timeline = Timeline(data.notices, data.documents, data.events,
                        cfg["examples"]["category_digits"])
    anchors = read_jsonl(destination / "heldout-anchor-index.jsonl")
    anchor_refs = {row["notice_ref"] for row in anchors}
    anchor_by_ref = {row["notice_ref"]: row for row in anchors}
    final_day = day(cfg["coverage"]["end"]).toordinal()
    pairs, _, rows, _ = pair_examples(data, timeline, evidence, cfg, final_day + 1)

    collected = defaultdict(list)
    output = []
    for (lead, comparison), row in zip(pairs, rows, strict=True):
        anchor = anchor_by_ref.get(row["notice_ref"])
        if anchor is None:
            continue
        delay = (day(row["outcome_date"]) - day(anchor["origin"])).days
        # The reserved cohort is complete for 90 days, regardless of the
        # longer lead window used to build training comparisons.
        if not 0 < delay <= 90:
            continue
        lv = smooth_pool(lead[None], bundle["rank_weights"],
                         bundle["settings"]["rank_temperature"],
                         np.ones((1, len(lead)), bool))[0][0]
        rv = smooth_pool(comparison[None], bundle["rank_weights"],
                         bundle["settings"]["rank_temperature"],
                         np.ones((1, len(comparison)), bool))[0][0]
        cosine_left = float(lead[:, -3].max())
        cosine_right = float(comparison[:, -3].max())
        rank_win = .5 if np.isclose(lv, rv, atol=1e-9, rtol=1e-8) else float(lv > rv)
        cosine_win = .5 if np.isclose(cosine_left, cosine_right, atol=1e-9, rtol=1e-8) else float(cosine_left > cosine_right)
        item = dict(row, lead_days=delay, rank_margin=float(lv-rv),
                    cosine_margin=cosine_left-cosine_right,
                    rank_win=rank_win, cosine_win=cosine_win)
        output.append(item)
        collected[(row["outcome_tender_id"], row["comparison"])].append(item)
    write_jsonl(destination / "heldout-linked-predictions.jsonl", output)

    by_method = defaultdict(list)
    for (project, comparison), group in collected.items():
        by_method[comparison].append({
            "project": project,
            "ranker": float(np.mean([r["rank_win"] for r in group])),
            "cosine": float(np.mean([r["cosine_win"] for r in group])),
            "pairs": len(group),
        })
    summary = {"pairs": len(output), "distinct_linked_procedures": len({r["outcome_tender_id"] for r in output}),
               "comparison_strata": {}}
    for stratum, projects in sorted(by_method.items()):
        if not projects:
            continue
        summary["comparison_strata"][stratum] = {
            "procedures": len(projects), "pairs": sum(x["pairs"] for x in projects),
            "ranker_project_weighted_win_rate": float(np.mean([x["ranker"] for x in projects])),
            "cosine_project_weighted_win_rate": float(np.mean([x["cosine"] for x in projects])),
            "procedures_ranker_beats_cosine": sum(x["ranker"] > x["cosine"] for x in projects),
            "procedures_cosine_beats_ranker": sum(x["cosine"] > x["ranker"] for x in projects),
        }
    return summary


def _timing_metrics(data, enc, cfg, bundle, destination):
    del enc
    timeline = Timeline(data.notices, data.documents, data.events,
                        cfg["examples"]["category_digits"])
    anchors = read_jsonl(destination / "heldout-anchor-index.jsonl")
    anchor_refs = {row["notice_ref"] for row in anchors}
    calls = defaultdict(list)
    for idx in data.events:
        n = data.notices[idx]
        calls[(n.buyer, n.tender)].append(idx)
    for key in calls:
        calls[key].sort(key=lambda i: data.notices[i].date)

    # Estimate a category-agnostic empirical timing baseline from the training
    # risk rows, weighting each planning notice once per interval.
    risk = read_jsonl(destination / "timing-risk-intervals.jsonl")
    interval_counts, interval_positive = Counter(), Counter()
    for row in risk:
        end = (day(row["interval_end"]) - day(row["origin"])).days
        interval_counts[end] += float(row.get("risk_weight", 1.0))
        interval_positive[end] += float(row.get("risk_weight", 1.0)) * row["event"]
    hazards = np.array([(interval_positive[h] + .5) / (interval_counts[h] + 1.0)
                        for h in BIN_ENDS])
    baseline_cumulative = 1 - np.cumprod(1 - hazards)

    seen, observations, prediction_rows = set(), [], []
    cat_digits = cfg["examples"]["category_digits"]
    for n in data.notices:
        proc = n.buyer, n.tender
        if (n.ref not in anchor_refs or not planning(n) or proc in seen or not n.buyer):
            continue
        seen.add(proc)
        codes = sorted(cpvs_of(n, cat_digits).intersection(bundle["categories"]))
        if not codes:
            continue
        features = timeline.context(n.buyer, n.date, codes, (0, 0, 0))[:, :8]
        for code, context in zip(codes, features, strict=True):
            # The next call must list this category and fall inside the known
            # 90-day window. Later calls are resolved zeros for these horizons.
            matching = next((data.notices[i] for i in calls.get(proc, ())
                             if n.date < data.notices[i].date <= n.date + 90
                             and code in timeline.codes[i]), None)
            hazards = []
            for bin_idx in range(len(BIN_ENDS)):
                design = np.r_[context, np.eye(len(BIN_ENDS))[bin_idx]][None, :]
                hazards.append(float(bundle["timing"].predict(design)[0]))
            cumulative = 1 - np.cumprod(1 - np.asarray(hazards))
            actual = [int(matching is not None and matching.date - n.date <= h)
                      for h in BIN_ENDS]
            observations.append((proc, np.asarray(actual), cumulative))
            prediction_rows.append({"notice_ref": n.ref, "buyer_key": n.buyer,
                                    "target_cpv": code, "origin": date_label(n.date),
                                    "observed_by_days": dict(zip(map(str, BIN_ENDS), actual, strict=True)),
                                    "predicted_by_days": dict(zip(map(str, BIN_ENDS), cumulative.tolist(), strict=True)),
                                    "matched_call_ref": matching.ref if matching else None})
    write_jsonl(destination / "heldout-timing-predictions.jsonl", prediction_rows)

    # Give each procedure total weight one, then score its CPV rows. This keeps
    # the binary buyer/category target while limiting pseudo-replication.
    proc_rows = defaultdict(list)
    for proc, actual, predicted in observations:
        proc_rows[proc].append((actual, predicted))
    summary = {"planning_procedures": len(proc_rows),
               "rows_buyer_procedure_category": len(observations),
               "distinct_positive_calls_within_90_days": len({r["matched_call_ref"] for r in prediction_rows if r["matched_call_ref"]}),
               "horizons": {}}
    if observations:
        for j, horizon in enumerate(BIN_ENDS):
            # AP and log loss require binary labels, so report them at the
            # category-level observations in addition to cluster-weighted Brier.
            raw_y = np.asarray([x[1][j] for x in observations])
            raw_p = np.asarray([x[2][j] for x in observations])
            row_weights = np.asarray([1 / len(proc_rows[proc]) for proc, _, _ in observations])
            metric = {"procedures": len(proc_rows),
                      "positive_procedures": sum(any(values[k][0][j] for k in range(len(values)))
                                                  for values in proc_rows.values()),
                      "category_rows": len(raw_y), "positive_category_rows": int(raw_y.sum()),
                      "observed_rate_procedure_weighted": float(np.average(raw_y, weights=row_weights)),
                      "model_mean_probability_procedure_weighted": float(np.average(raw_p, weights=row_weights)),
                      "training_rate_baseline": float(baseline_cumulative[j]),
                      "model_brier_procedure_weighted": float(np.average((raw_y-raw_p)**2, weights=row_weights)),
                      "baseline_brier_procedure_weighted": float(np.average((raw_y-baseline_cumulative[j])**2, weights=row_weights))}
            metric["category_row_average_precision"] = (float(average_precision_score(raw_y, raw_p))
                                                         if raw_y.any() else None)
            metric["category_row_log_loss"] = float(log_loss(
                raw_y, np.clip(raw_p, 1e-8, 1-1e-8), labels=[0, 1]))
            summary["horizons"][str(horizon)] = metric
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = read_config(args.config)
    out = cfg["_output"]
    destination = args.output or out / f"linked-v{cfg['linked'].get('version', 1)}"
    bundle = joblib.load(destination / "linked-model.joblib")
    if string_hash(out / "panel.joblib") != bundle["prepared_panel_sha"]:
        raise ValueError("Checkpoint and prepared panel do not match.")
    if string_hash(out / "encoded.joblib") != bundle["encoded_sha"]:
        raise ValueError("Checkpoint and encoded archive do not match.")
    data, enc = joblib.load(out / "panel.joblib"), joblib.load(out / "encoded.joblib")
    cfg["_prepared_categories"] = data.categories
    cfg["linked"] = bundle["settings"]
    ranks = _rank_metrics(data, enc, cfg, bundle, destination)
    timing = _timing_metrics(data, enc, cfg, bundle, destination)
    anchors = read_jsonl(destination / "heldout-anchor-index.jsonl")
    report = {
        "checkpoint": str(destination / "linked-model.joblib"),
        "checkpoint_sha256": string_hash(destination / "linked-model.joblib"),
        "dataset_revision": data.manifest["revision"],
        "fit_before": date_label(bundle["fit_before"]),
        "reserved_anchor_count": len(anchors),
        "heldout_anchor_dates": [min(x["origin"] for x in anchors), max(x["origin"] for x in anchors)] if anchors else [],
        "max_evaluated_horizon_days": 90,
        "evidence_ranking": ranks,
        "publication_timing": timing,
        "limitations": [
            "Pairwise positives are weak links based on buyer plus procedure identifiers, not reviewed causal evidence.",
            "Outcome means a matching call was observed in this snapshot; incomplete portal coverage can hide calls.",
            "The reserved period is short and observations are clustered by buyer and procurement procedure.",
            "No supplier evidence review is represented by these numerical metrics.",
        ],
    }
    write_json(destination / "heldout-evaluation.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
