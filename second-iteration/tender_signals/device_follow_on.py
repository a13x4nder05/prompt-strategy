"""Forecast a new follow-on competition after a published medical device award."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from pathlib import Path
import re

import duckdb
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import (CORRECTION, Notice, buyer_key, call_events, canonical_cpv,
                   json_object, month_labels, parquet_path, string_hash, write_json,
                   write_jsonl)

ROOT = Path(__file__).resolve().parents[2]
DEVICE = {
    "imaging": ("33111*", "33112*", "33113*", "33115*"),
    "endoscopy": ("33168000", "33168100"),
    "infusion_pumps": ("33194110",),
    "dialysis": ("33181100", "33181300", "33181400"),
    "clinical_analysers": ("38434500", "38434510", "38434520", "38434550",
                           "38434560", "38434570", "38434580"),
}
FOLLOW_ON = {
    "lab_reagents": ("33696100", "33696200", "33696500", "33696600", "33696700"),
    "dialysis_supplies": ("33141324", "33181200", "331815*", "33692800"),
    "infusion_supplies": ("33194120", "33692100"),
    "imaging_support": ("50421200", "51411000", "33696800", "48329000", "32354100"),
    "medical_equipment_service": ("50420000", "50421000", "50422000"),
}
RELATIONS = {
    "imaging": {"imaging_support", "medical_equipment_service"},
    "endoscopy": {"medical_equipment_service"},
    "infusion_pumps": {"infusion_supplies", "medical_equipment_service"},
    "dialysis": {"dialysis_supplies", "medical_equipment_service"},
    "clinical_analysers": {"lab_reagents", "medical_equipment_service"},
}
NON_COMPETITIVE_FORMS = {"veat", "can-veat", "pin-only", "pin-tran", "pmc"}
BASE_FEATURES = ("target_calls_30d", "target_calls_90d", "days_since_target_call",
                 "buyer_calls_90d", "buyer_previous_device_awards_90d", "month_sin", "month_cos",
                 *tuple(f"is_{target}" for target in FOLLOW_ON))
DEVICE_FEATURES = ("expected_family_target_link", "related_device_awards_90d",
                   *tuple(f"award_is_{family}" for family in DEVICE),
                   *tuple(f"{family}_x_{target}" for family in DEVICE for target in sorted(RELATIONS[family])
                          if target != "medical_equipment_service"))


def code_set(values):
    return {code for value in values if (code := canonical_cpv(value)) and len(code) == 8}


def groups(codes, rules):
    return {name for name, patterns in rules.items()
            if any(code.startswith(p[:-1]) if p.endswith("*") else code == p
                   for code in codes for p in patterns)}


def read_notices(path):
    with closing(duckdb.connect()) as db:
        db.execute("SET TimeZone='UTC'")
        rows = db.execute("""
            SELECT notice_ref, tender_id::VARCHAR, source, upper(trim(country)),
                   published_at::DATE, buyer_id, buyer_name, notice_type, title,
                   url, cpv_codes, lots, awards, raw
            FROM read_parquet(?)
            WHERE notice_type IN ('competition','award') AND published_at IS NOT NULL
            ORDER BY published_at, notice_ref
        """, [str(path)]).fetchall()

    notices, awarded, refs = [], {}, set()
    for ref, tender, source, country, published, ident, name, kind, title, url, codes, lots, awards, raw in rows:
        if not ref or not tender or ref in refs:
            continue
        refs.add(ref)
        meta = json_object(raw)
        subtype = meta.get("notice-type") or meta.get("formType") or ""
        if isinstance(subtype, list):
            subtype = next(iter(subtype), "")
        official = meta.get("procedure-identifier") or meta.get("procedure-id") or []
        tokens = [official] if isinstance(official, str) else official if isinstance(official, list) else []
        aliases = tuple(x.lower() for x in tokens if isinstance(x, str)
                        and re.fullmatch(r"[0-9a-fA-F-]{36}", x))
        lots = lots or []
        # Some national records classified as competition announce an intended direct award.
        if kind == "competition" and (str(subtype).lower() in NON_COMPETITIVE_FORMS or
                                      (source == "doffin" and (title or "").casefold().startswith("intensjonskunngjøring"))):
            continue
        notice = Notice(ref, tender, source, country, published.toordinal(),
                        buyer_key(source, country, ident, {}), name or "", kind,
                        title or "", "", url or "", tuple(codes or ()),
                        tuple({"cpvs": lot.get("cpv_codes") or ()} for lot in lots),
                        str(subtype), aliases=aliases)
        idx = len(notices)
        notices.append(notice)
        winners = [item for item in awards or [] if (item.get("company") or "").strip()
                   or (item.get("company_id") or "").strip()]
        if kind == "award" and winners and str(subtype).lower() not in CORRECTION | {"veat", "can-veat"}:
            winning_refs = {item["lot_ref"] for item in winners if item.get("lot_ref")}
            selected = [lot for lot in lots if lot.get("lot_ref") in winning_refs]
            # In multi-lot awards, require the winner to be linked to the device lot.
            if selected:
                awarded[idx] = code_set(code for lot in selected for code in lot.get("cpv_codes") or ())
                if len(lots) == 1 and not awarded[idx]:
                    awarded[idx] = code_set(notice.cpvs)
            elif len(lots) <= 1:
                awarded[idx] = code_set([*notice.cpvs, *(c for lot in notice.lots for c in lot["cpvs"])])
    return notices, awarded


def all_codes(notice):
    return code_set([*notice.cpvs, *(code for lot in notice.lots for code in lot["cpvs"])])


def construct_examples(notices, awarded, start, end, horizon, min_monthly_calls):
    audit = Counter()
    events = call_events(notices, audit)
    coverage = Counter()
    buyer_calls, target_calls, device_awards, same_project = (
        defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list))
    for idx in events:
        n = notices[idx]
        codes = all_codes(n)
        buyer_calls[n.buyer].append(n.date)
        coverage[n.cohort, date.fromordinal(n.date).strftime("%Y-%m")] += 1
        for target in groups(codes, FOLLOW_ON):
            target_calls[n.buyer, target].append((n.date, idx))
        same_project[n.buyer, n.tender].append((n.date, codes))
        for alias in n.aliases:
            same_project[n.buyer, alias].append((n.date, codes))

    anchors = []
    seen_tender, seen_official = set(), set()
    for idx, codes in awarded.items():
        n = notices[idx]
        families = groups(codes, DEVICE)
        if not n.buyer or not families:
            continue
        keys = {(n.buyer, alias) for alias in n.aliases}
        if n.tender in seen_tender or keys & seen_official:
            audit["duplicate_device_awards"] += 1
            continue
        seen_tender.add(n.tender)
        seen_official.update(keys)
        anchors.append((idx, families))
        device_awards[n.buyer].append((n.date, families))

    rows = []
    for idx, families in anchors:
        a = notices[idx]
        t = a.date
        if t - 90 < start or t + horizon > end:
            audit["device_awards_outside_complete_window"] += 1
            continue
        if any(coverage[a.cohort, m] < min_monthly_calls
               for m in month_labels(t - 89, t + horizon)):
            audit["device_awards_with_sparse_portal_coverage"] += 1
            continue
        bundled = all_codes(a)
        for identity in (a.tender, *a.aliases):
            for published, codes in same_project[a.buyer, identity]:
                if published <= t:
                    bundled.update(codes)
        excluded = groups(bundled, FOLLOW_ON)
        historical = [f for published, f in device_awards[a.buyer] if t-90 < published < t]
        dates = buyer_calls[a.buyer]
        activity = bisect_right(dates, t) - bisect_right(dates, t-90)
        phase = 2 * np.pi * (date.fromordinal(t).month - 1) / 12
        for target in FOLLOW_ON:
            if target in excluded:
                audit["already_in_scope_rows"] += 1
                continue
            calls = target_calls[a.buyer, target]
            through_origin = bisect_right(calls, (t, len(notices)))
            through_horizon = bisect_right(calls, (t+horizon, len(notices)))
            matched = [i for _, i in calls[through_origin:through_horizon]
                       if notices[i].tender != a.tender
                       and not set(notices[i].aliases).intersection(a.aliases)]
            count30 = through_origin - bisect_right(calls, (t-30, len(notices)))
            count90 = through_origin - bisect_right(calls, (t-90, len(notices)))
            recency = min(91, t-calls[through_origin-1][0]) if through_origin else 91
            compatible_families = {family for family, targets in RELATIONS.items() if target in targets}
            base = (count30, count90, recency, activity, len(historical), float(np.sin(phase)),
                    float(np.cos(phase)), *(int(target == key) for key in FOLLOW_ON))
            extra = (int(bool(families & compatible_families)),
                     sum(bool(previous & compatible_families) for previous in historical),
                     *(int(family in families) for family in DEVICE),
                     *(int(family in families and target == key)
                       for family in DEVICE for key in sorted(RELATIONS[family])
                       if key != "medical_equipment_service"))
            rows.append({"award_idx": idx, "families": sorted(families), "target": target,
                         "base": base, "full": base + extra, "matches": matched,
                         "label": int(bool(matched))})
    audit["new_competitions_with_buyer"] = len(events)
    audit["named_winner_rows_with_usable_lot_scope"] = len(awarded)
    audit["distinct_device_awards_before_coverage_filters"] = len(anchors)
    audit["eligible_device_awards_with_candidate_rows"] = len({r["award_idx"] for r in rows})
    return rows, dict(audit)


def counts(rows, notices):
    award_dates = {notices[r["award_idx"]].date for r in rows}
    return {"candidate_rows": len(rows), "positive_rows": sum(r["label"] for r in rows),
            "awards": len({r["award_idx"] for r in rows}),
            "buyers": len({notices[r["award_idx"]].buyer for r in rows}),
            "award_dates": [date.fromordinal(value) for value in
                            (min(award_dates), max(award_dates))] if award_dates else [],
            "distinct_observed_follow_on_calls": len({i for r in rows for i in r["matches"]}),
            "positive_rows_by_target": dict(Counter(r["target"] for r in rows if r["label"]))}


def notice_record(notice):
    return {"notice_ref": notice.ref, "procedure_id": notice.tender, "buyer": notice.buyer_name,
            "source": notice.source, "country": notice.country,
            "published": date.fromordinal(notice.date).isoformat(),
            "title": notice.title, "url": notice.url or None, "cpvs": sorted(all_codes(notice))}


def linked_record(row, notices):
    anchor = notices[row["award_idx"]]
    return {"award": notice_record(anchor), "device_families": row["families"],
            "candidate": row["target"], "label": row["label"],
            "observed_calls": [dict(notice_record(notices[j]), lead_days=notices[j].date-anchor.date)
                               for j in row["matches"]]}


def score(labels, probabilities, test, budget):
    order = np.argsort(-probabilities, kind="stable")[:budget]
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
        "top_n": len(order),
        "top_n_positive_rows": int(labels[order].sum()),
        "top_n_distinct_observed_calls": len({i for j in order for i in test[j]["matches"]}),
    }


def fit(rows, notices, args):
    t = args.test_start.toordinal()
    train = [r for r in rows if notices[r["award_idx"]].date + args.horizon_days < t]
    test = [r for r in rows if notices[r["award_idx"]].date >= t]
    report = {"train": counts(train, notices), "test": counts(test, notices),
              "embargo_candidate_rows": len(rows) - len(train) - len(test)}
    y = np.array([r["label"] for r in train])
    z = np.array([r["label"] for r in test])
    report["test_prevalence"] = float(z.mean()) if len(z) else None
    if len(np.unique(y)) < 2:
        return {}, {}, {**report, "status": "insufficient_training_labels"}
    models = {}
    for name, column in (("buyer_history", "base"), ("history_plus_device", "full")):
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
        model.fit([r[column] for r in train], y)
        models[name] = model
    if not len(z):
        return models, {}, {**report, "status": "no_eligible_test_rows"}
    predictions = {name: models[name].predict_proba([r[column] for r in test])[:, 1]
                   for name, column in (("buyer_history", "base"), ("history_plus_device", "full"))}
    predictions["constant_train_rate"] = np.full(len(z), y.mean())
    report["status"] = "heldout_scored" if len(np.unique(z)) == 2 else "single_test_class"
    report["metrics"] = {name: score(z, p, test, args.budget) for name, p in predictions.items()} if (
        len(np.unique(z)) == 2) else {}

    records = [{**linked_record(r, notices),
                "probabilities": {name: float(p[i]) for name, p in predictions.items()}}
               for i, r in enumerate(test)]
    return models, records, report


def artifact_report(output, notices, rows, models, predictions, report):
    write_json(output / "summary.json", report)
    write_jsonl(output / "observed-category-matches.jsonl",
                (linked_record(row, notices) for row in rows if row["label"]))
    write_jsonl(output / "heldout-predictions.jsonl", predictions)
    if models:
        joblib.dump({"models": models, "report": report, "base_features": BASE_FEATURES,
                     "device_features": DEVICE_FEATURES, "device_codes": DEVICE,
                     "follow_on_codes": FOLLOW_ON, "relations": RELATIONS},
                    output / "model.joblib", compress=3)
    print((output / "summary.json").read_text(), end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", type=Path, default=ROOT / "training-data/raw/notices.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/device-follow-on")
    parser.add_argument("--coverage-start", type=date.fromisoformat, default=date(2025, 12, 1))
    parser.add_argument("--coverage-end", type=date.fromisoformat, default=date(2026, 11, 26))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 7, 15))
    parser.add_argument("--horizon-days", type=int, default=60)
    parser.add_argument("--min-monthly-calls", type=int, default=2)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--audit-horizons", action="store_true",
                        help="Count eligible and positive examples at additional horizons without fitting.")
    args = parser.parse_args()
    if not (args.coverage_start < args.test_start < args.coverage_end
            and 0 < min(args.horizon_days, args.budget, args.min_monthly_calls)):
        parser.error("Dates must be chronological and horizon, monthly coverage and budget positive.")

    path = parquet_path(args.notices)
    notices, awards = read_notices(path)
    if not notices or args.coverage_end.toordinal() > notices[-1].date:
        parser.error("Coverage end exceeds the dated competition and award records in the input.")
    rows, audit = construct_examples(notices, awards, args.coverage_start.toordinal(),
                                     args.coverage_end.toordinal(), args.horizon_days,
                                     args.min_monthly_calls)
    models, predictions, report = fit(rows, notices, args)
    args.output.mkdir(parents=True, exist_ok=True)
    report.update({"dataset": str(args.notices), "sha256": string_hash(args.notices),
                   "coverage_start": args.coverage_start, "coverage_end": args.coverage_end,
                   "test_start": args.test_start, "horizon_days": args.horizon_days, "audit": audit,
                   "min_monthly_calls": args.min_monthly_calls,
                   "target": "same buyer and candidate scope, distinct new competition within horizon",
                   "buyer_identity": "source:country:buyer_id",
                   "warning": "Observed sample outcomes and CPV proxies. Device compatibility, facility and "
                              "causal linkage require source review."})
    if args.audit_horizons:
        report["horizon_sensitivity"] = {}
        for horizon in (30, 60, 90, 120, 180):
            cohort, _ = construct_examples(notices, awards, args.coverage_start.toordinal(),
                                           args.coverage_end.toordinal(), horizon, args.min_monthly_calls)
            report["horizon_sensitivity"][horizon] = counts(cohort, notices)
    artifact_report(args.output, notices, rows, models, predictions, report)


if __name__ == "__main__":
    main()
