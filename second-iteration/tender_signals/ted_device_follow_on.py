"""Run the device follow-on experiment on a targeted, dated TED extract."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import gzip
import json
import re

from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .data import Notice, normalize_name, string_hash
from .device_follow_on import (DEVICE, FOLLOW_ON, RELATIONS, ROOT, artifact_report, code_set,
                               construct_examples, fit, groups)


FIELDS = ["publication-number", "publication-date", "notice-type", "procedure-identifier",
          "change-notice-version-identifier", "buyer-name", "buyer-country",
          "classification-cpv", "title-proc", "winner-name", "winner-identifier",
          "result-lot-identifier", "tender-lot-identifier"]
IMAGING_SUPPLY_CODES = {"33111710", "33111730"}


def terms(field, values):
    return "(" + " OR ".join(f"{field}={v}" for v in sorted(set(values))) + ")"


def month_ranges(start, stop):
    while start < stop:
        next_month = date(start.year + (start.month == 12), start.month % 12 + 1, 1)
        end = min(stop, next_month)
        yield start, end
        start = end


def fetch_month(start, stop, destination):
    from scripts.filter_ted_amendments import get_page

    target = destination / f"v1-{start}_{stop}.jsonl.gz"
    if target.is_file():
        return target
    types = terms("notice-type", ["cn-standard", "cn-social", "can-standard", "can-social", "pin-cfc-standard",
                                  "pin-cfc-social"])
    codes = terms("classification-cpv", [p for rules in (DEVICE, FOLLOW_ON) for ps in rules.values() for p in ps])
    request = {
        "query": f"{codes} AND {types} AND publication-date>={start:%Y%m%d} AND publication-date<{stop:%Y%m%d}",
        "fields": FIELDS, "limit": 250, "paginationMode": "ITERATION", "scope": "ALL",
    }
    tmp = target.with_suffix(".partial")
    seen, tokens, expected = set(), set(), None
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        while True:
            page = get_page(request)
            if page.get("timedOut"):
                raise RuntimeError(f"TED timed out for {start} to {stop}")
            if expected is None:
                expected = page["totalNoticeCount"]
            for row in page.get("notices", []):
                ref = row["publication-number"]
                if ref not in seen:
                    seen.add(ref)
                    row.pop("links", None)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if len(seen) == expected:
                break
            token = page.get("iterationNextToken")
            if not token or token in tokens or not page.get("notices"):
                raise RuntimeError(f"TED returned {len(seen)} of {expected} notices for {start} to {stop}")
            tokens.add(token)
            request["iterationNextToken"] = token
    tmp.replace(target)
    print(f"TED {start} to {stop}: {len(seen):,} notices", flush=True)
    return target


def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream)


def strings(value):
    if isinstance(value, dict):
        for translated in value.values():
            yield from strings(translated)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, str) and value.strip():
        yield value.strip()


def first(value):
    return next(strings(value), "")


def adapt(paths):
    full, stats = [], Counter()
    for path in paths:
        full.extend(records(path))
    full.sort(key=lambda row: (row["publication-date"][:10], row["publication-number"]))
    notices, awarded = [], {}
    for row in full:
        ref = row["publication-number"]
        if row.get("change-notice-version-identifier"):
            stats["amendments_excluded"] += 1
            continue
        name = first(row.get("buyer-name"))
        country = first(row.get("buyer-country")).upper()
        if not (name and country and normalize_name(name)):
            stats["records_without_buyer"] += 1
            continue
        published = date.fromisoformat(row["publication-date"][:10])
        subtype = first(row.get("notice-type"))
        kind = "award" if subtype.startswith("can-") else "competition"
        proc = first(row.get("procedure-identifier"))
        proc = proc.lower() if re.fullmatch(r"[0-9a-fA-F-]{36}", proc) else ""
        codes = tuple(sorted(code_set(strings(row.get("classification-cpv")))))
        buyer = f"ted:{country}:{normalize_name(name)}"
        n = Notice(f"ted:{country}:{ref}", proc or ref, "ted", country,
                   published.toordinal(), buyer, name, kind, first(row.get("title-proc")), "",
                   f"https://ted.europa.eu/en/notice/-/detail/{ref}", codes, (), subtype,
                   aliases=(proc,) if proc else ())
        index = len(notices)
        notices.append(n)
        stats[kind + "_records"] += 1
        stats[kind + "_missing_procedure_id"] += int(not proc)
        if kind == "award" and (first(row.get("winner-name")) or first(row.get("winner-identifier"))):
            # The search results flatten CPVs, so require one device family
            # and at most one result lot.
            device_codes = set(codes) - IMAGING_SUPPLY_CODES
            families = groups(device_codes, DEVICE)
            lots = set(strings(row.get("result-lot-identifier")))
            if len(families) != 1 or len(lots) > 1:
                stats["award_without_single_device_family_or_result_lot"] += 1
                continue
            awarded[index] = device_codes
    return notices, awarded, dict(stats)


def evaluate_slices(predictions):
    specific = [row for row in predictions if row["candidate"] != "medical_equipment_service"]
    eligible = {
        "specific_categories": specific,
        "specific_categories_paired_with_device_family": [
            row for row in specific if any(row["candidate"] in RELATIONS[family]
                                           for family in row["device_families"])
        ],
    }
    subsets = {}
    for name, rows in eligible.items():
        labels = [row["label"] for row in rows]
        distinct_calls = {call["notice_ref"] for row in rows for call in row["observed_calls"]}
        stats = {"rows": len(rows), "positive_rows": sum(labels), "distinct_calls": len(distinct_calls)}
        if len(set(labels)) == 2:
            for model in ("buyer_history", "history_plus_device"):
                p = [row["probabilities"][model] for row in rows]
                stats[model] = {"roc_auc": roc_auc_score(labels, p),
                                "average_precision": average_precision_score(labels, p),
                                "brier": brier_score_loss(labels, p)}
        subsets[name] = stats
    return subsets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-start", type=date.fromisoformat, default=date(2024, 1, 1))
    parser.add_argument("--coverage-end", type=date.fromisoformat, default=date(2026, 11, 26))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--horizon-days", type=int, default=60)
    parser.add_argument("--min-monthly-calls", type=int, default=2)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/device-follow-on-ted")
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if not args.coverage_start < args.test_start < args.coverage_end or min(
            args.horizon_days, args.min_monthly_calls, args.budget) < 1:
        parser.error("Dates must be chronological and all counts must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "ted-cache"
    cache.mkdir(exist_ok=True)
    spans = list(month_ranges(args.coverage_start, args.coverage_end + timedelta(days=1)))
    if args.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(lambda span: fetch_month(*span, cache), spans))
    else:
        paths = [cache / f"v1-{start}_{stop}.jsonl.gz" for start, stop in spans]
        if missing := [p.name for p in paths if not p.is_file()]:
            parser.error(f"TED extract is incomplete ({len(missing)} missing months). Rerun with --fetch.")
    notices, awarded, adapter = adapt(paths)
    rows, audit = construct_examples(notices, awarded, args.coverage_start.toordinal(),
                                     args.coverage_end.toordinal(), args.horizon_days,
                                     args.min_monthly_calls)
    models, predictions, report = fit(rows, notices, args)
    report.update({"dataset": "TED Search API targeted CPV extract",
                   "coverage_start": args.coverage_start, "coverage_end": args.coverage_end,
                   "test_start": args.test_start, "horizon_days": args.horizon_days,
                   "min_monthly_calls": args.min_monthly_calls,
                   "tender_adapter": adapter, "audit": audit,
                   "specific_category_slices": evaluate_slices(predictions),
                   "input_month_hashes": {path.name: string_hash(path) for path in paths},
                   "buyer_identity": "TED country and normalized buyer name",
                   "limitation": "Flattened notice CPVs and same-buyer matches are proxies for installed "
                                 "devices and later purchases. Coverage is restricted to the selected CPVs."})
    artifact_report(args.output, notices, rows, models, predictions, report)


if __name__ == "__main__":
    main()
