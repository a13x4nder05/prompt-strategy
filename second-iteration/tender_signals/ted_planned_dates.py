"""Forecast the TED competition publication date from an explicit planning date."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import gzip
import json
from pathlib import Path
import re

import joblib
import numpy as np

from .data import string_hash, write_json, write_jsonl
from .ted_device_follow_on import ROOT, first, month_ranges, strings, terms

PLANNED = "BT-127-notice"
LINKS = ("BT-125(i)-Lot",)
CALLS = {"cn-standard", "cn-social", "cn-desg", "pin-cfc-standard", "pin-cfc-social"}
FIELDS = ["publication-number", "publication-date", "notice-identifier", "notice-version",
          "notice-type", "procedure-identifier", "change-notice-version-identifier",
          "buyer-country", "classification-cpv", "title-proc", PLANNED, *LINKS]
UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
FOLLOW_UP = 120
METHODS = ("stated_date", "global_median_correction", "country_and_lead_correction")


def download(start, stop, directory):
    from scripts.filter_ted_amendments import get_page

    path = directory / f"v1-{start}_{stop}.jsonl.gz"
    if path.is_file():
        return path
    planning = f"({PLANNED}=* AND notice-type=pin-only)"
    linked = f"({terms('notice-type', CALLS)} AND {LINKS[0]}=*)"
    request = {"query": (f"({planning} OR {linked}) AND publication-date>={start:%Y%m%d}"
                         f" AND publication-date<{stop:%Y%m%d}"),
               "fields": FIELDS, "limit": 250, "paginationMode": "ITERATION", "scope": "ALL"}
    seen, tokens, total = set(), set(), None
    tmp = path.with_suffix(".partial")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        while True:
            page = get_page(request)
            if page.get("timedOut"):
                raise RuntimeError(f"TED timed out for {start} to {stop}")
            if total is None:
                total = page["totalNoticeCount"]
            for row in page.get("notices", []):
                ref = row["publication-number"]
                if ref not in seen:
                    seen.add(ref)
                    row.pop("links", None)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if len(seen) == total:
                break
            token = page.get("iterationNextToken")
            if not token or token in tokens or not page.get("notices"):
                raise RuntimeError(f"TED returned {len(seen)} of {total} notices for {start} to {stop}")
            tokens.add(token)
            request["iterationNextToken"] = token
    tmp.replace(path)
    print(f"TED {start}: {len(seen):,} notices", flush=True)
    return path


def calendar_date(value):
    try:
        return date.fromisoformat(value[:10])
    except (ValueError, TypeError):
        return None


def published_record(row):
    return {"ref": row["publication-number"], "title": first(row.get("title-proc")),
            "country": first(row.get("buyer-country")),
            "published": calendar_date(first(row.get("publication-date"))),
            "cpvs": sorted(set(strings(row.get("classification-cpv")))),
            "url": f"https://ted.europa.eu/en/notice/-/detail/{row['publication-number']}"}


def reference_keys(row):
    keys = [row["publication-number"].lower()]
    identifier = first(row.get("notice-identifier")).lower()
    version = first(row.get("notice-version"))
    if re.fullmatch(UUID, identifier):
        keys.append(identifier)
        if version.isdecimal():
            keys.append(f"{identifier}-{int(version):02d}")
    return keys


def make_pairs(paths, test_start=None, coverage_end=None):
    plans, calls, audit = [], [], Counter()
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                audit["downloaded_notices"] += 1
                if row.get("change-notice-version-identifier"):
                    audit["amendments_excluded"] += 1
                    continue
                info = published_record(row)
                if not info["published"]:
                    continue
                kind = first(row.get("notice-type"))
                if kind == "pin-only":
                    dates = {calendar_date(value) for value in strings(row.get(PLANNED))}
                    dates.discard(None)
                    if len(dates) == 1:
                        stated = dates.pop()
                        if stated >= info["published"]:
                            plans.append((info, stated, reference_keys(row)))
                elif kind in CALLS:
                    linked = {value.lower() for field in LINKS for value in strings(row.get(field))}
                    proc = first(row.get("procedure-identifier")).lower()
                    identity = proc if re.fullmatch(UUID, proc) else info["ref"]
                    calls.append((info, linked, identity))
    index = defaultdict(list)
    for plan, stated, keys in plans:
        for key in keys:
            index[key].append((plan, stated))
    candidates = {}
    for call, references, identity in sorted(calls, key=lambda r: (r[0]["published"], r[0]["ref"])):
        if identity in candidates:
            continue
        eligible = {plan["ref"]: (plan, stated) for key in references
                    if len(index.get(key, [])) == 1
                    for plan, stated in index[key] if plan["published"] < call["published"]}
        if not eligible:
            continue
        plan, stated = min(eligible.values(), key=lambda item: (item[0]["published"], item[0]["ref"]))
        candidates[identity] = {"plan": plan, "competition": call, "stated_date": stated,
                                "lead_days": (stated-plan["published"]).days,
                                "actual_delay_days": (call["published"]-stated).days,
                                "medtech": any(code.startswith("331") or code.split("-")[0] == "33000000"
                                               for code in plan["cpvs"])}
    audit["planning_notices_with_valid_dates"] = len(plans)
    if test_start is not None and coverage_end is not None:
        audit["test_period_planning_notices_with_full_followup"] = sum(
            plan["published"] >= test_start
            and stated + timedelta(days=FOLLOW_UP) <= coverage_end
            for plan, stated, _ in plans)
    audit["competition_notices_examined"] = len(calls)
    audit["explicitly_linked_competitions"] = len(candidates)
    return list(candidates.values()), dict(audit)


def lead_band(days):
    return int(np.searchsorted([30, 90, 180], days, side="left"))


def fit(rows):
    delays, leads, local = [], defaultdict(list), defaultdict(list)
    for row in rows:
        delay = row["actual_delay_days"]
        band = lead_band(row["lead_days"])
        delays.append(delay)
        leads[band].append(delay)
        local[row["plan"]["country"], band].append(delay)
    return {"global": delays, "lead_bands": dict(leads), "country_lead_bands": dict(local)}


def offsets(model, lead_days, country):
    band = lead_band(lead_days)
    broad = model["lead_bands"].get(band, model["global"])
    specific = model["country_lead_bands"].get((country, band), [])
    # Use the lead band's whole distribution as a 30-example prior.
    # A country with little history therefore stays close to the broad pattern.
    values = np.asarray([*broad, *specific], dtype=int)
    weights = np.r_[np.full(len(broad), 30/len(broad)), np.ones(len(specific))]
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    indices = np.searchsorted(cdf, cdf[-1] * np.array([.1, .5, .9]))
    return values[order[indices]]


def forecast(model, publication, stated, country):
    first_possible = publication + timedelta(days=1)
    low, median, high = offsets(model, (stated-publication).days, country)
    point = max(first_possible, stated + timedelta(days=int(median)))
    start = max(first_possible, stated + timedelta(days=int(low)))
    end = max(first_possible, stated + timedelta(days=int(high)))
    global_offset = int(np.median(model["global"]))
    choices = {"stated_date": stated,
               "global_median_correction": max(first_possible, stated + timedelta(days=global_offset)),
               "country_and_lead_correction": point}
    return {"predicted_date": choices[model.get("point_method", "country_and_lead_correction")],
            "window_start": start, "window_end": end, **choices}


def score(rows, forecast_key):
    if not rows:
        return None
    errors = np.array([(row[forecast_key]-row["competition"]["published"]).days for row in rows])
    return {"rows": len(errors), "mean_absolute_error_days": float(np.abs(errors).mean()),
            "median_absolute_error_days": float(np.median(np.abs(errors))),
            "within_7_days": float(np.mean(np.abs(errors) <= 7)),
            "within_30_days": float(np.mean(np.abs(errors) <= 30)),
            "mean_signed_error_days": float(errors.mean())}


def run(paths, args):
    rows, audit = make_pairs(paths, args.test_start, args.end)
    # The follow-up date is determined from the plan, before seeing the call.
    # This defines a conditional timing task for calls observed by that date.
    eligible = [row for row in rows if row["actual_delay_days"] <= FOLLOW_UP]
    limit = timedelta(days=FOLLOW_UP)
    train = [r for r in eligible if r["plan"]["published"] < args.test_start
             and r["stated_date"] + limit < args.test_start]
    test = [r for r in eligible if r["plan"]["published"] >= args.test_start
            and r["stated_date"] + limit <= args.end]
    if not train or not test:
        raise ValueError(f"Insufficient linked notices to train and test: {len(train)} and {len(test)}.")
    # Choose the point forecast on a date split entirely inside training.
    # Candidate correction models see only outcomes resolved by that split.
    validation_start = args.start + (args.test_start - args.start) / 2
    inner = [r for r in train if r["stated_date"] + limit < validation_start]
    validation = [r for r in train if r["plan"]["published"] >= validation_start]
    validation_metrics = {}
    if inner and validation:
        prior = fit(inner)
        validation_predictions = [
            {**r, **forecast(prior, r["plan"]["published"], r["stated_date"], r["plan"]["country"])}
            for r in validation]
        validation_metrics = {key: score(validation_predictions, key) for key in METHODS}
    point_method = min(METHODS, key=lambda key: validation_metrics[key]["mean_absolute_error_days"]) if (
        validation_metrics) else "stated_date"
    model = {**fit(train), "point_method": point_method}
    median = int(np.median(model["global"]))
    for row in test:
        published, stated = row["plan"]["published"], row["stated_date"]
        row.update(forecast(model, published, stated, row["plan"]["country"]))

    slices = {}
    for name, cohort in (("all", test), ("medtech", [r for r in test if r["medtech"]])):
        slices[name] = {key: score(cohort, key) for key in (*METHODS, "predicted_date")}
        if cohort:
            slices[name]["nominal_80_percent_window_coverage"] = float(np.mean([
                r["window_start"] <= r["competition"]["published"] <= r["window_end"] for r in cohort]))
            slices[name]["median_window_width_days"] = float(np.median([
                (r["window_end"]-r["window_start"]).days for r in cohort]))
    report = {"source": "TED Search API, PIN-only stated planned dates and explicit competition references",
              "coverage_end": args.end, "test_start": args.test_start,
              "followup_days_after_stated_date": FOLLOW_UP, "audit": audit,
              "train_pairs": len(train), "test_pairs": len(test),
              "test_planning_dates": [min(r["plan"]["published"] for r in test),
                                      max(r["plan"]["published"] for r in test)],
              "pairs_more_than_120_days_late": len(rows)-len(eligible),
              "train_global_median_delay_days": median, "metrics": slices,
              "point_method_selected_on_validation": point_method,
              "validation_start": validation_start, "validation_metrics": validation_metrics,
              "scope": "Date error is conditional on an observed explicitly linked call within follow-up.",
              "input_month_hashes": {path.name: string_hash(path) for path in paths}}
    write_jsonl(args.output / "heldout-predictions.jsonl", test)
    write_json(args.output / "summary.json", report)
    # Refit the delivery model on linked outcomes known through the archive end.
    final = [r for r in eligible if r["stated_date"] + limit <= args.end]
    joblib.dump({"evaluation_model": model,
                 "deployment_model": {**fit(final), "point_method": point_method}},
                args.output / "model.joblib", compress=3)
    print(json.dumps({k: v for k, v in report.items() if k != "input_month_hashes"},
                     default=str, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "second-iteration/outputs/ted-planned-dates")
    parser.add_argument("--start", type=date.fromisoformat, default=date(2025, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 26))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 1, 1))
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--predict", nargs=3, metavar=("PUBLISHED", "STATED", "COUNTRY"),
                        help="Score a new plan using the trained model and a TED buyer country code.")
    args = parser.parse_args()
    if args.predict:
        published, stated = (calendar_date(value) for value in args.predict[:2])
        if not published or not stated or stated < published:
            parser.error("Use two ISO dates with the stated date on or after publication.")
        model = joblib.load(args.output / "model.joblib")["deployment_model"]
        print(json.dumps(forecast(model, published, stated, args.predict[2].upper()), default=str, indent=2))
        return
    if not args.start < args.test_start < args.end:
        parser.error("Use chronological dates for start, holdout and coverage end.")
    directory = args.output / "ted-cache"
    directory.mkdir(parents=True, exist_ok=True)
    periods = list(month_ranges(args.start, args.end + timedelta(days=1)))
    if args.fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(lambda span: download(*span, directory), periods))
    else:
        paths = [directory / f"v1-{start}_{stop}.jsonl.gz" for start, stop in periods]
        if missing := sum(not path.is_file() for path in paths):
            parser.error(f"{missing} TED months are missing. Run with --fetch.")
    if not args.download_only:
        run(paths, args)


if __name__ == "__main__":
    main()
