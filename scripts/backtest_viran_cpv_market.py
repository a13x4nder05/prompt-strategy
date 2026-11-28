#!/usr/bin/env python3
"""Backtest the category-only forecast and export rolling forecasts by CPV division."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

from backtest_viran_buyer_month import probability_metrics
from viran_buyer_month_forecast import HF_DATA, ROOT, load_notices, month_arg, parquet_path, score
from viran_cpv_market_forecast import (
    MARKET_OUTPUT, Market, fit_buyer_weights, fit_total, monthly_panel, validation,
)


def label(month):
    return str(pd.Period(ordinal=month, freq="M"))


def ranked_buyers(market, category, month, weights, rate):
    known = sorted(market.first_buyer)
    unknown = market.unknown_share(category, month)
    share = (market.experts(category, month, known) @ weights) * (1 - unknown)
    order = np.argsort(-share, kind="stable")[:5]
    records = [{
        "name": market.names.get(known[i], known[i][1]),
        "country": known[i][0],
        "probability": round(float(-np.expm1(-rate * share[i])), 6),
    } for i in order]
    return records, {known[i] for i in order}, round(unknown, 6)


def model_metrics(actual, predicted, baseline):
    def calculate(values):
        return {**score(actual, values), **probability_metrics(actual, values)}
    return {"xgboost": calculate(predicted), "three_month_mean": calculate(baseline)}


def run(args):
    source = parquet_path(args.notices) if args.notices else parquet_path(
        HF_DATA / "notices.parquet", ROOT / "training-data/raw/notices.parquet"
    )
    notices = load_notices(source, "", "9999-12-31", include_unidentified=True)
    if not notices:
        raise ValueError("No dated notices are available.")
    market = Market(notices)
    first, complete = args.first_test_month.ordinal, market.end - 1
    if not market.start < first <= complete:
        raise ValueError("The first test month must have earlier training and a complete observed total.")
    latest = joblib.load(args.model)
    if latest["through"] != complete or latest["pca"]:
        raise ValueError("The website needs the final tabular model fitted through the last complete month.")
    categories, months, features, observed = monthly_panel(market, market.end + 1)
    divisions = sorted(code for code in market.first_code if len(code) == 2)
    division_data = {code: {
        "actual": [[label(month), market.count(code, month)]
                   for month in range(first - 12, complete + 1)],
        "partial": [label(market.end), market.count(code, market.end)],
        "forecasts": [],
    } for code in divisions}

    pooled, rankings = [], []
    for month in range(first, market.end + 2):
        cutoff = min(month - 1, complete)
        if month <= complete:
            train_rows = months < month
            model = fit_total(features[train_rows], observed[train_rows])
            weights = fit_buyer_weights(market, cutoff)
        else:
            model, weights = latest["model"], latest["buyer_weights"]
        test_rows = months == month
        prediction = model.predict(features[test_rows]).astype(np.float64)
        category_rows = categories[test_rows]
        if month <= complete:
            summary, detail = validation(market, category_rows, months[test_rows], observed[test_rows],
                                         prediction, month, month, weights)
            detail["baseline"] = [
                sum(market.count(category, month - lag) for lag in range(1, 4)) / 3
                if market.first_code[category] < month else 0
                for category in detail.cpv
            ]
            pooled.append(detail)
            rankings.append(summary)
        forecasts = dict(zip(category_rows, prediction, strict=True))
        cutoff_notices = [notice for notice in notices if notice.day.to_period("M").ordinal < month]
        historical = Market(cutoff_notices)
        for division in divisions:
            if division not in forecasts:
                continue
            rate = forecasts[division]
            buyers, top, unknown = ranked_buyers(historical, division, month, weights, rate)
            observed_buyers = market.calls.get((division, month), {})
            hit = sum(observed_buyers.get(buyer, 0) for buyer in top)
            known_total = sum(count for buyer, count in observed_buyers.items() if buyer in historical.first_buyer)
            division_data[division]["forecasts"].append({
                "month": label(month), "trainedThrough": label(cutoff), "estimate": round(float(rate), 2),
                "interval": poisson.ppf([0.1, 0.9], rate).astype(int).tolist(),
                "unknownShare": unknown, "buyers": buyers,
                "topFiveHits": hit if month <= complete else None,
                "knownBuyerCalls": known_total if month <= complete else None,
            })
        print(f"{label(month)} ready", flush=True)

    rows = pd.concat(pooled, ignore_index=True)
    evaluated = rows.loc[rows.cpv.str.len() == 2]
    counts = sum(month["tested_division_procedure_assignments"] for month in rankings)
    fields = ("buyer_log_loss_divisions", "buyer_log_loss_market_baseline_divisions")
    buyer_report = {field: sum(month.get(field, 0) * month["tested_division_procedure_assignments"]
                               for month in rankings) / counts for field in fields} if counts else {}
    hits = sum(forecast["topFiveHits"] or 0 for item in division_data.values() for forecast in item["forecasts"])
    known = sum(forecast["knownBuyerCalls"] or 0 for item in division_data.values() for forecast in item["forecasts"])
    intervals = poisson.ppf([0.1, 0.9], evaluated.expected.to_numpy()[:, None])
    report = {
        "test_months": [label(first), label(complete)],
        "division_months": len(evaluated),
        "division_count_metrics": model_metrics(evaluated.actual.to_numpy(), evaluated.expected.to_numpy(),
                                                evaluated.baseline.to_numpy()),
        "division_80_percent_interval_coverage": float(np.mean(
            (intervals[:, 0] <= evaluated.actual) & (evaluated.actual <= intervals[:, 1]))),
        "all_prefix_category_months": len(rows),
        "all_prefix_count_metrics": model_metrics(rows.actual.to_numpy(), rows.expected.to_numpy(), rows.baseline.to_numpy()),
        "buyer_allocation": {**buyer_report, "division_procedure_assignments": counts,
                             "known_buyer_assignments": known, "top_five_hits": hits,
                             "top_five_share_of_known_calls": hits / known if known else None},
    }
    website = {"divisions": division_data, "lastNoticeDate": str(notices[-1].day.date()),
               "firstTestMonth": label(first), "lastTestMonth": label(complete)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output_dir / "rolling-by-category.csv", index=False)
    (args.output_dir / "rolling-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output_dir / "website-series.json").write_text(json.dumps(website, separators=(",", ":"), allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", type=Path)
    parser.add_argument("--model", type=Path, default=MARKET_OUTPUT / "tabular/model.joblib")
    parser.add_argument("--first-test-month", type=month_arg, default="2026-06")
    parser.add_argument("--output-dir", type=Path, default=MARKET_OUTPUT / "rolling")
    try:
        run(parser.parse_args())
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
