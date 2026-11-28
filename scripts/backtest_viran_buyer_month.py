#!/usr/bin/env python3
"""Run an expanding-window backtest of the Viran buyer-month count forecast."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import i0e
from scipy.stats import poisson

from viran_buyer_month_forecast import (
    HF_DATA,
    HISTORY_MONTHS,
    OUTPUT,
    ROOT,
    fit_model,
    index_notices,
    load_notices,
    month_arg,
    panel_rows,
    parquet_path,
    predict_counts,
    recent_call_rates,
    score,
    text_vectors,
)


def probability_metrics(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    any_call = actual > 0
    probability = -np.expm1(-expected)
    # For a Poisson rate λ, the sum of squared probabilities over all counts is
    # exp(-2λ) I₀(2λ). The scaled Bessel function evaluates it without truncation.
    count_brier = 1 - 2 * poisson.pmf(actual, expected) + i0e(2 * expected)
    return {
        "brier_any_call": float(np.mean((probability - any_call) ** 2)),
        "brier_count_distribution": float(np.mean(count_brier)),
        "mean_probability_any_call": float(probability.mean()),
    }


def run_backtest(args):
    start, first, end = args.start_month, args.first_test_month, args.end_month
    if not start < first <= end or args.components < 1:
        raise ValueError("Use at least one training month before the first test month and a positive PCA size.")
    prefix = "" if args.cpv.lower() == "all" else args.cpv
    if prefix and not re.fullmatch(r"\d{2,8}", prefix):
        raise ValueError("Use a 2–8 digit CPV prefix or 'all'.")
    path = parquet_path(args.notices) if args.notices else parquet_path(
        HF_DATA / "notices.parquet", ROOT / "training-data/raw/notices.parquet"
    )
    notices = load_notices(path, prefix, (end + 1).start_time.date())
    history, labels = index_notices(notices)
    by_month = defaultdict(list)
    for row in panel_rows(notices, start, end):
        by_month[row[1]].append(row)

    vectors, document_counts = {}, Counter()
    if args.with_embeddings:
        text_notices = [notice for notice in notices
                        if start - HISTORY_MONTHS <= notice.day.to_period("M") < end]
        vectors, document_counts = text_vectors(text_notices, parquet_path(args.documents), args.cache)

    monthly = []
    pooled_actual, pooled_prevalence = [], []
    pooled_predictions = defaultdict(list)
    model_inputs = [("tabular_xgboost", {}, Counter())]
    if args.with_embeddings:
        model_inputs.append(("embedding_xgboost", vectors, document_counts))
    train_rows = [row for month in pd.period_range(start, first - 1, freq="M") for row in by_month[month]]
    for month in pd.period_range(first, end, freq="M"):
        test_rows = by_month[month]
        if not train_rows or not test_rows:
            raise ValueError(f"Missing training or evaluation rows for {month}.")
        training_labels = np.array([labels[row] for row in train_rows])
        actual = np.array([labels[row] for row in test_rows])
        rate = training_labels.mean()
        prevalence = np.mean(training_labels > 0)
        predictions = {
            "always_zero": np.zeros(len(actual)),
            "constant_rate": np.full(len(actual), rate),
            "recent_call_rate": recent_call_rates(test_rows, labels, rate),
        }
        for name, embeddings, counts in model_inputs:
            bundle, _ = fit_model(history, train_rows, labels, embeddings, counts, args.components)
            predictions[name] = predict_counts(bundle, history, test_rows, embeddings, counts)

        for name, expected in predictions.items():
            monthly.append({
                "test_month": str(month),
                "trained_through": str(month - 1),
                "model": name,
                "train_rows": len(train_rows),
                "test_rows": len(test_rows),
                "positive_rows": int(np.count_nonzero(actual)),
                "brier_training_prevalence": float(np.mean((prevalence - (actual > 0)) ** 2)),
                **score(actual, expected),
                **probability_metrics(actual, expected),
            })
            pooled_predictions[name].append(expected)
        pooled_actual.append(actual)
        pooled_prevalence.append(np.full(len(actual), prevalence))
        print(f"{month}: {len(test_rows):,} buyer-months, {actual.sum():,} calls", flush=True)
        train_rows.extend(test_rows)

    actual = np.concatenate(pooled_actual)
    summary = {
        "cpv": prefix or "all",
        "first_training_month": str(start),
        "first_test_month": str(first),
        "last_test_month": str(end),
        "test_rows": len(actual),
        "positive_rows": int(np.count_nonzero(actual)),
        "observed_positive_rate": float(np.mean(actual > 0)),
        "brier_event": "At least one new matching competition procedure for a buyer in the forecast month",
        "probability_mapping": "Poisson with mean equal to the predicted count",
        "brier_count_definition": "Unnormalized sum of squared errors over all possible counts",
        "brier_training_prevalence": float(np.mean((np.concatenate(pooled_prevalence) - (actual > 0)) ** 2)),
        "models": {},
    }
    for name, folds in pooled_predictions.items():
        expected = np.concatenate(folds)
        summary["models"][name] = {**score(actual, expected), **probability_metrics(actual, expected)}
    destination = args.output_dir
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(monthly).to_csv(destination / "brier-by-month.csv", index=False)
    serialized = json.dumps(summary, indent=2)
    (destination / "backtest-summary.json").write_text(serialized + "\n")
    print(serialized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notices", type=Path)
    parser.add_argument("--cpv", default="33")
    parser.add_argument("--start-month", type=month_arg, default="2026-03")
    parser.add_argument("--first-test-month", type=month_arg, default="2026-06")
    parser.add_argument("--end-month", type=month_arg, default="2026-10")
    parser.add_argument("--with-embeddings", action="store_true")
    parser.add_argument("--documents", type=Path, default=HF_DATA / "documents.parquet")
    parser.add_argument("--cache", type=Path, default=OUTPUT / "embedding-cache.sqlite")
    parser.add_argument("--components", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "backtest")
    try:
        run_backtest(parser.parse_args())
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
