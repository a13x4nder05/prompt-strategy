#!/usr/bin/env python3
"""Fit an exponential time-to-first-call model on a chronological split."""

import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler


def score_forecasts(rates, durations, events, cutoffs):
    scores = {}
    for day in cutoffs:
        probabilities = -np.expm1(-rates * day)
        outcomes = (events == 1) & (durations <= day)
        scores[str(day)] = {
            "brier": float(np.mean((probabilities - outcomes) ** 2)),
            "mean_forecast": float(probabilities.mean()),
            "observed_rate": float(outcomes.mean()),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Parquet panel built with --time-to-call.")
    parser.add_argument("--test-start", required=True, type=date.fromisoformat)
    parser.add_argument("--horizon-days", required=True, type=int, help="The panel's --j value.")
    parser.add_argument("--feature", action="append", default=[], help="Past-only numeric feature. Repeat to add more.")
    parser.add_argument("--output", type=Path, help="Write fitted parameters and test scores to JSON.")
    parser.add_argument("--predictions", type=Path, help="Write held-out buyer-date probabilities to CSV.")
    args = parser.parse_args()
    if args.horizon_days <= 0:
        parser.error("--horizon-days must be positive")
    required = ["date", "buyer_key", "days_observed", "event_observed"]
    if set(args.feature).intersection([*required, "future_value", "future_calls", "future_call"]):
        parser.error("features must use information available before the forecast date")
    if len(set(args.feature)) != len(args.feature):
        parser.error("feature names must be distinct")
    outputs = [path for path in (args.output, args.predictions) if path]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("JSON output and CSV predictions must use different paths")
    for path in outputs:
        if path.exists():
            parser.error(f"output already exists: {path}")

    # Leave a gap so every training label is complete before the first test date.
    training_end = args.test_start - timedelta(days=args.horizon_days + 1)
    columns = [*required, *args.feature]
    quoted = ['"' + name.replace('"', '""') + '"' for name in columns]
    try:
        with duckdb.connect() as db:
            data = db.execute(f"""
                SELECT {', '.join(quoted)}
                FROM read_parquet(?)
                WHERE date <= ? OR date >= ? OR date IS NULL
                ORDER BY date, buyer_key
            """, [str(args.input), training_end, args.test_start]).fetchnumpy()
    except duckdb.Error as exc:
        parser.error(f"{exc}. Build the input panel with --time-to-call.")

    if any(np.ma.is_masked(values) for values in data.values()):
        parser.error("selected columns must have no missing values")
    try:
        durations = np.asarray(data["days_observed"], dtype=float)
        events = np.asarray(data["event_observed"], dtype=float)
        features = (
            np.column_stack([np.asarray(data[name], dtype=float) for name in args.feature])
            if args.feature else None
        )
    except (TypeError, ValueError):
        parser.error("durations, event indicators and features must be numeric")
    if (not np.isin(events, [0, 1]).all() or not np.isfinite(durations).all()
            or np.any(durations != np.floor(durations))
            or np.any((durations < 1) | (durations > args.horizon_days))):
        parser.error("expected binary event indicators and whole observed days within the horizon")
    if np.any((events == 0) & (durations != args.horizon_days)):
        parser.error("rows without a call must have days_observed equal to --horizon-days")
    if features is not None and not np.isfinite(features).all():
        parser.error("features must be finite")
    dates, buyers = data["date"], data["buyer_key"]
    if np.isnat(dates).any():
        parser.error("forecast dates must be present")
    if np.any((dates[1:] == dates[:-1]) & (buyers[1:] == buyers[:-1])):
        parser.error("expected one row per buyer and forecast date")
    train = dates <= np.datetime64(training_end)
    test = ~train
    if not train.any() or not test.any():
        parser.error("both training and test dates are required after excluding the horizon gap")

    total_days = float(durations[train].sum())
    train_events = int(events[train].sum())
    daily_rate = train_events / total_days
    cutoffs = sorted({args.horizon_days, *(day for day in (7, 14, 30) if day <= args.horizon_days)})
    baseline_rates = np.full(test.sum(), daily_rate)
    models = {"constant": {
        "daily_rate": daily_rate,
        "scores": score_forecasts(baseline_rates, durations[test], events[test], cutoffs),
    }}
    selected = "constant"
    if features is not None:
        if train_events == 0:
            parser.error("at least one training call is required to fit feature-specific rates")
        scaler = StandardScaler().fit(features[train])
        # Weighted Poisson regression maximizes the exponential survival likelihood
        # before the L2 penalty, using observed follow-up as exposure.
        exposure = durations[train] / args.horizon_days
        model = PoissonRegressor(alpha=0.001, max_iter=1000, tol=1e-9)
        model.fit(scaler.transform(features[train]), events[train] / exposure, sample_weight=exposure)
        rates = model.predict(scaler.transform(features[test])) / args.horizon_days
        coefficients = model.coef_ / scaler.scale_
        log_daily_intercept = float(model.intercept_ - coefficients @ scaler.mean_ - np.log(args.horizon_days))
        selected = "with_features"
        models[selected] = {
            "log_daily_intercept": log_daily_intercept,
            "coefficients": dict(zip(args.feature, coefficients.tolist())),
            "scores": score_forecasts(rates, durations[test], events[test], cutoffs),
        }
    else:
        rates = baseline_rates

    print(f"Train through {training_end}: {train.sum():,} rows, {train_events:,} observed first calls.")
    print(f"Test from {args.test_start}: {test.sum():,} rows.")
    print(f"Constant rate: {daily_rate:.8g} calls per day while waiting.")
    print("Model\tDay\tMean forecast\tObserved rate\tBrier")
    for name, fitted in models.items():
        for day, score in fitted["scores"].items():
            print(f"{name}\t{day}\t{score['mean_forecast']:.4%}\t{score['observed_rate']:.4%}\t{score['brier']:.8f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump({
                "training_end": training_end.isoformat(),
                "test_start": args.test_start.isoformat(),
                "horizon_days": args.horizon_days,
                "train_rows": int(train.sum()),
                "test_rows": int(test.sum()),
                "train_events": train_events,
                "train_days_observed": total_days,
                "models": models,
            }, output, indent=2)
            output.write("\n")
        print(f"Saved parameters and scores to {args.output}")

    if args.predictions:
        starts = [0, *cutoffs[:-1]]
        probabilities = [
            np.exp(-rates * start) * -np.expm1(-rates * (end - start))
            for start, end in zip(starts, cutoffs)
        ]
        probabilities.append(np.exp(-rates * cutoffs[-1]))
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions.open("x", newline="") as output:
            writer = csv.writer(output)
            writer.writerow([
                "date", "buyer_key", "daily_rate",
                *(f"p_days_{start + 1}_to_{end}" for start, end in zip(starts, cutoffs)),
                f"p_no_call_by_day_{cutoffs[-1]}",
            ])
            writer.writerows(zip(dates[test], buyers[test], rates, *probabilities))
        print(f"Saved {selected} test probabilities to {args.predictions}")


if __name__ == "__main__":
    main()
