#!/usr/bin/env python3
"""Fit and compare logistic forecasts on a chronological buyer-day split."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss


def identifier(column):
    return '"' + column.replace('"', '""') + '"'


def fit_model(data, train, target, features):
    # A column of zeros gives an intercept-only logistic baseline.
    x = np.column_stack([data[name] for name in features]) if features else np.zeros((len(target), 1))
    model = LogisticRegression(C=1.0, max_iter=1000)
    model.fit(x[train], target[train])
    probability = model.predict_proba(x[~train])[:, 1]
    return {
        "intercept": float(model.intercept_[0]),
        "coefficients": dict(zip(features, model.coef_[0].tolist())),
        "brier": float(brier_score_loss(target[~train], probability)),
        "log_loss": float(log_loss(target[~train], probability, labels=[0, 1])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Buyer-day panel in Parquet or CSV.")
    parser.add_argument("--test-start", required=True, type=date.fromisoformat)
    parser.add_argument("--horizon-days", required=True, type=int, help="Number of days in the label window.")
    parser.add_argument("--recent-column", default="past_value")
    parser.add_argument("--target-column", default="future_value")
    parser.add_argument("--history-column", help="Baseline feature. Defaults to history_calls if present.")
    parser.add_argument("--output", type=Path, help="Save coefficients, split dates and scores to JSON.")
    args = parser.parse_args()
    if args.horizon_days <= 0:
        parser.error("--horizon-days must be positive")
    if args.output and args.output.exists():
        parser.error(f"output already exists: {args.output}")

    # A training label must be fully observed before the first test anchor.
    train_end = args.test_start - timedelta(days=args.horizon_days + 1)
    try:
        with duckdb.connect() as db:
            if args.input.suffix.lower() == ".parquet":
                panel = db.read_parquet(str(args.input))
            elif args.input.suffix.lower() == ".csv":
                panel = db.read_csv(str(args.input), header=True)
            else:
                parser.error("input must end in .parquet or .csv")
            history = args.history_column
            if history is None and "history_calls" in panel.columns:
                history = "history_calls"
            value_columns = [args.recent_column, args.target_column] + ([history] if history else [])
            if len(set(value_columns)) != len(value_columns) or {"date", "buyer_key"}.intersection(value_columns):
                parser.error("value columns must be distinct from one another and from date and buyer_key")
            missing = {"date", "buyer_key", *value_columns}.difference(panel.columns)
            if missing:
                parser.error(f"missing input columns: {', '.join(sorted(missing))}")
            panel.create_view("panel")
            aliases = dict(zip(value_columns, ("recent", "outcome", "history")))
            values = ", ".join(
                f"CAST({identifier(name)} AS DOUBLE) AS {alias}" for name, alias in aliases.items()
            )
            data = db.execute(f"""
                WITH dated AS (
                    SELECT CAST(date AS DATE) AS anchor, buyer_key, {values}
                    FROM panel
                )
                SELECT anchor, buyer_key, {', '.join(aliases.values())},
                       anchor <= ? AS training,
                       count(*) OVER (PARTITION BY anchor, buyer_key) AS copies
                FROM dated
                WHERE anchor <= ? OR anchor >= ? OR anchor IS NULL
            """, [train_end, train_end, args.test_start]).fetchnumpy()
    except duckdb.Error as exc:
        parser.error(str(exc))

    if np.ma.is_masked(data["anchor"]) or np.isnat(data["anchor"]).any() or np.ma.is_masked(data["buyer_key"]):
        parser.error("dates and buyer keys are required")
    if (data["copies"] > 1).any():
        parser.error("expected one row per buyer and date")
    values_by_name = {name: data[alias] for name, alias in aliases.items()}
    for name, values in values_by_name.items():
        if np.ma.is_masked(values) or not np.isfinite(values).all():
            parser.error(f"{name} must contain finite, nonmissing numeric values")

    train = data["training"]
    target = values_by_name[args.target_column]
    if not np.isin(target, [0, 1]).all():
        parser.error("the target must be binary (0 or 1); build the panel with --future-rule any-call")
    if not train.any() or not (~train).any():
        parser.error("both training and test dates are required after excluding the horizon gap")
    if np.unique(target[train]).size != 2:
        parser.error("training data must contain both target values (0 and 1)")

    baseline_features = [history] if history else []
    results = {
        "train_end": train_end.isoformat(),
        "test_start": args.test_start.isoformat(),
        "horizon_days": args.horizon_days,
        "target_column": args.target_column,
        "train_rows": int(train.sum()),
        "test_rows": int((~train).sum()),
        "train_event_rate": float(target[train].mean()),
        "test_event_rate": float(target[~train].mean()),
        "baseline": fit_model(values_by_name, train, target, baseline_features),
        "with_recent": fit_model(values_by_name, train, target, [*baseline_features, args.recent_column]),
    }
    results["brier_improvement"] = results["baseline"]["brier"] - results["with_recent"]["brier"]

    print(f"Train through {train_end}: {results['train_rows']:,} rows, "
          f"{results['train_event_rate']:.2%} positive.")
    print(f"Test from {args.test_start}: {results['test_rows']:,} rows, "
          f"{results['test_event_rate']:.2%} positive.")
    for name, model in (("Baseline", results["baseline"]), ("With recent", results["with_recent"])):
        coefficients = ", ".join(f"{key}={value:+.6f}" for key, value in model["coefficients"].items())
        print(f"{name}: Brier={model['brier']:.8f}, log loss={model['log_loss']:.8f}, "
              f"intercept={model['intercept']:+.6f}" + (f", {coefficients}" if coefficients else ""))
    print(f"Brier improvement (baseline minus with recent): {results['brier_improvement']:+.8f}")
    if not history:
        print("The baseline uses the overall training event rate. Add history_calls for a buyer-history comparison.")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as output:
            json.dump(results, output, indent=2)
            output.write("\n")
        print(f"Saved models and scores to {args.output}")


if __name__ == "__main__":
    main()
