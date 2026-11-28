#!/usr/bin/env python3
"""Backtest one-month CPV 33 new-call forecasts on a chronological holdout."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from build_ted_demand_features import FEATURES, TARGET
from train_ted_demand_model import fit, predict_distribution
from train_ted_demand_state_space import (
    fit as fit_state_space,
    forecast_distribution as state_space_distribution,
    monthly_publication_days,
    observed_log_rates,
)


LEADING_SIGNALS = {
    "prior_notices_sum_3", "facility_calls_sum_6", "maintenance_calls_sum_6", "medical_it_calls_sum_6",
}
HISTORY_FEATURES = tuple(feature for feature in FEATURES if feature not in LEADING_SIGNALS)
SEASONAL_BASELINE = "new_calls_lag_12"
ALERT_PROBABILITY = 0.5
SPIKE_QUANTILE = 0.9


def state_space_forecasts(history, target, saved_model, calendar, common):
    month = target.target_month
    month_last_year = month - pd.DateOffset(years=1)
    if month not in calendar.index or month_last_year not in calendar.index:
        raise ValueError(f"the TED calendar must cover {month:%Y-%m} and the same month last year")
    yield {
        **common, "model": "calendar_adjusted_last_year",
        "forecast": float(target[SEASONAL_BASELINE] * calendar[month] / calendar[month_last_year]),
    }
    rates = observed_log_rates(history, calendar)
    models = {
        "state_space_fixed_parameters": saved_model,
        "state_space_refit": fit_state_space(history, calendar),
    }
    for name, model in models.items():
        predicted_month, _, distribution = state_space_distribution(model, calendar, rates)
        if predicted_month != month:
            raise ValueError("the state-space forecast does not match the target month")
        yield {
            **common, "model": name, "forecast": float(distribution.mean()),
            "p10": float(distribution.ppf(0.1)),
            "p90": float(distribution.ppf(0.9)),
            "spike_probability": float(distribution.sf(common["spike_threshold"])),
        }


def evaluate(train, test, saved_model, state_space_model=None, calendar=None):
    train = train.sort_values("target_month")
    test = test.sort_values("target_month")
    all_months = pd.concat([train, test], ignore_index=True)
    months = all_months["target_month"]
    if train.empty or test.empty or train["target_month"].max() >= test["target_month"].min():
        raise ValueError("the training months must precede the holdout months")
    if not months.equals(pd.Series(pd.date_range(months.iloc[0], months.iloc[-1], freq="MS"))):
        raise ValueError("expected one row per consecutive target month")
    if not (all_months["forecast_date"] + pd.offsets.Day() == months).all():
        raise ValueError("every forecast date must be the last day before its target month")
    if (saved_model["training_months"] != len(train)
            or saved_model["first_training_month"] != f"{train['target_month'].min():%Y-%m}"
            or saved_model["last_training_month"] != f"{train['target_month'].max():%Y-%m}"):
        raise ValueError("the saved model's training span does not match the training file")
    if state_space_model is not None:
        rates = observed_log_rates(train, calendar)
        if (state_space_model["training_start"] != rates.index[0].date().isoformat()
                or state_space_model["training_end"] != rates.index[-1].date().isoformat()
                or state_space_model["training_months"] != len(rates)
                or not np.allclose(state_space_model["log_calls_per_publication_day"], rates)):
            raise ValueError("the saved state-space model does not match the training file and calendar")

    results = []
    for index in range(len(train), len(all_months)):
        history = all_months.iloc[:index]
        row = all_months.iloc[[index]]
        target = row.iloc[0]
        # Fit the spike threshold on past seasonal ratios at each forecast origin.
        eligible = history[history[SEASONAL_BASELINE] > 0]
        ratios = eligible[TARGET] / eligible[SEASONAL_BASELINE]
        if ratios.empty or target[SEASONAL_BASELINE] <= 0:
            raise ValueError("the seasonal spike threshold needs positive baseline counts")
        threshold = int(np.floor(target[SEASONAL_BASELINE] * ratios.quantile(SPIKE_QUANTILE)))
        models = {
            "saved_full": saved_model,
            "rolling_history": fit(history, HISTORY_FEATURES),
            "rolling_full": fit(history),
        }
        common = {
            "target_month": target.target_month.strftime("%Y-%m"),
            "forecast_date": target.forecast_date.date().isoformat(),
            "actual": int(target[TARGET]),
            "spike_threshold": threshold,
            "actual_spike": bool(target[TARGET] > threshold),
        }
        results.append({**common, "model": "same_month_last_year", "forecast": float(target[SEASONAL_BASELINE])})
        for name, model in models.items():
            distribution = predict_distribution(row, model)
            results.append({
                **common, "model": name,
                "forecast": float(distribution.mean()[0]),
                "p10": int(distribution.ppf(0.1)[0]),
                "p90": int(distribution.ppf(0.9)[0]),
                "spike_probability": float(distribution.sf(threshold)[0]),
            })
        if state_space_model is not None:
            results.extend(state_space_forecasts(history, target, state_space_model, calendar, common))
    return pd.DataFrame(results)


def summarize(forecasts):
    results = {}
    for name, rows in forecasts.groupby("model", sort=False):
        errors = rows["forecast"] - rows["actual"]
        metrics = {
            "mae": float(errors.abs().mean()),
            "rmse": float(np.sqrt((errors ** 2).mean())),
            "bias_forecast_minus_actual": float(errors.mean()),
        }
        if rows["p10"].notna().all():
            covered = rows["actual"].between(rows["p10"], rows["p90"])
            alerts = rows["spike_probability"] >= ALERT_PROBABILITY
            correct_alerts = int((alerts & rows["actual_spike"]).sum())
            spike_count = int(rows["actual_spike"].sum())
            alert_count = int(alerts.sum())
            metrics.update({
                "interval_80_covered_months": int(covered.sum()),
                "interval_80_coverage": float(covered.mean()),
                "interval_80_mean_width": float((rows["p90"] - rows["p10"]).mean()),
                "spike_brier": float(((rows["spike_probability"] - rows["actual_spike"].astype(int)) ** 2).mean()),
                "spike_alerts": alert_count,
                "spike_alerts_correct": correct_alerts,
                "spike_precision": correct_alerts / alert_count if alert_count else None,
                "spike_recall": correct_alerts / spike_count if spike_count else None,
            })
        results[name] = metrics
    months = forecasts[forecasts["model"] == "same_month_last_year"]
    return {
        "first_test_month": months["target_month"].iloc[0],
        "last_test_month": months["target_month"].iloc[-1],
        "test_months": len(months),
        "actual_spike_months": int(months["actual_spike"].sum()),
        "spike_definition": "actual > floor(last-year count times the 90th percentile of past actual/last-year ratios)",
        "spike_alert_probability": ALERT_PROBABILITY,
        "models": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--state-space-model", type=Path)
    parser.add_argument("--calendar", type=Path)
    args = parser.parse_args()
    if bool(args.state_space_model) != bool(args.calendar):
        parser.error("--state-space-model and --calendar must be supplied together")
    with duckdb.connect() as db:
        train = db.read_parquet(str(args.train)).df()
        test = db.read_parquet(str(args.test)).df()
    try:
        model = json.loads(args.model.read_text())
        state_space_model = json.loads(args.state_space_model.read_text()) if args.state_space_model else None
        calendar = monthly_publication_days(args.calendar) if args.calendar else None
        forecasts = evaluate(train, test, model, state_space_model, calendar)
        summary = summarize(forecasts)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    forecasts.to_csv(args.output / "backtest-monthly.csv", index=False, float_format="%.8g")
    (args.output / "backtest-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{summary['test_months']} test months, {summary['actual_spike_months']} spikes.")
    for name, metrics in summary["models"].items():
        print(f"{name:22s} MAE {metrics['mae']:7.1f}  RMSE {metrics['rmse']:7.1f}")


if __name__ == "__main__":
    main()
