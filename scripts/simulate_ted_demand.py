#!/usr/bin/env python3
"""Generate and backtest synthetic monthly CPV 33 series using training residuals."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from train_ted_demand_state_space import E_FORMS_MONTH, TARGET, fit, forecast_distribution, monthly_publication_days
from backtest_ted_demand_model import ALERT_PROBABILITY, SPIKE_QUANTILE


def mean_design(months, first_month):
    elapsed = (months.year - first_month.year) * 12 + months.month - first_month.month
    season = np.eye(12)[months.month - 1, 1:]
    return np.column_stack([np.ones(len(months)), elapsed / 12, months >= E_FORMS_MONTH, season])


def generate(training, months, calendar, simulations, block_length, seed):
    train_months = pd.DatetimeIndex(training["target_month"])
    train_design = mean_design(train_months, months[0])
    log_rates = np.log(training[TARGET].to_numpy() / calendar.loc[train_months].to_numpy())
    coefficients = np.linalg.lstsq(train_design, log_rates, rcond=None)[0]
    residuals = log_rates - train_design @ coefficients
    blocks = np.lib.stride_tricks.sliding_window_view(residuals, block_length)
    rng = np.random.default_rng(seed)
    starts = rng.integers(len(blocks), size=(simulations, int(np.ceil(len(months) / block_length))))
    draws = blocks[starts].reshape(simulations, -1)[:, :len(months)]
    expected_log_rate = mean_design(months, months[0]) @ coefficients
    counts = np.maximum(1, np.rint(np.exp(expected_log_rate + draws) * calendar.loc[months].to_numpy()))
    return counts.astype(int)


def backtest_path(simulation, months, values, calendar, train_count):
    actual = pd.DataFrame({"target_month": months, TARGET: values})
    model = fit(actual.iloc[:train_count], calendar)
    days = calendar.loc[months].to_numpy()
    rows = []
    for index in range(train_count, len(months)):
        predicted_month, _, distribution = forecast_distribution(
            model, calendar, pd.Series(np.log(values[:index] / days[:index]), index=months[:index]),
        )
        ratios = values[12:index] / values[:index - 12]
        spike_threshold = int(np.floor(values[index - 12] * np.quantile(ratios, SPIKE_QUANTILE)))
        rows.append({
            "simulation": simulation,
            "target_month": predicted_month.date().isoformat(),
            "actual": int(actual[TARGET].iloc[index]),
            "state_space": float(distribution.mean()),
            "same_month_last_year": int(values[index - 12]),
            "calendar_adjusted_last_year": float(values[index - 12] * days[index] / days[index - 12]),
            "p10": float(distribution.ppf(0.1)),
            "p90": float(distribution.ppf(0.9)),
            "spike_threshold": spike_threshold,
            "spike_probability": float(distribution.sf(spike_threshold)),
            "actual_spike": bool(values[index] > spike_threshold),
        })
    return rows


def summarize(results, training, months, seed, block_length):
    scores = {}
    for name in ("state_space", "same_month_last_year", "calendar_adjusted_last_year"):
        error = results[name] - results.actual
        path_mae = error.abs().groupby(results.simulation).mean()
        scores[name] = {
            "mae": float(error.abs().mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "mape": float((error.abs() / results.actual).mean()),
            "simulation_mae_p10": float(path_mae.quantile(0.1)),
            "simulation_mae_p90": float(path_mae.quantile(0.9)),
        }
    errors = results[["state_space", "same_month_last_year", "calendar_adjusted_last_year"]].sub(results.actual, axis=0)
    by_path = errors.abs().groupby(results.simulation).mean()
    spike = results.actual_spike
    alerts = results.spike_probability >= ALERT_PROBABILITY
    true_alerts = int((alerts & spike).sum())
    return {
        "simulation_method": "Moving-block bootstrap of real training log-rate residuals after calendar, season, trend and eForms adjustment",
        "seed": seed,
        "block_length_months": block_length,
        "simulations": int(results.simulation.nunique()),
        "training_months_per_simulation": len(training),
        "test_months_per_simulation": len(months) - len(training),
        "test_start": months[len(training)].strftime("%Y-%m"),
        "test_end": months[-1].strftime("%Y-%m"),
        "forecast_count": len(results),
        "models": scores,
        "state_space_win_rate_vs_last_year": float((by_path.state_space < by_path.same_month_last_year).mean()),
        "state_space_win_rate_vs_adjusted_last_year": float((by_path.state_space < by_path.calendar_adjusted_last_year).mean()),
        "state_space_interval_80_coverage": float(results.actual.between(results.p10, results.p90).mean()),
        "spike_alert_probability_threshold": ALERT_PROBABILITY,
        "spike_count": int(spike.sum()),
        "spike_alert_count": int(alerts.sum()),
        "spike_true_alert_count": true_alerts,
        "spike_precision": true_alerts / int(alerts.sum()) if alerts.any() else None,
        "spike_recall": true_alerts / int(spike.sum()) if spike.any() else None,
        "spike_brier": float(((results.spike_probability - spike.astype(int)) ** 2).mean()),
        "constant_10_percent_spike_brier": float(((0.1 - spike.astype(int)) ** 2).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--calendar", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--simulations", type=int, default=200)
    parser.add_argument("--test-months", type=int, default=12)
    parser.add_argument("--block-length", type=int, default=6)
    parser.add_argument("--seed", type=int, default=33033)
    args = parser.parse_args()
    if min(args.simulations, args.test_months, args.block_length) < 1 or args.seed < 0:
        parser.error("simulation, month and block counts must be positive, and seed must be nonnegative")
    with duckdb.connect() as db:
        training = db.read_parquet(str(args.train)).df().sort_values("target_month")
    train_months = pd.DatetimeIndex(training.target_month, freq="MS")
    if len(training) < 24 or args.block_length > len(training):
        parser.error("training history must have at least 24 rows and cover the requested block length")
    months = pd.date_range(train_months[0], periods=len(training) + args.test_months, freq="MS")
    calendar = monthly_publication_days(args.calendar)
    if not months.isin(calendar.index).all() or not (training[TARGET] > 0).all():
        parser.error("the experiment needs complete publication days and positive training counts")
    counts = generate(training, months, calendar, args.simulations, args.block_length, args.seed)
    simulations = pd.DataFrame({
        "simulation": np.repeat(np.arange(1, args.simulations + 1), len(months)),
        "target_month": np.tile(months, args.simulations),
        TARGET: counts.ravel(),
        "split": np.tile(np.where(months <= train_months[-1], "train", "test"), args.simulations),
    })
    predictions = pd.DataFrame([
        row for simulation, values in enumerate(counts, 1)
        for row in backtest_path(simulation, months, values, calendar, len(training))
    ])
    summary = summarize(predictions, training, months, args.seed, args.block_length)
    args.output.mkdir(parents=True, exist_ok=True)
    simulations.to_csv(args.output / "simulated-counts.csv", index=False)
    predictions.to_csv(args.output / "monte-carlo-backtest.csv", index=False, float_format="%.9g")
    (args.output / "monte-carlo-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Backtested {summary['forecast_count']:,} forecasts across {args.simulations} simulated datasets.")


if __name__ == "__main__":
    main()
