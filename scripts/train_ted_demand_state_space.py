#!/usr/bin/env python3
"""Fit and forecast monthly new CPV 33 calls with a structural time-series model."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import io
import json
from pathlib import Path
from urllib.request import urlopen
import warnings

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import lognorm
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.structural import UnobservedComponents

from build_ted_demand_features import E_FORMS_MONTH, TARGET


CALENDAR_URL = "https://ted.europa.eu/en/release-calendar/-/download/file/CSV/{year}"
MODEL_NAME = "cpv33_local_level_seasonal_v1"


def calendar_year(year):
    with urlopen(CALENDAR_URL.format(year=year), timeout=30) as response:
        reader = csv.DictReader(io.StringIO(response.read().decode("utf-8-sig")), skipinitialspace=True)
    date_field = next((name for name in (reader.fieldnames or []) if name.strip() == "Publication date"), None)
    if date_field is None:
        raise ValueError(f"TED calendar {year} has no publication date column")
    dates = [datetime.strptime(row[date_field].strip(), "%d/%m/%Y").date() for row in reader if row[date_field]]
    if not dates or len(set(dates)) != len(dates) or any(day.year != year for day in dates):
        raise ValueError(f"TED calendar {year} has no valid unique dates")
    return dates


def fetch_calendar(start_year, end_year, output):
    if start_year > end_year:
        raise ValueError("calendar years must be in chronological order")
    with ThreadPoolExecutor(max_workers=3) as pool:
        dates = [day for year in pool.map(calendar_year, range(start_year, end_year + 1)) for day in year]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["publication_date"])
        writer.writerows((day.isoformat(),) for day in sorted(dates))
    print(f"Saved {len(dates):,} official TED publication dates to {output}")


def monthly_publication_days(path):
    dates = pd.to_datetime(pd.read_csv(path, usecols=["publication_date"])["publication_date"], format="%Y-%m-%d")
    if dates.empty or dates.isna().any() or dates.duplicated().any():
        raise ValueError("the calendar needs distinct publication dates")
    return dates.groupby(dates.dt.to_period("M").dt.to_timestamp()).size()


def eforms_indicator(months, start):
    return pd.DataFrame({"eforms_regime": (months >= start).astype(float)}, index=months)


def state_space(log_rates, eforms_start=None):
    exog = eforms_indicator(log_rates.index, eforms_start) if eforms_start is not None else None
    return UnobservedComponents(
        log_rates, level="local level", seasonal=12, stochastic_seasonal=False,
        exog=exog, use_exact_diffuse=True,
    )


def fit_structural(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        result = model.fit(disp=False, maxiter=500)
    if not result.mle_retvals["converged"] or not np.isfinite(result.params).all():
        result = model.fit(disp=False, method="powell", maxiter=500)
    if not result.mle_retvals["converged"] or not np.isfinite(result.params).all():
        raise ValueError("the local-level model did not converge to finite parameters")
    return result


def observed_log_rates(training, calendar):
    ordered = training.sort_values("target_month")
    months = pd.DatetimeIndex(ordered["target_month"], freq="MS")
    calls = ordered[TARGET].to_numpy(dtype=float)
    days = calendar.reindex(months)
    if not np.isfinite(calls).all() or (calls <= 0).any() or (np.floor(calls) != calls).any():
        raise ValueError("training call counts must be positive integers")
    if days.isna().any():
        raise ValueError("the TED publication calendar must cover every training month")
    return pd.Series(np.log(calls / days.to_numpy()), index=months, name="log_calls_per_publication_day")


def fit(training, calendar):
    log_rates = observed_log_rates(training, calendar)
    months = log_rates.index
    if len(months) < 24 or not months[0] < E_FORMS_MONTH <= months[-1]:
        raise ValueError("training requires 24 consecutive months and observations on both sides of the eForms transition")
    result = fit_structural(state_space(log_rates, E_FORMS_MONTH))
    return {
        "model": MODEL_NAME,
        "target": TARGET,
        "cpv_prefix": "33",
        "horizon_months": 1,
        "eforms_start": E_FORMS_MONTH.date().isoformat(),
        "training_start": months[0].date().isoformat(),
        "training_end": months[-1].date().isoformat(),
        "training_months": len(months),
        "log_calls_per_publication_day": log_rates.tolist(),
        "parameters": result.params.to_dict(),
    }


def forecast_distribution(model, calendar, log_rates=None):
    if model["model"] != MODEL_NAME:
        raise ValueError("this is not a compatible CPV 33 state-space model")
    if log_rates is None:
        months = pd.date_range(model["training_start"], model["training_end"], freq="MS")
        log_rates = pd.Series(model["log_calls_per_publication_day"], index=months, dtype=float)
    eforms_start = pd.Timestamp(model["eforms_start"])
    structural = state_space(log_rates, eforms_start)
    result = structural.filter([model["parameters"][name] for name in structural.param_names])
    next_month = log_rates.index[-1] + pd.offsets.MonthBegin()
    publication_days = calendar.get(next_month)
    if publication_days is None:
        raise ValueError(f"the TED publication calendar is missing {next_month:%Y-%m}")
    upcoming = pd.DatetimeIndex([next_month], freq="MS")
    prediction = result.get_forecast(steps=1, exog=eforms_indicator(upcoming, eforms_start))
    log_mean = float(prediction.predicted_mean.iloc[0])
    log_variance = float(prediction.var_pred_mean.iloc[0])
    if not np.isfinite([log_mean, log_variance]).all() or log_variance <= 0:
        raise ValueError("the state-space forecast returned invalid parameters")
    distribution = lognorm(s=np.sqrt(log_variance), scale=publication_days * np.exp(log_mean))
    return next_month, publication_days, distribution


def forecast(model, calendar):
    next_month, publication_days, distribution = forecast_distribution(model, calendar)
    p10, median, p90 = distribution.ppf([0.1, 0.5, 0.9])
    return {
        "target_month": next_month.strftime("%Y-%m"),
        "publication_days": int(publication_days),
        "expected_new_calls": float(distribution.mean()),
        "median_new_calls": float(median),
        "new_calls_p10": float(p10),
        "new_calls_p90": float(p90),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch-calendar", help="Fetch the official publication dates.")
    download.add_argument("--start-year", type=int, required=True)
    download.add_argument("--end-year", type=int, required=True)
    download.add_argument("--output", type=Path, required=True)

    train = commands.add_parser("fit", help="Fit on the provided training Parquet.")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--calendar", type=Path, required=True)
    train.add_argument("--model-output", type=Path, required=True)

    predict = commands.add_parser("forecast", help="Forecast the month after training from the saved model.")
    predict.add_argument("--model", type=Path, required=True)
    predict.add_argument("--calendar", type=Path, required=True)
    args = parser.parse_args()

    try:
        if args.command == "fetch-calendar":
            fetch_calendar(args.start_year, args.end_year, args.output)
            return
        calendar = monthly_publication_days(args.calendar)
        if args.command == "forecast":
            model = json.loads(args.model.read_text())
            print(json.dumps(forecast(model, calendar), indent=2, allow_nan=False))
            return
        with duckdb.connect() as db:
            training = db.read_parquet(str(args.train)).df()
        model = fit(training, calendar)
        args.model_output.parent.mkdir(parents=True, exist_ok=True)
        args.model_output.write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
        print(f"Fitted on {model['training_months']} months through {model['training_end'][:7]}.")
        print(args.model_output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
