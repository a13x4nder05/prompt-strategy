"""Precompute forecasts for each month and embed them in a standalone page."""

import argparse
from itertools import islice
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import lognorm

SITE = Path(__file__).resolve().parent
ROOT = SITE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_ted_demand_state_space import (
    E_FORMS_MONTH, eforms_indicator, fit_structural, monthly_publication_days, observed_log_rates, state_space,
)


def forecasts(counts, calendar, training_start, freeze_at=None):
    training = counts.loc[counts.target_month >= training_start]
    log_rates = observed_log_rates(training, calendar)
    origins = {}
    fixed_parameters = None
    for observed_count in range(24, len(log_rates) + 1):
        history = log_rates.iloc[:observed_count]
        origin = history.index[-1]
        months = pd.date_range(origin + pd.offsets.MonthBegin(), calendar.index[-1], freq="MS")
        if months.empty:
            break
        if not months.isin(calendar.index).all():
            raise ValueError("the publication calendar has a missing forecast month")
        if origin >= E_FORMS_MONTH:
            model = state_space(history, E_FORMS_MONTH)
            exog = eforms_indicator(months, E_FORMS_MONTH)
        else:
            model = state_space(history)
            exog = None

        result = fit_structural(model) if fixed_parameters is None else model.filter(fixed_parameters)
        if origin == freeze_at:
            fixed_parameters = result.params

        forecast = result.get_forecast(steps=len(months), exog=exog)
        means = forecast.predicted_mean.to_numpy()
        standard_deviations = np.sqrt(forecast.var_pred_mean.to_numpy())
        distribution = lognorm(s=standard_deviations, scale=calendar.loc[months].to_numpy() * np.exp(means))
        values = zip(months.strftime("%Y-%m"), distribution.mean(), distribution.ppf(0.1), distribution.ppf(0.9))
        origins[origin.strftime("%Y-%m")] = [[month, round(mean), round(low), round(high)]
                                              for month, mean, low, high in values]
    return origins


def chart_data(counts, calendar, model, fixed_after_training=False):
    cutoff = pd.Timestamp(model["training_end"])
    return {
        "actual": list(zip(counts.target_month.dt.strftime("%Y-%m"), counts.new_calls.astype(int))),
        "forecasts": forecasts(counts, calendar, pd.Timestamp(model["training_start"]),
                               freeze_at=cutoff if fixed_after_training else None),
        "defaultOrigin": cutoff.strftime("%Y-%m"),
    }


def ted_charts(args):
    if args.retain_ted_charts:
        existing = args.retain_ted_charts.read_text()
        match = re.search(r'<script id="forecast-data" type="application/json">(.*?)</script>', existing, re.S)
        if not match:
            raise ValueError("The existing page has no embedded chart data.")
        payload = json.loads(match[1])
        return {key: payload[key] for key in ("historical", "simulations", "monteCarlo")}
    counts = pd.read_csv(args.counts, parse_dates=["month"]).rename(columns={"month": "target_month"})
    counts = counts.sort_values("target_month")
    calendar = monthly_publication_days(args.calendar)
    model = json.loads(args.model.read_text())
    summary = json.loads((args.monte_carlo / "monte-carlo-summary.json").read_text())
    simulated = pd.read_csv(args.monte_carlo / "simulated-counts.csv", parse_dates=["target_month"])
    latest = pd.read_csv(args.monte_carlo / "monte-carlo-backtest.csv")
    examples = []
    for simulation, group in islice(simulated.groupby("simulation"), 6):
        rows = latest[latest.simulation == simulation]
        examples.append({
            **chart_data(group.sort_values("target_month"), calendar, model, fixed_after_training=True),
            "label": f"Simulation {simulation}",
            "mae": round((rows.state_space - rows.actual).abs().mean()),
        })
    return {
        "historical": chart_data(counts, calendar, model),
        "simulations": examples,
        "monteCarlo": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = ROOT / "data/generated/ted-cpv33-demand"
    parser.add_argument("--counts", type=Path, default=data / "monthly-notice-counts.csv")
    parser.add_argument("--calendar", type=Path, default=data / "publication-calendar.csv")
    parser.add_argument("--model", type=Path, default=data / "state-space-model.json")
    parser.add_argument("--monte-carlo", type=Path, default=data / "monte-carlo")
    parser.add_argument("--retain-ted-charts", type=Path, help="Reuse the TED chart data embedded in this HTML file.")
    parser.add_argument("--market", type=Path,
                        default=ROOT / "data/generated/viran-buyer-month/cpv-market/rolling/website-series.json")
    args = parser.parse_args()
    payload = ted_charts(args)
    payload["market"] = {
        **json.loads(args.market.read_text()),
        "backtest": json.loads(args.market.with_name("rolling-summary.json").read_text()),
    }
    output = SITE / "dist/index.html"
    html = (SITE / "page.html").read_text()
    output.parent.mkdir(parents=True, exist_ok=True)
    embedded = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output.write_text(html.replace("/* FORECAST_DATA */", embedded))
    print(f"Built {output} with the TED, Monte Carlo, and CPV market charts.")


if __name__ == "__main__":
    main()
