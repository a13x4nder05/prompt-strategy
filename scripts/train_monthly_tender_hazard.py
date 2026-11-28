#!/usr/bin/env python3
"""Fit monthly tender hazards and evaluate a one-year first-call distribution."""

import argparse
from datetime import date
import json
from pathlib import Path

import duckdb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


FEATURES = (
    "calls_preceding_335d", "calls_last_30d", "days_since_last_call",
    "prior_notice_last_90d", "days_until_expiry",
)
FEATURE_SQL = ", ".join(FEATURES)
MONTHS = 12
PENALTIES = (0.0001, 0.001, 0.01)
MODEL_FEATURES = {"history_only": 1, "five_features": len(FEATURES)}


def label_panel(db, panel):
    db.read_parquet(str(panel)).create_view("panel")
    db.execute(f"""
        CREATE TEMP TABLE labeled AS
        WITH endpoints AS (
            SELECT *, (forecast_date + INTERVAL 12 MONTHS)::DATE AS anniversary,
                   date_diff('month', forecast_date, coverage_end_date)::INTEGER AS coverage_month,
                   date_diff('month', forecast_date, next_call_date)::INTEGER AS call_month
            FROM panel
        ),
        months AS (
            SELECT *,
                least(12, coverage_month - (
                    (forecast_date + to_months(coverage_month))::DATE > coverage_end_date
                )::INTEGER) AS observed_months,
                call_month + ((forecast_date + to_months(call_month))::DATE < next_call_date)::INTEGER
                    AS event_month
            FROM endpoints
        )
        SELECT buyer_key, forecast_date, cpv_group, {FEATURE_SQL}, anniversary,
               coverage_end_date, next_call_date, next_call_notice_ref, observed_months,
               CASE WHEN next_call_date <= coverage_end_date AND event_month BETWEEN 1 AND observed_months
                    THEN event_month ELSE 0 END AS outcome
        FROM months
    """)


def training_data(db, cutoff):
    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW at_risk_anchors AS
        SELECT * FROM labeled
        WHERE anniversary <= DATE '{cutoff.isoformat()}' AND observed_months > 0
    """)
    summaries = ", ".join(f"median({feature})" for feature in FEATURES)
    medians = np.array([
        0.0 if value is None else value
        for value in db.execute(f"SELECT {summaries} FROM at_risk_anchors").fetchone()
    ], dtype=float)
    imputed = [f"coalesce({name}, {median!r})" for name, median in zip(FEATURES, medians.tolist())]
    moments = ", ".join(f"avg({value}), stddev_pop({value})" for value in imputed)
    stats = db.execute(f"SELECT count(*), {moments} FROM at_risk_anchors").fetchone()
    if not stats[0]:
        raise ValueError(f"no eligible training forecasts before {cutoff}")
    means = np.array(stats[1::2], dtype=float)
    scales = np.array([value or 1.0 for value in stats[2::2]], dtype=float)

    # Collapse identical likelihood contributions before expanding over months.
    # Weights preserve the loss of fitting every original daily person-month.
    data = db.execute(f"""
        WITH compressed AS (
            SELECT {FEATURE_SQL}, outcome,
                   CASE WHEN outcome > 0 THEN outcome ELSE observed_months END AS risk_end,
                   count(*) AS weight
            FROM at_risk_anchors
            GROUP BY ALL
        )
        SELECT {FEATURE_SQL}, month, sum(weight)::BIGINT AS exposure,
               sum(CASE WHEN outcome = month THEN weight ELSE 0 END)::BIGINT AS events
        FROM compressed JOIN range(1, 13) AS intervals(month) ON month <= risk_end
        GROUP BY ALL
    """).fetchnumpy()
    transform = dict(zip(("median", "mean", "scale"), (medians, means, scales)))
    x = transform_features(data, transform)
    month = data["month"] - 1
    at_risk = data["exposure"].astype(float)
    events = data["events"].astype(float)
    month_exposure = np.bincount(month, weights=at_risk, minlength=MONTHS)
    month_events = np.bincount(month, weights=events, minlength=MONTHS)
    if np.any(month_exposure == 0) or not events.sum():
        raise ValueError(f"training before {cutoff} needs calls and follow-up in all 12 months")
    return (x, month, at_risk, events), transform, month_events / month_exposure, stats[0]


def transform_features(data, transform):
    x = np.column_stack([
        np.ma.asarray(data[name], dtype=float).filled(np.nan) for name in FEATURES
    ])
    x = np.where(np.isnan(x), transform["median"], x)
    return (x - transform["mean"]) / transform["scale"]


def fit_hazards(x, month, exposure, events, baseline, penalty):
    total = exposure.sum()

    def likelihood(parameters):
        offsets, weights = parameters[:MONTHS], parameters[MONTHS:]
        logits = offsets[month] + np.einsum("ij,j->i", x, weights)
        error = (exposure * expit(logits) - events) / total
        loss = np.sum(exposure * np.logaddexp(0, logits) - events * logits) / total
        grad = np.concatenate((
            np.bincount(month, weights=error, minlength=MONTHS),
            np.einsum("i,ij->j", error, x) + penalty * weights,
        ))
        return loss + 0.5 * penalty * (weights @ weights), grad

    # Bounds on intercepts also give finite estimates for months with no events.
    rate = np.clip(baseline, 1e-8, 1 - 1e-8)
    initial = np.r_[np.log(rate / (1 - rate)), np.zeros(x.shape[1])]
    result = minimize(likelihood, initial, method="L-BFGS-B", jac=True,
                      bounds=[(-25, 25)] * MONTHS + [(None, None)] * x.shape[1],
                      options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-8})
    if not result.success:
        raise ValueError(f"hazard fit failed: {result.message}")
    return result.x


def probabilities(hazards):
    after_month = np.cumprod(1 - hazards, axis=-1)
    at_start = np.concatenate((np.ones_like(after_month[..., :1]), after_month[..., :-1]), axis=-1)
    return np.concatenate((at_start * hazards, after_month[..., -1:]), axis=-1)


def score(p, data):
    truth_index = (data["outcome"] - 1) % (MONTHS + 1)
    truth_probability = p[np.arange(len(truth_index)), truth_index]
    w = data["weight"].astype(float)
    return {
        "multiclass_brier": float(np.average(np.sum(p * p, axis=1) + 1 - 2 * truth_probability, weights=w)),
        "brier_12m": float(np.average((1 - p[:, -1] - (data["outcome"] > 0)) ** 2, weights=w)),
        "log_loss": float(np.average(-np.log(np.maximum(truth_probability, 1e-15)), weights=w)),
    }


def evaluate_groups(db, split):
    data = db.execute(f"""
        SELECT {FEATURE_SQL}, outcome, count(*) AS weight
        FROM {split} GROUP BY ALL
    """).fetchnumpy()
    if not len(data["weight"]):
        raise ValueError(f"no {split} forecasts have 12 months of follow-up")
    return data


def make_forecast_view(db, parameters, transform):
    terms = []
    for index, name in enumerate(FEATURES):
        median, mean, scale = (float(transform[key][index]) for key in ("median", "mean", "scale"))
        coefficient = float(parameters[MONTHS + index])
        terms.append(f"({coefficient!r}) * ((coalesce({name}, {median!r}) - ({mean!r})) / ({scale!r}))")
    linear = " + ".join(terms)
    hazards = ", ".join(
        f"1.0 / (1.0 + exp(-(({offset!r}) + effect))) AS h{i}"
        for i, offset in enumerate(parameters[:MONTHS].tolist(), 1)
    )
    survival = "1.0"
    bins = []
    for i in range(1, MONTHS + 1):
        bins.append(f"{survival} * h{i} AS p_month_{i:02d}")
        survival += f" * (1.0 - h{i})"
    db.execute(f"""
        CREATE TEMP VIEW forecasts AS
        WITH effects AS (SELECT *, {linear} AS effect FROM test),
        hazards AS (SELECT *, {hazards} FROM effects)
        SELECT buyer_key, forecast_date, cpv_group, {', '.join(bins)},
               {survival} AS p_no_call_within_12m, outcome, next_call_date, next_call_notice_ref
        FROM hazards
    """)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--validation-start", type=date.fromisoformat, required=True)
    parser.add_argument("--test-start", type=date.fromisoformat, required=True)
    parser.add_argument("--model-output", type=Path, required=True, help="JSON with parameters and scores.")
    parser.add_argument("--predictions", type=Path, required=True, help="Parquet with held-out distributions.")
    args = parser.parse_args()
    if args.validation_start >= args.test_start:
        parser.error("validation must start before test")
    if args.model_output.resolve() == args.predictions.resolve():
        parser.error("model and predictions must use separate files")
    for path in (args.model_output, args.predictions):
        if path.exists():
            parser.error(f"output already exists: {path}")

    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        label_panel(db, args.panel)
        db.execute(f"""
            CREATE TEMP VIEW validation AS SELECT * FROM labeled
            WHERE forecast_date >= DATE '{args.validation_start.isoformat()}'
              AND anniversary <= DATE '{args.test_start.isoformat()}' AND observed_months = 12
        """)
        db.execute(f"""
            CREATE TEMP VIEW test AS SELECT * FROM labeled
            WHERE forecast_date >= DATE '{args.test_start.isoformat()}' AND observed_months = 12
        """)
        try:
            data, transform, baseline, initial_rows = training_data(db, args.validation_start)
            val = evaluate_groups(db, "validation")
            val_x = transform_features(val, transform)
            validation = {}
            for name, size in MODEL_FEATURES.items():
                trials = {}
                for penalty in PENALTIES:
                    parameters = fit_hazards(data[0][:, :size], *data[1:], baseline, penalty)
                    logits = parameters[:MONTHS] + np.einsum("ij,j->i", val_x[:, :size], parameters[MONTHS:])[:, None]
                    trials[penalty] = score(probabilities(expit(logits)), val)
                chosen = min(trials, key=lambda penalty: trials[penalty]["multiclass_brier"])
                validation[name] = {"penalty": chosen, "trials": trials}
                print(f"{name}: selected L2={chosen} on validation", flush=True)

            data, transform, baseline, refit_rows = training_data(db, args.test_start)
            test = evaluate_groups(db, "test")
            test_x = transform_features(test, transform)
            constant = np.broadcast_to(probabilities(baseline), (len(test["weight"]), MONTHS + 1))
            models = {"constant": {"hazards": baseline.tolist(), "test": score(constant, test)}}
            for name, size in MODEL_FEATURES.items():
                penalty = validation[name]["penalty"]
                parameters = fit_hazards(data[0][:, :size], *data[1:], baseline, penalty)
                logits = parameters[:MONTHS] + np.einsum("ij,j->i", test_x[:, :size], parameters[MONTHS:])[:, None]
                models[name] = {
                    "monthly_intercepts": parameters[:MONTHS].tolist(),
                    "standardized_coefficients": dict(zip(FEATURES[:size], parameters[MONTHS:].tolist())),
                    "test": score(probabilities(expit(logits)), test),
                }
        except ValueError as exc:
            parser.error(str(exc))

        full_model = models["five_features"]
        full_parameters = np.r_[full_model["monthly_intercepts"],
                                list(full_model["standardized_coefficients"].values())]
        make_forecast_view(db, full_parameters, transform)
        dates, first, last, test_buyers, test_tenders, positive = db.execute("""
            SELECT count(DISTINCT forecast_date), min(forecast_date), max(forecast_date),
                   count(DISTINCT buyer_key), count(DISTINCT next_call_notice_ref) FILTER (WHERE outcome > 0),
                   count(*) FILTER (WHERE outcome > 0)
            FROM test
        """).fetchone()
        top10 = db.execute("""
            WITH ranked AS (
                SELECT *, row_number() OVER (
                    PARTITION BY forecast_date ORDER BY p_month_01 DESC, buyer_key
                ) AS rank
                FROM forecasts
            )
            SELECT count(*) FILTER (WHERE outcome = 1), count(*),
                   count(DISTINCT buyer_key) FILTER (WHERE outcome = 1),
                   count(DISTINCT next_call_notice_ref) FILTER (WHERE outcome = 1)
            FROM ranked WHERE rank <= 10
        """).fetchone()
        args.predictions.parent.mkdir(parents=True, exist_ok=True)
        db.execute("COPY (SELECT * FROM forecasts) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)",
                   [str(args.predictions)]).fetchone()

    report = {
        "validation_start": args.validation_start.isoformat(),
        "test_start": args.test_start.isoformat(),
        "test_end": last.isoformat(),
        "initial_training_rows": initial_rows,
        "validation_rows": int(val["weight"].sum()),
        "refit_training_rows": refit_rows,
        "test_rows": int(test["weight"].sum()),
        "test_positive_rows": positive,
        "test_distinct_buyers": test_buyers,
        "test_distinct_tenders": test_tenders,
        "top10_month1": dict(zip(("hits", "slots", "distinct_hit_buyers", "distinct_hit_tenders"), top10))
                        | {"forecast_dates": dates, "mean_hits_per_date": top10[0] / dates},
        "preprocessing": {key: dict(zip(FEATURES, values.tolist())) for key, values in transform.items()},
        "validation": validation,
        "models": models,
    }
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    with args.model_output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(f"Test {first} to {last}: {report['test_rows']:,} rows, {test_buyers:,} buyers, {test_tenders:,} distinct calls.")
    print("Model\tDistribution Brier\t12-month Brier\tLog loss")
    for name, model in models.items():
        metric = model["test"]
        print(f"{name}\t{metric['multiclass_brier']:.6f}\t{metric['brier_12m']:.6f}\t{metric['log_loss']:.6f}")
    print(f"Month-1 top 10: {top10[0] / dates:.2f} hits per forecast date, {top10[3]:,} distinct calls.")


if __name__ == "__main__":
    main()
