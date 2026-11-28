#!/usr/bin/env python3
"""Fit the next-month seasonal negative binomial model on training rows only."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np
from scipy.stats import nbinom
from statsmodels.discrete.discrete_model import NegativeBinomial

from build_ted_demand_features import COUNT_FEATURES, EXPOSURE, FEATURES, TARGET


def transform(data, order=FEATURES, log_features=COUNT_FEATURES):
    features = data[list(order)].astype(float).copy()
    features[list(log_features)] = np.log1p(features[list(log_features)])
    return features


def fit(data, feature_order=FEATURES):
    y = data[TARGET].to_numpy()
    exposure = data[EXPOSURE].to_numpy()
    log_features = [name for name in COUNT_FEATURES if name in feature_order]
    x = transform(data, feature_order, log_features)
    if (len(data) <= len(feature_order) + 2 or not np.isfinite(x).all().all()
            or not np.isfinite(y).all() or (y < 0).any() or (y != np.floor(y)).any()
            or not np.isfinite(exposure).all() or (exposure <= 0).any()):
        raise ValueError("training requires sufficient rows, finite features, positive exposure and integer counts")
    means = x.mean()
    scales = x.std(ddof=0)
    if (scales <= 0).any():
        raise ValueError("training features must vary across months")
    design = (x - means) / scales
    design.insert(0, "intercept", 1.0)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("training features must have full rank")
    model = NegativeBinomial(y, design, exposure=exposure, loglike_method="nb2", missing="raise")
    result = model.fit(method="bfgs", maxiter=1000, gtol=1e-5, disp=False)
    if not result.mle_retvals["converged"] or not np.isfinite(result.params).all() or result.params["alpha"] <= 0:
        raise ValueError("negative binomial model did not converge to finite parameters with positive dispersion")
    return {
        "model": "negative_binomial_nb2",
        "cpv_prefix": "33",
        "target": TARGET,
        "horizon_months": 1,
        "exposure_column": EXPOSURE,
        "feature_order": list(feature_order),
        "log1p_features": log_features,
        "means": means.to_dict(),
        "scales": scales.to_dict(),
        "coefficients": result.params.drop("alpha").to_dict(),
        "alpha": float(result.params["alpha"]),
        "training_months": len(data),
        "first_training_month": data["target_month"].min().strftime("%Y-%m"),
        "last_training_month": data["target_month"].max().strftime("%Y-%m"),
        "training_log_likelihood": float(result.llf),
    }


def predict_distribution(data, model):
    features = transform(data, model["feature_order"], model["log1p_features"])
    for column in features:
        features[column] = (features[column] - model["means"][column]) / model["scales"][column]
    weights = [model["coefficients"][name] for name in features]
    rates = np.exp(model["coefficients"]["intercept"] + features.to_numpy() @ weights)
    means = data[model["exposure_column"]].to_numpy() * rates
    size = 1 / model["alpha"]
    return nbinom(size, size / (size + means))


def write_forecasts(data, model, output, spike_threshold):
    distribution = predict_distribution(data, model)
    predictions = data[["target_month", "forecast_date"]].copy()
    predictions["expected_new_calls"] = distribution.mean()
    predictions["new_calls_p10"] = distribution.ppf(0.10)
    predictions["new_calls_p90"] = distribution.ppf(0.90)
    if not np.isfinite(predictions["expected_new_calls"]).all():
        raise ValueError("prediction features must produce finite counts")
    if spike_threshold is not None:
        predictions["spike_threshold"] = spike_threshold
        predictions["probability_above_threshold"] = distribution.sf(spike_threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as db:
        db.from_df(predictions).write_parquet(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--train", type=Path)
    inputs.add_argument("--predict", type=Path, help="Forecast from a supplied feature Parquet.")
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--model-input", type=Path)
    parser.add_argument("--predictions-output", type=Path)
    parser.add_argument("--spike-threshold", type=int, help="Also report the probability of exceeding this count.")
    args = parser.parse_args()
    if args.train:
        if not args.model_output or args.model_input or args.predictions_output or args.spike_threshold is not None:
            parser.error("training requires --model-output")
    elif not args.model_input or not args.predictions_output or args.model_output:
        parser.error("prediction requires --model-input and --predictions-output")
    if args.spike_threshold is not None and args.spike_threshold < 0:
        parser.error("--spike-threshold must be nonnegative")
    with duckdb.connect() as db:
        data = db.read_parquet(str(args.train or args.predict)).df()
    try:
        if args.predict:
            model = json.loads(args.model_input.read_text())
            write_forecasts(data, model, args.predictions_output, args.spike_threshold)
            return
        if data["target_month"].duplicated().any():
            raise ValueError("training data has duplicate target months")
        model = fit(data)
        prediction = predict_distribution(data.tail(1), model)
        if not np.isfinite(prediction.mean()).all():
            raise ValueError("exported parameters did not produce a finite predicted count")
    except ValueError as exc:
        parser.error(str(exc))
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.model_output.parent, delete=False) as stream:
        json.dump(model, stream, indent=2, allow_nan=False)
        stream.write("\n")
        staged = Path(stream.name)
    staged.replace(args.model_output)
    print(f"Trained NB2 on {model['training_months']} months. Dispersion alpha = {model['alpha']:.6f}.")
    print(args.model_output)


if __name__ == "__main__":
    main()
