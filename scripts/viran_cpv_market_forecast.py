#!/usr/bin/env python3
"""Forecast total new procedures and their buyer distribution for a CPV category."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import poisson
from xgboost import XGBRegressor

from backtest_viran_buyer_month import probability_metrics
from viran_buyer_month_forecast import (
    HF_DATA, OUTPUT, ROOT, fit_pcas, load_notices, month_arg, parquet_path,
    project_text, score, text_vectors,
)

MARKET_OUTPUT = OUTPUT / "cpv-market"
UNKNOWN = ("", "")
EXPERTS = ("category_recent", "category_previous", "division", "all_categories",
           "category_advance_notices", "uniform")


def prefixes(codes):
    return {code[:length] for code in codes for length in range(2, len(code) + 1)}


class Market:
    def __init__(self, notices):
        self.start = notices[0].day.to_period("M").ordinal
        self.end = notices[-1].day.to_period("M").ordinal
        self.first_code = {}
        self.first_buyer = {}
        self.names = {}
        self.calls = defaultdict(Counter)
        self.advance = defaultdict(Counter)
        self.unknown = Counter()
        self.records = defaultdict(list)
        first_competitions = set()
        for notice in notices:
            month = notice.day.to_period("M").ordinal
            buyer = notice.buyer
            if buyer != UNKNOWN:
                self.first_buyer.setdefault(buyer, month)
                if notice.buyer_name:
                    self.names[buyer] = notice.buyer_name
            tags = prefixes(notice.cpvs)
            for category in tags:
                self.first_code.setdefault(category, month)
                self.records[category, month].append(notice)
            if notice.kind == "prior_info":
                for category in tags:
                    self.advance[category, month][buyer] += 1
            if notice.kind == "competition" and notice.tender not in first_competitions:
                first_competitions.add(notice.tender)
                is_unknown = self.first_buyer.get(buyer, month) >= month
                for category in tags | {""}:
                    self.calls[category, month][buyer] += 1
                    if is_unknown:
                        self.unknown[category, month] += 1
        self.roster_size = Counter(self.first_buyer.values())

    def count(self, category, month):
        return self.calls.get((category, month), Counter()).total()

    @lru_cache(maxsize=2048)
    def activity(self, category, month, start_lag, end_lag, advance=False):
        result = Counter()
        history = self.advance if advance else self.calls
        for lag in range(start_lag, end_lag + 1):
            result.update(history.get((category, month - lag), {}))
        result.pop(UNKNOWN, None)
        return result

    @lru_cache(maxsize=512)
    def known_count(self, month):
        return sum(count for first, count in self.roster_size.items() if first < month)

    def unknown_share(self, category, month):
        offsets = range(1, 7)
        market_total = sum(self.count("", month - lag) for lag in offsets)
        market_unknown = sum(self.unknown["", month - lag] for lag in offsets)
        market_rate = (market_unknown + 1) / (market_total + 2)
        count = sum(self.count(category, month - lag) for lag in offsets)
        unknown = sum(self.unknown[category, month - lag] for lag in offsets)
        return (unknown + 10 * market_rate) / (count + 10)

    def experts(self, category, month, buyers):
        histories = (
            self.activity(category, month, 1, 3),
            self.activity(category, month, 4, 24),
            self.activity(category[:2], month, 1, 12),
            self.activity("", month, 1, 3),
            self.activity(category, month, 1, 3, advance=True),
        )
        background = histories[3]
        uniform = 1 / max(self.known_count(month), 1)
        result = np.full((len(buyers), len(EXPERTS)), uniform)
        for i, history in enumerate(histories):
            distribution = history or background
            if distribution:
                denominator = distribution.total()
                result[:, i] = [distribution[buyer] / denominator for buyer in buyers]
        return result


def monthly_panel(market, end, only_category=None):
    categories = np.array(sorted(market.first_code))
    months = np.arange(market.start, end + 1)
    counts = np.zeros((len(categories), len(months)), dtype=np.float32)
    advance = np.zeros_like(counts)
    market_counts = np.array([market.count("", month) for month in months], dtype=np.float32)
    index = {category: i for i, category in enumerate(categories)}
    for (category, month), buyers in market.calls.items():
        if category and month <= end:
            counts[index[category], month - market.start] = buyers.total()
    for (category, month), buyers in market.advance.items():
        if month <= end:
            advance[index[category], month - market.start] = buyers.total()
    known = months[None, :] > np.array([market.first_code[code] for code in categories])[:, None]
    if only_category is not None:
        known &= (categories == only_category)[:, None] & (months == end)[None, :]
    category_idx, month_idx = np.nonzero(known)

    def lagged(values, lags):
        sums = np.cumsum(np.pad(values, ((0, 0), (1, 0))), axis=1, dtype=np.float32)
        window = sums[:, :len(months)] - sums[:, np.maximum(np.arange(len(months)) - lags, 0)]
        return window[category_idx, month_idx]

    selected_categories = categories[category_idx]
    divisions = np.array([index[category[:2]] for category in selected_categories])
    global_counts = np.broadcast_to(market_counts, counts.shape)
    columns = [
        np.array([len(category) for category in selected_categories]),
        np.array([int(category[:2]) for category in selected_categories]) / 100,
        np.sin(2 * np.pi * (months[month_idx] % 12) / 12),
        np.cos(2 * np.pi * (months[month_idx] % 12) / 12),
    ]
    for values, windows in ((counts, (1, 3, 6, 12)), (advance, (1, 3, 12)), (global_counts, (1, 3, 12))):
        columns.extend(np.log1p(lagged(values, window)) for window in windows)
    for lag in (1, 2, 3, 12):
        columns.append(np.log1p(np.where(month_idx >= lag, counts[category_idx, np.maximum(month_idx-lag, 0)], 0)))
    columns.append(np.log1p(counts[divisions, np.maximum(month_idx - 1, 0)]))
    return selected_categories, months[month_idx], np.column_stack(columns).astype(np.float32), counts[category_idx, month_idx]


def training_refs(market, end):
    return {notice.ref for (category, month), group in market.records.items()
            if month < end for notice in group}


def text_features(market, categories, months, vectors, pcas):
    if not pcas:
        return None
    projected = project_text(vectors, pcas)
    blocks = []
    for name, pca in pcas.items():
        by_ref = projected[name]
        for advance_only in (False, True):
            block = np.full((len(categories), pca.n_components_), np.nan, dtype=np.float32)
            for i, (category, month) in enumerate(zip(categories, months, strict=True)):
                related = [by_ref[n.ref] for lag in range(1, 4)
                           for n in market.records.get((category, month - lag), ())
                           if n.ref in by_ref and (not advance_only or n.kind == "prior_info")]
                if related:
                    block[i] = np.mean(related, axis=0)
            blocks.append(block)
    return np.column_stack(blocks)


def design(market, categories, months, tabular, vectors, pcas):
    added = text_features(market, categories, months, vectors, pcas)
    return tabular if added is None else np.column_stack((tabular, added))


def fit_total(matrix, targets):
    model = XGBRegressor(objective="count:poisson", n_estimators=120, max_depth=5,
                         learning_rate=0.07, min_child_weight=8, reg_lambda=5,
                         random_state=42, n_jobs=6, tree_method="hist")
    return model.fit(matrix, targets)


def fit_buyer_weights(market, through):
    observed, weights = [], []
    for (category, month), counts in market.calls.items():
        if not category or month > through or market.first_code[category] >= month:
            continue
        buyers = [buyer for buyer in counts if market.first_buyer.get(buyer, month) < month]
        if buyers:
            observed.append(market.experts(category, month, buyers))
            weights.extend(counts[buyer] for buyer in buyers)
    if not observed:
        return np.full(len(EXPERTS), 1 / len(EXPERTS))
    matrix = np.vstack(observed)
    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()

    def objective(logits):
        mixture = softmax(logits)
        log_loss = -np.dot(weights, np.log(matrix @ mixture))
        return log_loss + 0.0005 * np.dot(logits, logits)

    result = minimize(objective, np.zeros(len(EXPERTS)), method="L-BFGS-B")
    if not result.success:
        raise ValueError(f"Buyer allocation fit failed: {result.message}")
    return softmax(result.x)


def validation(market, categories, months, targets, rates, first, end, weights):
    baseline_rates = [sum(market.count(category, month - lag) for lag in range(1, 4)) / 3
                      for category, month in zip(categories, months, strict=True)]
    # Codes first observed in their outcome month were outside the forecast catalogue.
    cold = [(category, month, buyers.total()) for (category, month), buyers in market.calls.items()
            if category and first <= month <= end and market.first_code[category] == month]
    if cold:
        cold_category, cold_month, cold_count = zip(*cold, strict=True)
        categories = np.r_[categories, cold_category]
        months = np.r_[months, cold_month]
        targets = np.r_[targets, cold_count]
        rates = np.r_[rates, np.zeros(len(cold))]
        baseline_rates.extend([0] * len(cold))
    summary = {**score(targets, rates), **probability_metrics(targets, rates)}
    summary["three_month_average_baseline"] = {
        **score(targets, baseline_rates), **probability_metrics(targets, baseline_rates),
    }
    detail = pd.DataFrame({"cpv": categories, "month": [str(pd.Period(ordinal=int(x), freq="M")) for x in months],
                           "actual": targets.astype(int), "expected": rates,
                           "brier_any_call": (-np.expm1(-rates) - (targets > 0)) ** 2})
    known_loss, market_loss, count = 0.0, 0.0, 0
    for (category, month), buyers in market.calls.items():
        # Evaluate allocation at division level, where each batch has meaningful support.
        if len(category) != 2 or not first <= month <= end:
            continue
        known = [buyer for buyer in buyers if market.first_buyer.get(buyer, month) < month]
        unknown = market.unknown[category, month]
        share = market.unknown_share(category, month)
        experts = market.experts(category, month, known)
        freq = np.array([buyers[buyer] for buyer in known], dtype=np.float64)
        known_loss -= np.dot(freq, np.log((1 - share) * (experts @ weights))) + unknown * np.log(share)
        baseline = (experts[:, 3] * 0.99 + experts[:, 5] * 0.01) * (1 - share)
        market_loss -= np.dot(freq, np.log(baseline)) + unknown * np.log(share)
        count += buyers.total()
    if count:
        summary["buyer_log_loss_divisions"] = known_loss / count
        summary["buyer_log_loss_market_baseline_divisions"] = market_loss / count
    summary["category_months"] = len(targets)
    summary["tested_division_procedure_assignments"] = count
    return summary, detail


def train(args, path):
    notices = load_notices(path, "", "9999-12-31", include_unidentified=True)
    if not notices:
        raise ValueError("The dataset contains no dated notices.")
    market = Market(notices)
    end = market.end - 1
    first = end - args.holdout_months + 1
    if args.holdout_months < 1 or first <= market.start:
        raise ValueError("Choose a holdout size that leaves earlier months for training.")
    categories, months, matrix, targets = monthly_panel(market, end)
    before = months < first
    vectors = {}
    if args.with_embeddings:
        vectors, _ = text_vectors(
            [notice for notice in notices if notice.day.to_period("M").ordinal < end],
            parquet_path(args.documents), args.cache,
        )
    pcas = fit_pcas(vectors, training_refs(market, first - 1), args.components)
    if args.with_embeddings and not pcas:
        raise ValueError("The training period has too little distinct text for PCA.")
    features = design(market, categories, months, matrix, vectors, pcas)
    model = fit_total(features[before], targets[before])
    weights = fit_buyer_weights(market, first - 1)
    rates = model.predict(features[~before]).astype(np.float64)
    report, detail = validation(market, categories[~before], months[~before], targets[~before], rates,
                                first, end, weights)
    del features
    pcas = fit_pcas(vectors, training_refs(market, end), args.components)
    model = fit_total(design(market, categories, months, matrix, vectors, pcas), targets)
    weights = fit_buyer_weights(market, end)
    output = args.output_dir / ("embeddings" if args.with_embeddings else "tabular")
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "buyer_weights": weights, "through": end, "pca": pcas}, output / "model.joblib", compress=3)
    detail.to_csv(output / "holdout-by-category.csv", index=False)
    summary = {"source": str(path), "notices": len(notices), "categories": len(market.first_code),
               "training_start": str(pd.Period(ordinal=market.start, freq="M")),
               "holdout": [str(pd.Period(ordinal=month, freq="M")) for month in (first, end)],
               "buyer_mixture": dict(zip(EXPERTS, weights)),
               "uses_text_embeddings": bool(pcas), **report}
    text = json.dumps(summary, indent=2)
    (output / "holdout-summary.json").write_text(text + "\n")
    print(text)


def predict(args, path):
    category = args.cpv
    if re.fullmatch(r"\d{8}-\d", category):
        category = category[:8]
    if not re.fullmatch(r"\d{2,8}", category):
        raise ValueError("Use a 2–8 digit CPV prefix.")
    month = args.month.ordinal
    fitted = joblib.load(args.model)
    if month <= fitted["through"]:
        raise ValueError("Choose a forecast month after the model training cutoff.")
    notices = load_notices(path, "", args.month.start_time.date(), include_unidentified=True)
    if not notices:
        raise ValueError("The dataset contains no dated notices before the forecast.")
    market = Market(notices)
    if category not in market.first_code:
        raise ValueError(f"CPV {category} has no notices before {args.month}.")
    categories, months, matrix, _ = monthly_panel(market, month, only_category=category)
    pcas = fitted["pca"]
    vectors = {}
    if pcas:
        relevant = [notice for lag in range(1, 4) for notice in market.records.get((category, month-lag), ())]
        if relevant:
            vectors, _ = text_vectors(relevant, parquet_path(args.documents), args.cache)
    expected = float(fitted["model"].predict(design(market, categories, months, matrix, vectors, pcas))[0])
    buyers = sorted(market.first_buyer)
    unknown_share = market.unknown_share(category, month) if buyers else 1.0
    shares = (market.experts(category, month, buyers) @ fitted["buyer_weights"]) * (1 - unknown_share)
    records = [(country, buyer, market.names.get((country, buyer), ""), float(share))
               for (country, buyer), share in zip(buyers, shares, strict=True)]
    records.append(("", "", "New or unidentified buyer", float(unknown_share)))
    output = pd.DataFrame(records, columns=["country", "buyer_id", "buyer_name", "share_of_next_calls"])
    output["expected_new_calls"] = expected * output["share_of_next_calls"]
    output["probability_at_least_one"] = -np.expm1(-output["expected_new_calls"])
    output = output.sort_values("expected_new_calls", ascending=False, kind="stable")
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"cpv-{category}-{args.month}"
    output.to_csv(directory / f"{stem}-buyers.csv", index=False)
    summary = {
        "category": category, "month": str(args.month),
        "trained_through": str(pd.Period(ordinal=fitted["through"], freq="M")),
        "last_available_notice_date": str(notices[-1].day.date()),
        "expected_total_new_calls": expected, "poisson_80_percent_interval": poisson.ppf([0.1, 0.9], expected).astype(int).tolist(),
        "new_or_unidentified_buyer_share": unknown_share,
        "named_buyer_ids": len(buyers), "top_named_buyers": output[output.buyer_id != ""].head(5).to_dict("records"),
    }
    text = json.dumps(summary, indent=2)
    (directory / f"{stem}-summary.json").write_text(text + "\n")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--notices", type=Path)
    common.add_argument("--documents", type=Path, default=HF_DATA / "documents.parquet")
    common.add_argument("--cache", type=Path, default=OUTPUT / "embedding-cache.sqlite")
    common.add_argument("--output-dir", type=Path, default=MARKET_OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train", parents=[common])
    training.add_argument("--holdout-months", type=int, default=2)
    training.add_argument("--with-embeddings", action="store_true")
    training.add_argument("--components", type=int, default=8)
    inference = sub.add_parser("predict", parents=[common])
    inference.add_argument("--cpv", required=True)
    inference.add_argument("--month", type=month_arg, default=pd.Timestamp.today().to_period("M") + 1)
    inference.add_argument("--model", type=Path, default=MARKET_OUTPUT / "tabular/model.joblib")
    args = parser.parse_args()
    try:
        path = parquet_path(args.notices) if args.notices else parquet_path(
            HF_DATA / "notices.parquet", ROOT / "training-data/raw/notices.parquet"
        )
        if args.command == "train":
            if args.components < 1:
                raise ValueError("PCA components must be positive.")
            train(args, path)
        else:
            predict(args, path)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
