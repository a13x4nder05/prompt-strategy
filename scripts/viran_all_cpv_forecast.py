#!/usr/bin/env python3
"""Forecast each observed CPV separately using the provided Viran dataset."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.special import gammaln, i0e
from xgboost import XGBRegressor

from viran_buyer_month_forecast import (
    HF_DATA, HISTORY_MONTHS, OUTPUT, ROOT, batches, fit_pcas, month_arg,
    panel_rows, parquet_path, project_text, recent_groups, load_notices, text_vectors,
)

ALL_OUTPUT = OUTPUT / "all-cpv"
KINDS = ("competition", "prior_info", "award", "modification", "cancellation")


class Panel:
    def __init__(self, notices, market_history=None, catalogue=None, prior_competitions=None):
        self.history = defaultdict(list)
        self.labels = defaultdict(Counter)
        self.market_history = market_history if market_history is not None else defaultdict(Counter)
        self.catalogue = dict(catalogue or {})
        self.competition_starts = {}
        prior_competitions = prior_competitions or {}
        for notice in notices:
            month = notice.day.to_period("M")
            self.history[notice.buyer, month].append(notice)
            for code in notice.cpvs:
                self.catalogue.setdefault(code, month)
            key = notice.buyer, notice.tender
            first_ref = prior_competitions.get(key, notice.ref)
            if notice.kind == "competition" and key not in self.competition_starts and first_ref == notice.ref:
                self.competition_starts[key] = notice.ref, month
                self.labels[notice.buyer, month].update(notice.cpvs)
                if market_history is None:
                    self.market_history[month].update(notice.cpvs)
        self.codes = sorted(self.catalogue, key=lambda code: (self.catalogue[code], code))
        self.code_index = {code: index for index, code in enumerate(self.codes)}
        self.divisions = np.array([int(code[:2]) for code in self.codes], dtype=np.int32)
        self.first_month = np.array([self.catalogue[code].ordinal for code in self.codes])
        self.market_cache = {}

    def market_features(self, month, market_through):
        if month not in self.market_cache:
            size = np.searchsorted(self.first_month, (month - 1).ordinal, side="right")
            divisions = self.divisions[:size]
            columns = [divisions / 100, [len(code) == 2 for code in self.codes[:size]]]
            for lag in range(HISTORY_MONTHS):
                counts = self.market_history.get(market_through - lag, {})
                rates = np.array([counts.get(code, 0) for code in self.codes[:size]])
                division_rates = np.bincount(divisions, weights=rates, minlength=100)
                columns.extend([np.log1p(rates), np.log1p(division_rates[divisions]),
                                np.full(size, np.log1p(rates.sum()))])
            self.market_cache[month] = np.asarray(columns, dtype=np.float32).T
        return self.market_cache[month]

    def buyer_features(self, row, market, projected):
        buyer, month = row
        size = len(market)
        local = np.zeros((size, 6), dtype=np.float32)
        divisions = np.zeros((100, 3), dtype=np.float32)
        competition = np.zeros(size, dtype=np.float32)
        calendar_angle = 2 * np.pi * (month.month - 1) / 12
        general = [np.sin(calendar_angle), np.cos(calendar_angle)]
        seen_indices = set()
        groups = recent_groups(self.history, buyer, month)
        for lag, group in enumerate(groups):
            previous_calls = self.labels.get((buyer, month - lag - 1), {})
            for code, count in previous_calls.items():
                index = self.code_index[code]
                local[index, lag * 2] = count
                competition[index] += count
                seen_indices.add(index)
            general.extend(len({n.tender for n in group if n.kind == kind}) for kind in KINDS)
            values = [notice.value_eur for notice in group if notice.value_eur is not None]
            general.extend([len(values), np.log1p(sum(values)), sum(n.is_ted for n in group)])
            for notice in group:
                seen_indices.update(self.code_index[code] for code in notice.cpvs)
                if notice.kind == "prior_info":
                    for code in notice.cpvs:
                        local[self.code_index[code], lag * 2 + 1] += 1
            for tender_type, index in (("competition", 0), ("prior_info", 1)):
                tags = {(n.tender, int(code[:2])) for n in group if n.kind == tender_type for code in n.cpvs}
                for _, division in tags:
                    divisions[division, index] += 1
        for division in {int(code[:2]) for group in groups for n in group for code in n.cpvs}:
            divisions[division, 2] = 1
        numeric = np.column_stack((market, np.broadcast_to(general, (size, len(general))),
                                   local, divisions[self.divisions[:size]])).astype(np.float32)
        if projected:
            recent = [n for group in groups for n in group]
            prior = [n for n in recent if n.kind == "prior_info"]
            pieces = [numeric]
            for by_ref, dimensions in projected.values():
                sums = np.zeros((size, dimensions), dtype=np.float32)
                counts = np.zeros(size, dtype=np.int32)
                for notice in recent:
                    vector = by_ref.get(notice.ref)
                    if vector is not None:
                        for code in notice.cpvs:
                            index = self.code_index[code]
                            sums[index] += vector
                            counts[index] += 1
                means = np.full_like(sums, np.nan)
                np.divide(sums, counts[:, None], out=means, where=counts[:, None] > 0)
                pieces.extend([means, counts[:, None].astype(np.float32)])
                for group in [*groups, prior]:
                    available = [by_ref[n.ref] for n in group if n.ref in by_ref]
                    mean = np.mean(available, axis=0) if available else np.full(dimensions, np.nan)
                    pieces.append(np.broadcast_to(mean, (size, dimensions)))
            numeric = np.column_stack(pieces).astype(np.float32)
        return numeric, competition, seen_indices


def prepare_text(vectors, pcas):
    projected = project_text(vectors, pcas)
    return {name: (items, pcas[name].n_components_) for name, items in projected.items()}


def fit(panel, rows, vectors, components, negatives):
    refs = {notice.ref for buyer, month in rows for group in recent_groups(panel.history, buyer, month)
            for notice in group} if vectors else set()
    pcas = fit_pcas(vectors, refs, components)
    if vectors and not pcas:
        raise ValueError("This fold has too little distinct notice text for PCA.")
    projected = prepare_text(vectors, pcas)
    samples, targets, weights = [], [], []
    rng = np.random.default_rng(42)
    for buyer, month in rows:
        market = panel.market_features(month, month - 1)
        if not len(market):
            continue
        matrix, _, recent = panel.buyer_features((buyer, month), market, projected)
        observed = panel.labels.get((buyer, month), {})
        positive = {panel.code_index[code]: value for code, value in observed.items()
                    if panel.code_index[code] < len(market)}
        keep = np.array(sorted(recent.union(positive)), dtype=np.int32)
        remaining = len(market) - len(keep)
        sampled_count = min(negatives, remaining)
        if sampled_count:
            if len(keep):
                pool = np.setdiff1d(np.arange(len(market)), keep, assume_unique=True)
                sampled = rng.choice(pool, sampled_count, replace=False)
            else:
                sampled = rng.choice(len(market), sampled_count, replace=False)
            selected = np.concatenate((keep, sampled))
            weight = np.concatenate((np.ones(len(keep)), np.full(sampled_count, remaining / sampled_count)))
        else:
            selected, weight = keep, np.ones(len(keep))
        samples.append(matrix[selected])
        targets.extend(positive.get(index, 0) for index in selected)
        weights.append(weight)
    if not any(targets):
        raise ValueError("This training period has no positive outcomes with previously observed CPV codes.")
    weights = np.concatenate(weights)
    model = XGBRegressor(objective="count:poisson", n_estimators=80, max_depth=5,
                         learning_rate=0.1, min_child_weight=1, max_delta_step=0.7,
                         random_state=42, n_jobs=6, tree_method="hist")
    model.fit(np.concatenate(samples), np.asarray(targets), sample_weight=weights / weights.mean())
    return model, pcas


def market_baseline(panel, train_rows, size):
    positive = Counter()
    for row in train_rows:
        positive.update(panel.labels.get(row, {}))
    return np.array([positive[code] / len(train_rows) for code in panel.codes[:size]])


def metric_sums(actual, rates):
    event = -np.expm1(-rates) - (actual > 0)
    probability = np.exp(-rates + actual * np.log(np.maximum(rates, 1e-15)) - gammaln(actual + 1))
    count = (1 - 2 * probability + i0e(2 * rates)).clip(min=0)
    return np.stack([(event ** 2).sum(axis=0), count.sum(axis=0), rates.sum(axis=0)])


def evaluate(panel, model, pcas, vectors, train_rows, test_rows, month):
    market = panel.market_features(month, month - 1)
    size = len(market)
    rates = market_baseline(panel, train_rows, size)
    projected = prepare_text(vectors, pcas)
    scores = {name: np.zeros((3, len(panel.codes))) for name in ("xgboost", "recent_call_rate", "always_zero")}
    opportunities = np.zeros(len(panel.codes), dtype=np.int64)
    opportunities[:size] = len(test_rows)
    actual_total = np.zeros(len(panel.codes), dtype=np.int64)
    positive_rows = np.zeros_like(actual_total)
    for group in batches(test_rows, 24):
        matrices, history, outcomes = [], [], []
        for row in group:
            matrix, competition, _ = panel.buyer_features(row, market, projected)
            matrices.append(matrix)
            history.append(competition)
            outcomes.append(panel.labels.get(row, {}))
        expected = model.predict(np.concatenate(matrices)).reshape(len(group), size).astype(np.float64)
        actual = np.zeros(expected.shape, dtype=np.int32)
        for index, outcome in enumerate(outcomes):
            for code, count in outcome.items():
                position = panel.code_index[code]
                actual_total[position] += count
                positive_rows[position] += 1
                if position < size:
                    actual[index, position] = count
                else:
                    opportunities[position] += 1
                    for model_scores in scores.values():
                        model_scores[:2, position] += [1, 2]
        scores["xgboost"][:, :size] += metric_sums(actual, expected)
        scores["recent_call_rate"][:, :size] += metric_sums(actual, (np.stack(history) / HISTORY_MONTHS + rates) / 2)
        scores["always_zero"][:2, :size] += np.stack([(actual > 0).sum(axis=0), 2 * (actual > 0).sum(axis=0)])
    return scores, opportunities, actual_total, positive_rows, int(positive_rows[size:].sum())


def summarize(scores, opportunities):
    pairs = opportunities.sum()
    return {name: {"brier_any_call": float(values[0].sum() / pairs),
                   "brier_count_distribution": float(values[1].sum() / pairs),
                   "predicted_total": float(values[2].sum())}
            for name, values in scores.items()}


def train(args, path):
    notices = load_notices(path, "", "9999-12-31")
    if not notices:
        raise ValueError("The source contains no dated notices with usable buyer IDs.")
    first_notice = notices[0].day.to_period("M")
    last_notice = notices[-1].day.to_period("M")
    end = args.end_month or last_notice - 1
    if end >= last_notice or not first_notice < args.first_test_month <= end:
        raise ValueError("Choose test months before the snapshot's final, potentially incomplete month.")
    panel = Panel(notices)
    rows = panel_rows(notices, first_notice, end)
    train_rows = [row for row in rows if row[1] < args.first_test_month]
    test_rows = defaultdict(list)
    for row in rows:
        if row[1] >= args.first_test_month:
            test_rows[row[1]].append(row)
    vectors = {}
    if args.with_embeddings:
        text_notices = [notice for notice in notices if notice.day.to_period("M") < end]
        vectors, _ = text_vectors(text_notices, parquet_path(args.documents), args.cache)

    all_scores = defaultdict(lambda: np.zeros((3, len(panel.codes))))
    total_pairs = np.zeros(len(panel.codes), dtype=np.int64)
    total_actual, total_positive = np.zeros_like(total_pairs), np.zeros_like(total_pairs)
    monthly, cold_total = [], 0
    for month in sorted(test_rows):
        model, pcas = fit(panel, train_rows, vectors, args.components, args.negatives)
        evaluated = evaluate(panel, model, pcas, vectors, train_rows, test_rows[month], month)
        scores, pairs, actual, positive, cold = evaluated
        for name, values in scores.items():
            all_scores[name] += values
        total_pairs += pairs
        total_actual += actual
        total_positive += positive
        cold_total += cold
        for name, values in summarize(scores, pairs).items():
            monthly.append(dict(month=str(month), trained_through=str(month - 1), buyers=len(test_rows[month]),
                                buyer_cpv_pairs=int(pairs.sum()), actual_calls=int(actual.sum()),
                                unseen_code_positive_rows=cold, model=name, **values))
        train_rows.extend(test_rows[month])
        print(f"{month}: {pairs.sum():,} buyer-CPV pairs scored", flush=True)

    model, pcas = fit(panel, train_rows, vectors, args.components, args.negatives)
    final_catalogue = {code: month for code, month in panel.catalogue.items() if month <= end}
    output = args.output_dir / ("embeddings" if args.with_embeddings else "tabular")
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model, "pca": pcas, "trained_through": end, "catalogue": final_catalogue,
        "market_history": {month: counts for month, counts in panel.market_history.items() if month <= end},
        "competition_refs": {key: ref for key, (ref, month) in panel.competition_starts.items() if month <= end},
        "buyers": {notice.buyer for notice in notices if notice.day.to_period("M") <= end},
    }, output / "model.joblib", compress=3)
    pd.DataFrame(monthly).to_csv(output / "brier-by-month.csv", index=False)
    per_code = []
    for index, pairs in enumerate(total_pairs):
        if pairs:
            result = summarize({name: values[:, index:index + 1] for name, values in all_scores.items()},
                               total_pairs[index:index + 1])
            for name, values in result.items():
                per_code.append(dict(cpv=panel.codes[index], buyer_months=pairs, actual_calls=total_actual[index],
                                     positive_buyer_months=total_positive[index], model=name, **values))
    pd.DataFrame(per_code).to_csv(output / "brier-by-cpv.csv", index=False)
    summary = {
        "source": str(path),
        "usable_dated_notices": len(notices),
        "first_notice_month": str(first_notice),
        "last_notice_month": str(last_notice),
        "first_test_month": str(min(test_rows)),
        "last_test_month": str(max(test_rows)),
        "final_model_trained_through": str(end),
        "final_training_buyer_months": len(train_rows),
        "forecast_cpv_codes_at_training_end": len(final_catalogue),
        "distinct_cpv_codes_with_scored_rows": int(np.count_nonzero(total_pairs)),
        "test_buyer_cpv_months": int(total_pairs.sum()),
        "positive_buyer_cpv_months": int(total_positive.sum()),
        "positive_rows_for_previously_unseen_codes": cold_total,
        "observed_procedure_cpv_assignments": int(total_actual.sum()),
        "brier_event": "At least one new competition procedure for this buyer and exact CPV",
        "brier_count_definition": "Unnormalized multiclass Brier over Poisson counts",
        "models": summarize(all_scores, total_pairs),
    }
    serialized = json.dumps(summary, indent=2)
    (output / "backtest-summary.json").write_text(serialized + "\n")
    print(serialized)


def predict(args, path):
    saved = joblib.load(args.model)
    month = args.month
    if month <= saved["trained_through"]:
        raise ValueError("The forecast month must follow the model training period.")
    notices = load_notices(path, "", month.start_time.date())
    all_buyers = saved["buyers"] | {notice.buyer for notice in notices}
    buyer_keys = {buyer for buyer in all_buyers if buyer[1] == args.buyer_id
                  and (not args.country or buyer[0] == args.country.upper())}
    if len(buyer_keys) != 1:
        raise ValueError("Use a buyer ID present in the provided history. Specify its country if ambiguous.")
    buyer, = buyer_keys
    catalogue = saved["catalogue"].copy()
    for notice in notices:
        for code in notice.cpvs:
            catalogue.setdefault(code, notice.day.to_period("M"))
    panel = Panel([notice for notice in notices if notice.buyer == buyer],
                  saved["market_history"], catalogue, saved["competition_refs"])
    projections = saved["pca"]
    history = [notice for group in recent_groups(panel.history, buyer, month) for notice in group]
    vectors = {}
    if projections and history:
        vectors, _ = text_vectors(history, parquet_path(args.documents), args.cache)
    market = panel.market_features(month, saved["trained_through"])
    matrix, _, _ = panel.buyer_features((buyer, month), market, prepare_text(vectors, projections))
    rates = saved["model"].predict(matrix)
    output = pd.DataFrame({"buyer_id": buyer[1], "country": buyer[0], "forecast_month": str(month),
                           "cpv": panel.codes[:len(market)], "expected_new_calls": rates,
                           "probability_at_least_one": -np.expm1(-rates)})
    output.sort_values(["expected_new_calls", "cpv"], ascending=[False, True]).to_csv(args.output or sys.stdout, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--notices", type=Path)
    common.add_argument("--documents", type=Path, default=HF_DATA / "documents.parquet")
    common.add_argument("--cache", type=Path, default=OUTPUT / "embedding-cache.sqlite")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", parents=[common])
    training.add_argument("--first-test-month", type=month_arg, default="2026-06")
    training.add_argument("--end-month", type=month_arg)
    training.add_argument("--with-embeddings", action="store_true")
    training.add_argument("--components", type=int, default=16)
    training.add_argument("--negatives", type=int, default=12)
    training.add_argument("--output-dir", type=Path, default=ALL_OUTPUT)
    inference = commands.add_parser("predict", parents=[common])
    inference.add_argument("--model", type=Path, default=ALL_OUTPUT / "tabular/model.joblib")
    inference.add_argument("--buyer-id", required=True)
    inference.add_argument("--country")
    inference.add_argument("--month", type=month_arg, default=pd.Timestamp.today().to_period("M") + 1)
    inference.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        path = parquet_path(args.notices) if args.notices else parquet_path(
            HF_DATA / "notices.parquet", ROOT / "training-data/raw/notices.parquet"
        )
        if args.command == "train":
            if args.components < 1 or args.negatives < 1:
                raise ValueError("Use positive values for components and negatives.")
            train(args, path)
        else:
            predict(args, path)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
