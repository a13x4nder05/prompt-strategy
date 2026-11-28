#!/usr/bin/env python3
"""Train and serve a buyer-month count forecast using the Viran Parquet tables."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import sqlite3

import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
HF_DATA = ROOT / "data/win-before-the-tender-drops/data"
OUTPUT = ROOT / "data/generated/viran-buyer-month"
NOTICE_TYPES = ("competition", "prior_info", "award", "modification", "cancellation")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 512
CHUNK_TOKENS = 4096
HISTORY_MONTHS = 3


def parquet_path(*paths):
    for path in paths:
        if path.is_file():
            with path.open("rb") as stream:
                if stream.read(4) == b"PAR1":
                    return path
    raise ValueError(f"Parquet bytes unavailable for {paths[0]}. Pass the downloaded file path.")


def match_cpv(codes, prefix):
    return not prefix or any(code and code.strip().startswith(prefix) for code in codes)


@dataclass(frozen=True)
class Notice:
    ref: str
    tender: str
    buyer: tuple[str, str]
    day: pd.Timestamp
    kind: str
    matches: bool
    value_eur: float | None
    text: str
    is_ted: bool
    cpvs: tuple[str, ...] = ()
    buyer_name: str | None = None


def canonical_cpv(code):
    if not code:
        return None
    match = re.fullmatch(r"(\d{8})(?:-\d)?|(\d{2})", code.strip())
    return (match[1] or match[2]) if match else None


def load_notices(path, prefix, before, include_unidentified=False):
    query = """
        SELECT notice_ref, CAST(tender_id AS VARCHAR), upper(trim(country)), trim(buyer_id), buyer_name,
               CAST(published_at AS DATE), notice_type, source, cpv_codes, value, currency,
               title, description, lots,
               coalesce(nullif(trim(buyer_id), '') IS NOT NULL AND nullif(trim(country), '') IS NOT NULL
                   AND NOT regexp_full_match(upper(trim(buyer_id)), '(ORG|OPT)-[0-9]+|0+|N/A|UNKNOWN|NONE|-'),
                   false) AS identified
        FROM read_parquet(?)
        WHERE published_at < ?::DATE AND notice_type IN
              ('competition', 'prior_info', 'award', 'modification', 'cancellation')
          AND notice_ref IS NOT NULL AND tender_id IS NOT NULL
          AND (? OR identified)
        ORDER BY published_at, notice_ref
    """
    with closing(duckdb.connect()) as db:
        db.execute("SET TimeZone = 'UTC'")
        rows = db.execute(query, [str(path), str(before), include_unidentified]).fetchall()
    notices = []
    for ref, tender, country, buyer_id, name, day, kind, source, codes, value, currency, title, description, lots, identified in rows:
        text_parts = [title, description]
        codes = list(codes or [])
        for lot in lots or []:
            codes.extend(lot["cpv_codes"] or [])
            text_parts.extend([lot["title"], lot["description"]])
        body = "\n".join(dict.fromkeys(part.strip() for part in text_parts if part and part.strip()))
        value_eur = None
        if currency == "EUR" and value is not None and math.isfinite(value) and value > 0:
            value_eur = value
        buyer = (country, buyer_id) if identified else ("", "")
        notices.append(Notice(ref, tender, buyer, pd.Timestamp(day), kind,
                              match_cpv(codes, prefix), value_eur, body, source == "ted",
                              tuple(sorted({cpv for code in codes if (cpv := canonical_cpv(code))})),
                              name))
    return notices


def index_notices(notices):
    history = defaultdict(list)
    first_competition = {}
    for notice in notices:
        history[notice.buyer, notice.day.to_period("M")].append(notice)
        if notice.kind == "competition":
            first_competition.setdefault((notice.buyer, notice.tender), notice)
    labels = Counter((notice.buyer, notice.day.to_period("M"))
                     for notice in first_competition.values() if notice.matches)
    return history, labels


def recent_groups(history, buyer, month):
    return [history.get((buyer, month - lag), []) for lag in range(1, HISTORY_MONTHS + 1)]


def panel_rows(notices, start, end):
    first_month = {}
    for notice in notices:
        month = notice.day.to_period("M")
        if month >= start - HISTORY_MONTHS:
            first_month.setdefault(notice.buyer, month)
    return [(buyer, month) for buyer, seen in first_month.items()
            for month in pd.period_range(max(start, seen + 1), end, freq="M")]


def batches(rows, size):
    rows = iter(rows)
    while batch := list(islice(rows, size)):
        yield batch


class EmbeddingCache:
    def __init__(self, db):
        self.db = db
        self.client = None
        self.tokenizer = None
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("""CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY, vector BLOB NOT NULL)""")

    def encode(self, texts):
        from tiktoken import get_encoding

        if self.tokenizer is None:
            self.tokenizer = get_encoding("cl100k_base")
        sequences = [self.tokenizer.encode_ordinary(text) for text in texts]
        chunks = {}
        files = []
        for tokens in sequences:
            parts = []
            for offset in range(0, len(tokens), CHUNK_TOKENS):
                chunk = tokens[offset:offset + CHUNK_TOKENS]
                payload = np.asarray(chunk, dtype="<i4").tobytes()
                namespace = f"{EMBEDDING_MODEL}/{EMBEDDING_DIMENSIONS}/cl100k_base:"
                key = sha256(namespace.encode() + payload).hexdigest()
                chunks.setdefault(key, chunk)
                parts.append((key, len(chunk)))
            files.append(parts)

        vectors = {}
        for keys in batches(chunks, 500):
            placeholders = ",".join("?" for _ in keys)
            rows = self.db.execute(
                f"SELECT cache_key, vector FROM embeddings WHERE cache_key IN ({placeholders})", keys
            )
            vectors.update((key, np.frombuffer(data, dtype="<f4")) for key, data in rows)
        for keys in batches((key for key in chunks if key not in vectors), 32):
            if self.client is None:
                from openai import OpenAI, OpenAIError

                try:
                    self.client = OpenAI(max_retries=5, timeout=90)
                except OpenAIError as exc:
                    raise ValueError("Uncached embeddings require OPENAI_API_KEY in the environment.") from exc
            response = self.client.embeddings.create(
                model=EMBEDDING_MODEL, dimensions=EMBEDDING_DIMENSIONS, encoding_format="float",
                input=[chunks[key] for key in keys],
            )
            returned = {item.index: np.asarray(item.embedding, dtype="<f4") for item in response.data}
            if set(returned) != set(range(len(keys))) or any(
                vector.shape != (EMBEDDING_DIMENSIONS,) or not np.isfinite(vector).all()
                for vector in returned.values()
            ):
                raise ValueError("The embedding response has invalid indexes or vectors.")
            with self.db:
                for index, key in enumerate(keys):
                    vector = returned[index]
                    self.db.execute("INSERT OR IGNORE INTO embeddings VALUES (?, ?)", (key, vector.tobytes()))
                    vectors[key] = vector

        return [np.average([vectors[key] for key, _ in parts], axis=0,
                           weights=[weight for _, weight in parts]).astype(np.float32)
                for parts in files]


def text_vectors(notices, documents_path, cache_path):
    notice_vectors = {}
    document_sums = {}
    document_counts = Counter()
    total_documents = 0
    if not cache_path.is_file() and not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY to create the embedding cache.")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(cache_path)) as connection, closing(duckdb.connect()) as db:
        cache = EmbeddingCache(connection)
        written_notices = [notice for notice in notices if notice.text]
        for group in batches(written_notices, 128):
            vectors = cache.encode([notice.text for notice in group])
            notice_vectors.update((notice.ref, vector) for notice, vector in zip(group, vectors, strict=True))

        if notices:
            db.register("history_refs", pd.DataFrame(
                [(notice.ref, notice.tender) for notice in notices], columns=["ref", "tender"]
            ))
            cursor = db.execute("""
                SELECT d.notice_ref, d.text FROM read_parquet(?) AS d
                JOIN history_refs AS h ON d.notice_ref = h.ref AND CAST(d.tender_id AS VARCHAR) = h.tender
                WHERE d.text IS NOT NULL AND trim(d.text) <> ''
            """, [str(documents_path)])
            while group := cursor.fetchmany(24):
                group = [(ref, body.strip()) for ref, body in group if body.strip()]
                if not group:
                    continue
                vectors = cache.encode([body for _, body in group])
                for (ref, _), vector in zip(group, vectors, strict=True):
                    if ref not in document_sums:
                        document_sums[ref] = np.zeros(EMBEDDING_DIMENSIONS, dtype=np.float32)
                    document_sums[ref] += vector
                    document_counts[ref] += 1
                    total_documents += 1
                    if total_documents % 2000 == 0:
                        print(f"Embedded {total_documents:,} document files", flush=True)
    documents = {ref: vector / document_counts[ref] for ref, vector in document_sums.items()}
    return {"notice": notice_vectors, "document": documents}, document_counts


def fit_pcas(vectors, refs, components):
    projections = {}
    for name, by_ref in vectors.items():
        examples = [vector for ref, vector in by_ref.items() if ref in refs]
        if len(examples) >= 2:
            matrix = np.stack(examples)
            if np.any(matrix != matrix[0]):
                projections[name] = PCA(
                    n_components=min(components, len(matrix) - 1, matrix.shape[1]),
                    svd_solver="randomized", random_state=42,
                ).fit(matrix)
    return projections


def project_text(vectors, projections):
    result = {}
    for name, pca in projections.items():
        by_ref = vectors.get(name, {})
        result[name] = dict(zip(by_ref, pca.transform(np.stack(list(by_ref.values()))), strict=True)) if by_ref else {}
    return result


def features(history, row, projected, projections, document_counts):
    buyer, month = row
    groups = recent_groups(history, buyer, month)
    month_angle = 2 * math.pi * (month.month - 1) / 12
    result = {"month_sin": math.sin(month_angle), "month_cos": math.cos(month_angle)}

    def add_text(label, notices):
        for name, pca in projections.items():
            by_ref = projected[name]
            vectors = [by_ref[notice.ref] for notice in notices if notice.ref in by_ref]
            result[f"{label}_{name}_observations"] = len(vectors)
            mean = np.mean(vectors, axis=0) if vectors else np.full(pca.n_components_, np.nan)
            for index, value in enumerate(mean):
                result[f"{label}_{name}_pc{index + 1}"] = value

    for lag, group in enumerate(groups, 1):
        label = f"month_{lag}_back"
        group_matches = [notice for notice in group if notice.matches]
        result[f"{label}_notice_count"] = len(group)
        result[f"{label}_ted_count"] = sum(notice.is_ted for notice in group)
        for kind in NOTICE_TYPES:
            result[f"{label}_{kind}_count"] = len({notice.tender for notice in group if notice.kind == kind})
            result[f"{label}_{kind}_cpv_count"] = len(
                {notice.tender for notice in group_matches if notice.kind == kind}
            )
        values = [notice.value_eur for notice in group_matches if notice.value_eur is not None]
        result[f"{label}_cpv_value_eur_count"] = len(values)
        result[f"{label}_cpv_value_eur_log_sum"] = math.log1p(sum(values))
        if "document" in projections:
            result[f"{label}_document_files"] = sum(document_counts[notice.ref] for notice in group)
        add_text(label, group)

    recent = [notice for group in groups for notice in group]
    for kind in ("competition", "prior_info"):
        dates = [notice.day for notice in recent if notice.matches and notice.kind == kind]
        result[f"days_since_cpv_{kind}"] = (month.start_time - max(dates)).days if dates else np.nan
    add_text("recent_prior_info", [notice for notice in recent if notice.kind == "prior_info"])
    return result


def fit_model(history, rows, labels, vectors, document_counts, components):
    refs = {notice.ref for buyer, month in rows for group in recent_groups(history, buyer, month)
            for notice in group}
    projections = fit_pcas(vectors, refs, components)
    if vectors and "notice" not in projections:
        raise ValueError("The training months have too few distinct notice embeddings to fit PCA.")
    projected = project_text(vectors, projections)
    matrix = pd.DataFrame(features(history, row, projected, projections, document_counts) for row in rows)
    targets = np.array([labels[row] for row in rows])
    if not targets.any():
        raise ValueError("Training rows contain zero new calls. Change the CPV prefix or training period.")
    model = XGBRegressor(objective="count:poisson", n_estimators=160, max_depth=3,
                         learning_rate=0.05, min_child_weight=10, reg_lambda=5,
                         random_state=42, n_jobs=4, tree_method="hist")
    model.fit(matrix, targets)
    return {"model": model, "pca": projections}, matrix.shape[1]


def predict_counts(bundle, history, rows, vectors, document_counts):
    projections = bundle["pca"]
    projected = project_text(vectors, projections)
    matrix = pd.DataFrame(features(history, row, projected, projections, document_counts) for row in rows)
    return bundle["model"].predict(matrix)


def score(actual, expected):
    expected = np.asarray(expected, dtype=np.float64)
    return {
        "mae": mean_absolute_error(actual, expected),
        "mean_poisson_deviance": mean_poisson_deviance(actual, np.maximum(expected, 1e-9)),
        "actual_total": int(np.sum(actual)),
        "predicted_total": float(expected.sum()),
    }


def recent_call_rates(rows, labels, train_rate):
    return np.array([
        (sum(labels[buyer, month - lag] for lag in range(1, HISTORY_MONTHS + 1))
         + HISTORY_MONTHS * train_rate) / (2 * HISTORY_MONTHS)
        for buyer, month in rows
    ])


def train(args, path, prefix):
    start, end = args.start_month, args.end_month
    holdout = end - args.holdout_months + 1
    if not start < holdout <= end:
        raise ValueError("Pick dates that leave at least one training month and one holdout month.")
    notices = load_notices(path, prefix, (end + 1).start_time.date())
    history, labels = index_notices(notices)
    rows = panel_rows(notices, start, end)
    train_rows = [row for row in rows if row[1] < holdout]
    test_rows = [row for row in rows if row[1] >= holdout]
    if not train_rows or not test_rows:
        raise ValueError("The date split must contain buyer-month rows on both sides.")

    vectors, document_counts = {}, Counter()
    if not args.tabular_only:
        text_notices = [notice for notice in notices if start - HISTORY_MONTHS <= notice.day.to_period("M") < end]
        docs = parquet_path(args.documents)
        print(f"Preparing embeddings from {len(text_notices):,} dated notices and directly attached files.", flush=True)
        vectors, document_counts = text_vectors(text_notices, docs, args.cache)

    empty_documents = Counter()
    tabular, tabular_features = fit_model(history, train_rows, labels, {}, empty_documents, args.components)
    target = np.array([labels[row] for row in test_rows])
    train_rate = np.mean([labels[row] for row in train_rows])
    recent_rate = recent_call_rates(test_rows, labels, train_rate)
    tabular_preds = predict_counts(tabular, history, test_rows, {}, empty_documents)
    metrics = {
        "constant_rate": score(target, np.full(len(target), train_rate)),
        "recent_call_rate": score(target, recent_rate),
        "tabular_xgboost": score(target, tabular_preds),
    }
    columns = tabular_features
    evaluated_pca = {}
    if vectors:
        combined, columns = fit_model(history, train_rows, labels, vectors, document_counts, args.components)
        evaluated_pca = {name: pca.n_components_ for name, pca in combined["pca"].items()}
        preds = predict_counts(combined, history, test_rows, vectors, document_counts)
        metrics["embedding_xgboost"] = score(target, preds)

    final, final_columns = fit_model(history, rows, labels, vectors, document_counts, args.components)
    final["cpv"] = prefix
    final["trained_through"] = str(end)
    final["embedding_model"] = EMBEDDING_MODEL if vectors else None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cpv-{prefix or 'all'}-{'tabular' if args.tabular_only else 'embeddings'}"
    model_path = args.output_dir / f"{stem}.joblib"
    joblib.dump(final, model_path, compress=3)
    summary = {
        "cpv": prefix or "all",
        "training_months": [str(start), str(holdout - 1)],
        "holdout_months": [str(holdout), str(end)],
        "training_rows": len(train_rows),
        "holdout_rows": len(test_rows),
        "holdout_positive_rows": int(np.count_nonzero(target)),
        "holdout_features": columns,
        "holdout_pca_components": evaluated_pca,
        "final_model_training_through": str(end),
        "final_model_features": final_columns,
        "final_pca_components": {name: pca.n_components_ for name, pca in final["pca"].items()},
        "embedded_notice_texts": len(vectors.get("notice", {})),
        "embedded_document_files": sum(document_counts.values()),
        "holdout_metrics": metrics,
        "model": str(model_path),
    }
    serialized = json.dumps(summary, indent=2)
    (args.output_dir / f"{stem}-report.json").write_text(serialized + "\n")
    print(serialized)


def predict(args, path):
    bundle = joblib.load(args.model)
    month = args.month
    if month <= pd.Period(bundle["trained_through"], freq="M"):
        raise ValueError(f"Choose a forecast month after the model's training end, {bundle['trained_through']}.")
    notices = load_notices(path, bundle["cpv"], month.start_time.date())
    matching = {notice.buyer for notice in notices if notice.buyer[1] == args.buyer_id}
    if args.country:
        matching = {buyer for buyer in matching if buyer[0] == args.country.upper()}
    if not matching:
        raise ValueError("Buyer ID has no dated records before the forecast month in this input.")
    if len(matching) > 1:
        raise ValueError(f"This buyer ID occurs in multiple countries. Specify --country from {sorted(key[0] for key in matching)}.")
    buyer = matching.pop()
    history, _ = index_notices(notices)
    recent = [notice for group in recent_groups(history, buyer, month) for notice in group]
    vectors, document_counts = {}, Counter()
    if bundle["embedding_model"] and recent:
        if bundle["embedding_model"] != EMBEDDING_MODEL:
            raise ValueError("This model requires a different embedding model than this script uses.")
        vectors, document_counts = text_vectors(recent, parquet_path(args.documents), args.cache)
    prediction = predict_counts(bundle, history, [(buyer, month)], vectors, document_counts)
    print(json.dumps({
        "buyer_id": buyer[1],
        "country": buyer[0],
        "forecast_month": str(month),
        "history_notice_count": len(recent),
        "cpv": bundle["cpv"] or "all",
        "expected_new_calls": float(prediction[0]),
        "model_trained_through": bundle["trained_through"],
    }, indent=2))


def month_arg(value):
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        raise argparse.ArgumentTypeError("Use YYYY-MM.")
    return pd.Period(value, freq="M")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--notices", type=Path)
    shared.add_argument("--documents", type=Path, default=HF_DATA / "documents.parquet")
    shared.add_argument("--cache", type=Path, default=OUTPUT / "embedding-cache.sqlite")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", parents=[shared])
    training.add_argument("--cpv", default="33", help="CPV prefix, or 'all'.")
    training.add_argument("--start-month", type=month_arg, default="2026-03")
    training.add_argument("--end-month", type=month_arg, default="2026-10")
    training.add_argument("--holdout-months", type=int, default=2)
    training.add_argument("--components", type=int, default=16)
    training.add_argument("--output-dir", type=Path, default=OUTPUT)
    training.add_argument("--tabular-only", action="store_true")
    inference = commands.add_parser("predict", parents=[shared])
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--buyer-id", required=True)
    inference.add_argument("--country")
    inference.add_argument("--month", type=month_arg, default=pd.Timestamp.today().to_period("M") + 1,
                           help="Month to forecast, in YYYY-MM. Defaults to the next calendar month.")
    args = parser.parse_args()
    try:
        path = parquet_path(args.notices) if args.notices else parquet_path(
            HF_DATA / "notices.parquet", ROOT / "training-data/raw/notices.parquet"
        )
        if args.command == "train":
            prefix = "" if args.cpv.lower() == "all" else args.cpv
            if (prefix and not re.fullmatch(r"\d{2,8}", prefix)) or args.components < 1:
                raise ValueError("Use a 2–8 digit CPV prefix or 'all', and at least one PCA component.")
            train(args, path, prefix)
        else:
            predict(args, path)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
