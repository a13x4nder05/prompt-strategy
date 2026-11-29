#!/usr/bin/env python3
"""Compile monthly reported award values from the raw TED extracts."""

import argparse
from pathlib import Path
import re

import duckdb

from cpv_values import create_ted_value_awards, register_value_groups


RAW = Path(__file__).resolve().parents[1] / "final/first_iteration/data_raw"
DEFAULT_INPUTS = [str(RAW / "ted_buyer/ted_med_*.jsonl"), str(RAW / "ted_inst/ted_inst_*.jsonl")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", help="Raw JSONL path or glob. Can be repeated.")
    parser.add_argument("--currency", default="EUR")
    parser.add_argument("--grain", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    currency = args.currency.strip().upper()
    if not re.fullmatch("[A-Z]{3}", currency):
        parser.error("--currency must be a three-letter currency code")
    if args.output.suffix.lower() != ".parquet" or args.output.exists():
        parser.error("--output must be a new .parquet file")

    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        register_value_groups(db)
        create_ted_value_awards(db, args.input or DEFAULT_INPUTS, currency)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = db.execute("""
            COPY (
                WITH grouped AS (
                    SELECT day, awarded_value, value_groups(codes, ?) AS groups FROM award_amounts
                ),
                tagged AS (
                    SELECT day, unnest(groups) AS cpv,
                           CASE WHEN len(groups) = 1 THEN awarded_value END AS amount
                    FROM grouped
                )
                SELECT date_trunc('month', day)::DATE AS month, cpv, ? AS currency,
                       count(*) AS award_notices, count(amount) AS valued_awards,
                       coalesce(sum(amount), 0) AS known_award_value,
                       CASE WHEN count(amount) = count(*) THEN sum(amount) END AS total_award_value
                FROM tagged GROUP BY ALL ORDER BY month, cpv
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [args.grain, currency, str(args.output)]).fetchone()[0]
    print(f"Wrote {rows:,} rows to {args.output}")


if __name__ == "__main__":
    main()
