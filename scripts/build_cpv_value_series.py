#!/usr/bin/env python3
"""Compile monthly reported call values or full-span buyer averages by CPV."""

import argparse
from pathlib import Path
import re

import duckdb

from build_cpv_dataset import DEFAULT_VALUE_INPUT, cpv_code
from cpv_values import create_value_calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_VALUE_INPUT)
    parser.add_argument("--currency", default="EUR")
    parser.add_argument("--grain", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--mode", choices=("monthly", "buyer-average"), default="monthly")
    parser.add_argument("--cpv", type=cpv_code, help="Restrict to this exact CPV (requires --grain 8).")
    parser.add_argument("--exclude-amendments", type=Path,
                        help="Use this TED amendment index and keep only TED contract notice forms.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    currency = args.currency.strip().upper()
    if not re.fullmatch("[A-Z]{3}", currency):
        parser.error("--currency must be a three-letter currency code")
    if args.cpv and args.grain != 8:
        parser.error("--cpv requires --grain 8")
    output_format = {".parquet": "parquet", ".csv": "csv"}.get(args.output.suffix.lower())
    if not output_format or args.output.exists():
        parser.error("--output must be a new .parquet or .csv file")

    with duckdb.connect() as db:
        db.execute("SET TimeZone='UTC'")
        create_value_calls(db, args.input, currency, args.grain, args.exclude_amendments)
        if args.mode == "monthly":
            keys = "date_trunc('month', call_date)::DATE AS month, cpv"
            extra = ""
            buyer_filter = ""
        else:
            first, last = db.execute("""
                SELECT min(published_at::DATE), max(published_at::DATE)
                FROM read_parquet(?) WHERE notice_type='competition'
            """, [str(args.input)]).fetchone()
            if first is None:
                parser.error("no dated competition notices in the input")
            days = (last - first).days + 1
            keys = "buyer_key, cpv"
            extra = f""", arg_max(buyer_name, call_date ORDER BY buyer_name) AS buyer_name,
                         {days} AS days_in_sample, coalesce(sum(amount), 0) / {days} AS average_known_value_per_day"""
            buyer_filter = "AND buyer_key IS NOT NULL"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        rows = db.execute(f"""
            COPY (
                SELECT {keys}, ? AS currency, count(*) AS calls, count(amount) AS valued_calls,
                       coalesce(sum(amount), 0) AS known_value,
                       CASE WHEN count(amount) = count(*) THEN sum(amount) END AS total_value
                       {extra}
                FROM value_calls WHERE (? IS NULL OR cpv = ?) {buyer_filter}
                GROUP BY ALL
                ORDER BY 1,2
            ) TO ? (FORMAT {output_format})
        """, [currency, args.cpv, args.cpv, str(args.output)]).fetchone()[0]
    print(f"Wrote {rows:,} rows to {args.output}")


if __name__ == "__main__":
    main()
