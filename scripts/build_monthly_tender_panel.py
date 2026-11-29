#!/usr/bin/env python3
"""Build daily forecasts and observed next-call dates from the TED buyer history."""

import argparse
from datetime import date, timedelta
from pathlib import Path
import re

import duckdb
from cpv_values import create_ted_value_awards


DEFAULT_INPUT = Path(__file__).resolve().parents[1] / "final/first_iteration/data/ted_buyer_notices.parquet"


def main(*, award_values=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cpv-group", default="3310", help="Four-digit group in the TED history.")
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--coverage-end", type=date.fromisoformat, help="Last day of reliable TED observation.")
    parser.add_argument("--output", type=Path, required=True)
    if award_values:
        parser.add_argument("--currency", default="EUR")
        parser.add_argument("--raw-awards", default=str(DEFAULT_INPUT.parents[1] / "data_raw/ted_buyer/ted_med_*.jsonl"),
                            help="TED raw files used to recover amount fields and currencies.")
    args = parser.parse_args()
    if len(args.cpv_group) != 4 or not args.cpv_group.isascii() or not args.cpv_group.isdigit():
        parser.error("--cpv-group must be a four-digit code")
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")

    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        db.read_parquet(str(args.input)).create_view("ted")
        first_day, last_day = db.execute("SELECT min(pub::DATE), max(pub::DATE) FROM ted").fetchone()
        if first_day is None or args.start < first_day + timedelta(days=364):
            parser.error("the first forecast date must have 365 calendar days of input history")
        coverage_end = args.coverage_end or last_day
        if not args.end < coverage_end <= last_day:
            parser.error("coverage must end after the final forecast date and within the input history")

        db.execute("""
            CREATE TEMP TABLE notices AS
            SELECT buyer, pub::DATE AS day, pubno, kind, ends, len(groups) AS group_count
            FROM ted
            WHERE buyer IS NOT NULL AND buyer <> '' AND country IS DISTINCT FROM 'GB'
              AND pub::DATE <= ? AND list_contains(groups, ?)
        """, [coverage_end, args.cpv_group])
        daily_values = calendar_values = window_values = ""
        value_join = ""
        if award_values:
            currency = args.currency.strip().upper()
            if not re.fullmatch("[A-Z]{3}", currency):
                parser.error("--currency must be a three-letter currency code")
            # A single reported tender amount on a single-group award is
            # usable as a proxy. Multi-amount awards need lot/winner joins.
            create_ted_value_awards(db, args.raw_awards, currency)
            value_join = "LEFT JOIN (SELECT pubno, awarded_value FROM award_amounts) amounts USING (pubno)"
            daily_values = """,
                sum(awarded_value) FILTER (WHERE kind='award' AND group_count=1) AS award_value,
                count(DISTINCT pubno) FILTER (WHERE kind='award'
                        AND (group_count <> 1 OR awarded_value IS NULL)) AS unvalued_awards
            """
            calendar_values = """, coalesce(d.award_value,0) AS award_value,
                                   coalesce(d.unvalued_awards,0) AS unvalued_awards"""
            window_values = """,
                sum(award_value) OVER (w ROWS BETWEEN 29 PRECEDING AND CURRENT ROW) AS award_value_last_30d,
                coalesce(sum(award_value) OVER (w ROWS BETWEEN 364 PRECEDING AND 30 PRECEDING),0)
                    AS award_value_preceding_335d,
                sum(unvalued_awards) OVER (w ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)::BIGINT
                    AS unvalued_awards_last_30d,
                coalesce(sum(unvalued_awards) OVER (w ROWS BETWEEN 364 PRECEDING AND 30 PRECEDING),0)::BIGINT
                    AS unvalued_awards_preceding_335d
            """
        buyers = db.execute("SELECT count(DISTINCT buyer) FROM notices WHERE day <= ?", [args.end]).fetchone()[0]
        if not buyers:
            parser.error(f"no buyers known by the final forecast date for CPV group {args.cpv_group}")
        db.execute(f"""
            CREATE TEMP TABLE daily AS
            SELECT buyer, day, count(DISTINCT pubno) FILTER (WHERE kind = 'call') AS calls,
                   count(DISTINCT pubno) FILTER (WHERE kind = 'pin') AS pins,
                   min(pubno) FILTER (WHERE kind = 'call') AS call_id {daily_values}
            FROM notices {value_join} GROUP BY buyer, day
        """)
        # The cleaned source has notice-level dates. Use only awards with one
        # CPV group so a lot expiry cannot be attributed to the wrong group.
        db.execute("""
            CREATE TEMP TABLE expiries AS
            SELECT buyer, try_cast(raw_end AS DATE) AS expiry, min(day) AS published
            FROM notices, unnest(ends) AS dates(raw_end)
            WHERE kind = 'award' AND group_count = 1 AND try_cast(raw_end AS DATE) >= day
            GROUP BY buyer, expiry
        """)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_values = (
            f""", a.award_value_last_30d, a.award_value_preceding_335d,
                  a.unvalued_awards_last_30d, a.unvalued_awards_preceding_335d,
                  '{currency}' AS award_value_currency"""
            if award_values else ""
        )
        rows = db.execute(f"""
            COPY (
                WITH roster AS (
                    SELECT buyer, min(day) AS first_seen
                    FROM daily WHERE day <= ? GROUP BY buyer
                ),
                calendar AS (
                    SELECT r.buyer, dates.day::DATE AS day, coalesce(d.calls, 0) AS calls,
                           coalesce(d.pins, 0) AS pins {calendar_values}
                    FROM roster r, LATERAL generate_series(r.first_seen, ?::DATE, INTERVAL 1 DAY) dates(day)
                    LEFT JOIN daily d ON r.buyer = d.buyer AND dates.day::DATE = d.day
                ),
                features AS (
                    SELECT buyer, day,
                       sum(calls) OVER (w ROWS BETWEEN 29 PRECEDING AND CURRENT ROW)::INTEGER AS calls_last_30d,
                       coalesce(sum(calls) OVER (w ROWS BETWEEN 364 PRECEDING AND 30 PRECEDING), 0)::INTEGER
                           AS calls_preceding_335d,
                       day - max(day) FILTER (WHERE calls > 0)
                           OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS days_since_last_call,
                       max((pins > 0)::INTEGER) OVER (w ROWS BETWEEN 89 PRECEDING AND CURRENT ROW)
                           AS prior_notice_last_90d {window_values}
                    FROM calendar
                    WINDOW w AS (PARTITION BY buyer ORDER BY day)
                ),
                anchors AS MATERIALIZED (
                    SELECT * FROM features WHERE day BETWEEN ? AND ?
                ),
                expiry_dates AS (
                    SELECT a.buyer, a.day, min(e.expiry) - a.day AS days_until_expiry
                    FROM anchors a JOIN expiries e
                    ON a.buyer = e.buyer AND a.day BETWEEN e.published AND e.expiry
                    GROUP BY a.buyer, a.day
                ),
                next_calls AS (
                    SELECT buyer, day, call_id FROM daily WHERE calls > 0
                )
                SELECT a.buyer AS buyer_key, a.day AS forecast_date, ?::VARCHAR AS cpv_group,
                       a.calls_last_30d, a.calls_preceding_335d, a.days_since_last_call,
                       a.prior_notice_last_90d, e.days_until_expiry,
                       n.day AS next_call_date, n.call_id AS next_call_notice_ref, ?::DATE AS coverage_end_date
                       {output_values}
                FROM anchors a
                LEFT JOIN expiry_dates e ON a.buyer = e.buyer AND a.day = e.day
                ASOF LEFT JOIN next_calls n ON a.buyer = n.buyer AND a.day < n.day
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [args.end, args.end, args.start, args.end, args.cpv_group, coverage_end,
              str(args.output)]).fetchone()[0]
    print(f"Wrote {rows:,} daily rows for {buyers:,} buyers to {args.output}. Coverage through {coverage_end}.")


if __name__ == "__main__":
    main()
