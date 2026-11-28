#!/usr/bin/env python3
"""Build a daily panel of calls for bids for one CPV code."""

import argparse
import ast
from datetime import date, timedelta
from pathlib import Path
import re

import duckdb
from cpv_values import create_value_calls


DEFAULT_INPUT = (
    Path(__file__).resolve().parents[1]
    / "data/win-before-the-tender-drops/data/notices.parquet"
)
DEFAULT_VALUE_INPUT = Path(__file__).resolve().parents[1] / "training-data/raw/notices.parquet"

WINDOW_RULES = {
    "calls": "sum(call_count)",
    "value": "sum(call_value)",
    "call-days": "count(*) FILTER (WHERE call_count > 0)",
    "any-call": "max((call_count > 0)::INTEGER)",
}


def nonnegative_days(value):
    days = int(value)
    if days < 0:
        raise argparse.ArgumentTypeError("days must be nonnegative")
    return days


def cpv_code(value):
    match = re.fullmatch(r"([0-9]{8})(?:-[0-9])?", value.strip())
    if not match:
        raise argparse.ArgumentTypeError("expected an eight-digit CPV code")
    return match[1]


def window_value(rule, days, frame):
    if rule.startswith("scalar:"):
        return f"({rule.removeprefix('scalar:')})"
    if not days:
        return "0::BIGINT"
    aggregate = WINDOW_RULES.get(rule, rule)
    result = f"({aggregate} OVER (w ROWS BETWEEN {frame}))"
    return f"{result}::BIGINT" if rule == "calls" else result


def parse_features(specifications, parser):
    features = {}
    names = set()
    for name, source in specifications:
        name = name.strip()
        if not name or name.casefold() in names:
            parser.error("--feature names must be nonempty and unique")
        try:
            expression = ast.parse(source.strip(), mode="eval")
        except SyntaxError as exc:
            parser.error(f"invalid lambda for {name!r}: {exc.msg}")
        if not isinstance(expression.body, ast.Lambda):
            parser.error(f"--feature {name!r} requires a Python lambda")
        features[name] = eval(compile(expression, "<window feature>", "eval"))
        names.add(name.casefold())
    return features


def register_window_features(db, features, monetary=False):
    def evaluate(daily_counts):
        # All features see the same counts even when a function wants to reorder them.
        days = tuple(daily_counts)
        results = []
        for name, function in features.items():
            try:
                value = function(days)
                results.append(None if value is None else float(value))
            except Exception as exc:
                raise ValueError(f"window feature {name!r}: {exc}") from exc
        return results

    db.create_function(
        "evaluate_window_features", evaluate,
        [duckdb.list_type("DOUBLE" if monetary else "BIGINT")], duckdb.list_type("DOUBLE"),
        side_effects=True,
    )


def sql_identifier(name):
    return '"' + name.replace('"', '""') + '"'


def main(*, configurable_rules=False, monetary=False):
    description = (
        "Build a daily CPV panel with configurable window rules."
        if configurable_rules else __doc__
    )
    if monetary:
        description = "Build a daily CPV panel of reported tender values."
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--k", required=True, type=nonnegative_days, help="Lookback days.")
    parser.add_argument("--j", required=True, type=nonnegative_days, help="Forward days.")
    if configurable_rules:
        rule_help = "calls, call-days, any-call, a DuckDB aggregate, or scalar:<expression>"
        if monetary:
            rule_help = "value, " + rule_help
        parser.add_argument("--past-rule", default="value" if monetary else "calls", help=f"Past rule ({rule_help}).")
        parser.add_argument("--future-rule", default="value" if monetary else "any-call", help=f"Future rule ({rule_help}).")
        parser.add_argument(
            "--feature", action="append", nargs=2, metavar=("NAME", "LAMBDA"), default=[],
            help="Apply a named Python lambda to daily values or counts in both windows. Repeat for more columns.",
        )
        parser.add_argument(
            "--history-days", type=nonnegative_days,
            help="Add older call counts between this many days back and k+1 days back. "
                 "Include buyers only after their first observed matching call.",
        )
        parser.add_argument(
            "--time-to-call", action="store_true",
            help="Add days_observed and event_observed for the first call in the forward window.",
        )
    parser.add_argument("--cpv", default="45000000", type=cpv_code)
    parser.add_argument("--input", type=Path, default=DEFAULT_VALUE_INPUT if monetary else DEFAULT_INPUT)
    if monetary:
        parser.add_argument("--currency", default="EUR")
    parser.add_argument("--output", required=True, type=Path, help="Output .parquet or .csv.")
    parser.add_argument("--start", type=date.fromisoformat, help="First anchor date (inclusive).")
    parser.add_argument("--end", type=date.fromisoformat, help="Last anchor date (inclusive).")
    args = parser.parse_args()
    default_rule = "value" if monetary else "calls"
    past_rule = args.past_rule if configurable_rules else default_rule
    future_rule = args.future_rule if configurable_rules else default_rule
    past_column = "past_value" if configurable_rules or monetary else "prior_calls"
    future_column = "future_value" if configurable_rules or monetary else "future_calls"
    if monetary:
        args.currency = args.currency.strip().upper()
        if not re.fullmatch("[A-Z]{3}", args.currency):
            parser.error("--currency must be a three-letter currency code")
    history_days = args.history_days if configurable_rules else None
    time_to_call = configurable_rules and args.time_to_call
    features = parse_features(args.feature, parser) if configurable_rules else {}
    if history_days is not None and history_days <= args.k:
        parser.error("--history-days must exceed --k")
    if time_to_call and not args.j:
        parser.error("--time-to-call requires a positive --j")
    padding = history_days if history_days is not None else args.k

    output_format = {".parquet": "parquet", ".csv": "csv"}.get(args.output.suffix.lower())
    if output_format is None:
        parser.error("--output must end in .parquet or .csv")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        with args.input.open("rb") as source:
            if source.read(4) != b"PAR1":
                parser.error("input is not a Parquet file. Fetch the Git LFS payload first.")
    except OSError as exc:
        parser.error(str(exc))

    with duckdb.connect() as db:
        if features:
            register_window_features(db, features, monetary)
        db.execute("SET TimeZone = 'UTC'")
        db.execute("""
            CREATE TEMP TABLE competitions AS
            SELECT notice_ref, published_at::DATE AS call_date, cpv_codes,
                   upper(trim(coalesce(country, ''))) AS country,
                   nullif(trim(buyer_id), '') AS buyer_id,
                   nullif(trim(buyer_name), '') AS buyer_name
            FROM read_parquet(?)
            WHERE notice_type = 'competition' AND published_at IS NOT NULL
        """, [str(args.input)])
        first_day, last_day = db.execute(
            "SELECT min(call_date), max(call_date) FROM competitions"
        ).fetchone()
        if first_day is None:
            parser.error("input has no dated competition notices")

        # An explicit historical-only anchor can sit just after the final notice.
        end_limit = last_day
        if not args.j and any(bound is not None and bound > last_day for bound in (args.start, args.end)):
            end_limit += timedelta(days=1)

        # DuckDB date arithmetic keeps the padding and anchor bounds in days.
        start, end = db.execute("""
            SELECT greatest(?::DATE + ?::INTEGER, ?::DATE),
                   least(?::DATE - ?::INTEGER, ?::DATE)
        """, [first_day, padding, args.start, end_limit, args.j, args.end]).fetchone()
        if start > end:
            parser.error("no anchor dates have room for both windows in the input date span")

        if monetary:
            create_value_calls(db, args.input, args.currency, 8)
            db.execute("""
                CREATE TEMP TABLE calls AS
                SELECT buyer_key, buyer_name, notice_ref, call_date, amount
                FROM value_calls WHERE cpv = ? AND buyer_key IS NOT NULL
            """, [args.cpv])
        else:
            db.execute("""
            CREATE TEMP TABLE calls AS
            SELECT country || ':' ||
                       coalesce('id:' || buyer_id, 'name:' || lower(buyer_name)) AS buyer_key,
                   buyer_name, notice_ref, call_date
            FROM competitions
            WHERE (buyer_id IS NOT NULL OR buyer_name IS NOT NULL)
              AND list_contains(
                  list_transform(cpv_codes, lambda code: regexp_replace(trim(code), '-[0-9]$', '')),
                  ?
              )
            """, [args.cpv])
        buyers = db.execute("""
            SELECT count(DISTINCT buyer_key) FROM calls WHERE NOT ? OR call_date < ?
        """, [history_days is not None, end]).fetchone()[0]
        if buyers == 0:
            parser.error(f"no eligible buyers with a matching call for CPV {args.cpv}")

        # Compute windows on the padded calendar before filtering to anchor dates.
        # ROWS corresponds to days because every buyer has exactly one row per date.
        past_frame = f"{args.k} PRECEDING AND 1 PRECEDING"
        future_frame = f"1 FOLLOWING AND {args.j} FOLLOWING"
        past = window_value(past_rule, args.k, past_frame)
        future = window_value(future_rule, args.j, future_frame)
        extra_windows = ""
        extra_column = ""
        buyer_filter = ""
        evaluation = "SELECT * FROM anchor_rows"
        daily_amounts = daily_panel = ""
        if monetary:
            daily_amounts = ", sum(amount) AS call_value, count(*) FILTER (WHERE amount IS NULL) AS unvalued_calls"
            daily_panel = ", coalesce(daily_calls.call_value, 0) AS call_value, coalesce(daily_calls.unvalued_calls, 0) AS unvalued_calls"
            extra_column = f", '{args.currency}' AS currency"
            for name, days, frame in (("past", args.k, past_frame), ("future", args.j, future_frame)):
                known = window_value("value", days, frame)
                unknown = window_value("sum(unvalued_calls)", days, frame)
                extra_windows += f"""
                    , coalesce({known}, 0) AS {name}_known_value
                    , coalesce({unknown}, 0)::BIGINT AS {name}_unvalued_calls
                """
                extra_column += f"""
                    , {name}_known_value, {name}_unvalued_calls
                    , CASE WHEN {name}_unvalued_calls = 0 THEN {name}_known_value END AS {name}_total_value
                """
        if history_days is not None:
            older_frame = f"{history_days} PRECEDING AND {args.k + 1} PRECEDING"
            history_column = "history_known_value" if monetary else "history_calls"
            older = window_value(default_rule, history_days, older_frame)
            extra_windows += f", coalesce({older}, 0) AS {history_column}"
            extra_column += f", {history_column}"
            if monetary:
                unknown = window_value("sum(unvalued_calls)", history_days, older_frame)
                extra_windows += f", coalesce({unknown}, 0)::BIGINT AS history_unvalued_calls"
                extra_column += ", history_unvalued_calls"
            buyer_filter = "AND first_seen < date"
        if time_to_call:
            extra_windows += f"""
                , min(date) FILTER (WHERE call_count > 0)
                    OVER (w ROWS BETWEEN 1 FOLLOWING AND {args.j} FOLLOWING) AS first_call
            """
            extra_column += f"""
                , coalesce(date_diff('day', date, first_call), {args.j}) AS days_observed
                , (first_call IS NOT NULL)::INTEGER AS event_observed
            """
        if features:
            measure = "coalesce(call_value, 0)::DOUBLE" if monetary else "call_count"
            feature_columns = []
            for index, name in enumerate(features, start=1):
                previous = sql_identifier(f"{name} previous {args.k} days")
                following = sql_identifier(f"{name} next {args.j} days")
                feature_columns.extend([
                    f"past_features[{index}] AS {previous}",
                    f"future_features[{index}] AS {following}",
                ])
            evaluation = f"""
                , daily_lookup AS (
                    SELECT buyer_key,
                           map(list(date_diff('day', DATE '1970-01-01', call_date)),
                               list({measure})) AS daily_counts
                    FROM daily_calls
                    GROUP BY buyer_key
                ),
                evaluated AS MATERIALIZED (
                    SELECT a.*,
                           evaluate_window_features(list_transform(
                               range(anchor_day - {args.k}, anchor_day),
                               lambda day: coalesce(map_extract_value(daily_counts, day), 0)
                           )) AS past_features,
                           evaluate_window_features(list_transform(
                               range(anchor_day + 1, anchor_day + {args.j} + 1),
                               lambda day: coalesce(map_extract_value(daily_counts, day), 0)
                           )) AS future_features
                    FROM (
                        SELECT *, date_diff('day', DATE '1970-01-01', date) AS anchor_day
                        FROM anchor_rows
                    ) a
                    LEFT JOIN daily_lookup USING (buyer_key)
                )
                SELECT * EXCLUDE (anchor_day, past_features, future_features), {', '.join(feature_columns)}
                FROM evaluated
            """
        query = f"""
            WITH buyers AS (
                SELECT buyer_key, arg_max(buyer_name, call_date ORDER BY buyer_name) AS buyer_name,
                       min(call_date) AS first_seen
                FROM calls GROUP BY buyer_key
            ),
            days AS (
                SELECT day::DATE AS date
                FROM generate_series(
                    ?::DATE - ?::INTEGER, ?::DATE + ?::INTEGER, INTERVAL '1 day'
                ) AS calendar(day)
            ),
            daily_calls AS (
                SELECT buyer_key, call_date, count(DISTINCT notice_ref) AS call_count
                       {daily_amounts}
                FROM calls
                WHERE call_date BETWEEN ?::DATE - ?::INTEGER AND ?::DATE + ?::INTEGER
                GROUP BY buyer_key, call_date
            ),
            panel AS (
                SELECT buyers.buyer_key, buyers.buyer_name, buyers.first_seen, days.date,
                       coalesce(daily_calls.call_count, 0) AS call_count
                       {daily_panel}
                FROM buyers CROSS JOIN days
                LEFT JOIN daily_calls
                    ON daily_calls.buyer_key = buyers.buyer_key AND daily_calls.call_date = days.date
            ),
            counts AS (
                SELECT date, buyer_key, buyer_name, first_seen,
                       coalesce({past}, 0) AS {past_column},
                       coalesce({future}, 0) AS {future_column}
                       {extra_windows}
                FROM panel
                WINDOW w AS (PARTITION BY buyer_key ORDER BY date)
            ),
            anchor_rows AS (
                SELECT date, buyer_key, buyer_name, ? AS cpv, {past_column}, {future_column}
                       {extra_column}
                FROM counts WHERE date BETWEEN ? AND ? {buyer_filter}
            )
            {evaluation}
            ORDER BY buyer_key, date
        """
        args.output.parent.mkdir(parents=True, exist_ok=True)
        bounds = [start, padding, end, args.j]
        row_count = db.execute(
            f"COPY ({query}) TO ? (FORMAT {output_format})",
            [*bounds, *bounds, args.cpv, start, end, str(args.output)],
        ).fetchone()[0]
        print(f"Wrote {row_count:,} rows for {buyers:,} buyers ({start} to {end}) to {args.output}")


if __name__ == "__main__":
    main()
