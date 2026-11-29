#!/usr/bin/env python3
"""Build chronological monthly feature sets for forecasting new TED CPV 33 calls."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from index_ted_demand_amendments import FILTERS


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "final/first_iteration/data_raw"
E_FORMS_MONTH = pd.Timestamp("2023-11-01")
COUNT_FEATURES = (
    "new_calls_lag_1", "new_calls_mean_3", "new_calls_lag_12", "prior_notices_sum_3",
    "facility_calls_sum_6", "maintenance_calls_sum_6", "medical_it_calls_sum_6",
)
FEATURES = (*COUNT_FEATURES, "season_sin", "season_cos", "eforms_regime")
TARGET = "new_calls"
EXPOSURE = "forecast_month_weekdays"


def source_files(buyer_dir, institution_dir, months):
    files = []
    for directory, prefix in ((buyer_dir, "ted_med"), (institution_dir, "ted_inst")):
        for month in months:
            path = directory / f"{prefix}_{month:%Y%m}.jsonl"
            if not path.is_file():
                raise ValueError(f"missing input for {month:%Y-%m}: {path}")
            files.append(str(path))
    return files


def load_amendments(path, start, end):
    with path.open() as stream:
        header = json.loads(next(stream, "{}"))
        if (header.get("query") != FILTERS or header.get("start", "") > start.isoformat()
                or header.get("end", "") < end.isoformat() or not header.get("start")):
            raise ValueError("the amendment index must cover the full CPV scope and input date range")
        return sorted({json.loads(line)["publication_number"] for line in stream if line.strip()})


def monthly_counts(db, source, amendment_ids, start, end):
    return db.execute("""
        WITH raw AS (
            SELECT regexp_replace("publication-number", '^0+', '') AS publication_number,
                   try_cast(left("publication-date", 10) AS DATE) AS published,
                   "notice-type" AS notice_type,
                   coalesce("classification-cpv", []) AS codes
            FROM read_json(?, format='newline_delimited', maximum_object_size=67108864,
                columns={'publication-number':'VARCHAR', 'publication-date':'VARCHAR',
                         'notice-type':'VARCHAR', 'classification-cpv':'VARCHAR[]'})
        ), notices AS (
            SELECT publication_number, min(published) AS published,
                   first(notice_type ORDER BY notice_type) AS notice_type,
                   list_distinct(flatten(list(codes))) AS codes
            FROM raw WHERE publication_number IS NOT NULL AND published >= ? AND published < ?
            GROUP BY publication_number
        ), flagged AS (
            SELECT date_trunc('month', published)::DATE AS month,
                   amendments.id IS NOT NULL AS amended,
                   starts_with(notice_type, 'cn-') AS is_call,
                   notice_type IN ('pin-only', 'pin-rtl', 'pin-cfc-standard', 'pin-cfc-social') AS is_pin,
                   list_has_any(list_transform(codes, lambda code: left(code, 2)), ['33']) AS cpv33,
                   list_transform(codes, lambda code: left(code, 5)) AS cpv5
            FROM notices
            LEFT JOIN (SELECT DISTINCT regexp_replace(unnest(?::VARCHAR[]), '^0+', '') AS id) amendments
                ON publication_number = amendments.id
        )
        SELECT month,
               count(*) FILTER (WHERE is_call AND cpv33 AND NOT amended) AS new_calls,
               count(*) FILTER (WHERE is_call AND cpv33 AND amended) AS call_amendments_removed,
               count(*) FILTER (WHERE is_pin AND cpv33 AND NOT amended) AS prior_notices,
               count(*) FILTER (WHERE is_call AND list_contains(cpv5, '45215') AND NOT amended) AS facility_calls,
               count(*) FILTER (WHERE is_call AND list_contains(cpv5, '50421') AND NOT amended) AS maintenance_calls,
               count(*) FILTER (WHERE is_call AND list_contains(cpv5, '48814') AND NOT amended) AS medical_it_calls
        FROM flagged GROUP BY month ORDER BY month
    """, [source, start, end, amendment_ids]).df()


def build_features(monthly, months):
    monthly["month"] = pd.to_datetime(monthly["month"])
    data = monthly.set_index("month").reindex(months)
    if data.isna().any().any():
        raise ValueError("input is missing one or more full calendar months")
    history = data[TARGET].shift(1)
    data["new_calls_lag_1"] = history
    data["new_calls_mean_3"] = history.rolling(3).mean()
    data["new_calls_lag_12"] = data[TARGET].shift(12)
    data["prior_notices_sum_3"] = data["prior_notices"].shift(1).rolling(3).sum()
    for signal in ("facility_calls", "maintenance_calls", "medical_it_calls"):
        data[f"{signal}_sum_6"] = data[signal].shift(1).rolling(6).sum()
    month_angle = 2 * np.pi * (data.index.month - 1) / 12
    data["season_sin"] = np.sin(month_angle)
    data["season_cos"] = np.cos(month_angle)
    data["eforms_regime"] = (data.index >= E_FORMS_MONTH).astype(int)
    # Weekdays are known in advance and proxy the publication schedule, including holiday weeks.
    month_starts = data.index.values.astype("datetime64[D]")
    data[EXPOSURE] = np.busday_count(month_starts,
                                     (data.index + pd.offsets.MonthBegin()).values.astype("datetime64[D]"))
    data.insert(0, "forecast_date", pd.to_datetime(month_starts - np.timedelta64(1, "D")))
    return data.dropna(subset=list(FEATURES)).reset_index(names="target_month")[
        ["target_month", "forecast_date", TARGET, EXPOSURE, *FEATURES]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="First complete input month.")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive month boundary.")
    parser.add_argument("--test-start", type=date.fromisoformat, required=True, help="First held-out target month.")
    parser.add_argument("--amendments", type=Path, required=True)
    parser.add_argument("--buyer-dir", type=Path, default=RAW / "ted_buyer")
    parser.add_argument("--institution-dir", type=Path, default=RAW / "ted_inst")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (any(day.day != 1 for day in (args.start, args.test_start, args.end))
            or not args.start < args.test_start < args.end):
        parser.error("use month starts with --start < --test-start < --end")
    months = pd.date_range(args.start, args.end - timedelta(days=1), freq="MS")
    try:
        files = source_files(args.buyer_dir, args.institution_dir, months)
        ids = load_amendments(args.amendments, args.start, args.end)
        with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
            monthly = monthly_counts(db, files, ids, args.start, args.end)
            features = build_features(monthly, months)
            test = features["target_month"] >= pd.Timestamp(args.test_start)
            if not test.any() or test.all():
                raise ValueError("both sets need rows after the 12-month history warm-up")
            args.output.mkdir(parents=True, exist_ok=True)
            for name, frame in (("train", features.loc[~test]), ("test", features.loc[test])):
                db.from_df(frame).write_parquet(str(args.output / f"{name}.parquet"))
                print(f"{name}: {len(frame)} months, {frame.target_month.min():%Y-%m} to {frame.target_month.max():%Y-%m}")
        monthly.to_csv(args.output / "monthly-notice-counts.csv", index=False)
        print(f"Removed {monthly.call_amendments_removed.sum():,} TED-marked CPV 33 call revisions.")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
