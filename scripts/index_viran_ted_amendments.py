#!/usr/bin/env python3
"""Identify TED-marked amendments among Viran competition records."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb

from build_cpv_dataset import DEFAULT_VALUE_INPUT
from cpv_values import TED_PUBLICATION_PATTERN
from filter_ted_amendments import get_page


def find_amendments(ids):
    page = get_page({
        "query": f"publication-number IN ({' '.join(ids)}) AND change-notice-version-identifier=*",
        "fields": ["publication-number", "change-notice-version-identifier"],
        "limit": 250,
        "paginationMode": "ITERATION",
        "scope": "ALL",
    })
    records = page.get("notices", [])
    if page.get("timedOut") or len(records) != page["totalNoticeCount"]:
        raise RuntimeError("Incomplete TED search result")
    found = [(r["publication-number"].lstrip("0"), r["change-notice-version-identifier"]) for r in records]
    if set(number for number, _ in found) - set(ids):
        raise RuntimeError("TED returned publication numbers outside the requested batch")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_VALUE_INPUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    with duckdb.connect() as db:
        ids = [row[0] for row in db.execute("""
            SELECT DISTINCT ltrim(regexp_extract(notice_ref, ?, 1), '0') AS publication_number
            FROM read_parquet(?) WHERE notice_type = 'competition'
                AND publication_number <> ''
            ORDER BY 1
        """, [TED_PUBLICATION_PATTERN, str(args.input)]).fetchall()]
        if not ids:
            parser.error("No TED publication numbers found")
        db.execute("CREATE TABLE amendments (publication_number VARCHAR PRIMARY KEY, amends VARCHAR)")
        with ThreadPoolExecutor(max_workers=4) as workers:
            batches = [ids[start:start + 175] for start in range(0, len(ids), 175)]
            for records in workers.map(find_amendments, batches):
                if records:
                    db.executemany("INSERT INTO amendments VALUES (?, ?)", records)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        count = db.execute("COPY amendments TO ? (FORMAT PARQUET)", [str(args.output)]).fetchone()[0]
    print(f"Checked {len(ids):,} TED publication numbers and indexed {count:,} amendments.")


if __name__ == "__main__":
    main()
