#!/usr/bin/env python3
"""Remove TED-marked amendments from the committed competition extracts."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
from pathlib import Path
from threading import Lock
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "final/first_iteration/data_raw"
SOURCE = [str(RAW / "ted_buyer/ted_med_*.jsonl"), str(RAW / "ted_inst/ted_inst_*.jsonl")]
URL = "https://api.ted.europa.eu/v3/notices/search"
CPV = "(classification-cpv=331* OR classification-cpv=33000000 OR classification-cpv=45215* OR classification-cpv=50421* OR classification-cpv=48814*)"
TYPES = "(notice-type=cn-standard OR notice-type=cn-social OR notice-type=cn-desg)"
RATE_LOCK = Lock()
NEXT_REQUEST = 0.0


def request_slot(cooldown=0):
    global NEXT_REQUEST
    with RATE_LOCK:
        if cooldown:
            NEXT_REQUEST = max(NEXT_REQUEST, time.monotonic() + cooldown)
            return
        time.sleep(max(0.0, NEXT_REQUEST - time.monotonic()))
        NEXT_REQUEST = time.monotonic() + 0.65


def get_page(body):
    request = Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(10):
        request_slot()
        try:
            with urlopen(request, timeout=30) as result:
                return json.load(result)
        except HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise RuntimeError(exc.read().decode()) from exc
            if attempt == 9:
                raise
            if exc.code == 429:
                delay = exc.headers.get("Retry-After", "")
                request_slot(int(delay) if delay.isdecimal() else 15)
                continue
        except (URLError, TimeoutError):
            if attempt == 9:
                raise
        time.sleep(min(2 ** attempt, 15))


def download(bounds, filters=f"{CPV} AND {TYPES}"):
    start, stop, cache = bounds
    path = cache / f"{start}_{stop}.json"
    if path.exists():
        return json.loads(path.read_text())
    body = {
        "query": (f"{filters} AND change-notice-version-identifier=*"
                  f" AND publication-date>={start:%Y%m%d} AND publication-date<{stop:%Y%m%d}"),
        "fields": ["publication-number", "change-notice-version-identifier", "procedure-identifier"],
        "limit": 250, "paginationMode": "ITERATION", "scope": "ALL",
    }
    records = {}
    expected = None
    seen_tokens = set()
    while True:
        page = get_page(body)
        if page.get("timedOut"):
            raise RuntimeError(f"TED timed out for {start} to {stop}")
        if expected is None:
            expected = page["totalNoticeCount"]
        for notice in page.get("notices", []):
            key = notice["publication-number"]
            records[key] = {
                "publication_number": key,
                "amends": notice["change-notice-version-identifier"],
                "procedure_id": notice.get("procedure-identifier"),
            }
        if len(records) == expected:
            break
        token = page.get("iterationNextToken")
        if not token or token in seen_tokens or not page.get("notices"):
            raise RuntimeError(f"{start} to {stop}: TED returned {len(records):,} of {expected:,} amendments")
        seen_tokens.add(token)
        body["iterationNextToken"] = token
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(list(records.values())))
    partial.replace(path)
    return list(records.values())


def month_starts(first, last):
    # Legacy notices have separate corrigenda. Still query this span so the
    # filter is driven by TED metadata rather than a hard-coded start year.
    month = first.replace(day=1)
    if month < date(2023, 1, 1):
        cutoff = min(date(2023, 1, 1), date(last.year + 1, 1, 1))
        yield month, cutoff
        month = cutoff
    while month <= last:
        following = date(month.year + (month.month == 12), month.month % 12 + 1, 1)
        yield month, following
        month = following


def write_monthly_counts(db, output):
    """Export monthly CPV counts from the clean calls in the current database."""
    db.execute("""
        COPY (
            WITH coded AS (
                SELECT DISTINCT publication_number,date_trunc('month',publication_date)::DATE AS month,
                       grain,left(trim(code),grain) AS cpv
                FROM clean, unnest(cpv_codes) u(code), (VALUES (2),(4),(8)) levels(grain)
                WHERE regexp_full_match(trim(code),'[0-9]{8}(-[0-9])?')
            ), monthly AS (
                SELECT date_trunc('month',publication_date)::DATE AS month,count(*) AS all_calls
                FROM clean GROUP BY 1
            )
            SELECT month,grain,cpv,count(*) AS calls,all_calls
            FROM coded JOIN monthly USING (month) GROUP BY ALL ORDER BY month,grain,cpv
        ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(output)]).fetchone()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Store completed TED queries for retries or reruns.")
    parser.add_argument("--output", type=Path, default=ROOT / "data/generated")
    args = parser.parse_args()
    paths = {
        "calls": args.output / "ted-new-call-notices.parquet",
        "buyer": args.output / "ted-buyer-notices-without-call-amendments.parquet",
        "monthly": args.output / "ted-new-calls-by-cpv-month.parquet",
        "amendments": args.output / "ted-call-amendments.parquet",
        "audit": args.output / "ted-call-amendments-by-year.csv",
    }
    if any(path.exists() for path in paths.values()):
        parser.error("output files already exist; use a fresh --output directory")
    args.cache.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    with duckdb.connect(config={"threads": 4, "memory_limit": "3GB"}) as db:
        db.execute("""
            CREATE TEMP TABLE calls AS
            SELECT "publication-number" AS publication_number,
                   min(try_cast(left("publication-date",10) AS DATE)) AS publication_date,
                   first("notice-type" ORDER BY "notice-type") AS notice_type,
                   coalesce(list_distinct(flatten(list("classification-cpv"))), []) AS cpv_codes
            FROM read_json(?, format='newline_delimited', maximum_object_size=67108864,
                columns={'publication-number':'VARCHAR','publication-date':'VARCHAR',
                         'notice-type':'VARCHAR','classification-cpv':'VARCHAR[]'})
            WHERE "publication-number" IS NOT NULL AND starts_with("notice-type",'cn-')
            GROUP BY 1 HAVING publication_date IS NOT NULL
        """, [SOURCE])
        first, last = db.execute("SELECT min(publication_date),max(publication_date) FROM calls").fetchone()
        db.execute("CREATE TEMP TABLE indexed (publication_number VARCHAR PRIMARY KEY, amends VARCHAR, procedure_id VARCHAR)")
        windows = [(a, b, args.cache) for a, b in month_starts(first, last)]
        with ThreadPoolExecutor(max_workers=5) as workers:
            jobs = {workers.submit(download, bounds): bounds[0] for bounds in windows}
            for job in as_completed(jobs):
                start = jobs[job]
                records = job.result()
                if records:
                    db.executemany("INSERT OR IGNORE INTO indexed VALUES (?,?,?)",
                                   [(r["publication_number"], r["amends"], r["procedure_id"]) for r in records])
                print(f"{start:%Y-%m}: {len(records):,} amendments indexed by TED", flush=True)
        db.execute("""
            CREATE TEMP TABLE clean AS
            SELECT * FROM calls ANTI JOIN indexed USING (publication_number)
        """)
        raw_count = db.execute("SELECT count(*) FROM calls").fetchone()[0]
        new_count = db.execute("SELECT count(*) FROM clean").fetchone()[0]
        if raw_count == new_count:
            raise RuntimeError("No indexed amendments match the raw extracts")

        db.execute("COPY clean TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(paths["calls"])]).fetchone()
        db.execute("""
            COPY (SELECT publication_number, publication_date, amends, procedure_id
                  FROM calls JOIN indexed USING (publication_number) ORDER BY publication_date, publication_number)
            TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(paths["amendments"])]).fetchone()
        db.execute("""
            COPY (
                SELECT n.* FROM read_parquet(?) n
                WHERE n.kind IS DISTINCT FROM 'call'
                   OR NOT EXISTS (SELECT 1 FROM indexed i WHERE i.publication_number = n.pubno)
            ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
        """, [str(ROOT / "final/first_iteration/data/ted_buyer_notices.parquet"), str(paths["buyer"])]).fetchone()
        write_monthly_counts(db, paths["monthly"])
        db.execute("""
            COPY (
                SELECT year(publication_date) AS year,count(*) AS original_calls,
                       count(i.publication_number) AS amendments_removed,
                       count(*) - count(i.publication_number) AS new_calls
                FROM calls LEFT JOIN indexed i USING (publication_number)
                GROUP BY 1 ORDER BY 1
            ) TO ? (FORMAT CSV, HEADER)
        """, [str(paths["audit"])]).fetchone()
    print(f"Retained {new_count:,} of {raw_count:,} calls; removed {raw_count-new_count:,} amendments.")


if __name__ == "__main__":
    main()
