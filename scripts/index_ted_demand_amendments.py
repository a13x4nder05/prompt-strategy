#!/usr/bin/env python3
"""Index TED-marked revisions for the full CPV 33 target and its predictors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from filter_ted_amendments import download, month_starts


FILTERS = (
    "(classification-cpv=33* OR classification-cpv=45215*"
    " OR classification-cpv=50421* OR classification-cpv=48814*)"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True, help="First month, YYYY-MM-01.")
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Exclusive end, YYYY-MM-01.")
    parser.add_argument("--cache", type=Path, required=True, help="Cache directory for this query.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start.day != 1 or args.end.day != 1 or args.end <= args.start:
        parser.error("--start and --end must be ordered month starts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cache = args.cache / "cpv33-and-institutional-all-notice-types"
    cache.mkdir(parents=True, exist_ok=True)
    windows = [(start, min(stop, args.end), cache)
               for start, stop in month_starts(args.start, args.end - timedelta(days=1))]
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(json.dumps({"start": args.start.isoformat(), "end": args.end.isoformat(),
                                     "query": FILTERS}) + "\n")
            with ThreadPoolExecutor(max_workers=5) as pool:
                for (start, _, _), records in zip(windows, pool.map(partial(download, filters=FILTERS), windows)):
                    for record in records:
                        stream.write(json.dumps(record, separators=(",", ":")) + "\n")
                    print(f"{start:%Y-%m}: {len(records):,} TED-marked revisions indexed", flush=True)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    staged.replace(args.output)


if __name__ == "__main__":
    main()
