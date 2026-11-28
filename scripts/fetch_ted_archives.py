#!/usr/bin/env python3
"""Download official TED XML archives across every CPV division."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile


BASE_URL = "https://ted.europa.eu/packages"


def month(text):
    try:
        return date.fromisoformat(text + "-01")
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use YYYY-MM") from exc


def monthly_packages(start, end):
    while start <= end:
        yield f"monthly/{start.year}-{start.month}", f"monthly-{start:%Y-%m}.tar.gz"
        start = date(start.year + (start.month == 12), start.month % 12 + 1, 1)


def download(package, output):
    url_path, filename = package
    target = output / filename
    if target.is_file():
        return f"{filename}: already downloaded"

    with NamedTemporaryFile(dir=output, prefix=f".{filename}.", delete=False) as stream:
        partial = Path(stream.name)
    try:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error",
             "--retry", "4", "--retry-max-time", "180", "--connect-timeout", "15",
             "--speed-limit", "1024", "--speed-time", "45",
             "--output", str(partial), f"{BASE_URL}/{url_path}"],
            check=True,
        )
        with partial.open("rb") as stream:
            if stream.read(2) != b"\x1f\x8b":
                raise RuntimeError(f"{filename}: TED did not return a gzip archive")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return f"{filename}: {target.stat().st_size / 1024**2:.1f} MiB"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=month, help="First month, inclusive (YYYY-MM).")
    parser.add_argument("--end", type=month, help="Last month, inclusive (YYYY-MM).")
    parser.add_argument("--issue", action="append", default=[], help="Daily OJ S issue (YYYYNNNNN), repeatable.")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.start or args.end) and not (args.start and args.end and args.start <= args.end):
        parser.error("--start and --end must give an ordered month range")
    if any(not re.fullmatch(r"[0-9]{9}", issue) for issue in args.issue):
        parser.error("--issue must have nine digits, YYYYNNNNN")
    packages = list(monthly_packages(args.start, args.end)) if args.start else []
    packages.extend((f"daily/{issue}", f"daily-{issue}.tar.gz") for issue in dict.fromkeys(args.issue))
    if not packages:
        parser.error("specify a month range or at least one --issue")
    args.output.mkdir(parents=True, exist_ok=True)

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(download, package, args.output): package[1] for package in packages}
        for job in as_completed(jobs):
            try:
                print(job.result(), flush=True)
            except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
                failures.append(f"{jobs[job]}: {exc}")
                print(failures[-1], flush=True)
    if failures:
        parser.exit(1, f"{len(failures)} download(s) failed. Rerun to retry those packages.\n")


if __name__ == "__main__":
    main()
