"""Read raw JSONL pulls whether they are plain (.jsonl, as the pull scripts write them) or gzipped (.jsonl.gz,
as data_raw/national/ is stored in git LFS; see gzip_national.py)."""
import glob, gzip, json, os


def jsonl_files(pattern):
    """Files matching a '*.jsonl' glob pattern, or its '.jsonl.gz' twin. When both copies of a file exist, the
    newer one wins (a pull may have rewritten the plain file after it was compressed)."""
    pattern = str(pattern)
    best = {}
    for f in glob.glob(pattern) + glob.glob(pattern + ".gz"):
        key = f[:-3] if f.endswith(".gz") else f
        if key not in best or os.path.getmtime(f) > os.path.getmtime(best[key]):
            best[key] = f
    return [best[k] for k in sorted(best)]


def open_jsonl(path):
    path = str(path)
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def read_jsonl(pattern):
    """Yield one parsed record per line from every file matching the pattern."""
    for f in jsonl_files(pattern):
        with open_jsonl(f) as fh:
            for line in fh:
                yield json.loads(line)
