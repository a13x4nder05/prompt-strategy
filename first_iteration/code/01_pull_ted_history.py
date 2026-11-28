"""Pull TED history of medical-technology notices (CPV 33*) 2014-2026 (args: first_year last_year), month by month.
Source: TED Search API v3 (public, no key). Output: data_raw/ted/ted_cpv33_YYYYMM.jsonl
Only notice-level fields needed for counting are kept (no contact details)."""
import json, sys, time, pathlib, datetime, requests
from concurrent.futures import ThreadPoolExecutor
OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "ted"; OUT.mkdir(parents=True, exist_ok=True)
URL = "https://api.ted.europa.eu/v3/notices/search"
FIELDS = ["publication-number", "publication-date", "notice-type", "place-of-performance",
          "buyer-country", "classification-cpv", "buyer-name"]

def month_ranges(y0, y1, m1_last):
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if y == y1 and m > m1_last: return
            a = datetime.date(y, m, 1); b = datetime.date(y + (m == 12), m % 12 + 1, 1)
            yield a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), a.strftime("%Y%m")

def pull(rng):
    a, b, tag = rng
    f = OUT / f"ted_cpv33_{tag}.jsonl"
    if f.exists() and f.stat().st_size > 0 and (OUT / f"{tag}.done").exists(): return tag, "skip"
    body = {"query": f"classification-cpv=33* AND publication-date>={a} AND publication-date<{b}",
            "fields": FIELDS, "limit": 250, "paginationMode": "ITERATION"}
    n = 0
    with open(f, "w", encoding="utf-8") as fh:
        while True:
            for attempt in range(6):
                try:
                    r = requests.post(URL, json=body, timeout=120)
                    if r.status_code == 200: break
                except Exception as e: r = None
                time.sleep(5 * (attempt + 1))
            else: return tag, "FAILED"
            d = r.json(); ns = d.get("notices", [])
            for x in ns:
                x.pop("links", None)
                bn = x.get("buyer-name") or {}
                x["buyer-name"] = next(iter(bn.values()), [None])[0] if isinstance(bn, dict) and bn else None
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            n += len(ns)
            tok = d.get("iterationNextToken")
            if not ns or not tok: break
            body["iterationNextToken"] = tok
    (OUT / f"{tag}.done").write_text(str(n))
    return tag, n

if __name__ == "__main__":
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2018
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    rngs = list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))
    with ThreadPoolExecutor(3) as ex:
        for tag, n in ex.map(pull, rngs): print(tag, n, flush=True)
