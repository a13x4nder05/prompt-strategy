"""Refinement step 6: pull buyer-level TED history for medtech (CPV 331*, 33000000), Nov 2016 to Nov 2026.

Why: iteration 1 counted calls per NUTS2 region and year. The whiteboard pipeline (step 1 "Out") and the
Viran brief ("spot demand before the tender is published") need the buyer x CPV group as the unit, so the
history has to keep the buyer and the contract fields.

Source: TED Search API v3 (public, no key). Output: data_raw/ted_buyer/ted_med_YYYYMM.jsonl.
Kept: notice ids, dates, type, buyer name and id, place, CPV, procedure, and eForms lot fields (contract
start/end, duration, renewals, framework), winners (company name, id, country), bid counts, value, EU funds
and the procedure title. Never kept: contact persons, e-mails, phones (dataset terms; not needed).
Pre-eForms notices (before about Nov 2023) only carry the basic fields; the eForms fields come back empty.
Usage: python 06_pull_ted_buyer_history.py [first_year] [last_year] [threads]"""
import json, sys, time, pathlib, datetime, requests
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "ted_buyer"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://api.ted.europa.eu/v3/notices/search"
FIELDS = ["publication-number", "publication-date", "notice-type", "notice-subtype", "procedure-type",
          "buyer-name", "buyer-identifier", "buyer-country", "place-of-performance", "classification-cpv",
          "title-proc", "contract-duration-start-date-lot", "contract-duration-end-date-lot",
          "duration-period-value-lot", "duration-period-unit-lot", "renewal-maximum-lot",
          "framework-agreement-lot", "contract-conclusion-date", "winner-name", "winner-identifier",
          "winner-country", "received-submissions-type-code", "received-submissions-type-val",
          "tender-value", "tender-value-cur", "eu-funds-programme-lot"]


def first_lang(v):
    """TED returns names as {lang: [..]} or {lang: str}; keep the first value."""
    if isinstance(v, dict) and v:
        x = next(iter(v.values()))
        return x if isinstance(x, list) else [x]
    return v


def month_ranges(y0, y1, last_month):
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if (y == y1 and m > last_month) or (y == 2016 and m < 11):
                continue
            a = datetime.date(y, m, 1)
            b = datetime.date(y + (m == 12), m % 12 + 1, 1)
            yield a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), a.strftime("%Y%m")


def pull(rng):
    a, b, tag = rng
    f, done = OUT / f"ted_med_{tag}.jsonl", OUT / f"{tag}.done"
    if done.exists():
        return tag, "skip"
    body = {"query": f"(classification-cpv=331* OR classification-cpv=33000000) AND publication-date>={a} "
                     f"AND publication-date<{b}",
            "fields": FIELDS, "limit": 250, "paginationMode": "ITERATION"}
    n = 0
    with open(f, "w", encoding="utf-8") as fh:
        while True:
            for attempt in range(40):
                try:
                    r = requests.post(URL, json=body, timeout=120)
                    if r.status_code == 200:
                        break
                    # 429 = TED's rate limit: wait briefly and retry; other errors back off longer
                    time.sleep(1.5 if r.status_code == 429 else 5 * min(attempt + 1, 6))
                except requests.RequestException:
                    time.sleep(5 * min(attempt + 1, 6))
            else:
                return tag, "FAILED"
            d = r.json()
            ns = d.get("notices", [])
            for x in ns:
                x.pop("links", None)
                for k in ("buyer-name", "winner-name", "title-proc"):
                    if k in x:
                        x[k] = first_lang(x[k])
                fh.write(json.dumps(x, ensure_ascii=False) + "\n")
            n += len(ns)
            tok = d.get("iterationNextToken")
            if not ns or not tok:
                break
            body["iterationNextToken"] = tok
    done.write_text(str(n))
    return tag, n


if __name__ == "__main__":
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2016
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    rngs = list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        for tag, n in ex.map(pull, rngs):
            print(tag, n, flush=True)
