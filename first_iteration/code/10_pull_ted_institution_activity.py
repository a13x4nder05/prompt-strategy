"""Quiet-pairs study, step 10: pull what hospitals buy besides medtech, as institution-level signals.

Three CPV families that plausibly come BEFORE a medtech call by the same buyer:
  45215*  construction of health and social facilities (new wards and buildings need equipment 1-3 years later)
  50421*  repair and maintenance of medical equipment (old devices kept alive; or service contracts that end)
  48814*  medical information systems (digital programmes, often with equipment and EU money)
Also keeps the buyer type fields (buyer-legal-type, main-activity), which the medtech pull did not.

Source: TED Search API v3 (public, no key), Nov 2016 to Nov 2026. Output: data_raw/ted_inst/ted_inst_YYYYMM.jsonl.
No contact details are kept. Usage: python 10_pull_ted_institution_activity.py [first_year] [last_year] [threads]"""
import json, sys, time, pathlib, datetime, requests
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "ted_inst"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://api.ted.europa.eu/v3/notices/search"
QUERY = "(classification-cpv=45215* OR classification-cpv=50421* OR classification-cpv=48814*)"
FIELDS = ["publication-number", "publication-date", "notice-type", "buyer-name", "buyer-country",
          "place-of-performance", "classification-cpv", "title-proc", "buyer-legal-type", "main-activity",
          "tender-value", "tender-value-cur", "contract-duration-end-date-lot", "eu-funds-programme-lot"]


def first_lang(v):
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
    f, done = OUT / f"ted_inst_{tag}.jsonl", OUT / f"{tag}.done"
    if done.exists():
        return tag, "skip"
    body = {"query": f"{QUERY} AND publication-date>={a} AND publication-date<{b}",
            "fields": FIELDS, "limit": 250, "paginationMode": "ITERATION"}
    n = 0
    with open(f, "w", encoding="utf-8") as fh:
        while True:
            for attempt in range(40):
                try:
                    r = requests.post(URL, json=body, timeout=120)
                    if r.status_code == 200:
                        break
                    time.sleep(1.5 if r.status_code == 429 else 5 * min(attempt + 1, 6))
                except requests.RequestException:
                    time.sleep(5 * min(attempt + 1, 6))
            else:
                return tag, "FAILED"
            d = r.json()
            ns = d.get("notices", [])
            for x in ns:
                x.pop("links", None)
                for k in ("buyer-name", "title-proc"):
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
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as ex:
        for tag, n in ex.map(pull, list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))):
            print(tag, n, flush=True)
