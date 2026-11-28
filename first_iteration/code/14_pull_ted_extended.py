"""Step 14: extend TED history back to 2010 (from 2016).

Capital equipment cycles are 7-12 years. With only 2016-2026 we see at most
one cycle per buyer. Going back to 2010 gives 16 years — two full imaging
replacement cycles — dramatically improving A_dueness estimation.

Same API and format as 06_pull_ted_buyer_history.py. Writes to data_raw/ted_buyer/
using the same ted_med_YYYYMM.jsonl naming so 07_build_buyer_panel.py picks them up.

Usage: python 14_pull_ted_extended.py [first_year] [last_year] [threads]
Default: 2010 to 2016 (the gap before existing data)
"""
import json, sys, time, pathlib, datetime, requests
from concurrent.futures import ThreadPoolExecutor

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "ted_buyer"
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://api.ted.europa.eu/v3/notices/search"
FIELDS = ["publication-number", "publication-date", "notice-type", "notice-subtype",
          "buyer-name", "buyer-identifier", "buyer-country", "place-of-performance",
          "classification-cpv", "title-proc",
          "contract-duration-start-date-lot", "contract-duration-end-date-lot",
          "duration-period-value-lot", "duration-period-unit-lot", "renewal-maximum-lot",
          "framework-agreement-lot", "winner-name", "winner-identifier", "winner-country",
          "received-submissions-type-code", "received-submissions-type-val",
          "tender-value", "tender-value-cur", "eu-funds-programme-lot"]


def first_lang(v):
    if isinstance(v, dict) and v:
        x = next(iter(v.values()))
        return x if isinstance(x, list) else [x]
    return v


def month_ranges(y0, y1):
    for y in range(y0, y1 + 1):
        for m in range(1, 13):
            if y == y1 and m >= 11:
                break  # stop before existing 2016-11 data
            a = datetime.date(y, m, 1)
            b = datetime.date(y + (m == 12), m % 12 + 1, 1)
            yield a.strftime("%Y%m%d"), b.strftime("%Y%m%d"), a.strftime("%Y%m")


def pull(rng):
    a, b, tag = rng
    f    = OUT / f"ted_med_{tag}.jsonl"
    done = OUT / f"{tag}.done"
    if done.exists():
        return tag, "skip"
    body = {
        "query": f"(classification-cpv=331* OR classification-cpv=33000000) "
                 f"AND publication-date>={a} AND publication-date<{b}",
        "fields": FIELDS,
        "limit": 250,
        "paginationMode": "ITERATION",
    }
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
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2010
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2016
    threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    rngs = list(month_ranges(y0, y1))
    print(f"Pulling {len(rngs)} months ({y0}-{y1}) with {threads} threads...")
    with ThreadPoolExecutor(threads) as ex:
        for tag, n in ex.map(pull, rngs):
            print(tag, n, flush=True)
    print("Done.")
