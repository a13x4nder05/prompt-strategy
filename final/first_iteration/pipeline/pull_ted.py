"""Pull TED notices: the CPV 33 history, the medtech buyer history and institution notices.

Stages (run with `python run.py <stage>`): pull_ted_history, pull_ted_buyers, pull_ted_institutions.
"""
import datetime, json, pathlib, requests, sys, time
from concurrent.futures import ThreadPoolExecutor


# ----------------------------------------------------------------------------------------------------
# pull_ted_history  (was code/01_pull_ted_history.py)
# ----------------------------------------------------------------------------------------------------
def pull_ted_history():
    """Pull TED history of medical-technology notices (CPV 33*) 2014-2026 (args: first_year last_year), month by month.
Source: TED Search API v3 (public, no key). Output: data_raw/ted/ted_cpv33_YYYYMM.jsonl
Only notice-level fields needed for counting are kept (no contact details).

    Former code/01_pull_ted_history.py."""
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
        with open(f, "w") as fh:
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

    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2018
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    rngs = list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))
    with ThreadPoolExecutor(3) as ex:
        for tag, n in ex.map(pull, rngs): print(tag, n, flush=True)


# ----------------------------------------------------------------------------------------------------
# pull_ted_buyers  (was code/06_pull_ted_buyer_history.py)
# ----------------------------------------------------------------------------------------------------
def pull_ted_buyers():
    """Refinement step 6: pull buyer-level TED history for medtech (CPV 331*, 33000000), Nov 2016 to Nov 2026.

Why: iteration 1 counted calls per NUTS2 region and year. The whiteboard pipeline (step 1 "Out") and the
Viran brief ("spot demand before the tender is published") need the buyer x CPV group as the unit, so the
history has to keep the buyer and the contract fields.

Source: TED Search API v3 (public, no key). Output: data_raw/ted_buyer/ted_med_YYYYMM.jsonl.
Kept: notice ids, dates, type, buyer name and id, place, CPV, procedure, and eForms lot fields (contract
start/end, duration, renewals, framework), winners (company name, id, country), bid counts, value, EU funds
and the procedure title. Never kept: contact persons, e-mails, phones (dataset terms; not needed).
Pre-eForms notices (before about Nov 2023) only carry the basic fields; the eForms fields come back empty.
Usage: python 06_pull_ted_buyer_history.py [first_year] [last_year] [threads]

    Former code/06_pull_ted_buyer_history.py."""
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
        with open(f, "w") as fh:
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


    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2016
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    rngs = list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        for tag, n in ex.map(pull, rngs):
            print(tag, n, flush=True)


# ----------------------------------------------------------------------------------------------------
# pull_ted_calls  (new, for whiteboard step 6)
# ----------------------------------------------------------------------------------------------------
CALL_FIELDS = ["publication-number", "publication-date", "notice-type", "notice-subtype", "notice-version",
               "procedure-identifier", "procedure-type", "buyer-name", "buyer-country", "classification-cpv",
               "title-proc", "description-proc", "identifier-lot", "title-lot", "description-lot",
               "main-classification-lot", "estimated-value-lot", "estimated-value-cur-lot", "estimated-value-proc",
               "estimated-value-cur-proc", "award-criterion-type-lot", "award-criterion-name-lot",
               "award-criterion-number-weight-lot", "award-criterion-number-lot", "selection-criterion-lot",
               "selection-criterion-description-lot", "selection-criterion-used-lot",
               "deadline-receipt-tender-date-lot", "framework-agreement-lot", "renewal-maximum-lot",
               "duration-period-value-lot", "duration-period-unit-lot", "sme-lot", "green-procurement-criteria-lot",
               "eu-funds-programme-lot", "option-description-lot"]
CALL_TEXT_CAP = 1500   # characters kept per text value (descriptions can be pages long)


def pull_ted_calls():
    """Whiteboard step 6 input: the CONTENT of eForms medtech calls and PINs (Nov 2023 on), which the buyer pull
does not keep: lots (identifier, title, description, CPV, estimated value), award criteria (type, name, weight),
selection criteria (type and description), tender deadline, framework, renewals, duration, SME suitability, green
criteria, EU funds, options, and the procedure identifier and notice version (exact grouping of re-versions).

Source: TED Search API v3 (public, no key). Query: CPV 331* or 33000000, notice types cn-* and pin-*.
Output: data_raw/ted_calls/ted_calls_YYYYMM.jsonl (gzipped before committing: `gzip data_raw/ted_calls/*.jsonl`,
since raw months reach 107 MB, over GitHub's file limit; the loader reads both). Multilingual text keeps the first language TED returns, cut
to CALL_TEXT_CAP characters. No contact details are requested. Usage: [first YYYYMM] [last YYYYMM] [threads]."""
    OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "ted_calls"
    OUT.mkdir(parents=True, exist_ok=True)
    URL = "https://api.ted.europa.eu/v3/notices/search"
    TYPES = "(cn-standard cn-social cn-desg pin-only pin-rtl pin-cfc-standard pin-cfc-social pin-buyer pin-tran)"

    def first_lang(v):
        if isinstance(v, dict) and v:
            x = next(iter(v.values()))
            x = x if isinstance(x, list) else [x]
            return [s[:CALL_TEXT_CAP] if isinstance(s, str) else s for s in x]
        return v

    def months(a, b):
        y, m = int(a[:4]), int(a[4:])
        while (y, m) <= (int(b[:4]), int(b[4:])):
            s = datetime.date(y, m, 1)
            e = datetime.date(y + (m == 12), m % 12 + 1, 1)
            yield s.strftime("%Y%m%d"), e.strftime("%Y%m%d"), s.strftime("%Y%m")
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)

    def pull(rng):
        a, b, tag = rng
        f, done = OUT / f"ted_calls_{tag}.jsonl", OUT / f"{tag}.done"
        if done.exists() or f.with_suffix(".jsonl.gz").exists():   # the months in git are gzipped
            return tag, "skip"
        body = {"query": f"(classification-cpv=331* OR classification-cpv=33000000) AND notice-type IN {TYPES} "
                         f"AND publication-date>={a} AND publication-date<{b}",
                "fields": CALL_FIELDS, "limit": 100, "paginationMode": "ITERATION"}
        n = 0
        with open(f, "w") as fh:
            while True:
                for attempt in range(60):
                    try:
                        r = requests.post(URL, json=body, timeout=180)
                        if r.status_code == 200:
                            break
                        time.sleep(2 if r.status_code == 429 else 5 * min(attempt + 1, 6))
                    except requests.RequestException:
                        time.sleep(5 * min(attempt + 1, 6))
                else:
                    return tag, "FAILED"
                d = r.json()
                ns = d.get("notices", [])
                for x in ns:
                    x.pop("links", None)
                    for k, v in list(x.items()):
                        if isinstance(v, dict):
                            x[k] = first_lang(v)
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
                n += len(ns)
                tok = d.get("iterationNextToken")
                if not ns or not tok:
                    break
                body["iterationNextToken"] = tok
        done.write_text(str(n))
        return tag, n

    a = sys.argv[1] if len(sys.argv) > 1 else "202311"
    b = sys.argv[2] if len(sys.argv) > 2 else "202611"
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as ex:
        for tag, n in ex.map(pull, list(months(a, b))):
            print(tag, n, flush=True)


# ----------------------------------------------------------------------------------------------------
# pull_ted_institutions  (was code/10_pull_ted_institution_activity.py)
# ----------------------------------------------------------------------------------------------------
def pull_ted_institutions():
    """Quiet-pairs study, step 10: pull what hospitals buy besides medtech, as institution-level signals.

Three CPV families that plausibly come BEFORE a medtech call by the same buyer:
  45215*  construction of health and social facilities (new wards and buildings need equipment 1-3 years later)
  50421*  repair and maintenance of medical equipment (old devices kept alive; or service contracts that end)
  48814*  medical information systems (digital programmes, often with equipment and EU money)
Also keeps the buyer type fields (buyer-legal-type, main-activity), which the medtech pull did not.

Source: TED Search API v3 (public, no key), Nov 2016 to Nov 2026. Output: data_raw/ted_inst/ted_inst_YYYYMM.jsonl.
No contact details are kept. Usage: python 10_pull_ted_institution_activity.py [first_year] [last_year] [threads]

    Former code/10_pull_ted_institution_activity.py."""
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
        with open(f, "w") as fh:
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


    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2016
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    with ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 3) as ex:
        for tag, n in ex.map(pull, list(month_ranges(y0, y1, 11 if y1 == 2026 else 12))):
            print(tag, n, flush=True)


# ----------------------------------------------------------------------------------------------------
# pull_buyer_addresses  (new: buyer addresses for the dashboard map)
# ----------------------------------------------------------------------------------------------------
def pull_buyer_addresses():
    """Street, postcode and city of every buyer with a predicted 2027 tender, from its latest TED notices.

Source: TED Search API v3 (public, no key): eForms organisation-street/post-code/city-buyer, and the legacy
buyer-city for older notices. Up to 3 notices per buyer, latest first (the buyer's own medtech notices, else the
evidence notices behind its signals). Only the buyer's postal address is kept: no contact persons, e-mails or
phones. Output: data_raw/ted_buyer_address/addresses.jsonl (one line per buyer; reruns skip buyers done).
About 5 minutes."""
    import pandas as pd
    from pipeline.panel import norm_name
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    OUT = ROOT / "data_raw" / "ted_buyer_address"
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "addresses.jsonl"
    done = set()
    if out.exists():
        done = {json.loads(l)["buyer"] for l in out.open()}
    from pipeline.common import RESULTS
    t = pd.read_csv(RESULTS / "step5" / "step5_tenders_2027.csv", usecols=["buyer", "buyer_name", "tender_id", "evidence_urls"])
    n = pd.read_parquet(ROOT / "data" / "ted_buyer_notices.parquet", columns=["pubno", "pub", "buyer"])
    n = n[n.buyer.isin(t.buyer)].sort_values("pub", ascending=False)
    own = n.groupby("buyer").pubno.apply(lambda s: list(dict.fromkeys(s))[:3]).to_dict()
    ev = {}
    for r in t.itertuples():
        urls = r.evidence_urls.split() if isinstance(r.evidence_urls, str) else []
        ev.setdefault(r.buyer, []).extend(u.rsplit("/", 1)[-1] for u in urls if "ted.europa.eu" in u)
    names = dict(zip(t.buyer, t.buyer_name))
    todo = [b for b in names if b not in done]
    cand = {b: (own.get(b) or list(dict.fromkeys(ev.get(b, [])))[:3]) for b in todo}
    URL = "https://api.ted.europa.eu/v3/notices/search"
    FIELDS = ["organisation-name-buyer", "organisation-street-buyer", "organisation-post-code-buyer",
              "organisation-city-buyer", "organisation-country-buyer", "buyer-name", "buyer-city"]
    pubs = sorted({p for ps in cand.values() for p in ps})
    got = {}
    for i in range(0, len(pubs), 50):
        body = {"query": f"publication-number IN ({' '.join(pubs[i:i + 50])})", "fields": FIELDS, "limit": 250}
        for attempt in range(6):
            try:
                r = requests.post(URL, json=body, timeout=120)
                if r.status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(5 * (attempt + 1))
        else:
            print("batch failed", i, flush=True)
            continue
        for x in r.json().get("notices", []):
            got[x["publication-number"]] = x
        print(f"{min(i + 50, len(pubs))}/{len(pubs)} notices", flush=True)

    def first_lang(v):
        if isinstance(v, dict):
            for vals in v.values():
                return vals
        return v if isinstance(v, list) else []

    def address(buyer, x):
        orgs = [norm_name(s) for s in first_lang(x.get("organisation-name-buyer"))]
        want = buyer.split("|", 1)[1]
        k = orgs.index(want) if want in orgs else 0
        pick = lambda f: (x.get(f) or [None] * (k + 1))[k] if len(x.get(f) or []) > k else None
        city = pick("organisation-city-buyer") or next(iter(first_lang(x.get("buyer-city"))), None)
        return {"street": pick("organisation-street-buyer"), "postcode": pick("organisation-post-code-buyer"), "city": city}

    with out.open("a") as fh:
        for b in todo:
            rec = {"buyer": b, "name": names[b], "street": None, "postcode": None, "city": None, "pubno": None}
            for p in cand[b]:
                if p in got:
                    a = address(b, got[p])
                    if a["city"] or a["postcode"]:
                        rec.update(a, pubno=p)
                        if a["street"]:
                            break
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    rows = [json.loads(l) for l in out.open()]
    print(f"{len(rows)} buyers: {sum(bool(r['street']) for r in rows)} with a street, "
          f"{sum(bool(r['city']) for r in rows)} with a city")
