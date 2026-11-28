"""Step 16: pull medtech tenders from OpenTender (DIGIWHIST), to find the national-only tenders TED misses.

Why: everything so far is TED, so it only sees tenders above the EU thresholds (or ones buyers chose to send
to TED). The whiteboard lists OpenTender as the source for "long buyer histories incl. national
below-threshold portals" and the iteration-1 caveat says the counts are "TED notices, not national-only
tenders". OpenTender merges TED with national portals per country.

Source: the OCP Data Registry copy of OpenTender, one publication per country, one JSONL file per year
(https://data.open-contracting.org/en/publication/<id>/download?name=<year>.jsonl.gz). No key.
Licence: CC BY-NC-SA 4.0 (research and the hackathon are fine; not for commercial use).

Scope: same medtech scope as step 6 (any item CPV 331* or 33000000). Countries: the EU/EEA ones plus
Switzerland. Left out: the UK (left TED at Brexit, dropped in step 7), the EU institutions and the
OpenTender copy of TED (we have TED directly), Georgia, North Macedonia and Serbia (not in the TED panel).
Years: 2016 to the last year each country has, so the panel's 2018 cutoffs have two years of history.

Each record gets a `source` label from its document links and tender id:
  ted       a TED link or a TED notice id (YYYY/S NNN-NNNNNN): already in our TED pull, or could be
  national  links only to a national portal (e.g. dati.anticorruzione.it for Italy)
  none      no links; decided later by matching against the TED pull (step 17)
Kept: ids, dates, title, CPVs, value, procedure, tender and contract periods, lots and bids counts, award
dates, values and supplier names, buyer id, name and address (country, region, town). Never kept: contact
points (names, e-mails, phones), as the dataset terms require.

Output: data_raw/opentender/<cc>_<year>.jsonl.gz (medtech only) and data_raw/opentender/source_counts.csv
(all records and medtech records per country, year and source, to see which countries have national data).
Usage: python 16_pull_opentender.py [threads]"""
import csv, gzip, json, pathlib, re, sys, time, collections, requests
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data_raw" / "opentender"
TMP = OUT / "_tmp"
OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(exist_ok=True)
REG = "https://data.open-contracting.org/en/publication/{pid}/download?name={year}.jsonl.gz"

# OCP registry publication id per country (OpenTender copies), checked Nov 2026.
PUBS = {"CZ": 12, "BG": 44, "HR": 45, "AT": 46, "BE": 47, "CY": 48, "DK": 49, "EE": 50, "FI": 51, "DE": 53,
        "FR": 54, "GR": 55, "HU": 56, "IS": 57, "IE": 58, "LV": 60, "LT": 68, "LU": 69, "MT": 70, "NL": 71,
        "NO": 72, "PL": 73, "PT": 74, "RO": 75, "IT": 87, "SK": 88, "ES": 89, "SE": 90, "CH": 91, "SI": 93}
YEARS = range(2016, 2026)
TED_ID = re.compile(r"^\d{4}/S \d+-\d+")


def medtech(cpvs):
    return any(c.startswith("331") or c == "33000000" for c in cpvs)


def domain(u):
    m = re.match(r"https?://([^/]+)", u or "")
    return m.group(1).lower() if m else None


def slim(r):
    """Keep what the panel needs; drop every contact point."""
    t = r.get("tender") or {}
    cpvs = sorted({((it.get("classification") or {}).get("id") or "").split("-")[0]
                   for it in t.get("items") or []} - {""})   # some portals add the CPV check digit ("-8")
    docs = [d for d in t.get("documents") or []]
    awards = r.get("awards") or []
    adocs = [d for a in awards for d in a.get("documents") or []]
    doms = sorted({domain(d.get("url")) for d in docs + adocs} - {None})
    tid = t.get("id") or ""
    source = "ted" if (TED_ID.match(tid) or any("ted.europa.eu" in d for d in doms)) else (
        "national" if doms else "none")
    buyer = r.get("buyer") or {}
    addr = {}
    for p in r.get("parties") or []:
        if p.get("id") == buyer.get("id") or "buyer" in (p.get("roles") or []):
            a = p.get("address") or {}
            addr = {k: a.get(k) for k in ("countryName", "region", "locality", "postalCode")}
            break
    pubs = sorted({(d.get("datePublished") or "")[:10] for d in docs if d.get("datePublished")})
    return {
        "ocid": r.get("ocid"), "date": (r.get("date") or "")[:10], "tender_id": tid, "source": source,
        "domains": doms, "doc_pub_dates": pubs,
        "doc_types": sorted({d.get("documentType") for d in docs + adocs} - {None}),
        "title": t.get("title"), "cpvs": cpvs,
        "value": (t.get("value") or {}).get("amount"), "currency": (t.get("value") or {}).get("currency"),
        "method": t.get("procurementMethod"), "method_details": t.get("procurementMethodDetails"),
        "category": t.get("mainProcurementCategory"),
        "tender_end": ((t.get("tenderPeriod") or {}).get("endDate") or "")[:10] or None,
        "contract_days": (t.get("contractPeriod") or {}).get("durationInDays"),
        "n_lots": len(t.get("lots") or []), "n_bids": len(((r.get("bids") or {}).get("details")) or []),
        "buyer_id": buyer.get("id"), "buyer_name": buyer.get("name"), "buyer_addr": addr,
        "awards": [{"date": (a.get("date") or "")[:10] or None,
                    "value": (a.get("value") or {}).get("amount"),
                    "suppliers": [s.get("name") for s in a.get("suppliers") or []],
                    "lots": a.get("relatedLots")} for a in awards],
    }


def get(url, path):
    for attempt in range(8):
        try:
            with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
                if r.status_code == 404:
                    return False
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(int(r.headers.get("Retry-After", 20 * (attempt + 1))))
                    continue
                r.raise_for_status()
                with open(path, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            return True
        except (requests.RequestException, OSError):
            time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def pull(job):
    cc, year = job
    out, done = OUT / f"{cc}_{year}.jsonl.gz", OUT / f"{cc}_{year}.done"
    if done.exists():
        return cc, year, "skip", None
    tmp = TMP / f"{cc}_{year}.jsonl.gz"
    if not get(REG.format(pid=PUBS[cc], year=year), tmp):
        done.write_text("missing\n")
        return cc, year, "missing", None
    counts = collections.Counter()
    try:
        with gzip.open(tmp, "rt") as fh, gzip.open(out, "wt") as fo:
            for line in fh:
                r = json.loads(line)
                s = slim(r)
                med = medtech(s["cpvs"])
                counts[("all", s["source"])] += 1
                if med:
                    counts[("medtech", s["source"])] += 1
                    fo.write(json.dumps(s, ensure_ascii=False) + "\n")
    except (EOFError, gzip.BadGzipFile, json.JSONDecodeError) as e:   # truncated download: retry next run
        tmp.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        return cc, year, f"bad file ({e.__class__.__name__})", None
    tmp.unlink(missing_ok=True)
    done.write_text(json.dumps({f"{a}|{b}": n for (a, b), n in counts.items()}) + "\n")
    return cc, year, "ok", counts


def main():
    threads = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    jobs = [(cc, y) for cc in PUBS for y in YEARS]
    with ThreadPoolExecutor(threads) as ex:
        for cc, year, status, counts in ex.map(pull, jobs):
            med = sum(n for (a, _), n in (counts or {}).items() if a == "medtech")
            print(f"{cc} {year} {status} medtech={med}", flush=True)
    rows = []
    for cc, y in jobs:
        d = OUT / f"{cc}_{y}.done"
        if d.exists() and d.read_text().strip() not in ("", "missing"):
            for k, n in json.loads(d.read_text()).items():
                scope, source = k.split("|")
                rows.append({"country": cc, "year": y, "scope": scope, "source": source, "records": n})
    with open(OUT / "source_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["country", "year", "scope", "source", "records"])
        w.writeheader()
        w.writerows(rows)
    print("wrote", OUT / "source_counts.csv", len(rows), "rows")


if __name__ == "__main__":
    main()
