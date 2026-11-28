"""Step 16: pull Poland e-Zamówienia national procurement portal.

Poland is the largest quiet-pair country (14,256 rows, 14.5% call rate).
Most Polish hospital procurement is published nationally, not on TED.
This script pulls MedTech notices (CPV 331*) from the e-Zamówienia REST API.

API docs: https://ezamowienia.gov.pl/api-swagger-ui
No key required for read-only access. Rate limit: ~10 req/s.

Output: data_raw/national/poland_YYYY.jsonl — same schema as TED jsonl.

Usage: python 16_pull_poland_ezamowienia.py [start_year] [end_year]
Default: 2016 2026
"""
import json, re, time, pathlib, requests
from datetime import date, timedelta

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "https://ezamowienia.gov.pl/mo-board/api/v1"
MEDTECH_CPV_PREFIX = ["331", "3300", "33000000"]

def is_medtech(cpv_list):
    for c in (cpv_list or []):
        s = str(c).strip()
        if s.startswith("331") or s.startswith("33000"):
            return True
    return False

def cpv4(cpv_str):
    c = str(cpv_str).strip().replace("-", "")[:8]
    if c.startswith("331") or c.startswith("3300"):
        return c[:4]
    return None

def norm_name(name):
    if not name:
        return None
    return re.sub(r"\s+", " ", str(name).upper().strip())

def to_notice(item):
    """Convert e-Zamówienia API item to our notice schema."""
    # CPV from item
    cpvs = item.get("cpvCodes") or item.get("cpv") or []
    if isinstance(cpvs, str):
        cpvs = [cpvs]
    cpv_groups = list(set(filter(None, [cpv4(c) for c in cpvs])))
    if not cpv_groups:
        return None

    buyer_name = (item.get("contractingAuthorityName") or
                  item.get("nameOfContractingAuthority") or "")
    if not buyer_name:
        return None

    pub_date = (item.get("publicationDate") or item.get("noticePublicationDate") or "")[:10]
    if not pub_date:
        return None

    notice_type_raw = (item.get("noticeType") or item.get("type") or "").lower()
    if any(x in notice_type_raw for x in ["award", "wynik", "udziel"]):
        notice_type = "can-standard"
    elif any(x in notice_type_raw for x in ["contract", "oglosz", "zamówi"]):
        notice_type = "cn-standard"
    elif any(x in notice_type_raw for x in ["prior", "wstępne", "pin"]):
        notice_type = "pin-only"
    else:
        notice_type = "cn-standard"

    value = None
    try:
        v = item.get("estimatedValue") or item.get("totalValue") or item.get("value")
        value = float(v) if v else None
    except (TypeError, ValueError):
        pass

    winners = []
    for w in (item.get("contractors") or item.get("winners") or []):
        n = w.get("name") or w.get("companyName") or ""
        if n:
            winners.append(n)

    notice_id = (item.get("noticeNumber") or item.get("id") or
                 f"PL-{buyer_name[:20]}-{pub_date}")

    return {
        "publication-number":    f"PL-{notice_id}",
        "publication-date":      pub_date,
        "notice-type":           notice_type,
        "notice-subtype":        "ezamowienia-pl",
        "buyer-name":            [buyer_name],
        "buyer-identifier":      [item.get("contractingAuthorityRegon") or
                                   item.get("regon") or ""],
        "buyer-country":         ["PL"],
        "place-of-performance":  [],
        "classification-cpv":    [c + "0000-0" for c in cpv_groups],
        "title-proc":            [item.get("title") or item.get("subject") or ""],
        "contract-duration-end-date-lot": [],
        "winner-name":           winners,
        "winner-identifier":     [],
        "winner-country":        ["PL"] * len(winners),
        "received-submissions-type-code": [],
        "received-submissions-type-val":  [],
        "tender-value":          [str(value)] if value else [],
        "tender-value-cur":      ["PLN"] if value else [],
        "eu-funds-programme-lot": [True] if item.get("euFunded") else [],
        "renewal-maximum-lot":    [],
        "framework-agreement-lot": ["framework"] if item.get("isFramework") else [],
        "_source": "ezamowienia-pl",
    }

def pull_month(year, month):
    """Pull one calendar month of MedTech notices from e-Zamówienia."""
    start = date(year, month, 1)
    end   = date(year + (month == 12), month % 12 + 1, 1)
    tag   = start.strftime("%Y%m")
    out_f = OUT / f"poland_{tag}.jsonl"
    done  = OUT / f"poland_{tag}.done"

    if done.exists():
        return tag, "skip"

    # e-Zamówienia search endpoint
    # Docs: https://ezamowienia.gov.pl/api-swagger-ui/#/Notices/searchNotices
    params = {
        "cpvCode":        "331",
        "publicationDateFrom": start.isoformat(),
        "publicationDateTo":   end.isoformat(),
        "pageSize":  100,
        "pageNumber": 0,
    }

    n = 0
    with open(out_f, "w", encoding="utf-8") as fh:
        while True:
            for attempt in range(10):
                try:
                    r = requests.get(
                        f"{BASE}/notices/search",
                        params=params,
                        timeout=60,
                        headers={"Accept": "application/json"},
                    )
                    if r.status_code == 200:
                        break
                    time.sleep(2 * (attempt + 1))
                except requests.RequestException:
                    time.sleep(5)
            else:
                return tag, "FAILED"

            data = r.json()
            items = data.get("content") or data.get("notices") or data.get("results") or []
            if isinstance(data, list):
                items = data

            for item in items:
                row = to_notice(item)
                if row:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1

            # Pagination
            total_pages = data.get("totalPages") if isinstance(data, dict) else 1
            if total_pages and params["pageNumber"] < total_pages - 1:
                params["pageNumber"] += 1
                time.sleep(0.1)
            else:
                break

    done.write_text(str(n))
    return tag, n


if __name__ == "__main__":
    import sys
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2016
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026

    print(f"Pulling Poland e-Zamówienia MedTech notices {y0}-{y1}...")
    print("Note: API endpoint and exact parameters may need adjustment.")
    print("Docs: https://ezamowienia.gov.pl/api-swagger-ui")
    print()

    for year in range(y0, y1 + 1):
        for month in range(1, 13):
            if year == 2026 and month > 11:
                break
            tag, n = pull_month(year, month)
            print(f"  {tag}: {n}", flush=True)
            time.sleep(0.1)

    print(f"\nDone. Output: {OUT}")
