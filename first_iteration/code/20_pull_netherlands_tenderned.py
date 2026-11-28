"""Step 20: pull Netherlands TenderNed national procurement portal.

Netherlands has 1,602 quiet pair rows, 9.9% call rate.
TenderNed is the Dutch national procurement platform, with a clean REST API.

API: https://www.tenderned.nl/papi/tenderned-rs-tns/v2/publicaties
CPV MedTech: 331*, queried per CPV group.
No API key required.

Output: data_raw/national/netherlands_YYYY.jsonl

Usage: python 20_pull_netherlands_tenderned.py
"""
import json, re, time, pathlib, requests
from datetime import date

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "https://www.tenderned.nl/papi/tenderned-rs-tns/v2/publicaties"

# TenderNed uses full 8-digit CPV codes with check digit
MEDTECH_CPVS = [
    "33100000-1", "33110000-4", "33111000-7", "33112000-0", "33113000-3",
    "33115000-7", "33120000-7", "33130000-0", "33140000-3", "33141000-0",
    "33150000-6", "33160000-9", "33170000-2", "33180000-5", "33190000-8",
]

NOTICE_TYPE_MAP = {
    "AGO": "can-standard",   # Aankondiging gegunde opdracht = contract award
    "AO":  "cn-standard",    # Aankondiging opdracht = contract notice
    "VI":  "pin-only",        # Vooraankondiging = prior information notice
    "WIJ": "corr",            # Wijziging = modification
}

def cpv4(cpv_full):
    return str(cpv_full).replace("-","")[:4]

def pull_cpv(cpv_code, page_size=100):
    """Pull all notices for one CPV code."""
    rows = []
    page = 0
    while True:
        for attempt in range(5):
            try:
                r = requests.get(
                    BASE,
                    params={
                        "cpvCodes": cpv_code,
                        "pageSize": page_size,
                        "page": page,
                    },
                    headers={"Accept": "application/json"},
                    timeout=30,
                )
                if r.status_code == 200:
                    break
                time.sleep(2)
            except requests.RequestException:
                time.sleep(3)
        else:
            break

        d = r.json()
        items = d.get("content", [])
        if not items:
            break

        for item in items:
            pub_date = (item.get("publicatieDatum") or "")[:10]
            if not pub_date:
                continue

            notice_type_code = (item.get("typePublicatie") or {}).get("code", "AO")
            notice_type = NOTICE_TYPE_MAP.get(notice_type_code, "cn-standard")

            buyer = item.get("opdrachtgeverNaam") or ""
            if not buyer:
                continue

            cpv_grp = cpv4(cpv_code)

            row = {
                "publication-number":    f"NL-{item.get('publicatieId', '')}",
                "publication-date":      pub_date,
                "notice-type":           notice_type,
                "notice-subtype":        "tenderned-nl",
                "buyer-name":            [buyer],
                "buyer-identifier":      [],
                "buyer-country":         ["NL"],
                "place-of-performance":  [],
                "classification-cpv":    [cpv_code],
                "title-proc":            [item.get("aanbestedingNaam") or ""],
                "contract-duration-end-date-lot": [],
                "winner-name":           [],
                "winner-identifier":     [],
                "winner-country":        [],
                "received-submissions-type-code": [],
                "received-submissions-type-val":  [],
                "tender-value":          [],
                "tender-value-cur":      [],
                "eu-funds-programme-lot": [],
                "renewal-maximum-lot":    [],
                "framework-agreement-lot": [],
                "_source": "tenderned-nl",
            }
            rows.append(row)

        total_pages = d.get("totalPages") or 1
        page += 1
        if page >= total_pages:
            break
        time.sleep(0.2)

    return rows


if __name__ == "__main__":
    all_rows = []
    for cpv in MEDTECH_CPVS:
        print(f"  Pulling CPV {cpv}...", end=" ", flush=True)
        rows = pull_cpv(cpv)
        print(f"{len(rows)} notices")
        all_rows.extend(rows)
        time.sleep(0.5)

    # Deduplicate by publication-number
    seen = set()
    deduped = []
    for r in all_rows:
        k = r["publication-number"]
        if k not in seen:
            seen.add(k)
            deduped.append(r)

    # Group by year and write
    by_year = {}
    for r in deduped:
        yr = r["publication-date"][:4]
        by_year.setdefault(yr, []).append(r)

    total = 0
    for yr, rows in sorted(by_year.items()):
        out_file = OUT / f"netherlands_{yr}.jsonl"
        with open(out_file, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {yr}: {len(rows):,} notices written")
        total += len(rows)

    print(f"\nTotal: {total:,} Netherlands MedTech notices")
    print(f"Output: {OUT}")
