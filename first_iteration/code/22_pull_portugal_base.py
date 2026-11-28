"""Step 22: pull Portugal BASE portal procurement data.

Base: https://base.gov.pt/base4/rest/contratos
No API key required. Returns JSON with pagination.
MedTech CPV: 331* categories.

Output: data_raw/national/portugal_YYYY.jsonl
"""
import json, re, pathlib, time, requests

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

BASE_URL = "https://base.gov.pt/base4/rest/contratos"
MEDTECH_RE = re.compile(r"^(331|3300)")

HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)",
}


def fetch_page(offset, page_size=50):
    for attempt in range(5):
        try:
            r = requests.get(
                BASE_URL,
                params={
                    "adjudicationType": "",
                    "page": offset // page_size,
                    "pageSize": page_size,
                },
                headers=HEADERS,
                timeout=30,
            )
            if r.status_code == 200:
                return r.json()
            time.sleep(2 ** attempt)
        except requests.RequestException as e:
            time.sleep(2 ** attempt)
    return None


def fetch_cpv_page(cpv_prefix, page, page_size=50):
    """Fetch contracts for a CPV prefix."""
    for attempt in range(4):
        try:
            r = requests.get(
                BASE_URL,
                params={
                    "cpvDesignation": cpv_prefix,
                    "page": page,
                    "size": page_size,
                },
                headers=HEADERS,
                timeout=30,
            )
            if r.status_code == 200:
                return r.json()
            time.sleep(2 ** attempt)
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def contract_to_notice(c):
    if not isinstance(c, dict):
        return None

    cpv = str(c.get("cpvs") or c.get("cpv") or c.get("cpvDesignation") or "").strip()
    # Try to extract CPV code from string like "33100000 - Medical equipments"
    cpv_code = re.search(r"(\d{8})", cpv)
    if cpv_code:
        cpv = cpv_code.group(1)
    if not MEDTECH_RE.match(cpv[:4] if len(cpv) >= 4 else ""):
        return None

    contract_id = str(c.get("id") or c.get("contractId") or "").strip()
    if not contract_id:
        return None

    buyer = str(c.get("contractingEntity") or c.get("acquisitionEntity") or
                c.get("acquisitionEntityName") or "").strip()
    if not buyer:
        return None

    buyer_id = str(c.get("contractingEntityId") or c.get("acquisitionEntityId") or "").strip()

    pub_date = str(c.get("publicationDate") or c.get("signingDate") or
                   c.get("contractDate") or "")[:10]
    if not pub_date or len(pub_date) < 10:
        return None

    winner = str(c.get("contracted") or c.get("contractor") or c.get("contractedName") or "").strip()
    winner_id = str(c.get("contractedId") or c.get("contractorId") or "").strip()

    value = None
    for vk in ["initialContractualPrice", "globalPrice", "contractualPrice", "price"]:
        try:
            v = float(c.get(vk) or 0)
            if v > 0:
                value = v
                break
        except (TypeError, ValueError):
            pass

    cpv8 = (cpv[:8] + "00000000")[:8]

    return {
        "publication-number":    f"PT-{contract_id}",
        "publication-date":      pub_date,
        "notice-type":           "can-standard",
        "notice-subtype":        "base-pt",
        "buyer-name":            [buyer],
        "buyer-identifier":      [buyer_id] if buyer_id else [],
        "buyer-country":         ["PT"],
        "place-of-performance":  [],
        "classification-cpv":    [cpv8],
        "title-proc":            [str(c.get("description") or c.get("objectDescription") or "")[:200]],
        "contract-duration-end-date-lot": [],
        "winner-name":           [winner] if winner else [],
        "winner-identifier":     [winner_id] if winner_id else [],
        "winner-country":        ["PT"] if winner else [],
        "received-submissions-type-code": [],
        "received-submissions-type-val":  [str(c.get("numberOfTenders") or "")],
        "tender-value":          [str(value)] if value else [],
        "tender-value-cur":      ["EUR"] if value else [],
        "eu-funds-programme-lot": [],
        "renewal-maximum-lot":    [],
        "framework-agreement-lot": [],
        "_source": "base-pt",
    }


def pull_all():
    # Portugal BASE uses a search endpoint with CPV filter
    # Try fetching by CPV group
    cpv_groups = ["3310", "3311", "3312", "3313", "3314", "3315",
                  "3316", "3317", "3318", "3319", "3300"]

    all_notices = {}  # publication-number -> notice

    for cpv_grp in cpv_groups:
        print(f"  CPV {cpv_grp}...", end=" ", flush=True)
        page = 0
        grp_count = 0
        while True:
            data = fetch_cpv_page(cpv_grp, page)
            if not data:
                break
            contracts = (data if isinstance(data, list) else
                        data.get("items") or data.get("contracts") or
                        data.get("results") or data.get("content") or [])
            if not contracts:
                break
            for c in contracts:
                n = contract_to_notice(c)
                if n:
                    k = n["publication-number"]
                    if k not in all_notices:
                        all_notices[k] = n
                        grp_count += 1
            # Check if there's a next page
            total = (data.get("totalElements") or data.get("total") or
                     data.get("count") or 0 if isinstance(data, dict) else 0)
            page_size = 50
            if isinstance(data, list) and len(data) < page_size:
                break
            if isinstance(data, dict):
                if not data.get("hasMore") and total and (page + 1) * page_size >= total:
                    break
                if len(contracts) < page_size:
                    break
            page += 1
            time.sleep(0.3)
        print(f"{grp_count} notices")

    # Group by year and write
    by_year = {}
    for n in all_notices.values():
        yr = n["publication-date"][:4]
        by_year.setdefault(yr, []).append(n)

    total = 0
    for yr, rows in sorted(by_year.items()):
        out_f = OUT / f"portugal_{yr}.jsonl"
        with open(out_f, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {yr}: {len(rows):,} notices")
        total += len(rows)

    print(f"\nTotal Portugal: {total:,} notices")


if __name__ == "__main__":
    print("Pulling Portugal BASE procurement data (MedTech CPV 331*)...")
    pull_all()
    print(f"Output: {OUT}")
