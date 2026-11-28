"""Step 18: pull Romania SEAP (Sistemul Electronic de Achizitii Publice).

Romania has 8,844 quiet pair rows, 13.3% call rate — second highest after Poland.
SEAP publishes all public procurement via open data CSV exports.

Source: https://data.gov.ro/dataset/achizitii-publice
Format: annual CSV files with all contracts.
MedTech filter: CPV 331*, 33000000.

Output: data_raw/national/romania_YYYY.jsonl

Usage: python 18_pull_romania_seap.py
"""
import json, re, io, pathlib, requests, csv

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

# Romania open data portal — annual procurement CSVs
# https://data.gov.ro/dataset/achizitii-publice
SEAP_DATASET_API = "https://data.gov.ro/api/3/action/package_show?id=achizitii-publice"

def cpv4(cpv_str):
    if not cpv_str:
        return None
    c = str(cpv_str).strip().replace("-", "").replace(" ", "")[:8]
    if c.startswith("331") or c.startswith("3300"):
        return c[:4]
    return None

def get_resource_urls():
    print("Fetching Romania SEAP resource list...")
    try:
        r = requests.get(SEAP_DATASET_API, timeout=30)
        r.raise_for_status()
        resources = r.json().get("result", {}).get("resources", [])
        files = []
        for res in resources:
            url   = res.get("url", "")
            name  = res.get("name", "") or res.get("description", "")
            m = re.search(r"(\d{4})", name)
            if m and (url.endswith(".csv") or url.endswith(".zip")):
                yr = int(m.group(1))
                if 2016 <= yr <= 2026:
                    files.append((yr, url))
        return sorted(files)
    except Exception as e:
        print(f"  API failed: {e}, using fallback URLs")
        return []

def process_csv(year, url):
    out_file = OUT / f"romania_{year}.jsonl"
    if (out_file.exists() and out_file.stat().st_size > 500) or out_file.with_suffix(".jsonl.gz").exists():
        print(f"  {year}: already done, skip")
        return

    print(f"  {year}: downloading {url}...")
    try:
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        content = r.content.decode("utf-8-sig", errors="replace")
    except Exception as e:
        print(f"  {year}: FAILED — {e}")
        return

    n = 0
    try:
        reader = csv.DictReader(io.StringIO(content))
        with open(out_file, "w", encoding="utf-8") as fh:
            for row in reader:
                # Try multiple CPV column names
                cpv_raw = (row.get("CPVCode") or row.get("cpvCode") or
                           row.get("cpv_code") or row.get("Cod CPV") or
                           row.get("CodCPV") or "")
                cpv = cpv4(cpv_raw)
                if not cpv:
                    continue

                buyer = (row.get("ContractingAuthorityName") or
                         row.get("contractingAuthorityName") or
                         row.get("Autoritate contractanta") or
                         row.get("denumire_ac") or "")
                if not buyer:
                    continue

                pub_date = (row.get("PublicationDate") or row.get("publicationDate") or
                            row.get("Data publicarii") or row.get("data_publicarii") or
                            row.get("ContractDate") or "")[:10]
                if not pub_date or len(pub_date) < 10:
                    pub_date = f"{year}-06-01"

                ntype_raw = (row.get("ContractType") or row.get("NoticeType") or
                             row.get("TipAnunt") or "").lower()
                if any(x in ntype_raw for x in ["award", "atrib", "rezultat"]):
                    notice_type = "can-standard"
                elif any(x in ntype_raw for x in ["prior", "prealabil", "intentie"]):
                    notice_type = "pin-only"
                else:
                    notice_type = "cn-standard"

                value = None
                try:
                    v = (row.get("ContractValue") or row.get("EstimatedValue") or
                         row.get("Valoare") or row.get("valoare") or "")
                    value = float(str(v).replace(",", "").replace(" ", "")) or None
                except (TypeError, ValueError):
                    pass

                winner = (row.get("SupplierName") or row.get("supplierName") or
                          row.get("Furnizor") or row.get("denumire_of") or "")

                uid = (row.get("ContractID") or row.get("contractId") or
                       row.get("CUI") or f"RO-{buyer[:15]}-{pub_date}-{cpv}")

                notice = {
                    "publication-number":    f"RO-{uid}",
                    "publication-date":      pub_date,
                    "notice-type":           notice_type,
                    "notice-subtype":        "seap-ro",
                    "buyer-name":            [buyer],
                    "buyer-identifier":      [row.get("ContractingAuthorityID") or
                                              row.get("CUI_AC") or ""],
                    "buyer-country":         ["RO"],
                    "place-of-performance":  [],
                    "classification-cpv":    [cpv + "0000-0"],
                    "title-proc":            [row.get("ContractTitle") or
                                              row.get("Obiect") or ""],
                    "contract-duration-end-date-lot": [],
                    "winner-name":           [winner] if winner else [],
                    "winner-identifier":     [],
                    "winner-country":        ["RO"] if winner else [],
                    "received-submissions-type-code": [],
                    "received-submissions-type-val":  [],
                    "tender-value":          [str(value)] if value else [],
                    "tender-value-cur":      ["RON"] if value else [],
                    "eu-funds-programme-lot": [],
                    "renewal-maximum-lot":    [],
                    "framework-agreement-lot": [],
                    "_source": "seap-ro",
                }
                fh.write(json.dumps(notice, ensure_ascii=False) + "\n")
                n += 1

    except Exception as e:
        print(f"  {year}: parse error — {e}")
        return

    print(f"  {year}: {n:,} MedTech notices written")


if __name__ == "__main__":
    resources = get_resource_urls()
    if not resources:
        # Fallback: try direct ANAF/SEAP open data URLs
        print("Trying fallback SEAP URLs...")
        resources = [
            (yr, f"https://data.gov.ro/dataset/achizitii-publice/resource/achizitii_{yr}.csv")
            for yr in range(2016, 2026)
        ]

    print(f"Found {len(resources)} annual files")
    for year, url in resources:
        process_csv(year, url)

    print(f"\nDone. Output: {OUT}")
