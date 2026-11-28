"""Step 19: pull Italy ANAC (Autorità Nazionale Anticorruzione) procurement data.

Italy has 10,758 quiet pair rows but only 3.5% call rate (regional central purchasers
buy for hospitals, fragmenting the signal). Still worth pulling — ANAC publishes
all public contracts as OCDS-format open data.

Source: https://dati.anticorruzione.it/opendata
OCDS dataset: all contracts above threshold, annual files.
MedTech filter: CPV 331*, 33000000.

Output: data_raw/national/italy_YYYY.jsonl

Usage: python 19_pull_italy_anac.py
"""
import json, re, io, pathlib, requests, csv, zipfile

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

# ANAC open data portal
ANAC_API = "https://dati.anticorruzione.it/opendata/api/3/action/package_show?id=contratti-scp"

# Known stable ANAC OCDS URLs (smartcig dataset — all contracts)
ANAC_URLS = {
    2019: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2019.csv",
    2020: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2020.csv",
    2021: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2021.csv",
    2022: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2022.csv",
    2023: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2023.csv",
    2024: "https://dati.anticorruzione.it/opendata/dataset/contratti-scp/resource/smartcig_2024.csv",
}

def cpv4(cpv_str):
    if not cpv_str:
        return None
    c = str(cpv_str).strip().replace("-", "").replace(" ", "")[:8]
    if c.startswith("331") or c.startswith("3300"):
        return c[:4]
    return None

def get_anac_resources():
    """Try to get resource URLs from ANAC API."""
    try:
        r = requests.get(ANAC_API, timeout=30)
        r.raise_for_status()
        resources = r.json().get("result", {}).get("resources", [])
        files = []
        for res in resources:
            url  = res.get("url", "")
            name = res.get("name", "")
            m = re.search(r"(\d{4})", name)
            if m and url.endswith((".csv", ".zip")):
                yr = int(m.group(1))
                if 2018 <= yr <= 2025:
                    files.append((yr, url))
        return sorted(files)
    except Exception:
        return []

def process_year(year, url):
    out_file = OUT / f"italy_{year}.jsonl"
    if (out_file.exists() and out_file.stat().st_size > 500) or out_file.with_suffix(".jsonl.gz").exists():
        print(f"  {year}: already done, skip")
        return

    print(f"  {year}: downloading {url}...")
    try:
        r = requests.get(url, timeout=300)
        r.raise_for_status()
        content_bytes = r.content
    except Exception as e:
        print(f"  {year}: FAILED — {e}")
        return

    # Handle zip
    if url.endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(content_bytes)) as z:
                csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
                content_bytes = z.read(csv_name)
        except Exception as e:
            print(f"  {year}: zip error — {e}")
            return

    content = content_bytes.decode("utf-8-sig", errors="replace")
    n = 0

    try:
        # ANAC smartcig columns (may vary by year):
        # codiceCIG, codiceAusa, cf_amministrazione, denominazione_amministrazione,
        # sezione_regionale, descrizione_oggetto, scelta_contraente, importo_complessivo_gara,
        # n_lotti_componenti, importo_lotto, oggetto_lotto, cpv, stato, data_pubblicazione,
        # data_scadenza_offerta, data_inizio_contratto, data_fine_contratto
        reader = csv.DictReader(io.StringIO(content), delimiter=";")
        with open(out_file, "w", encoding="utf-8") as fh:
            for row in reader:
                cpv_raw = row.get("cpv") or row.get("CPV") or row.get("codice_cpv") or ""
                cpv = cpv4(cpv_raw)
                if not cpv:
                    continue

                buyer = (row.get("denominazione_amministrazione") or
                         row.get("denominazioneAmministrazione") or
                         row.get("stazione_appaltante") or "")
                if not buyer:
                    continue

                pub_date = (row.get("data_pubblicazione") or
                            row.get("dataPubblicazione") or "")[:10]
                if not pub_date or len(pub_date) < 10:
                    pub_date = f"{year}-06-01"

                # ANAC data is award/contract records
                notice_type = "can-standard"

                value = None
                for vk in ["importo_complessivo_gara", "importo_lotto",
                           "importoComplessivoGara", "valore_contratto"]:
                    try:
                        v = row.get(vk, "")
                        value = float(str(v).replace(",", ".").replace(" ", "")) or None
                        if value:
                            break
                    except (TypeError, ValueError):
                        pass

                winner = (row.get("aggiudicatario") or row.get("denominazione_aggiudicatario") or "")
                uid    = row.get("codiceCIG") or row.get("codice_cig") or f"IT-{buyer[:15]}-{pub_date}"

                notice = {
                    "publication-number":    f"IT-{uid}",
                    "publication-date":      pub_date,
                    "notice-type":           notice_type,
                    "notice-subtype":        "anac-it",
                    "buyer-name":            [buyer],
                    "buyer-identifier":      [row.get("cf_amministrazione") or
                                              row.get("codiceAusa") or ""],
                    "buyer-country":         ["IT"],
                    "place-of-performance":  [],
                    "classification-cpv":    [cpv + "0000-0"],
                    "title-proc":            [row.get("descrizione_oggetto") or
                                              row.get("oggetto_lotto") or ""],
                    "contract-duration-end-date-lot": [],
                    "winner-name":           [winner] if winner else [],
                    "winner-identifier":     [],
                    "winner-country":        ["IT"] if winner else [],
                    "received-submissions-type-code": [],
                    "received-submissions-type-val":  [],
                    "tender-value":          [str(value)] if value else [],
                    "tender-value-cur":      ["EUR"] if value else [],
                    "eu-funds-programme-lot": [],
                    "renewal-maximum-lot":    [],
                    "framework-agreement-lot": [],
                    "_source": "anac-it",
                }
                fh.write(json.dumps(notice, ensure_ascii=False) + "\n")
                n += 1

    except Exception as e:
        print(f"  {year}: parse error — {e}")
        return

    print(f"  {year}: {n:,} MedTech notices written")


if __name__ == "__main__":
    resources = get_anac_resources()
    if not resources:
        resources = [(yr, url) for yr, url in ANAC_URLS.items()]

    print(f"Pulling Italy ANAC MedTech data ({len(resources)} years)...")
    for year, url in sorted(resources):
        process_year(year, url)

    print(f"\nDone. Output: {OUT}")
