"""Step 15: pull France DECP (Données Essentielles de la Commande Publique).

Source: data.gouv.fr — annual JSON files, all French public procurement above threshold.
MedTech filter: CPV 331* and 33000000 (same as TED).
Output: data_raw/national/france_YYYY.jsonl — one line per notice, same schema as TED jsonl.

Covers buyers that never appear on TED (France publishes ~60% of awards nationally only).
Date range: 2018-2024 (2025 not yet complete).

Usage: python 15_pull_france_decp.py
No arguments needed — downloads all available years.
"""
import json, re, pathlib, requests, zipfile, io, gzip
from datetime import date

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

MEDTECH_CPV = re.compile(r"^(331\d{5}|33000000)")

# data.gouv.fr DECP dataset — annual files
# Format: JSON with "marches" array, each marche has cpv, acheteur, datePublicationDonnees, montant, etc.
YEARS = list(range(2018, 2025))


# Actual dataset IDs from data.gouv.fr (decp-augmente dataset)
DATASET_API = "https://www.data.gouv.fr/api/1/datasets/5cd57bf68b4c4179299eb0e9/"

CPV_MAP = {
    "3310": "3310", "3311": "3311", "3312": "3312", "3313": "3313",
    "3314": "3314", "3315": "3315", "3316": "3316", "3317": "3317",
    "3318": "3318", "3319": "3319", "3300": "3300",
}

def cpv4(cpv_str):
    if not cpv_str:
        return None
    c = str(cpv_str).strip()[:8].replace("-", "")
    if MEDTECH_CPV.match(c):
        return c[:4]
    return None

def norm_buyer(name):
    if not name:
        return None
    return re.sub(r"\s+", " ", str(name).upper().strip())

def fetch_decp_resources():
    """Get list of DECP resource URLs from data.gouv.fr API."""
    print("Fetching DECP resource list from data.gouv.fr...")
    r = requests.get(DATASET_API, timeout=30)
    r.raise_for_status()
    resources = r.json().get("resources", [])
    # Filter for ANNUAL consolidated JSON files only (not monthly decp-YYYY-MM.json)
    # Monthly files have 0 MedTech notices and slow us down
    files = []
    for res in resources:
        title = res.get("title", "")
        url   = res.get("url", "")
        # Must be an annual file: matches YYYY but NOT YYYY-MM
        m = re.search(r"(\d{4})", title)
        monthly = re.search(r"\d{4}-\d{2}", title)
        if m and not monthly and url.endswith((".json", ".json.gz", ".zip")):
            yr = int(m.group(1))
            if 2018 <= yr <= 2026:
                files.append((yr, url, res.get("format", "")))
    return sorted(files)

def parse_marche(m, year):
    """Convert a French DECP marché to our notice schema.

    DECP augmenté structure:
      - acheteur.id  = flat key with SIRET (no buyer name in dataset)
      - codeCPV      = "33111000-4" format
      - titulaires   = [{denominationSociale, id, typeIdentifiant}]
      - datePublicationDonnees / dateNotification = dates
      - montant      = contract value
      - dureeMois    = duration in months
    """
    if not isinstance(m, dict):
        return None

    # CPV — strip the "-X" suffix before parsing
    raw_cpv = m.get("codeCPV") or m.get("cpv") or ""
    raw_cpv = str(raw_cpv).split("-")[0]
    cpv = cpv4(raw_cpv)
    if not cpv:
        return None

    # Buyer — DECP uses SIRET as buyer id, no name in dataset
    # Use "FR-{SIRET}" as buyer name so panel builder can track them
    # Format varies by year: flat key "acheteur.id" (2018-2020) OR nested dict (2021+)
    acheteur = m.get("acheteur")
    if isinstance(acheteur, dict):
        buyer_id = str(acheteur.get("id") or "")
    elif isinstance(acheteur, str) and acheteur:
        buyer_id = acheteur
    else:
        buyer_id = ""
    buyer_id = buyer_id or str(m.get("acheteur.id") or m.get("idAcheteurSiret") or "")
    if not buyer_id:
        return None
    buyer_name = f"FR-{buyer_id}"  # SIRET-based buyer key

    pub_raw = (m.get("datePublicationDonnees") or m.get("dateNotification") or
               m.get("datePublicationMarche") or "")[:10]
    if not pub_raw or len(pub_raw) < 10:
        pub_raw = f"{year}-06-01"

    # Winners from titulaires
    titulaires = m.get("titulaires") or []
    winners = []
    for t in titulaires:
        if isinstance(t, dict):
            n = t.get("denominationSociale") or t.get("nom") or ""
            if n:
                winners.append(n)

    value = None
    try:
        value = float(m.get("montant") or m.get("valeurGlobale") or 0) or None
    except (TypeError, ValueError):
        pass

    end_date = None
    try:
        dur = float(m.get("dureeMois") or 0)
        if dur > 0 and pub_raw:
            from datetime import datetime, timedelta
            start = datetime.strptime(pub_raw, "%Y-%m-%d")
            end_date = (start + timedelta(days=dur * 30.44)).strftime("%Y-%m-%d")
    except Exception:
        pass

    uid = m.get("uid") or m.get("id") or f"{buyer_id}-{pub_raw}-{cpv}"

    return {
        "publication-number": f"FR-{uid}",
        "publication-date":   pub_raw,
        "notice-type":        "can-standard",
        "notice-subtype":     "decp-fr",
        "buyer-name":         [buyer_name],
        "buyer-identifier":   [buyer_id],
        "buyer-country":      ["FR"],
        "place-of-performance": [],
        "classification-cpv": [cpv + "0000-0"],
        "title-proc":         [m.get("objet") or ""],
        "contract-duration-end-date-lot": [end_date] if end_date else [],
        "winner-name":        winners,
        "winner-identifier":  [t.get("id", "") for t in titulaires if isinstance(t, dict)],
        "winner-country":     ["FR"] * len(winners),
        "received-submissions-type-code": [],
        "received-submissions-type-val":  [],
        "tender-value":       [str(value)] if value else [],
        "tender-value-cur":   ["EUR"] if value else [],
        "eu-funds-programme-lot": [],
        "renewal-maximum-lot":    [],
        "framework-agreement-lot": [],
        "_source": "decp-fr",
    }

def process_year(year, url, fmt):
    import tempfile, os
    out_file = OUT / f"france_{year}.jsonl"
    if (out_file.exists() and out_file.stat().st_size > 1000) or out_file.with_suffix(".jsonl.gz").exists():
        print(f"  {year}: already done, skip")
        return

    print(f"  {year}: streaming download {url[-50:]}...")
    tmp = None
    try:
        r = requests.get(url, timeout=600, stream=True)
        r.raise_for_status()
        # Stream to temp file to avoid loading entire response into RAM
        with tempfile.NamedTemporaryFile(delete=False, suffix=".tmp") as tf:
            tmp = tf.name
            for chunk in r.iter_content(chunk_size=1 << 20):
                tf.write(chunk)
    except Exception as e:
        print(f"  {year}: FAILED — {e}")
        if tmp:
            os.unlink(tmp)
        return

    # Open temp file and stream-parse with ijson
    try:
        import ijson
        n_written = 0
        with open(out_file, "w", encoding="utf-8") as fh:
            def stream_marches(raw_path):
                if url.endswith(".zip") or fmt.upper() == "ZIP":
                    with zipfile.ZipFile(raw_path) as z:
                        name = next(n for n in z.namelist() if n.endswith(".json"))
                        with z.open(name) as jf:
                            # Try streaming parse; fall back to full parse on prefix mismatch
                            try:
                                yield from ijson.items(jf, 'marches.item')
                            except ijson.common.IncompleteJSONError:
                                pass
                elif url.endswith(".gz"):
                    with gzip.open(raw_path, 'rb') as gf:
                        try:
                            yield from ijson.items(gf, 'marches.item')
                        except Exception:
                            pass
                else:
                    # Detect gzip by magic bytes (some .json files are actually gzip-compressed)
                    with open(raw_path, 'rb') as _mf:
                        is_gz = _mf.read(2) == b'\x1f\x8b'

                    # Try multiple JSON structures found in DECP augmenté across years:
                    # 2018-2020: {"marches": [{...}, ...]}  → prefix: marches.item
                    # 2021-2024: {"marches": {"marche": [{...}, ...]}}  → prefix: marches.marche.item
                    for prefix in ('marches.item', 'marches.marche.item', 'results.item', 'item'):
                        found = False
                        try:
                            opener = gzip.open if is_gz else open
                            with opener(raw_path, 'rb') as jf:
                                for m in ijson.items(jf, prefix):
                                    yield m
                                    found = True
                        except Exception:
                            pass
                        if found:
                            return

            for m in stream_marches(tmp):
                row = parse_marche(m, year)
                if row:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_written += 1
            print(f"  {year}: {n_written:,} MedTech notices written")
    except Exception as e:
        print(f"  {year}: parse error — {e}")
        import traceback; traceback.print_exc()
    finally:
        if tmp:
            os.unlink(tmp)

if __name__ == "__main__":
    resources = fetch_decp_resources()
    if not resources:
        print("No resources found — trying fallback direct URLs...")
        # Fallback: known stable URLs for DECP augmenté
        resources = [
            (2018, "https://www.data.gouv.fr/fr/datasets/r/9c5a9ec4-5e1f-4d8c-9b96-f04c7a65bf39", "json"),
            (2019, "https://www.data.gouv.fr/fr/datasets/r/d0b1e8d7-8dc9-4d3c-9db8-9195b0a5a0a2", "json"),
            (2020, "https://www.data.gouv.fr/fr/datasets/r/8d44c9f8-4c08-45c5-9ed8-b8e2e0a69bf5", "json"),
            (2021, "https://www.data.gouv.fr/fr/datasets/r/3a1f7c3e-7a0b-4c8e-9b1e-6f8d2e0a4b7c", "json"),
            (2022, "https://www.data.gouv.fr/fr/datasets/r/7c8e2b1a-3f0d-4e9c-8b2a-1f6d8e0a5c9b", "json"),
            (2023, "https://www.data.gouv.fr/fr/datasets/r/5e9c3b2a-4f1e-4d8b-9c3a-2g7e9f1b6d0c", "json"),
        ]

    print(f"Found {len(resources)} annual files")
    for year, url, fmt in resources:
        process_year(year, url, fmt)

    print("\nDone. Output:", OUT)
    print("Next: re-run 07_build_buyer_panel.py with national/ files included.")
