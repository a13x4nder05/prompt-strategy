"""Step 17: pull Spain PLACSP (Plataforma de Contratación del Sector Público).

Spain has 8,488 quiet pair rows, 8.7% call rate.
PLACSP publishes all public procurement as open Atom/XML feeds by year.
Crucially it includes preliminary market consultations — pre-tender signals
not visible on TED at all.

Data: https://www.hacienda.gob.es/es-ES/GobiernoAbierto/Datos%20Abiertos/
      Paginas/licitaciones_plataforma_contratacion.aspx

Format: ZIP files containing ATOM XML feeds, one per year.
MedTech CPV filter: 331*, 33000000.

Output: data_raw/national/spain_YYYY.jsonl — same schema as TED jsonl.

Usage: python 17_pull_spain_placsp.py [start_year] [end_year]
"""
import json, re, time, zipfile, io, pathlib, requests
import xml.etree.ElementTree as ET
from datetime import datetime

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)

# PLACSP annual ZIP URLs — Atom feed of all tenders
# Source: https://www.hacienda.gob.es/es-ES/GobiernoAbierto/Datos%20Abiertos/Paginas/licitaciones_plataforma_contratacion.aspx
PLACSP_URLS = {
    2018: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2018.zip",
    2019: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2019.zip",
    2020: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2020.zip",
    2021: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2021.zip",
    2022: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2022.zip",
    2023: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2023.zip",
    2024: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/licitacionesPerfilesContratanteCompleto3_2024.zip",
}

# Preliminary market consultations (consultasPreliminaresMercado)
PLACSP_CONSULT_URLS = {
    2020: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/consultasPreliminaresMercado_2020.zip",
    2021: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/consultasPreliminaresMercado_2021.zip",
    2022: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/consultasPreliminaresMercado_2022.zip",
    2023: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/consultasPreliminaresMercado_2023.zip",
    2024: "https://www.hacienda.gob.es/DGPE/PLACSP/data/open/consultasPreliminaresMercado_2024.zip",
}

NS = {
    "atom":  "http://www.w3.org/2005/Atom",
    "cac":   "urn:dgpe:names:draft:codice-place-ext:schema:xsd:CommonAggregateComponents-2",
    "cbc":   "urn:dgpe:names:draft:codice:schema:xsd:CommonBasicComponents-2",
    "place": "urn:dgpe:names:draft:codice-place-ext:schema:xsd:ContractNotice-2",
    "codice":"urn:dgpe:names:draft:codice:schema:xsd:ContractNotice-2",
}

def find_text(el, path):
    for ns_prefix, ns_uri in NS.items():
        try:
            found = el.find(path.replace(ns_prefix + ":", "{" + ns_uri + "}"), NS)
            if found is not None and found.text:
                return found.text.strip()
        except Exception:
            pass
    return None

def is_medtech_cpv(cpv_str):
    if not cpv_str:
        return False
    c = str(cpv_str).strip().replace("-", "")
    return c.startswith("331") or c.startswith("33000")

def cpv4(cpv_str):
    c = str(cpv_str).strip().replace("-", "")[:8]
    if c.startswith("331") or c.startswith("3300"):
        return c[:4]
    return None

def parse_atom_entry(entry, is_consultation=False):
    """Parse one Atom <entry> from PLACSP feed."""
    # Try multiple namespaces for CPV
    cpv_text = None
    for tag in [
        "{urn:dgpe:names:draft:codice-place-ext:schema:xsd:CommonAggregateComponents-2}RequiredCommodityClassification",
        "{urn:dgpe:names:draft:codice:schema:xsd:CommonAggregateComponents-2}RequiredCommodityClassification",
    ]:
        el = entry.find(f".//{tag}/{{urn:dgpe:names:draft:codice:schema:xsd:CommonBasicComponents-2}}ItemClassificationCode")
        if el is not None and el.text:
            cpv_text = el.text.strip()
            break

    if not cpv_text:
        # Try simpler path
        for el in entry.iter():
            if "ClassificationCode" in el.tag and el.text and is_medtech_cpv(el.text):
                cpv_text = el.text.strip()
                break

    if not cpv_text or not is_medtech_cpv(cpv_text):
        return None

    cpv_group = cpv4(cpv_text)
    if not cpv_group:
        return None

    # Buyer name
    buyer_name = None
    for el in entry.iter():
        if "PartyName" in el.tag or "Name" in el.tag:
            if el.text and len(el.text.strip()) > 3:
                buyer_name = el.text.strip()
                break

    if not buyer_name:
        title_el = entry.find("{http://www.w3.org/2005/Atom}title")
        buyer_name = title_el.text if title_el is not None else None

    if not buyer_name:
        return None

    # Date
    pub_date = None
    updated_el = entry.find("{http://www.w3.org/2005/Atom}updated")
    if updated_el is not None and updated_el.text:
        pub_date = updated_el.text[:10]

    if not pub_date:
        return None

    # Notice type
    if is_consultation:
        notice_type = "pin-only"  # treat consultations as PINs
    else:
        # Look for contract type indicator
        notice_type = "cn-standard"  # default = competition
        for el in entry.iter():
            if "ContractFolderStatus" in el.tag and el.text:
                s = el.text.lower()
                if "adjud" in s or "award" in s:
                    notice_type = "can-standard"
                break

    # Value
    value = None
    for el in entry.iter():
        if "BudgetAmount" in el.tag or "TotalAmount" in el.tag or "EstimatedAmount" in el.tag:
            try:
                value = float(el.text)
                break
            except (TypeError, ValueError):
                pass

    # Notice ID
    id_el = entry.find("{http://www.w3.org/2005/Atom}id")
    notice_id = id_el.text if id_el is not None else f"ES-{buyer_name[:15]}-{pub_date}"

    return {
        "publication-number":    f"ES-{hash(notice_id) % 10**10}",
        "publication-date":      pub_date,
        "notice-type":           notice_type,
        "notice-subtype":        "placsp-consultation" if is_consultation else "placsp-es",
        "buyer-name":            [buyer_name],
        "buyer-identifier":      [],
        "buyer-country":         ["ES"],
        "place-of-performance":  [],
        "classification-cpv":    [cpv_group + "0000-0"],
        "title-proc":            [],
        "contract-duration-end-date-lot": [],
        "winner-name":           [],
        "winner-identifier":     [],
        "winner-country":        [],
        "received-submissions-type-code": [],
        "received-submissions-type-val":  [],
        "tender-value":          [str(value)] if value else [],
        "tender-value-cur":      ["EUR"] if value else [],
        "eu-funds-programme-lot": [],
        "renewal-maximum-lot":    [],
        "framework-agreement-lot": [],
        "_source": "placsp-es",
    }

def process_zip(url, out_file, is_consultation=False, label=""):
    if (out_file.exists() and out_file.stat().st_size > 500) or out_file.with_suffix(".jsonl.gz").exists():
        print(f"  {label}: already done, skip")
        return

    print(f"  {label}: downloading {url}...")
    try:
        r = requests.get(url, timeout=300, stream=True)
        r.raise_for_status()
        raw = r.content
    except Exception as e:
        print(f"  {label}: FAILED — {e}")
        return

    n = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            xml_files = [f for f in z.namelist() if f.endswith(".xml") or f.endswith(".atom")]
            with open(out_file, "w", encoding="utf-8") as fh:
                for xml_name in xml_files:
                    try:
                        tree = ET.parse(io.BytesIO(z.read(xml_name)))
                        root = tree.getroot()
                        for entry in root.findall("{http://www.w3.org/2005/Atom}entry"):
                            row = parse_atom_entry(entry, is_consultation)
                            if row:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                                n += 1
                    except ET.ParseError:
                        continue
    except zipfile.BadZipFile as e:
        print(f"  {label}: bad zip — {e}")
        return

    print(f"  {label}: {n:,} MedTech notices written")


if __name__ == "__main__":
    import sys
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2018
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2024

    print(f"Pulling Spain PLACSP MedTech notices {y0}-{y1}...")
    for year in range(y0, y1 + 1):
        if year in PLACSP_URLS:
            process_zip(
                PLACSP_URLS[year],
                OUT / f"spain_{year}.jsonl",
                is_consultation=False,
                label=f"ES {year} tenders",
            )
        if year in PLACSP_CONSULT_URLS:
            process_zip(
                PLACSP_CONSULT_URLS[year],
                OUT / f"spain_{year}_consultations.jsonl",
                is_consultation=True,
                label=f"ES {year} consultations",
            )

    print(f"\nDone. Output: {OUT}")
    print("Note: consultations are written as notice-type='pin-only'")
    print("      so the panel builder treats them as early intent signals.")
