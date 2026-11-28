"""Step 19b: pull Italy's ANAC CIG register (every public contract lot gets a CIG).

Replaces the guessed URLs in step 19. Checked 28 Nov 2026:
- CKAN at https://dati.anticorruzione.it/opendata/api/3/action/package_show?id=cig-YYYY
  (the site rejects requests without a browser-like User-Agent).
- One zipped CSV per month (cig_csv_YYYY_MM.zip, ';'-separated), one row per CIG x CPV.

Kept: rows whose CPV is 331* or 33000000. Kind from tipo_scelta_contraente:
- open / restricted / negotiated / competitive dialogue -> "cn-standard" (a call)
- affidamento diretto (not via a framework)             -> "veat" (direct award)
- adesione / discendente da accordo quadro o convenzione -> "callof" (framework call-off: not a new call)
Contract end = data_pubblicazione + DURATA_PREVISTA (days), when given.
Extra fields kept for the silent-buyer work: CUI_PROGRAMMA (link to the buyer's 3-year
purchase programme), FLAG_PNRR_PNC, codice_ausa, ESITO.

Also writes data_raw/national/it_inst_YYYYMM.jsonl: the same buyers' health building works (45215*),
equipment maintenance (50421*) and hospital IT (48814*) contracts, for the silent-buyer study.
Delegation fields (FLAG_DELEGA, CF_SA_DELEGANTE/DELEGATA) record which authority bought for which.
2026 comes as monthly update files (YYYYMMDD-cig_csv.zip, tag uYYYYMM) that can repeat CIGs: dedupe on CIG.

Output: data_raw/national/it_cig_YYYYMM.jsonl in the TED jsonl schema (ISO3 country,
8-digit CPV), plus .done markers. Zips are streamed through a temp file and deleted.

Usage: python 19b_pull_italy_cig.py [start_year] [end_year]   (default 2018 2026)
"""
import csv, io, json, sys, time, zipfile, tempfile, pathlib, datetime as dt
import requests

OUT = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "national"
OUT.mkdir(parents=True, exist_ok=True)
CKAN = "https://dati.anticorruzione.it/opendata/api/3/action/package_show?id={}"
S = requests.Session()
S.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"
csv.field_size_limit(10_000_000)


def monthly_zips(year):
    """[(YYYYMM, url)] for the CSV zips of one year's package (cig-YYYY, or 'cig' for the open year)."""
    out = {}
    for pkg in (f"cig-{year}", "cig"):
        try:
            res = S.get(CKAN.format(pkg), timeout=60).json()["result"]["resources"]
        except Exception:
            continue
        for r in res:
            name = r["url"].rsplit("/", 1)[-1]
            if name.startswith(f"cig_csv_{year}_") and name.endswith(".zip"):
                out[f"{year}{name[-6:-4]}"] = r["url"]
            elif pkg == "cig" and name.startswith(f"{year}") and name.endswith("-cig_csv.zip"):
                out[f"u{name[:6]}"] = r["url"]  # open-year monthly update files, e.g. 20260401-cig_csv.zip
    return sorted(out.items())


def kind_of(tipo):
    t = (tipo or "").upper()
    if "ACCORDO QUADRO" in t or "CONVENZIONE" in t or "ADESIONE" in t:
        return "callof"
    if "AFFIDAMENTO DIRETTO" in t:
        return "veat"
    return "cn-standard"


def num(s):
    try:
        return float(str(s).replace(",", "."))
    except (TypeError, ValueError):
        return None


# Institution precursors (steps 10-13 found these on TED): health building works,
# medical equipment repair and maintenance, hospital information systems.
INST = ("45215", "50421", "48814")


def process(tag, url):
    out, done = OUT / f"it_cig_{tag}.jsonl", OUT / f"it_cig_{tag}.done"
    out_inst = OUT / f"it_inst_{tag}.jsonl"
    if done.exists():
        return "skip"
    with tempfile.TemporaryFile() as tmp:
        for attempt in range(5):
            try:
                with S.get(url, stream=True, timeout=600) as r:
                    r.raise_for_status()
                    tmp.seek(0); tmp.truncate()
                    for chunk in r.iter_content(1 << 20):
                        tmp.write(chunk)
                break
            except requests.RequestException:
                time.sleep(10 * (attempt + 1))
        else:
            return "FAILED download"
        tmp.seek(0)
        rows, inst = {}, {}
        with zipfile.ZipFile(tmp) as z:
            member = next(n for n in z.namelist() if n.endswith(".csv"))
            with z.open(member) as fh:
                for x in csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"), delimiter=";"):
                    cpv = (x.get("cod_cpv") or "")[:8]
                    med = cpv.startswith("331") or cpv == "33000000"
                    if not med and not cpv.startswith(INST):
                        continue
                    cig = x.get("cig")
                    if not med:
                        inst.setdefault(cig, {
                            "cig": cig, "publication-date": (x.get("data_pubblicazione") or "")[:10],
                            "family": {"45215": "building", "50421": "maintenance", "48814": "it"}[cpv[:5]],
                            "cpv": cpv, "kind": "callof" if x.get("cig_accordo_quadro") else kind_of(x.get("tipo_scelta_contraente")),
                            "buyer-identifier": x.get("cf_amministrazione_appaltante"),
                            "buyer-name": x.get("denominazione_amministrazione_appaltante"),
                            "duration-days": num(x.get("DURATA_PREVISTA")),
                            "value": num(x.get("importo_lotto")) or num(x.get("importo_complessivo_gara")),
                            "pnrr": x.get("FLAG_PNRR_PNC") == "1", "title": x.get("oggetto_lotto") or x.get("oggetto_gara")})
                        continue
                    if cig in rows:  # one CIG can list several CPVs
                        if cpv not in rows[cig]["classification-cpv"]:
                            rows[cig]["classification-cpv"].append(cpv)
                        continue
                    pub = (x.get("data_pubblicazione") or "")[:10]
                    dur = num(x.get("DURATA_PREVISTA"))
                    end = None
                    if pub and dur and 0 < dur < 3650:
                        end = (dt.date.fromisoformat(pub) + dt.timedelta(days=dur)).isoformat()
                    val = num(x.get("importo_lotto")) or num(x.get("importo_complessivo_gara"))
                    rows[cig] = {
                        "publication-number": f"IT-{cig}",
                        "publication-date": pub,
                        "notice-type": "callof" if x.get("cig_accordo_quadro") else kind_of(x.get("tipo_scelta_contraente")),
                        "notice-subtype": "anac-cig",
                        "procedure-type": x.get("tipo_scelta_contraente"),
                        "buyer-name": [x.get("denominazione_amministrazione_appaltante")],
                        "buyer-identifier": [x.get("cf_amministrazione_appaltante")],
                        "buyer-country": ["ITA"],
                        "place-of-performance": [],
                        "classification-cpv": [cpv],
                        "title-proc": [x.get("oggetto_lotto") or x.get("oggetto_gara")],
                        "contract-duration-end-date-lot": [end] if end else [],
                        "tender-value": [str(val)] if val else [],
                        "tender-value-cur": ["EUR"] if val else [],
                        "framework-agreement-lot": ["framework"] if x.get("cig_accordo_quadro") else [],
                        "eu-funds-programme-lot": [True] if x.get("FLAG_PNRR_PNC") == "1" else [],
                        "procedure-id": x.get("numero_gara"),
                        "programme-cui": x.get("CUI_PROGRAMMA") or None,
                        "buyer-ausa": x.get("codice_ausa"),
                        "buyer-region": x.get("sezione_regionale"),
                        "outcome": x.get("ESITO"),
                        "status": x.get("stato"),
                        "award-date": x.get("DATA_COMUNICAZIONE_ESITO") or None,
                        "delegated": x.get("FLAG_DELEGA") == "1",
                        "delegating-buyer-id": x.get("CF_SA_DELEGANTE") or None,
                        "delegating-buyer-name": x.get("DENOMINAZIONE_SA_DELEGANTE") or None,
                        "delegated-buyer-id": x.get("CF_SA_DELEGATA") or None,
                        "delegated-buyer-name": x.get("DENOMINAZIONE_SA_DELEGATA") or None,
                        "framework-cig": x.get("cig_accordo_quadro") or None,
                        "cost-centre": x.get("denominazione_centro_costo") or None,
                        "_source": "anac-cig",
                    }
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_inst, "w", encoding="utf-8") as fh:
        for r in inst.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    done.write_text(str(len(rows)))
    return len(rows), len(inst)


if __name__ == "__main__":
    y0 = int(sys.argv[1]) if len(sys.argv) > 1 else 2018
    y1 = int(sys.argv[2]) if len(sys.argv) > 2 else 2026
    for y in range(y0, y1 + 1):
        zs = monthly_zips(y)
        print(y, f"{len(zs)} monthly files", flush=True)
        for tag, url in zs:
            print(" ", tag, process(tag, url), flush=True)
