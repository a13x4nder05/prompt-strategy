"""Building projects PoC, step 1 (Italy): health building projects -> the medtech contracts that follow.

1. Download OpenCUP's national file (every public investment project code, CUP, since 2003; ~3.3 GB zip)
   and keep health projects: settore 05 / sottosettore 30 (health buildings; categories 111 hospitals,
   130, 150 territorial facilities incl. Case/Ospedali della Comunità, 153 RSA care homes, 999 other),
   plus equipment-purchase CUPs (natura 01) owned by any buyer that publishes medtech contracts.
2. Join with ANAC's CIG<->CUP table and the team's CIG register (first_iteration/data_raw/national/it_cig_*,
   medtech CPV 331*/33000000, and it_inst_* building works / maintenance / IT).
3. Report the first real counts: health projects by year, category and nature; projects with directly linked
   medtech contracts; medtech contracts at the same owner 0-48 months after a health works project starts;
   lags; which CPV groups follow which project category.

Outputs: building_projects/data/opencup_health.parquet, results/poc_counts.json, results/*.csv
Usage: python 01_italy_projects_to_contracts.py
"""
import csv, io, json, pathlib, re, sys, time, zipfile, glob
import pandas as pd
import requests

HERE = pathlib.Path(__file__).resolve().parent
RAW, DATA, RES = HERE / "data_raw", HERE / "data", HERE / "results"
for d in (RAW, DATA, RES):
    d.mkdir(parents=True, exist_ok=True)
NAT = HERE.parent / "first_iteration" / "data_raw" / "national"
sys.path.insert(0, str(HERE.parent / "first_iteration" / "code"))
from jsonl_io import read_jsonl  # noqa: E402

OPENCUP_URL = ("https://www.opencup.gov.it/portale/documents/21195/299152/OpendataComplessivo.zip/"
               "e2ed40f1-54ef-9a36-6d49-a1349175e500")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/130.0 Safari/537.36"}
KEEP = ["CUP", "DESCRIZIONE_SINTETICA_CUP", "DESCRIZIONE_INTERVENTO", "ANNO_DECISIONE", "STATO_PROGETTO",
        "COSTO_PROGETTO", "FINANZIAMENTO_PROGETTO", "REGIONE", "PROVINCIA", "COMUNE", "SOGGETTO_TITOLARE",
        "PIVA_CODFISCALE_SOG_TITOLARE", "CODICE_NATURA_INTERVENTO", "NATURA_INTERVENTO",
        "CODICE_TIPO_INTERVENTO", "TIPOLOGIA_INTERVENTO", "CODICE_SETTORE_INTERVENTO",
        "CODICE_SOTTOSETTORE_INTERVENTO", "SOTTOSETTORE_INTERVENTO", "CODICE_CATEGORIA_INTERVENTO",
        "CATEGORIA_INTERVENTO", "STRUTTURA_INFRASTRUTTURA", "COPERTURA_FINANZIARIA", "STRUMENTO_PROGRAMMAZIONE",
        "CUP_MASTER", "DATA_GENERAZIONE_CUP", "DATA_CHIUSURA_REVOCA"]
MED_WORDS = re.compile(r"(?i)sanit|ospedal|ospedale|clinic|asl|azienda sanitaria|rsa|casa della comunit|"
                       r"apparecchiatur|elettromedical|diagnost|radiolog|tac\b|risonanza|ecograf")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 1e8:
        log("have", dest.name, f"{dest.stat().st_size/1e6:.0f} MB")
        return
    tmp = dest.with_suffix(".part")
    for attempt in range(6):
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            h = dict(UA, Range=f"bytes={have}-") if have else UA
            with requests.get(url, headers=h, stream=True, timeout=600) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(tmp, mode) as fh:
                    for i, chunk in enumerate(r.iter_content(1 << 22)):
                        fh.write(chunk)
                        if i % 100 == 0:
                            log(f"  {dest.name}: {tmp.stat().st_size/1e6:.0f} MB")
            tmp.rename(dest)
            return
        except requests.RequestException as e:
            log("download retry", attempt, e)
            time.sleep(30 * (attempt + 1))
    raise SystemExit("OpenCUP download failed")


def medtech_buyers():
    ids = set()
    for x in read_jsonl(NAT / "it_cig_*.jsonl"):
        b = re.sub(r"\D", "", str((x.get("buyer-identifier") or [""])[0]))[-11:]
        if b:
            ids.add(b)
    return ids


def filter_opencup(zpath, buyers):
    out = DATA / "opencup_health.parquet"
    if out.exists():
        return pd.read_parquet(out)
    rows, seen = [], 0
    csv.field_size_limit(50_000_000)
    with zipfile.ZipFile(zpath) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".csv")]
        inner_zips = [n for n in z.namelist() if n.lower().endswith(".zip")]
        log("members", len(members), "csv,", len(inner_zips), "zip")
        sources = [(z, n) for n in members]
        for n in inner_zips:  # nested zips (per area / per year)
            iz = zipfile.ZipFile(io.BytesIO(z.read(n)))
            sources += [(iz, m) for m in iz.namelist() if m.lower().endswith(".csv")]
        for zz, n in sources:
            with zz.open(n) as fh:
                head = fh.read(4096).decode("utf-8", "replace")
            delim = ";" if head.count(";") >= head.count(",") else ","
            with zz.open(n) as fh:
                rd = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"), delimiter=delim)
                for x in rd:
                    seen += 1
                    sett, sub = (x.get("CODICE_SETTORE_INTERVENTO") or "").zfill(2), (x.get("CODICE_SOTTOSETTORE_INTERVENTO") or "").zfill(2)
                    owner = re.sub(r"\D", "", x.get("PIVA_CODFISCALE_SOG_TITOLARE") or "")[-11:]
                    health_bld = sett == "05" and sub == "30"
                    equip = (x.get("CODICE_NATURA_INTERVENTO") or "").zfill(2) == "01" and owner in buyers and \
                        bool(MED_WORDS.search((x.get("DESCRIZIONE_INTERVENTO") or "") + " " + (x.get("DESCRIZIONE_SINTETICA_CUP") or "")))
                    if health_bld or equip:
                        r = {k: x.get(k) for k in KEEP}
                        r["owner_id"], r["kind"] = owner, "health_building" if health_bld else "medtech_equipment"
                        rows.append(r)
                    if seen % 2_000_000 == 0:
                        log(f"  scanned {seen:,} CUPs, kept {len(rows):,}")
    log(f"scanned {seen:,} CUPs, kept {len(rows):,}")
    d = pd.DataFrame(rows).drop_duplicates("CUP")
    d["ANNO_DECISIONE"] = pd.to_numeric(d.ANNO_DECISIONE, errors="coerce")
    d["COSTO_PROGETTO"] = pd.to_numeric(d.COSTO_PROGETTO.str.replace(",", "."), errors="coerce")
    d.to_parquet(out, index=False)
    return d


def main():
    buyers = medtech_buyers()
    log("medtech buyers (tax ids)", len(buyers))
    z = RAW / "OpendataComplessivo.zip"
    download(OPENCUP_URL, z)
    proj = filter_opencup(z, buyers)
    summ = {"health_projects": int(len(proj)), "by_kind": proj.kind.value_counts().to_dict()}
    hb = proj[proj.kind == "health_building"]
    summ["health_buildings_by_category"] = hb.CATEGORIA_INTERVENTO.value_counts().head(15).to_dict()
    summ["health_buildings_by_type"] = hb.TIPOLOGIA_INTERVENTO.value_counts().head(10).to_dict()
    hb.groupby("ANNO_DECISIONE").size().to_csv(RES / "health_buildings_by_year.csv")

    # CIG <-> CUP
    with zipfile.ZipFile(RAW / "anac_cup_csv.zip") as zz:
        link = pd.read_csv(zz.open(zz.namelist()[0]), sep=";", dtype=str)
    link.columns = [c.strip().upper() for c in link.columns]
    link = link[link.CUP.isin(set(proj.CUP))]
    log("CIG-CUP links to health projects", len(link))

    # contracts
    med = pd.DataFrame([(x["publication-number"][3:], x["publication-date"], x["notice-type"],
                         (x.get("classification-cpv") or [""])[0][:4], (x.get("buyer-identifier") or [""])[0],
                         (x.get("tender-value") or [None])[0]) for x in read_jsonl(NAT / "it_cig_*.jsonl")],
                       columns=["CIG", "date", "notice_kind", "cpv4", "buyer", "value"]).drop_duplicates("CIG")
    med["date"] = pd.to_datetime(med.date, errors="coerce")
    log("medtech contracts", len(med))
    inst = pd.DataFrame([(x["cig"], x["publication-date"], x["family"], x.get("buyer-identifier"))
                         for x in read_jsonl(NAT / "it_inst_*.jsonl")], columns=["CIG", "date", "family", "buyer"]).drop_duplicates("CIG")
    inst["date"] = pd.to_datetime(inst.date, errors="coerce")
    log("institutional contracts", len(inst))

    # A. direct: medtech contracts that carry a health project's CUP
    direct = link.merge(med, on="CIG").merge(proj[["CUP", "kind", "CATEGORIA_INTERVENTO", "ANNO_DECISIONE", "COSTO_PROGETTO"]], on="CUP")
    direct.to_csv(RES / "direct_cup_medtech_contracts.csv", index=False)
    log("direct CUP-linked medtech contracts", len(direct))
    summ["direct"] = {"medtech_contracts": int(len(direct)), "projects": int(direct.CUP.nunique()),
                      "health_building_projects": int(direct[direct.kind == "health_building"].CUP.nunique()),
                      "by_cpv4": direct.cpv4.value_counts().head(12).to_dict(),
                      "by_category": direct.CATEGORIA_INTERVENTO.value_counts().head(8).to_dict()}

    # B. works start for health buildings = first linked building-works CIG (or decision year)
    works = link.merge(inst[inst.family == "building"], on="CIG").groupby("CUP").date.min().rename("works_date")
    hb = hb.join(works, on="CUP")
    hb["start"] = hb.works_date.fillna(pd.to_datetime(hb.ANNO_DECISIONE.astype("Int64").astype(str) + "-07-01", errors="coerce"))
    hb = hb.dropna(subset=["start"])
    # same-owner medtech contracts 0-48 months after start
    # one owner at a time (a full merge is projects x contracts per ASL and does not fit in memory);
    # keep one row per (project, CPV group): contract count and first / median lag
    log("same-owner follow-ups, health building projects", len(hb))
    medo = med[["date", "cpv4", "value"]].assign(owner_id=med.buyer.str.replace(r"\D", "", regex=True).str[-11:])
    medo = medo.dropna(subset=["date"])
    by_owner = dict(tuple(medo.groupby("owner_id")))
    hbo = hb[["CUP", "owner_id", "start", "CATEGORIA_INTERVENTO", "COSTO_PROGETTO"]]
    parts, lags, n_pairs = [], [], 0
    for owner, g in hbo.groupby("owner_id"):
        c = by_owner.get(owner)
        if c is None:
            continue
        p = g.merge(c, on="owner_id")
        p["lag_m"] = ((p.date - p.start).dt.days / 30.44).astype("float32")
        p = p[(p.lag_m >= 0) & (p.lag_m <= 48)]
        if p.empty:
            continue
        n_pairs += len(p)
        lags.append(p.lag_m.to_numpy())
        parts.append(p.groupby(["CUP", "owner_id", "CATEGORIA_INTERVENTO", "COSTO_PROGETTO", "start", "cpv4"],
                               dropna=False).lag_m.agg(n_contracts="size", first_lag_m="min", median_lag_m="median")
                     .reset_index())
    m = pd.concat(parts, ignore_index=True)
    m.to_csv(RES / "same_owner_followups.csv", index=False)
    import numpy as np
    alllags = pd.Series(np.concatenate(lags))
    summ["same_owner_0_48m"] = {"projects_with_followups": int(m.CUP.nunique()), "pairs": int(n_pairs),
                                "project_cpv4_rows": int(len(m)),
                                "health_building_projects_with_start": int(len(hb)),
                                "projects_with_works_cig": int(hb.works_date.notna().sum()),
                                "lag_months_quartiles_all_pairs": alllags.quantile([.25, .5, .75]).round(1).to_dict(),
                                "first_lag_months_quartiles_per_project_cpv4":
                                    m.first_lag_m.quantile([.25, .5, .75]).round(1).to_dict()}
    tab = m.groupby(["CATEGORIA_INTERVENTO", "cpv4"]).CUP.nunique().rename("projects").reset_index() \
        .sort_values("projects", ascending=False)
    tab.to_csv(RES / "category_to_cpv4.csv", index=False)
    (RES / "poc_counts.json").write_text(json.dumps(summ, indent=1, default=str, ensure_ascii=False))
    log(json.dumps(summ, indent=1, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
