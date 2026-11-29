"""Pull and parse the non-TED sources: Eurostat, cohesion and World Bank (B data), OpenTender, EUDAMED actors, RRF projects, COCIR equipment age.

Stages (run with `python run.py <stage>`): pull_b_sources, pull_opentender, pull_eudamed, pull_rrf, extract_cocir.
"""
import collections, csv, gzip, html, itertools, json, pathlib, re, requests, sys, time
import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from pypdf import PdfReader


# ----------------------------------------------------------------------------------------------------
# eurostat.py  (was code/eurostat.py)
# ----------------------------------------------------------------------------------------------------
# Tiny Eurostat dissemination API client (JSON-stat 2.0 -> long DataFrame).

BASE = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
RAW = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "eurostat"; RAW.mkdir(parents=True, exist_ok=True)

def eurostat_get(code, **filters):
    params = [("format", "JSON"), ("lang", "EN")]
    for k, v in filters.items():
        for x in (v if isinstance(v, (list, tuple)) else [v]): params.append((k, x))
    tag = code + "_" + "_".join(f"{k}-{'+'.join(map(str, v if isinstance(v,(list,tuple)) else [v]))}" for k, v in filters.items())
    f = RAW / (tag[:150] + ".json")
    if f.exists(): d = json.loads(f.read_text())
    else:
        r = requests.get(BASE + code, params=params, timeout=300); r.raise_for_status(); d = r.json()
        f.write_text(json.dumps(d))
    ids, size = d["id"], d["size"]
    cats = [sorted(d["dimension"][i]["category"]["index"].items(), key=lambda kv: kv[1]) for i in ids]
    cats = [[k for k, _ in c] for c in cats]
    vals = d["value"]; rows = []
    # strides
    strides = [1] * len(size)
    for i in range(len(size) - 2, -1, -1): strides[i] = strides[i + 1] * size[i + 1]
    for key, v in vals.items():
        k = int(key); idx = []
        for s in strides: idx.append(k // s); k %= s
        rows.append([cats[j][idx[j]] for j in range(len(ids))] + [v])
    return pd.DataFrame(rows, columns=ids + ["value"])


# ----------------------------------------------------------------------------------------------------
# pull_b_sources  (was code/02_pull_B_sources.py)
# ----------------------------------------------------------------------------------------------------
def pull_b_sources():
    """Pull type-B (external, non-challenge) data and save tidy tables to data/B_*.parquet.
Sources (all public, no key):
  Eurostat API  - regional (NUTS2) health capacity, demography, economy; country health tech & spending
  EU Cohesion open data (cohesiondata.ec.europa.eu) - health infrastructure/equipment investments 2021-27
  World Bank API - country fallbacks for NO/CH/GB/IS
Each table: geo, year, feature, value  (geo = NUTS2 code or 2-letter country)

    Former code/02_pull_B_sources.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]; OUT = ROOT / "data"; RAW = ROOT / "data_raw"; OUT.mkdir(exist_ok=True)
    S = 2012
    rows = []
    def add(df, name, geo="geo", time_="time", val="value"):
        d = df[[geo, time_, val]].copy(); d.columns = ["geo", "year", "value"]; d["feature"] = name
        d["year"] = d.year.astype(int); rows.append(d); print(f"{name:40s} {len(d):6d} rows, {d.geo.nunique()} geos", flush=True)

    def safe(fn):
        try: fn()
        except Exception as e: print("FAILED", fn.__name__, e)

    # ---------------- Eurostat regional (NUTS2) ----------------
    def eurostat_regional():
        b = eurostat_get("hlth_rs_bdsrg2", sinceTimePeriod=S, unit="P_HTHAB"); add(b, "beds_per_100k")
        b = eurostat_get("hlth_rs_bdsrg2", sinceTimePeriod=S, unit="NR"); add(b, "beds_total")
        p = eurostat_get("hlth_rs_prsrg", sinceTimePeriod=S, unit="P_HTHAB", isco08=["OC221", "OC222_322"])
        add(p[p.isco08 == "OC221"], "physicians_per_100k"); add(p[p.isco08 == "OC222_322"], "nurses_per_100k")
        a = eurostat_get("demo_r_pjanaggr3", sinceTimePeriod=S, sex="T", age=["TOTAL", "Y_GE65"], unit="NR")
        w = a.pivot_table(index=["geo", "time"], columns="age", values="value").reset_index()
        w["share65"] = w.Y_GE65 / w.TOTAL * 100; add(w, "pop_share_65plus", val="share65"); add(w, "population", val="TOTAL")
        g = eurostat_get("nama_10r_2gdp", sinceTimePeriod=S, unit="PPS_EU27_2020_HAB"); add(g, "gdp_pps_per_hab")
        l = eurostat_get("demo_r_mlifexp", sinceTimePeriod=S, sex="T", age="Y_LT1"); add(l, "life_expectancy")
        d = eurostat_get("hlth_cd_asdr2", sinceTimePeriod=S, sex="T", age="TOTAL", icd10=["A-R_V-Y", "C", "I"], unit="RT")
        add(d[d.icd10 == "A-R_V-Y"], "death_rate_std"); add(d[d.icd10 == "C"], "cancer_death_rate_std"); add(d[d.icd10 == "I"], "circulatory_death_rate_std")
        h = eurostat_get("hlth_co_disch2t", sinceTimePeriod=S, age="TOTAL", sex="T", icd10="A-T_Z_XNB", indic_he="INPAT", unit="P_HTHAB")
        add(h, "inpatient_discharges_per_100k")
        u = eurostat_get("lfst_r_lfu3rt", sinceTimePeriod=S, sex="T", age="Y15-74", isced11="TOTAL"); add(u, "unemployment_rate")

    # ---------------- Eurostat country level ----------------
    def eurostat_country():
        m = eurostat_get("hlth_rs_medim", sinceTimePeriod=S, unit="P_HTHAB", icha_hp="HP1_3")
        if m.empty: m = eurostat_get("hlth_rs_medim", sinceTimePeriod=S, unit="P_HTHAB")
        for f, g in m.groupby("facility"):
            add(g.groupby(["geo", "time"], as_index=False).value.max(), f"units_{f.lower()}_per_100k")
        e = eurostat_get("hlth_co_exam", sinceTimePeriod=S, unit="P_HTHAB", icha_hp="HP1_3")
        for f, g in e.groupby("facility"): add(g, f"exams_{f.lower()}_per_100k")
        x = eurostat_get("gov_10a_exp", sinceTimePeriod=S, sector="S13", cofog99=["GF07", "GF0701", "GF0703"], na_item=["P51G", "TE"], unit=["PC_GDP", "MIO_EUR"])
        for (c, n, u), g in x.groupby(["cofog99", "na_item", "unit"]):
            add(g, f"gov_{ {'P51G':'capex','TE':'spend'}[n] }_{ {'GF07':'health','GF0701':'medprod','GF0703':'hospital'}[c] }_{u.lower()}")
        s = eurostat_get("hlth_sha11_hf", sinceTimePeriod=S, icha11_hf=["TOT_HF", "HF1"], unit=["EUR_HAB", "PC_GDP"])
        for (f, u), g in s.groupby(["icha11_hf", "unit"]): add(g, f"health_exp_{f.lower()}_{u.lower()}")
        d = eurostat_get("gov_10dd_edpt1", sinceTimePeriod=S, sector="S13", na_item=["B9", "GD"], unit="PC_GDP")
        add(d[d.na_item == "B9"], "gov_balance_pc_gdp"); add(d[d.na_item == "GD"], "gov_debt_pc_gdp")
        i = eurostat_get("prc_hicp_aind", sinceTimePeriod=S, coicop="CP00", unit="RCH_A_AVG"); add(i, "inflation_hicp")

    # ---------------- Cohesion policy health investment ----------------
    CO = "https://cohesiondata.ec.europa.eu/resource/"
    def soql(ds, **p):
        out, off = [], 0
        while True:
            q = dict(p); q["$limit"] = 50000; q["$offset"] = off
            r = requests.get(CO + ds + ".json", params=q, timeout=300); r.raise_for_status(); b = r.json()
            out += b; off += len(b)
            if len(b) < 50000: return pd.DataFrame(out)

    def cohesion():
        # selected operations by NUTS location for health intervention fields 128-131, snapshots Dec 2023/24/25
        df = soql("7twf-r3rc", **{"$where": "interv_field_code in('128','129','130','131')",
                  "$select": "tod_cycle,ms,location_code,interv_field_code,sum(total_eligible_cost) as cost,sum(selected_operat_n) as ops",
                  "$group": "tod_cycle,ms,location_code,interv_field_code"})
        df.to_parquet(RAW / "cohesion_health_selected_ops.parquet")
        df["year"] = df.tod_cycle.str[:4].astype(int); df["cost"] = df.cost.astype(float)
        df["geo"] = df.location_code.fillna("").str[:4]          # NUTS2 (shorter codes = country/NUTS1 level, kept as-is)
        lab = {"128": "infra", "129": "equipment", "130": "mobile", "131": "digital"}
        for c, g in df.groupby("interv_field_code"):
            add(g.groupby(["geo", "year"], as_index=False).cost.sum(), f"cohesion_selected_health_{lab[c]}_eur", time_="year", val="cost")
        # planned EU+national amounts 2021-27 by country for health categories
        p = soql("hgyj-gyin", **{"$where": "category_code in('128','129','130','131') AND dimension_type='Intervention Field'",
                 "$select": "ms,category_code,sum(total_amount) as amt", "$group": "ms,category_code"})
        p.to_parquet(RAW / "cohesion_health_planned.parquet")
        p["amt"] = p.amt.astype(float); p["year"] = 2021
        add(p.groupby(["ms", "year"], as_index=False).amt.sum(), "cohesion_planned_health_2127_eur", geo="ms", time_="year", val="amt")

    # ---------------- World Bank (country, incl. non-EU) ----------------
    WB = {"SH.XPD.CHEX.PC.CD": "wb_health_exp_per_cap_usd", "SH.XPD.GHED.GE.ZS": "wb_gov_health_share_of_gov_exp",
          "SP.POP.65UP.TO.ZS": "wb_pop_65plus_pct", "SH.MED.BEDS.ZS": "wb_beds_per_1000", "NY.GDP.PCAP.PP.KD": "wb_gdp_pc_ppp"}
    ISO3 = {"AUT":"AT","BEL":"BE","BGR":"BG","HRV":"HR","CYP":"CY","CZE":"CZ","DNK":"DK","EST":"EE","FIN":"FI","FRA":"FR","DEU":"DE","GRC":"EL","HUN":"HU","ISL":"IS","IRL":"IE","ITA":"IT","LVA":"LV","LTU":"LT","LUX":"LU","MLT":"MT","NLD":"NL","NOR":"NO","POL":"PL","PRT":"PT","ROU":"RO","SVK":"SK","SVN":"SI","ESP":"ES","SWE":"SE","CHE":"CH","GBR":"GB"}
    def worldbank():
        for ind, name in WB.items():
            r = requests.get(f"https://api.worldbank.org/v2/country/{';'.join(ISO3)}/indicator/{ind}", params={"format": "json", "per_page": 5000, "date": f"{S}:2025"}, timeout=120)
            d = pd.DataFrame([{"geo": ISO3[x["countryiso3code"]], "time": x["date"], "value": x["value"]} for x in r.json()[1] if x["value"] is not None])
            add(d, name)

    for f in (eurostat_regional, eurostat_country, cohesion, worldbank): safe(f)
    B = pd.concat(rows, ignore_index=True); B["geo"] = B.geo.replace({"GR": "EL", "UK": "GB"})
    B.to_parquet(OUT / "B_long.parquet"); print("B_long", B.shape, B.feature.nunique(), "features")


# ----------------------------------------------------------------------------------------------------
# pull_opentender  (was code/16_pull_opentender.py)
# ----------------------------------------------------------------------------------------------------
def pull_opentender():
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
Usage: python 16_pull_opentender.py [threads]

    Former code/16_pull_opentender.py."""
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


    main()


# ----------------------------------------------------------------------------------------------------
# pull_eudamed  (was code/17_pull_eudamed_actors.py)
# ----------------------------------------------------------------------------------------------------
def pull_eudamed():
    """Step 17: pull EUDAMED actors (manufacturers, authorised representatives, importers, notified bodies).

Why: signal B "MDR / IVDR: supplier withdraws a legacy device" (whiteboard step 2). The supplier side of
that signal needs to know which tender winners are registered medical device makers under MDR / IVDR, in
which country, and whether their registration is still active. The actor list gives each one an SRN
(e.g. DE-MF-000006413) and a status, and joins to TED and OpenTender award winners (step 9 incumbents) by
name or VAT number.

Source: the official Public EUDAMED API on the DG SANTE data platform (no key, JSON, 1,000 records a page
with a nextLink), https://api.datalake.sante.service.ec.europa.eu/eudamed/actors?api-version=v1.0&format=json
What is NOT here: certificates (issued, suspended, withdrawn) and devices. The official API only has actors
and reference lists (checked Nov 2026). The public search site has a certificates endpoint, but it answers
automated clients with 429 and asks them to use the official API instead, so this project does not scrape
it. Certificates would need a manual export from the EUDAMED site or a later version of the official API.
Kept: SRN, name, abbreviated name, actor type, status and its date, VAT number, country and town.
Never kept: e-mail, telephone, website, street address and the named person responsible for regulatory
compliance (PRRC) — personal or contact data the project does not need.
Output: data_raw/eudamed/actors_pXXXX.jsonl (pages, contact fields removed) and data/eudamed_actors.parquet
Usage: python 17_pull_eudamed_actors.py

    Former code/17_pull_eudamed_actors.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    OUT = ROOT / "data_raw" / "eudamed"
    OUT.mkdir(parents=True, exist_ok=True)
    START = "https://api.datalake.sante.service.ec.europa.eu/eudamed/actors?api-version=v1.0&format=json"
    KEEP = ["ACTOR_ID", "NAME", "ABBREVIATED_NAME", "ACTOR_TYPE", "STATUS", "STATUS_FROM_DATE", "VERSION",
            "EUROPEAN_VAT_NUMBER", "ACT_COUNTRY_ISO2_CODE", "ACT_COUNTRY_TYPE", "ACT_ADDR_CITY_NAME"]


    def get(url):
        for attempt in range(8):
            try:
                r = requests.get(url, timeout=120)
                if r.status_code == 200:
                    return r.json()
                try:
                    wait = float(r.headers.get("Retry-After", 0))
                except ValueError:
                    wait = 0
                time.sleep(max(wait, 15 * (attempt + 1)))
            except requests.RequestException:
                time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"failed: {url}")


    def main():
        url, n, rows = START, 0, []
        while url:
            f = OUT / f"actors_p{n:04d}.jsonl"
            if f.exists() and (OUT / f"actors_p{n:04d}.next").exists():   # resume
                page = [json.loads(l) for l in open(f)]
                url = (OUT / f"actors_p{n:04d}.next").read_text().strip() or None
            else:
                d = get(url)
                page = [{k: x.get(k) for k in KEEP} for x in d.get("value", [])]
                with open(f, "w") as fh:
                    for x in page:
                        fh.write(json.dumps(x, ensure_ascii=False) + "\n")
                url = d.get("nextLink")
                (OUT / f"actors_p{n:04d}.next").write_text(url or "")
                time.sleep(1.0)
            rows += page
            n += 1
            if n % 10 == 0:
                print(f"page {n}: {len(rows):,} actors", flush=True)
        df = pd.DataFrame(rows).drop_duplicates("ACTOR_ID")
        df.columns = ["srn", "name", "abbreviated_name", "actor_type", "status", "status_from", "version",
                      "vat", "country", "country_type", "city"]
        df["status_from"] = pd.to_datetime(df.status_from, errors="coerce")
        df.to_parquet(ROOT / "data" / "eudamed_actors.parquet", index=False)
        print(f"{len(df):,} actors")
        print(df.groupby(["actor_type", "status"]).size().unstack(fill_value=0).to_string())
        print(df[df.actor_type == "Manufacturer"].country.value_counts().head(15).to_string())


    main()


# ----------------------------------------------------------------------------------------------------
# pull_rrf  (was code/18_pull_rrf_projects.py)
# ----------------------------------------------------------------------------------------------------
def pull_rrf():
    """Step 18: pull health projects funded by the Recovery and Resilience Facility (RRF).

Why: signal B "EU funding with deadlines" (whiteboard step 2; research doc signal 5). National recovery
plans pay for hospital equipment programmes (Italy M6C2 I1.1, EUR 2.6 bn for 3,133 large devices; Spain
INVEAT, EUR 796 m) and the RRF must be finished by 31 Aug 2026, which bunched tenders in 2023-26 and leaves
a gap after. The project pages name the country, the measure (e.g. M6C2), the EU contribution and often
the hospital or region, so funded buyers that have not tendered yet can be flagged.

Source: the Commission's project showcase, https://reforms-investments.ec.europa.eu/projects_en (about
5,000 RRF and TSI projects, 10 per list page). There is no bulk download (the RRF scoreboard is a Qlik app),
so the script walks the list pages, keeps projects whose title or summary mentions health, then opens
each kept page. The output marks the ones about health care itself (care) and whether the amount shown is
the project's or the whole measure's (amount_level). It waits 5 s between requests; the site answers 429
to header-less clients and after about 100 quick requests (it then sends Retry-After: 0.000, so the script
backs off a minute or more). About 3 hours.
Output: data_raw/rrf/project_list.jsonl, data_raw/rrf/health_projects.jsonl, data/rrf_health_projects.parquet
Usage: python 18_pull_rrf_projects.py

    Former code/18_pull_rrf_projects.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    OUT = ROOT / "data_raw" / "rrf"
    OUT.mkdir(parents=True, exist_ok=True)
    BASE = "https://reforms-investments.ec.europa.eu"
    HDR = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/130 Safari/537.36", "Accept": "text/html", "Accept-Language": "en"}
    # health care in English plus the words that turn up in translated titles (hospital, clinic, health).
    HEALTH = re.compile(r"hospital|health|medic|clinic|diagnos|imaging|radiolog|radiother|oncolog|cancer|patient|"
                        r"nursing|care home|long-term care|telemedic|ambulan|emergency (?:care|department|service)|"
                        r"mammogra|tomograph|\bmri\b|linac|\bm6c|ospedal|sanit|szpital|zdrow|bolnic|nemocnic|krankenh|"
                        r"hôpital|hopital|santé|sairaal|sjukhus|sygehus|kórház|spital|hospitais|saúde", re.I)
    # HEALTH is wide on purpose (it picks which pages to open). CARE then keeps projects about health care itself:
    # "health" alone also matches "the health of their inhabitants" (trams, sewers) and "harmful to health" (roofs).
    CARE = re.compile(r"hospital|health ?care|health (?:cent|unit|facilit|service|system|personnel|worker|professional|"
                      r"insurance|infrastructure|extension)|primary care|mental health|ministry of health|patient|clinic|"
                      r"diagnos|cancer|oncolog|radiolog|radiother|imaging|mammogra|tomograph|\bmri\b|surg|nursing|"
                      r"long-term care|telemedic|tele-?consult|ambulan|emergency (?:medical|physician|care|department)|"
                      r"medical (?:equipment|device|centre|center|care)|house of the community|community (?:health )?houses?|"
                      r"dental|\bm6c|ospedal|szpital|krankenh|nemocnic|bolnic|kórház|hospitais|saúde|\bsns\b", re.I)
    S = requests.Session()
    S.headers.update(HDR)


    def fetch(url, tries=14):
        for attempt in range(tries):
            try:
                r = S.get(url, timeout=60)
                if r.status_code == 200:
                    return r.text
                if r.status_code == 404:
                    return None
                try:   # the site sends Retry-After as "0.000" at times: wait at least 30 s anyway
                    wait = float(r.headers.get("Retry-After", 0))
                except ValueError:
                    wait = 0
                time.sleep(max(wait, 60 * (attempt + 1)))
            except requests.RequestException:
                time.sleep(15 * (attempt + 1))
        raise RuntimeError(f"failed: {url}")


    def text(s):
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


    def parse_list(page):
        out = []
        for art in re.findall(r'<article[^>]*ecl-content-item[^>]*>.*?</article>', page, flags=re.S):
            m = re.search(r'href="(/projects/[^"]+)"[^>]*>(.*?)</a>', art, flags=re.S)
            if not m:
                continue
            d = re.search(r'ecl-content-block__description">(.*?)</div>', art, flags=re.S)
            loc = re.findall(r'<dd class="ecl-description-list__definition">(.*?)</dd>', art, flags=re.S)
            out.append({"url": BASE + m.group(1), "title": text(m.group(2)), "summary": text(d.group(1) if d else ""),
                        "locations": text(loc[0]) if loc else None})
        return out


    def parse_project(page):
        body = re.sub(r"<script.*?</script>|<style.*?</style>", "", page, flags=re.S)
        fields = {text(a): text(b) for a, b in re.findall(r"<dt[^>]*>(.*?)</dt>\s*<dd[^>]*>(.*?)</dd>", body, flags=re.S)}
        # The description is the page text between the breadcrumb ("Home Projects <title> <title>") and the
        # field list ("Reference", "Project locations", ...).
        full = text(body)
        i = full.find("Home Projects ")
        j = min([k for k in (full.find(" Reference ", i), full.find(" Project locations ", i)) if k > 0] or [len(full)])
        desc = full[i + len("Home Projects "):j] if i >= 0 else ""
        return fields, desc[:4000]


    def eur(s):
        m = re.search(r"€\s*([\d\s.,]+)", s or "")
        if not m:
            return None
        v = re.sub(r"[\s.,](?=\d{3}\b)", "", m.group(1).strip()).replace(",", ".")
        try:
            return float(v)
        except ValueError:
            return None


    def main():
        lst_file, pages_file = OUT / "project_list.jsonl", OUT / "list_pages.jsonl"
        if lst_file.exists():
            projects = [json.loads(l) for l in open(lst_file)]
        else:   # resumable: each list page is saved as it comes in
            seen = {json.loads(l)["page"]: json.loads(l)["items"] for l in open(pages_file)} if pages_file.exists() else {}
            first = fetch(f"{BASE}/projects_en")
            last = max(int(x) for x in re.findall(r"\?page=(\d+)", first))
            seen[0] = parse_list(first)
            with open(pages_file, "a") as fh:
                for p in range(1, last + 1):
                    if p in seen:
                        continue
                    seen[p] = parse_list(fetch(f"{BASE}/projects_en?page={p}"))
                    fh.write(json.dumps({"page": p, "items": seen[p]}, ensure_ascii=False) + "\n")
                    fh.flush()
                    if p % 50 == 0:
                        print(f"list page {p}/{last}", flush=True)
                    time.sleep(5.0)
            projects = [x for p in sorted(seen) for x in seen[p]]
            with open(lst_file, "w") as fh:
                for x in projects:
                    fh.write(json.dumps(x, ensure_ascii=False) + "\n")
        health = [p for p in {p["url"]: p for p in projects}.values() if HEALTH.search(p["title"] + " " + p["summary"])]
        print(f"{len(projects)} projects listed, {len(health)} about health care", flush=True)

        done_file = OUT / "health_projects.jsonl"
        done = {json.loads(l)["url"]: json.loads(l) for l in open(done_file)} if done_file.exists() else {}
        with open(done_file, "a") as fh:
            for i, p in enumerate(health):
                if p["url"] in done:
                    continue
                page = fetch(p["url"])
                fields, desc = parse_project(page) if page else ({}, "")
                rec = {**p, "fields": fields, "description": desc}
                done[p["url"]] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                time.sleep(5.0)
                if i % 50 == 0:
                    print(f"project {i}/{len(health)}", flush=True)
        rows = []
        for r in done.values():
            f = r["fields"]
            rows.append({"url": r["url"], "title": r["title"], "country": f.get("Project locations") or r["locations"],
                         "measure": f.get("Reference"), "eu_contribution_eur": eur(f.get("EU contribution")),
                         "website": f.get("Project website"), "summary": r["summary"],
                         "description": r["description"]})
        df = pd.DataFrame(rows)
        df["care"] = [bool(CARE.search(t + " " + s)) for t, s in zip(df.title, df.summary)]
        # Many pages show the whole measure's budget (e.g. EUR 8.9 bn on every Polish B3.4.1 project), not the
        # project's. An amount shared by two or more projects in the same country is taken as a measure total.
        shared = df.groupby(["country", "eu_contribution_eur"]).url.transform("size") > 1
        df["amount_level"] = np.where(df.eu_contribution_eur.isna(), None, np.where(shared, "measure", "project"))
        df.to_parquet(ROOT / "data" / "rrf_health_projects.parquet", index=False)
        print(df.country.value_counts().head(20).to_string())
        c = df[df.care]
        print(f"{len(c)} of {len(df)} about health care; EU contribution at project level, EUR bn:",
              round(c.loc[c.amount_level.eq("project"), "eu_contribution_eur"].sum() / 1e9, 2))


    main()


# ----------------------------------------------------------------------------------------------------
# extract_cocir  (was code/19_extract_cocir_age_profile.py)
# ----------------------------------------------------------------------------------------------------
def extract_cocir():
    """Step 19: COCIR equipment age profile per country: imaging 2021, 2023 and 2026 editions, radiotherapy 2025.

Why: signal A "equipment cycle end: award year + about 10 years for imaging (COCIR)" (whiteboard step 2).
COCIR's golden rules say at most 10% of an installed base should be over 10 years old; countries with a
large share of old CT, MRI, interventional X-ray, PET or mammography units are under replacement pressure,
so their buyers are more likely to call for those CPV groups (33111 X-ray, 33113 MRI, 33115 CT, 33114/33117
PET and nuclear, 33111650 mammography). The data is per country, so it works as a prior for every buyer
in that country, not a buyer-level trigger.

Source (PDF, COCIR, the European trade association of imaging makers; data from Canon, GE, Philips and
Siemens installed bases):
  2021 edition: shares aged 1-5, 6-10 and 10+ years per country at end 2020, 2018, 2015, 2013, 2011, 2008,
                2006, 2001 and 1998 (tables "Compliance with golden rules", one per modality)
  2023 edition: shares at end 2022 per country (infographics) and units per million inhabitants
  2026 edition: shares at end 2025 for CT, MRI, PET/CT and mammography, and units per million (published
                24 Nov 2026; one PDF per modality). Some PET/CT values are marked confidential.
  Radiotherapy 2025 edition: linacs at end 2024 (Accuray, Elekta, Varian), in COCIR's radiotherapy bands
                0-7, 7-10 and 10+ years (golden rules 58/25/17%; 12 years is end of life).
Parsing notes: the text comes from the PDF text layer. In the 2021 tables a country with fewer than nine
columns is read from the newest year back (assumed: missing columns are the oldest years). In the 2023
infographics a few labels run together ("NETHERLANDSSWITZERLAND") or come after their numbers; three
orphan numbers before a label belong to that label (the first one, if two run together). Density pairs
whose numbers run together are dropped.
The 2026 imaging and 2025 radiotherapy PDFs draw the country names as graphics, so their text layer holds
the numbers but not which country each belongs to. Those values were read from the rendered charts by hand
into data_raw/cocir/cocir_2026_2025_read_from_charts.csv and cocir_density_read_from_charts.csv. This
script checks every hand-read value against the PDF's own text layer (the multiset of numbers must match)
and that each complete row adds up to 98-102%, and stops if either check fails. In those editions Belgium
includes Luxembourg and Italy includes Malta (countries "BE+LU", "IT+MT"); rows with confidential parts
have partial = True.
Output: data_raw/cocir/*.pdf, data/cocir_age_profile.parquet (imaging, country x modality x year),
data/cocir_radiotherapy_age.parquet (linacs, end 2024) and data/cocir_density.parquet (units per million:
2022, 2025 and linacs 2024).
Usage: python 19_extract_cocir_age_profile.py

    Former code/19_extract_cocir_age_profile.py."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    RAW = ROOT / "data_raw" / "cocir"
    RAW.mkdir(parents=True, exist_ok=True)
    PDFS = {2021: "https://www.cocir.org/wp-content/uploads/COCIR_Medical_Imaging_Equipment_Age_Profile_Density_-_2021_Edition-1.pdf",
            2023: "https://www.cocir.org/wp-content/uploads/23049_COC_Medical-Imaging_Age-Profile-Density-combined.pdf"}
    YEARS_2021 = [2020, 2018, 2015, 2013, 2011, 2008, 2006, 2001, 1998]
    ISO = {"AUSTRIA": "AT", "BELGIUM": "BE", "BULGARIA": "BG", "CROATIA": "HR", "CYPRUS": "CY", "CZECH REPUBLIC": "CZ",
           "DENMARK": "DK", "FINLAND": "FI", "FRANCE": "FR", "GERMANY": "DE", "GREECE": "GR", "HUNGARY": "HU",
           "IRELAND": "IE", "ITALY": "IT", "NETHERLANDS": "NL", "NORWAY": "NO", "POLAND": "PL", "PORTUGAL": "PT",
           "ROMANIA": "RO", "SLOVAKIA": "SK", "SLOVENIA": "SI", "SPAIN": "ES", "SWEDEN": "SE", "SWITZERLAND": "CH",
           "UK": "GB", "BALTICS": "EE+LV+LT", "EU 27": "EU27", "LUXEMBOURG": "LU", "ICELAND": "IS", "MALTA": "MT"}
    MOD_2021 = {"CT": "CT", "MRI": "MRI", "X-RAY": "XRAY_INTERV", "MI-PET": "PET"}
    MOD_2023 = {"CT": "CT", "MRI": "MRI", "X-RAY INTERV.": "XRAY_INTERV", "MI-PET": "PET", "X-RAY MAMMOGRAPHY": "MAMMO"}
    CPV = {"CT": "33115", "MRI": "33113", "XRAY_INTERV": "33111", "PET": "33114/33117", "MAMMO": "33111650",
           "LINAC": "33151"}
    NEW_PDFS = {"CT": "2026_COC_IB_CT.pdf", "MRI": "2026_COC_IB_MRI.pdf", "PET": "2026_COC_IB_MI-PETCT.pdf",
                "MAMMO": "2026_COC_IB_X-Ray-Mammography-1.pdf", "LINAC": "250901_COC_RT_Age-Profile-Density-v2.pdf"}


    def read_from_charts():
        """Hand-read 2026 imaging and 2025 radiotherapy values, checked against each PDF's text layer."""
        for f in NEW_PDFS.values():
            if not (RAW / f).exists():
                r = requests.get("https://www.cocir.org/wp-content/uploads/" + f, headers={"User-Agent": "Mozilla/5.0"},
                                 timeout=120)
                r.raise_for_status()
                (RAW / f).write_bytes(r.content)
        age = pd.read_csv(RAW / "cocir_2026_2025_read_from_charts.csv")
        dens = pd.read_csv(RAW / "cocir_density_read_from_charts.csv")
        for mod, f in NEW_PDFS.items():
            text = " ".join(p.extract_text() or "" for p in PdfReader(RAW / f).pages)
            pdf_pct = collections.Counter(int(x) for x in re.findall(r"(\d+)%", text))
            pdf_dec = collections.Counter(float(x.replace(",", ".")) for x in re.findall(r"\b(\d{1,2}[.,]\d)\b", text))
            vals = age.loc[age.modality == mod, ["young", "mid", "old"]].values.ravel()
            mine = collections.Counter(int(v) for v in vals if v == v)
            extra = mine - pdf_pct
            extra_d = collections.Counter(dens.loc[dens.modality == mod, "units_per_million"]) - pdf_dec
            if extra or extra_d:
                raise SystemExit(f"{mod}: hand-read values not in the PDF text: {dict(extra)} {dict(extra_d)}")
        full = age.dropna(subset=["young", "mid", "old"])
        tot = full.young + full.mid + full.old
        bad = full[((tot < 98) | (tot > 102)) & full.partial.isna()]
        if len(bad):
            raise SystemExit(f"rows not adding up to about 100%:\n{bad}")
        age["partial"] = age.partial.eq(1)
        for c in ("young", "mid", "old"):
            age[c] = age[c] / 100
        img = age[age.modality != "LINAC"].rename(columns={"young": "share_1_5", "mid": "share_6_10", "old": "share_10p"})
        rt = age[age.modality == "LINAC"].rename(columns={"young": "share_0_7", "mid": "share_7_10", "old": "share_10p"})
        return img, rt, dens


    def pages(edition):
        f = RAW / pathlib.Path(PDFS[edition]).name
        if not f.exists():
            r = requests.get(PDFS[edition], headers={"User-Agent": "Mozilla/5.0"}, timeout=120)
            r.raise_for_status()
            f.write_bytes(r.content)
        return [p.extract_text() or "" for p in PdfReader(f).pages]


    def pct(s):
        return float(s.rstrip("%")) / 100


    def parse_2021(texts):
        rows = []
        for t in texts:
            m = re.search(r"GOLDEN\s*\n?RULES\n([A-Z-]+)", t.replace(" \n", "\n"))
            if not m or m.group(1).strip() not in MOD_2021:
                continue
            mod = MOD_2021[m.group(1).strip()]
            for line in t.splitlines():
                m = re.match(r"^([A-Za-zÀ-ÿ&().' -]+?)\s+((?:\d+%\s*)+)$", line.strip())
                if not m:
                    continue
                name, nums = m.group(1).strip().upper(), re.findall(r"\d+%", m.group(2))
                if name not in ISO or len(nums) % 3:
                    continue
                for k in range(len(nums) // 3):
                    a, b, c = (pct(x) for x in nums[3 * k:3 * k + 3])
                    rows.append({"edition": 2021, "year": YEARS_2021[k], "modality": mod, "country": ISO[name],
                                 "share_1_5": a, "share_6_10": b, "share_10p": c})
        return rows


    def parse_2023(texts):
        rows, dens = [], []
        names = sorted(ISO, key=len, reverse=True)
        for t in texts:
            toks = [x.strip() for x in t.split("\n") if x.strip()]
            head = next((x for x in toks if x.endswith(" AGE PROFILE")), None)
            if not head or head[:-len(" AGE PROFILE")] not in MOD_2023:
                continue
            mod = MOD_2023[head[:-len(" AGE PROFILE")]]
            # age shares: "<COUNTRY>|10+%|6-10%|1-5%" after "UNITS / COMPLIANCE WITH GOLDEN RULES / EUROPE"
            i = next(k for k, x in enumerate(toks) if "COMPLIANCE WITH GOLDEN RULES" in x)
            seq, pending = toks[i + 1:], []   # the table may come after the density title, so scan to the end
            k = 0
            while k < len(seq):
                x = seq[k]
                if re.fullmatch(r"\d+%", x):
                    pending.append(pct(x))
                    k += 1
                    continue
                label = x.upper()
                parts = []
                while label:   # split run-together labels ("NETHERLANDSSWITZERLAND")
                    n = next((n for n in names if label.startswith(n)), None)
                    if not n:
                        break
                    parts.append(n)
                    label = label[len(n):]
                if not parts or label:
                    k += 1
                    pending = []
                    continue
                nxt = [s for s in seq[k + 1:k + 4] if re.fullmatch(r"\d+%", s)]
                if len(pending) == 3 and (len(parts) == 2 or len(nxt) < 3):   # orphan numbers: the first label's
                    rows.append((mod, parts[0], pending))
                    parts = parts[1:]
                pending = []
                if len(parts) == 1 and len(nxt) == 3:
                    rows.append((mod, parts[0], [pct(s) for s in nxt]))
                    k += 4
                    continue
                k += 1
            # density: "<number>|<COUNTRY>" pairs after "<MOD> DENSITY"
            for a, b in zip(toks, toks[1:]):
                if re.fullmatch(r"\d+,\d", a) and b.upper() in ISO:
                    dens.append({"modality": mod, "country": ISO[b.upper()], "units_per_million": float(a.replace(",", "."))})
        out = [{"edition": 2023, "year": 2022, "modality": m, "country": ISO[c],
                "share_10p": v[0], "share_6_10": v[1], "share_1_5": v[2]} for m, c, v in rows]
        return out, dens


    def main():
        r21 = parse_2021(pages(2021))
        r23, dens = parse_2023(pages(2023))
        df = pd.DataFrame(r21 + r23).drop_duplicates(["edition", "year", "modality", "country"])
        df["partial"] = False
        df["sum_check"] = (df.share_1_5 + df.share_6_10 + df.share_10p).round(2)
        bad = df[(df.sum_check < 0.97) | (df.sum_check > 1.03)]
        if len(bad):
            print(f"dropping {len(bad)} rows whose shares do not add up to about 100%")
            df = df.drop(bad.index)
        img, rt, dens_new = read_from_charts()
        df = pd.concat([df.drop(columns="sum_check"), img], ignore_index=True)
        df["cpv"] = df.modality.map(CPV)
        df = df.sort_values(["modality", "country", "year"])
        df.to_parquet(ROOT / "data" / "cocir_age_profile.parquet", index=False)
        rt.assign(cpv=CPV["LINAC"]).to_parquet(ROOT / "data" / "cocir_radiotherapy_age.parquet", index=False)
        dens = pd.concat([pd.DataFrame(dens).drop_duplicates().assign(edition=2023, year=2022), dens_new],
                         ignore_index=True)
        dens.to_parquet(ROOT / "data" / "cocir_density.parquet", index=False)
        old = ROOT / "data" / "cocir_density_2022.parquet"
        old.unlink(missing_ok=True)
        print(df.groupby(["edition", "modality"]).country.nunique().to_string())
        print(df[df.year >= 2022].pivot_table(index="country", columns=["modality", "year"], values="share_10p")
              .round(2).to_string())
        print("radiotherapy (end 2024), share 10+ years:")
        print(rt.set_index("country").share_10p.sort_values(ascending=False).to_string())
        print(f"density rows: {len(dens)}")


    main()


# ----------------------------------------------------------------------------------------------------
# pull_nuts_points  (new: map pins for the dashboard)
# ----------------------------------------------------------------------------------------------------
def pull_nuts_points():
    """Eurostat GISCO label points (lat/lon) of every NUTS region, 2021 and 2024 versions, into data_raw/gisco/.

TED place-of-performance codes mix NUTS versions, so both are kept; the dashboard places each buyer at the label
point of its most common NUTS 3 code. Source: gisco-services.ec.europa.eu (EuroGeographics, free reuse with
attribution). A few seconds."""
    out = pathlib.Path(__file__).resolve().parents[1] / "data_raw" / "gisco"
    out.mkdir(parents=True, exist_ok=True)
    for year in (2021, 2024):
        url = f"https://gisco-services.ec.europa.eu/distribution/v2/nuts/geojson/NUTS_LB_{year}_4326.geojson"
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        (out / f"NUTS_LB_{year}_4326.geojson").write_bytes(r.content)
        print(f"{year}: {len(r.json()['features'])} regions")


# ----------------------------------------------------------------------------------------------------
# geocode_buyers  (new: buyer addresses -> coordinates for the dashboard map)
# ----------------------------------------------------------------------------------------------------
def geocode_buyers():
    """Geocode the buyer addresses from pull_buyer_addresses with OpenStreetMap Nominatim.

Tries street + postcode + city, then postcode + city, then city, each restricted to the buyer's country; the
first hit wins and its precision is kept (address, postcode, city). Nominatim's usage policy allows one request
per second, so this takes about an hour for 2,800 buyers; every answer is cached in
data_raw/geocode/nominatim.jsonl and reruns only ask what is new. Data (c) OpenStreetMap contributors, ODbL.
Output: data/buyer_geo.parquet (buyer, lat, lon, precision, display name)."""
    ROOT = pathlib.Path(__file__).resolve().parents[1]
    src = ROOT / "data_raw" / "ted_buyer_address" / "addresses.jsonl"
    cdir = ROOT / "data_raw" / "geocode"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_f = cdir / "nominatim.jsonl"
    cache = {}
    if cache_f.exists():
        for l in cache_f.open():
            r = json.loads(l)
            cache[r["q"]] = r["hit"]
    ses = requests.Session()
    ses.headers["User-Agent"] = "tender-foresight-dashboard/1.0 (research prototype; batch geocoding of public buyers)"
    last = [0.0]

    def ask(params):
        q = json.dumps(params, sort_keys=True, ensure_ascii=False)
        if q in cache:
            return cache[q]
        wait = 1.1 - (time.time() - last[0])
        if wait > 0:
            time.sleep(wait)
        hit = None
        for attempt in range(4):
            try:
                last[0] = time.time()
                r = ses.get("https://nominatim.openstreetmap.org/search", params={**params, "format": "jsonv2", "limit": 1}, timeout=60)
                if r.status_code == 200:
                    js = r.json()
                    hit = {"lat": float(js[0]["lat"]), "lon": float(js[0]["lon"]), "name": js[0].get("display_name")} if js else None
                    break
                time.sleep(10 * (attempt + 1))
            except Exception:
                time.sleep(10 * (attempt + 1))
        else:
            return None   # not cached: retried next run
        cache[q] = hit
        with cache_f.open("a") as fh:
            fh.write(json.dumps({"q": q, "hit": hit}, ensure_ascii=False) + "\n")
        return hit

    cc_iso = {"EL": "gr", "UK": "gb"}
    rows = [json.loads(l) for l in src.open()]
    out = []
    for k, r in enumerate(rows):
        cc = cc_iso.get(r["buyer"][:2], r["buyer"][:2].lower())
        street = (r.get("street") or "").strip()
        pc = (r.get("postcode") or "").strip()
        city = (r.get("city") or "").strip()
        tries = []
        if street and city:
            tries.append(("address", {"street": street, "postalcode": pc, "city": city, "countrycodes": cc} if pc else {"street": street, "city": city, "countrycodes": cc}))
        if pc and city:
            tries.append(("postcode", {"postalcode": pc, "city": city, "countrycodes": cc}))
        if city:
            tries.append(("city", {"city": city, "countrycodes": cc}))
        for prec, params in tries:
            hit = ask(params)
            if hit:
                out.append({"buyer": r["buyer"], "lat": hit["lat"], "lon": hit["lon"], "precision": prec, "place": hit["name"]})
                break
        if k % 100 == 0:
            print(f"{k}/{len(rows)} buyers, {len(out)} placed", flush=True)
    pd.DataFrame(out).to_parquet(ROOT / "data" / "buyer_geo.parquet", index=False)
    print(f"{len(out)}/{len(rows)} buyers geocoded:", pd.Series([o["precision"] for o in out]).value_counts().to_dict())
