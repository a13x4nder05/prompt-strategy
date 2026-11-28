"""Pull type-B (external, non-challenge) data and save tidy tables to data/B_*.parquet.
Sources (all public, no key):
  Eurostat API  - regional (NUTS2) health capacity, demography, economy; country health tech & spending
  EU Cohesion open data (cohesiondata.ec.europa.eu) - health infrastructure/equipment investments 2021-27
  World Bank API - country fallbacks for NO/CH/GB/IS
Each table: geo, year, feature, value  (geo = NUTS2 code or 2-letter country)"""
import pathlib, requests, pandas as pd, json, time
import eurostat as es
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
    b = es.get("hlth_rs_bdsrg2", sinceTimePeriod=S, unit="P_HTHAB"); add(b, "beds_per_100k")
    b = es.get("hlth_rs_bdsrg2", sinceTimePeriod=S, unit="NR"); add(b, "beds_total")
    p = es.get("hlth_rs_prsrg", sinceTimePeriod=S, unit="P_HTHAB", isco08=["OC221", "OC222_322"])
    add(p[p.isco08 == "OC221"], "physicians_per_100k"); add(p[p.isco08 == "OC222_322"], "nurses_per_100k")
    a = es.get("demo_r_pjanaggr3", sinceTimePeriod=S, sex="T", age=["TOTAL", "Y_GE65"], unit="NR")
    w = a.pivot_table(index=["geo", "time"], columns="age", values="value").reset_index()
    w["share65"] = w.Y_GE65 / w.TOTAL * 100; add(w, "pop_share_65plus", val="share65"); add(w, "population", val="TOTAL")
    g = es.get("nama_10r_2gdp", sinceTimePeriod=S, unit="PPS_EU27_2020_HAB"); add(g, "gdp_pps_per_hab")
    l = es.get("demo_r_mlifexp", sinceTimePeriod=S, sex="T", age="Y_LT1"); add(l, "life_expectancy")
    d = es.get("hlth_cd_asdr2", sinceTimePeriod=S, sex="T", age="TOTAL", icd10=["A-R_V-Y", "C", "I"], unit="RT")
    add(d[d.icd10 == "A-R_V-Y"], "death_rate_std"); add(d[d.icd10 == "C"], "cancer_death_rate_std"); add(d[d.icd10 == "I"], "circulatory_death_rate_std")
    h = es.get("hlth_co_disch2t", sinceTimePeriod=S, age="TOTAL", sex="T", icd10="A-T_Z_XNB", indic_he="INPAT", unit="P_HTHAB")
    add(h, "inpatient_discharges_per_100k")
    u = es.get("lfst_r_lfu3rt", sinceTimePeriod=S, sex="T", age="Y15-74", isced11="TOTAL"); add(u, "unemployment_rate")

# ---------------- Eurostat country level ----------------
def eurostat_country():
    m = es.get("hlth_rs_medim", sinceTimePeriod=S, unit="P_HTHAB", icha_hp="HP1_3")
    if m.empty: m = es.get("hlth_rs_medim", sinceTimePeriod=S, unit="P_HTHAB")
    for f, g in m.groupby("facility"):
        add(g.groupby(["geo", "time"], as_index=False).value.max(), f"units_{f.lower()}_per_100k")
    e = es.get("hlth_co_exam", sinceTimePeriod=S, unit="P_HTHAB", icha_hp="HP1_3")
    for f, g in e.groupby("facility"): add(g, f"exams_{f.lower()}_per_100k")
    x = es.get("gov_10a_exp", sinceTimePeriod=S, sector="S13", cofog99=["GF07", "GF0701", "GF0703"], na_item=["P51G", "TE"], unit=["PC_GDP", "MIO_EUR"])
    for (c, n, u), g in x.groupby(["cofog99", "na_item", "unit"]):
        add(g, f"gov_{ {'P51G':'capex','TE':'spend'}[n] }_{ {'GF07':'health','GF0701':'medprod','GF0703':'hospital'}[c] }_{u.lower()}")
    s = es.get("hlth_sha11_hf", sinceTimePeriod=S, icha11_hf=["TOT_HF", "HF1"], unit=["EUR_HAB", "PC_GDP"])
    for (f, u), g in s.groupby(["icha11_hf", "unit"]): add(g, f"health_exp_{f.lower()}_{u.lower()}")
    d = es.get("gov_10dd_edpt1", sinceTimePeriod=S, sector="S13", na_item=["B9", "GD"], unit="PC_GDP")
    add(d[d.na_item == "B9"], "gov_balance_pc_gdp"); add(d[d.na_item == "GD"], "gov_debt_pc_gdp")
    i = es.get("prc_hicp_aind", sinceTimePeriod=S, coicop="CP00", unit="RCH_A_AVG"); add(i, "inflation_hicp")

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
