"""Build the region x year panel.
Unit: NUTS2 region (from TED place-of-performance), years 2018-2026.
Target y: number of medtech CALLS (TED cn-* notices with a CPV under 331xxxxx / 33000000) in region r and year t.
A features (from tender history itself, i.e. the 'obvious' cycle signals): lagged calls, lagged awards 4-7y ago
  (equipment replacement cycle), PINs last year, pharma activity, corrections/modifications.
B features (external, data/B_long.parquet): regional NUTS2 value if present, else country value; taken as the
  latest value available up to t-2 (statistics are published with ~2 years delay, so this avoids look-ahead)."""
import pathlib, glob, json, pandas as pd, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]; DATA = ROOT / "data"
ISO3 = {"AUT":"AT","BEL":"BE","BGR":"BG","HRV":"HR","CYP":"CY","CZE":"CZ","DNK":"DK","EST":"EE","FIN":"FI","FRA":"FR","DEU":"DE","GRC":"EL","HUN":"HU","ISL":"IS","IRL":"IE","ITA":"IT","LVA":"LV","LTU":"LT","LUX":"LU","MLT":"MT","NLD":"NL","NOR":"NO","POL":"PL","PRT":"PT","ROU":"RO","SVK":"SK","SVN":"SI","ESP":"ES","SWE":"SE","CHE":"CH","GBR":"GB"}

def load_ted():
    fs = sorted(glob.glob(str(ROOT / "data_raw/ted/ted_cpv33_*.jsonl")))
    d = pd.concat([pd.read_json(f, lines=True, dtype=False) for f in fs], ignore_index=True)
    d = d.drop_duplicates("publication-number")
    d["year"] = d["publication-date"].str[:4].astype(int)
    cpv = d["classification-cpv"].apply(lambda x: x if isinstance(x, list) else [])
    d["is_medtech"] = cpv.apply(lambda c: any(x.startswith("331") or x == "33000000" for x in c))
    d["is_pharma"] = cpv.apply(lambda c: any(x.startswith("336") for x in c))
    pop = d["place-of-performance"].apply(lambda x: [p for p in x if isinstance(p, str) and len(p) >= 4 and p[:2].isalpha() and p[2:].isalnum() and p[:3] not in ISO3] if isinstance(x, list) else [])
    d["nuts2"] = pop.apply(lambda x: x[0][:4] if x else None)
    d["country"] = d["buyer-country"].apply(lambda x: ISO3.get(x[0]) if isinstance(x, list) and x else None)
    d["nuts2"] = d.nuts2.str.replace("^GR", "EL", regex=True).str.replace("^UK", "GB", regex=True)
    t = d["notice-type"].fillna("")
    d["kind"] = np.select([t.str.startswith("cn-"), t.str.startswith("can-standard") | t.str.startswith("can-social"),
                           t.str.startswith("pin"), t.isin(["corr", "can-modif"]), t == "veat"],
                          ["call", "award", "pin", "change", "direct"], "other")
    return d

def counts(d):
    d = d[d.nuts2.notna()]
    g = d.groupby(["nuts2", "year"])
    c = pd.DataFrame({
        "calls_med": g.apply(lambda x: ((x.kind == "call") & x.is_medtech).sum()),
        "awards_med": g.apply(lambda x: ((x.kind == "award") & x.is_medtech).sum()),
        "pins_med": g.apply(lambda x: ((x.kind == "pin") & x.is_medtech).sum()),
        "direct_med": g.apply(lambda x: ((x.kind == "direct") & x.is_medtech).sum()),
        "changes_med": g.apply(lambda x: ((x.kind == "change") & x.is_medtech).sum()),
        "calls_pharma": g.apply(lambda x: ((x.kind == "call") & x.is_pharma).sum()),
        "buyers_med": g.apply(lambda x: x.loc[x.is_medtech, "buyer-name"].nunique()),
    }).reset_index()
    regions = c.nuts2.unique(); years = range(2017, 2027)   # TED search returns CPV-coded notices only from Nov 2016
    full = pd.MultiIndex.from_product([regions, years], names=["nuts2", "year"]).to_frame(index=False)
    return full.merge(c, how="left").fillna(0)

def add_A(p):
    p = p.sort_values(["nuts2", "year"]).copy(); g = p.groupby("nuts2")
    for k in (1, 2, 3): p[f"A_calls_lag{k}"] = g.calls_med.shift(k)
    p["A_calls_mean_lag1_3"] = p[["A_calls_lag1", "A_calls_lag2", "A_calls_lag3"]].mean(axis=1)
    p["A_calls_hist_mean"] = g.calls_med.transform(lambda s: s.shift(1).expanding().mean())   # long-run level (region 'fixed effect')
    p["A_awards_hist_mean"] = g.awards_med.transform(lambda s: s.shift(1).expanding().mean())
    p["A_calls_trend"] = p.A_calls_lag1 - p.A_calls_lag2
    for k in (4, 5, 6, 7): p[f"A_awards_lag{k}"] = g.awards_med.shift(k)   # replacement cycle (TED CPV history usable from 2017)
    p["A_awards_lag1"] = g.awards_med.shift(1)
    p["A_pins_lag1"] = g.pins_med.shift(1)
    p["A_direct_lag1"] = g.direct_med.shift(1)
    p["A_changes_lag1"] = g.changes_med.shift(1)
    p["A_pharma_calls_lag1"] = g.calls_pharma.shift(1)
    p["A_buyers_lag1"] = g.buyers_med.shift(1)
    return p

def add_B(p):
    B = pd.read_parquet(DATA / "B_long.parquet").dropna(subset=["value"])
    B = B.groupby(["geo", "feature", "year"], as_index=False).value.mean()
    feats = sorted(B.feature.unique()); out = {}
    p["country"] = p.nuts2.str[:2]
    for f in feats:
        b = B[B.feature == f]
        reg = b[b.geo.str.len() == 4].pivot(index="geo", columns="year", values="value")
        cty = b[b.geo.str.len() == 2].pivot(index="geo", columns="year", values="value")
        def latest(tab, key, yr):
            if key not in tab.index: return np.nan
            s = tab.loc[key]; s = s[(s.index <= yr - 2)].dropna()          # as of t-2: no look-ahead
            return s.iloc[-1] if len(s) else np.nan
        def change(tab, key, yr):
            if key not in tab.index: return np.nan
            s = tab.loc[key].dropna(); s = s[s.index <= yr - 2]
            return (s.iloc[-1] - s.iloc[-4]) / abs(s.iloc[-4]) if len(s) >= 4 and s.iloc[-4] else np.nan
        v = [latest(reg, r, y) for r, y in zip(p.nuts2, p.year)]
        vc = [latest(cty, c, y) for c, y in zip(p.country, p.year)]
        out[f"B_{f}"] = np.where(pd.isna(v), vc, v)
        if not f.startswith("cohesion"):
            ch = [change(reg, r, y) for r, y in zip(p.nuts2, p.year)]
            chc = [change(cty, c, y) for c, y in zip(p.country, p.year)]
            out[f"B_{f}_chg3y"] = np.where(pd.isna(ch), chc, ch)
    Bdf = pd.DataFrame(out, index=p.index)
    # per-capita versions of totals where it matters
    if "B_beds_total" in Bdf and "B_population" in Bdf:
        Bdf["B_beds_per_100k_derived"] = Bdf.B_beds_total / Bdf.B_population * 1e5
    for c in [c for c in Bdf if c.startswith("B_cohesion") and not c.endswith("chg3y")]:
        Bdf[c] = Bdf[c].fillna(0)  # no selected/planned health investment recorded = 0
        Bdf[c + "_per_cap"] = Bdf[c] / Bdf.get("B_population")
    return pd.concat([p, Bdf], axis=1)

if __name__ == "__main__":
    d = load_ted()
    d[["publication-number", "year", "notice-type", "kind", "is_medtech", "is_pharma", "nuts2", "country"]].to_parquet(DATA / "ted_notices_slim.parquet")
    print("TED notices", len(d), "with NUTS2", d.nuts2.notna().mean().round(3), d.groupby("year").size().to_dict())
    p = add_B(add_A(counts(d)))
    p.to_parquet(DATA / "panel_region_year.parquet")
    print("panel", p.shape, "regions", p.nuts2.nunique(), "B cols", sum(c.startswith("B_") for c in p))
    print(p.groupby("year").calls_med.sum().to_dict())
